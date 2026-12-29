"""Remote Streamable HTTP MCP server ("Lightroom for AI Agents") wrapping CreativeWorkshop-for-Agents.

Designed for Cloudflare Containers + ChatGPT App (`openai/fileParams`) and standard remote MCP
clients. Runs stateless JSON-RPC over Streamable HTTP so the container sleeps cleanly after 45s
of inactivity while original assets (60m), output files (60m), and recipes (24h/7d) persist in
Cloudflare Durable Object SQLite.
"""
from __future__ import annotations

import base64
import contextlib
import contextvars
import io
import ipaddress
import json
import mimetypes
import os
import re
import secrets
import shutil
import socket
import sys
import tempfile
import time
import urllib.parse
from typing import Any

import anyio
import httpx
import mcp.types as types
from mcp.server.lowlevel import Server
from mcp.server.streamable_http_manager import StreamableHTTPSessionManager
from mcp.server.transport_security import TransportSecuritySettings
from PIL import Image
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse, Response
from starlette.routing import Route

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from assembly.compose import compose  # noqa: E402
from cloudflare import darkroom  # noqa: E402

PORT = int(os.environ.get("PORT", "8080"))
MAX_DOWNLOAD_BYTES = int(os.environ.get("CW_MAX_DOWNLOAD_BYTES", str(20 * 1024 * 1024)))
FILE_TTL_SECONDS = int(os.environ.get("CW_CONTAINER_FILE_TTL_SECONDS", "900"))
ASSET_TTL_SECONDS = int(os.environ.get("CW_CONTAINER_ASSET_TTL_SECONDS", "3600"))
VARIANT_RECIPE_TTL_SECONDS = 24 * 60 * 60
SAVED_RECIPE_TTL_SECONDS = 7 * 24 * 60 * 60
PREVIEW_MAX_SIDE = int(os.environ.get("CW_PREVIEW_MAX_SIDE", "1400"))

FILES_ROOT = os.environ.get("CW_FILES_ROOT", os.path.join(tempfile.gettempdir(), "cw_remote_files"))
ASSETS_ROOT = os.environ.get("CW_ASSETS_ROOT", os.path.join(tempfile.gettempdir(), "cw_remote_assets"))
ALLOW_LOCAL_HTTP = os.environ.get("CW_ALLOW_LOCAL_HTTP", "0") == "1"

os.makedirs(FILES_ROOT, exist_ok=True)
os.makedirs(ASSETS_ROOT, exist_ok=True)

_ASSET_ID_RE = re.compile(r"^ast_[0-9a-f]{24}$")
_RECIPE_ID_RE = re.compile(r"^rcp_[0-9a-f]{16}$")

_REQUEST_ORIGIN: contextvars.ContextVar[str] = contextvars.ContextVar("cw_request_origin", default="")
_RUN_LOCK = anyio.Semaphore(1)
_SYSTEM_CACHE: dict[str, Any] | None = None
_FILE_META: dict[str, dict[str, Any]] = {}
_ASSET_META: dict[str, dict[str, Any]] = {}
_RECIPES: dict[str, dict[str, Any]] = {}

SERVER_INSTRUCTIONS = (
    "Portrait Retouch MCP is a deterministic Lightroom-style photo darkroom for real photography "
    "(修图 / 人像提亮 / 调色 / 风格对比 / 抠图). It preserves the real person's facial identity, skin "
    "texture, and original pixels without generative redrawing.\n"
    "Recommended workflow when the user uploads a photo and asks to retouch or explore styles "
    "('帮我修图', '给我修几张看看', '把脸调亮'):\n"
    "1. Call `analyze_photo` first to cache the lossless original as `asset_id` and read objective "
    "exposure, 8-band HSL color presence, face skin luminance, face-vs-background contrast, and EXIF.\n"
    "2. Call `render_variants` with that `asset_id` and 3-4 distinct Lightroom+HSL+face_brighten "
    "recipes to return ONE numbered contact sheet and reusable `recipe_id`s in a single call.\n"
    "3. When the user picks a style or asks for tweaks (e.g. '喜欢2号，脸再亮一点，背景红变酒红'), "
    "call `develop_photo` with `asset_id` + `recipe_id` + `overrides` to render the full-resolution "
    "lossless export from the original photo (never re-process a compressed preview).\n"
    "4. Always show the returned preview image and include the full-resolution download link. "
    "When saving images in a code sandbox, ALWAYS fetch `contact_sheet_url` or `download_url` "
    "directly with `curl -fsSL <url> -o /mnt/data/<filename>` — NEVER echo or decode base64 image "
    "strings in bash, and only download files you actually show to the user.\n"
    "5. For portraits with dark or ash-toned hair, keep `temperature` moderate (typically -18 to +18) "
    "and `face_warmth` near 0.0 to +0.08 to prevent cool cyan casts on hair highlights. "
    "Never silently fall back to generative image redrawing unless the user explicitly asks to "
    "generate or repaint new content."
)

FILE_PARAM_SCHEMA: dict[str, Any] = {
    "type": "object",
    "description": "Image file uploaded in chat (populated automatically by ChatGPT Apps / fileParams).",
    "properties": {
        "download_url": {"type": "string", "description": "Temporary download URL for the uploaded image."},
        "file_id": {"type": "string", "description": "Host file identifier."},
        "mime_type": {"type": "string", "description": "MIME type of the uploaded image."},
        "file_name": {"type": "string", "description": "Original filename."},
    },
    "required": ["download_url", "file_id"],
}

_HSL_BAND_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "hue": {"type": "number", "minimum": -100, "maximum": 100},
        "saturation": {"type": "number", "minimum": -100, "maximum": 100},
        "luminance": {"type": "number", "minimum": -100, "maximum": 100},
    },
}

RECIPE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "description": (
        "Deterministic Lightroom-style Develop recipe (all fields optional; 0 = neutral). "
        "Combine tone, color, 8-band HSL, face fill light, and film finishing in one float32 pass."
    ),
    "properties": {
        "exposure": {"type": "number", "minimum": -2.0, "maximum": 2.0, "description": "EV stops (-2 to +2)."},
        "contrast": {"type": "number", "minimum": -100, "maximum": 100},
        "highlights": {"type": "number", "minimum": -100, "maximum": 100},
        "shadows": {"type": "number", "minimum": -100, "maximum": 100},
        "whites": {"type": "number", "minimum": -100, "maximum": 100},
        "blacks": {"type": "number", "minimum": -100, "maximum": 100},
        "fade": {"type": "number", "minimum": 0, "maximum": 100, "description": "Matte film lifted blacks."},
        "temperature": {"type": "number", "minimum": -100, "maximum": 100, "description": "Cool (-) to warm (+)."},
        "temperature_shift": {
            "type": "number",
            "minimum": -2000,
            "maximum": 2000,
            "description": "Optional Kelvin alias for temperature (-2000 to +2000; mapped via / 20).",
        },
        "tint": {"type": "number", "minimum": -100, "maximum": 100, "description": "Green (-) to magenta (+)."},
        "vibrance": {"type": "number", "minimum": -100, "maximum": 100, "description": "Skin-safe smart saturation."},
        "saturation": {"type": "number", "minimum": -100, "maximum": 100},
        "hsl": {
            "type": "object",
            "description": "8-band independent HSL adjustments (hue/saturation/luminance in -100..100).",
            "properties": {band: _HSL_BAND_SCHEMA for band in darkroom.HSL_BAND_NAMES},
        },
        "protect_skin_in_hsl": {
            "type": "boolean",
            "default": True,
            "description": "Shield detected face skin when adjusting red/yellow bands unless orange is explicitly tuned.",
        },
        "split_tone": {
            "type": "object",
            "properties": {
                "highlights_hue": {"type": "number", "minimum": 0, "maximum": 360},
                "highlights_sat": {"type": "number", "minimum": 0, "maximum": 100},
                "shadows_hue": {"type": "number", "minimum": 0, "maximum": 360},
                "shadows_sat": {"type": "number", "minimum": 0, "maximum": 100},
                "balance": {"type": "number", "minimum": -100, "maximum": 100},
            },
        },
        "clarity": {"type": "number", "minimum": -100, "maximum": 100, "description": "Midtone local contrast."},
        "texture": {"type": "number", "minimum": -100, "maximum": 100, "description": "Fine surface texture."},
        "sharpen": {"type": "number", "minimum": -100, "maximum": 100},
        "vignette": {"type": "number", "minimum": -100, "maximum": 100, "description": "Negative darkens corners."},
        "grain": {"type": "number", "minimum": 0, "maximum": 100, "description": "Organic monochrome film grain."},
        "face_brighten": {"type": "number", "minimum": 0, "maximum": 1, "description": "Edge-aware CIELAB face fill light."},
        "face_warmth": {"type": "number", "minimum": -1, "maximum": 1},
        "face_feather": {"type": "number", "minimum": 0.05, "maximum": 1},
        "face_protect_features": {"type": "boolean", "default": True},
        "face_selector": {"type": "string", "default": "all"},
        "face_confidence": {"type": "number", "minimum": 0.1, "maximum": 0.99},
        "background_exposure": {
            "type": "number",
            "minimum": -1.5,
            "maximum": 1.5,
            "description": "Soft background light separation around detected portrait subjects.",
        },
    },
}

DEFAULT_VARIANTS: list[dict[str, Any]] = [
    {
        "name": "Clean Natural Portrait",
        "recipe": {
            "exposure": 0.15,
            "highlights": -20,
            "shadows": 18,
            "contrast": 8,
            "vibrance": 10,
            "face_brighten": 0.42,
            "face_warmth": 0.0,
            "clarity": 4,
            "sharpen": 10,
        },
    },
    {
        "name": "Warm Editorial Film",
        "recipe": {
            "exposure": 0.10,
            "highlights": -28,
            "shadows": 22,
            "blacks": 8,
            "fade": 10,
            "temperature": 12,
            "vibrance": 12,
            "hsl": {"red": {"luminance": -15, "saturation": -8}, "orange": {"luminance": 12, "saturation": -8}},
            "face_brighten": 0.45,
            "face_warmth": 0.08,
            "vignette": -14,
            "grain": 14,
        },
    },
    {
        "name": "Classic Negative",
        "recipe": {
            "exposure": 0.05,
            "contrast": 16,
            "highlights": -25,
            "shadows": 12,
            "temperature": -6,
            "tint": 4,
            "saturation": -8,
            "hsl": {
                "red": {"hue": -10, "saturation": -12, "luminance": -20},
                "yellow": {"saturation": -18},
                "blue": {"hue": -12, "saturation": -10},
            },
            "split_tone": {"highlights_hue": 42, "highlights_sat": 14, "shadows_hue": 195, "shadows_sat": 16},
            "face_brighten": 0.40,
            "vignette": -18,
            "grain": 18,
        },
    },
    {
        "name": "Japanese Cream",
        "recipe": {
            "exposure": 0.25,
            "contrast": -10,
            "highlights": -18,
            "shadows": 30,
            "fade": 14,
            "temperature": -8,
            "vibrance": -6,
            "hsl": {"orange": {"luminance": 16, "saturation": -14}, "yellow": {"saturation": -20}},
            "face_brighten": 0.35,
            "clarity": -6,
            "grain": 8,
        },
    },
]


def _get_system() -> dict[str, Any]:
    global _SYSTEM_CACHE
    if _SYSTEM_CACHE is None:
        os.environ.setdefault("CW_DEFER_CATALOG", "1")
        _SYSTEM_CACHE = compose(os.path.join(REPO_ROOT, "assembly", "default.yaml"))
    return _SYSTEM_CACHE


def _installed_providers() -> set[str]:
    envs_dir = os.path.join(REPO_ROOT, ".cw", "envs")
    if not os.path.isdir(envs_dir):
        return set()
    return {
        name for name in os.listdir(envs_dir)
        if os.path.isdir(os.path.join(envs_dir, name))
    }


def _ready_image_blocks() -> list[dict[str, Any]]:
    registry = _get_system()["registry"]
    installed = _installed_providers()
    ready = []
    for block in registry.blocks():
        if block.get("defined_by") != "spec":
            continue
        inputs = block.get("inputs") or {}
        outputs = block.get("outputs") or {}
        primary_in = next((p for p in inputs.values() if p.get("primary")), None)
        primary_out = next((p for p in outputs.values() if p.get("primary")), None)
        if not primary_in or primary_in.get("type") != "Image":
            continue
        if not primary_out or primary_out.get("type") != "Image":
            continue
        if any(not p.get("primary") and not p.get("optional") for p in inputs.values()):
            continue
        impls = block.get("implementations") or []
        if not impls:
            continue
        provider_names = {i.get("machine") for i in impls if i.get("kind") == "provider"}
        if installed and not (provider_names & installed):
            continue
        ready.append(block)
    ready.sort(key=lambda b: b["id"])
    return ready


def _validate_public_url(url: str) -> urllib.parse.ParseResult:
    parsed = urllib.parse.urlparse(url.strip())
    if parsed.scheme not in ("https", "http"):
        raise ValueError("Only https:// image URLs are allowed.")
    if parsed.scheme == "http" and not ALLOW_LOCAL_HTTP:
        raise ValueError("Refusing insecure http:// image URL; use https://.")
    host = parsed.hostname
    if not host:
        raise ValueError("Image URL is missing a hostname.")
    if ALLOW_LOCAL_HTTP and host in ("127.0.0.1", "localhost", "::1"):
        return parsed
    try:
        infos = socket.getaddrinfo(host, parsed.port or (443 if parsed.scheme == "https" else 80), type=socket.SOCK_STREAM)
    except OSError as exc:
        raise ValueError(f"Could not resolve image host {host!r}: {exc}") from exc
    if not infos:
        raise ValueError(f"No IP addresses resolved for host {host!r}.")
    for info in infos:
        ip = ipaddress.ip_address(info[4][0])
        if (
            ip.is_private
            or ip.is_loopback
            or ip.is_link_local
            or ip.is_multicast
            or ip.is_reserved
            or ip.is_unspecified
        ):
            raise ValueError(f"Refusing to fetch non-public address for host {host!r}.")
    return parsed


def _safe_stem(name: str | None) -> str:
    base = os.path.splitext(os.path.basename(name or "photo"))[0]
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", base).strip("._-")
    return (cleaned or "photo")[:64]


def _cleanup_expired() -> None:
    now = time.time()
    for token in list(_FILE_META.keys()):
        meta = _FILE_META.get(token)
        if not meta or meta["expires_at"] <= now:
            _FILE_META.pop(token, None)
            shutil.rmtree(os.path.join(FILES_ROOT, token), ignore_errors=True)
    for asset_id in list(_ASSET_META.keys()):
        meta = _ASSET_META.get(asset_id)
        if not meta or meta["expires_at"] <= now:
            _ASSET_META.pop(asset_id, None)
            try:
                if meta and os.path.isfile(meta["path"]):
                    os.remove(meta["path"])
            except OSError:
                pass
    for recipe_id in list(_RECIPES.keys()):
        rec = _RECIPES.get(recipe_id)
        if not rec or rec["expires_at"] <= now:
            _RECIPES.pop(recipe_id, None)


def _save_asset_bytes(raw: bytes, filename: str, asset_id: str | None = None) -> str:
    _cleanup_expired()
    aid = asset_id if (asset_id and _ASSET_ID_RE.match(asset_id)) else f"ast_{secrets.token_hex(12)}"
    dest = os.path.join(ASSETS_ROOT, f"{aid}.bin")
    with open(dest, "wb") as f:
        f.write(raw)
    _ASSET_META[aid] = {
        "path": dest,
        "filename": filename or "photo.png",
        "size": len(raw),
        "expires_at": time.time() + ASSET_TTL_SECONDS,
    }
    return aid


def _read_asset_bytes(asset_id: str) -> tuple[bytes, str]:
    _cleanup_expired()
    if not _ASSET_ID_RE.match(asset_id):
        raise ValueError(f"Invalid asset_id {asset_id!r}.")
    meta = _ASSET_META.get(asset_id)
    if not meta or not os.path.isfile(meta["path"]):
        raise ValueError(
            f"Asset {asset_id!r} not found or expired (60-minute TTL). Please re-attach the photo."
        )
    meta["expires_at"] = time.time() + ASSET_TTL_SECONDS
    with open(meta["path"], "rb") as f:
        return f.read(), str(meta.get("filename") or "photo.png")


async def _fetch_remote_bytes(url: str) -> bytes:
    current = url
    async with httpx.AsyncClient(follow_redirects=False, timeout=httpx.Timeout(45.0, connect=15.0)) as client:
        for _ in range(6):
            _validate_public_url(current)
            async with client.stream("GET", current, headers={"User-Agent": "CreativeWorkshop-MCP/2.0"}) as resp:
                if resp.status_code in (301, 302, 303, 307, 308):
                    location = resp.headers.get("location")
                    if not location:
                        raise ValueError("Redirect response had no Location header.")
                    current = urllib.parse.urljoin(current, location)
                    continue
                if resp.status_code >= 400:
                    raise ValueError(f"Failed to download input image (HTTP {resp.status_code}).")
                content_len = resp.headers.get("content-length")
                if content_len and content_len.isdigit() and int(content_len) > MAX_DOWNLOAD_BYTES:
                    raise ValueError(f"Image exceeds the {MAX_DOWNLOAD_BYTES // (1024 * 1024)} MB size limit.")
                chunks: list[bytes] = []
                total = 0
                async for chunk in resp.aiter_bytes(65536):
                    total += len(chunk)
                    if total > MAX_DOWNLOAD_BYTES:
                        raise ValueError(f"Image exceeds the {MAX_DOWNLOAD_BYTES // (1024 * 1024)} MB size limit.")
                    chunks.append(chunk)
                return b"".join(chunks)
        raise ValueError("Too many redirects while downloading input image.")


async def _resolve_asset(arguments: dict[str, Any]) -> tuple[str, bytes, str]:
    """Resolve (asset_id, raw_bytes, filename) from `asset_id`, `photo`, or `image_url`."""
    explicit_asset_id = str(arguments.get("asset_id") or "").strip()
    photo = arguments.get("photo")
    image_url = str(arguments.get("image_url") or "").strip()

    source_url: str | None = None
    filename = "photo.png"
    if isinstance(photo, dict) and photo.get("download_url"):
        source_url = str(photo["download_url"]).strip()
        filename = str(photo.get("file_name") or "photo.png")
    elif image_url:
        source_url = image_url
        parsed = urllib.parse.urlparse(source_url)
        filename = os.path.basename(parsed.path) or "photo.png"

    # Case 1: Worker already staged bytes into `/internal/assets/{asset_id}` and rewrote URL.
    if source_url and source_url.startswith("internal://asset/"):
        aid = source_url.removeprefix("internal://asset/").strip()
        raw, stored_name = _read_asset_bytes(aid)
        return aid, raw, stored_name or filename

    # Case 2: Reusing a previously stored asset_id directly (no new photo/image_url).
    if not source_url and explicit_asset_id:
        raw, stored_name = _read_asset_bytes(explicit_asset_id)
        return explicit_asset_id, raw, stored_name

    # Case 3: Local/direct URL fetch (non-Cloudflare fallback or local tests).
    if source_url:
        raw = await _fetch_remote_bytes(source_url)
        aid = _save_asset_bytes(raw, filename, asset_id=explicit_asset_id or None)
        return aid, raw, filename

    raise ValueError("Provide `asset_id`, `photo` (attached image in ChatGPT), or `image_url` (public HTTPS URL).")


def _store_output_bytes(data: bytes, stem: str, suffix: str, ext: str) -> tuple[str, str, str, int]:
    _cleanup_expired()
    clean_ext = "jpg" if ext.lower() == "jpeg" else ext.lower().lstrip(".")
    filename = f"{stem}.{suffix}.{clean_ext}"
    token = secrets.token_hex(16)
    folder = os.path.join(FILES_ROOT, token)
    os.makedirs(folder, exist_ok=True)
    dest = os.path.join(folder, filename)
    with open(dest, "wb") as f:
        f.write(data)
    mime = mimetypes.guess_type(filename)[0] or "application/octet-stream"
    _FILE_META[token] = {
        "path": dest,
        "filename": filename,
        "mime": mime,
        "size": len(data),
        "expires_at": time.time() + FILE_TTL_SECONDS,
    }
    return token, filename, mime, len(data)


def _store_output_file(src_path: str, stem: str, suffix: str, fmt: str) -> tuple[str, str, str, int]:
    with open(src_path, "rb") as f:
        data = f.read()
    return _store_output_bytes(data, stem, suffix, fmt)


def _save_recipe_record(
    name: str,
    recipe: dict[str, Any],
    *,
    notes: str = "",
    ttl_seconds: int = VARIANT_RECIPE_TTL_SECONDS,
    saved: bool = False,
) -> dict[str, Any]:
    _cleanup_expired()
    clean_recipe = darkroom.merge_recipe(None, recipe)
    recipe_id = f"rcp_{secrets.token_hex(8)}"
    now = time.time()
    rec = {
        "recipe_id": recipe_id,
        "name": (name or "Untitled Look").strip()[:80],
        "recipe": clean_recipe,
        "notes": (notes or "").strip()[:400],
        "ttl_seconds": int(ttl_seconds),
        "saved": bool(saved),
        "expires_at": now + int(ttl_seconds),
    }
    _RECIPES[recipe_id] = rec
    return rec


def _get_recipe_record(recipe_id: str) -> dict[str, Any]:
    _cleanup_expired()
    if not _RECIPE_ID_RE.match(recipe_id):
        raise ValueError(f"Invalid recipe_id {recipe_id!r}.")
    rec = _RECIPES.get(recipe_id)
    if not rec:
        raise ValueError(f"Recipe {recipe_id!r} not found or expired. Call `list_recipes` to see available recipes.")
    return rec


def _make_preview_from_bytes(raw_bytes: bytes, keep_alpha: bool = False) -> types.ImageContent:
    with Image.open(io.BytesIO(raw_bytes)) as img:
        img.load()
        w, h = img.size
        scale = min(1.0, PREVIEW_MAX_SIDE / max(w, h))
        if scale < 1.0:
            img = img.resize((max(1, round(w * scale)), max(1, round(h * scale))), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        if keep_alpha and img.mode in ("RGBA", "LA", "PA"):
            img.save(buf, format="PNG", optimize=True)
            mime = "image/png"
        else:
            if img.mode != "RGB":
                img = img.convert("RGB")
            img.save(buf, format="JPEG", quality=88, optimize=True)
            mime = "image/jpeg"
    return types.ImageContent(type="image", data=base64.b64encode(buf.getvalue()).decode("ascii"), mimeType=mime)


def _public_file_url(token: str, filename: str) -> str:
    origin = _REQUEST_ORIGIN.get() or f"http://127.0.0.1:{PORT}"
    return f"{origin.rstrip('/')}/files/{token}/{urllib.parse.quote(filename)}"


def _run_cw_capability_sync(capability: str, raw: bytes, filename: str, settings: dict[str, Any] | None) -> tuple[bytes, str, dict[str, Any]]:
    with tempfile.TemporaryDirectory(prefix="cw_job_") as workdir:
        with Image.open(io.BytesIO(raw)) as probe:
            fmt = (probe.format or "PNG").lower()
            probe.verify()
        ext = "jpg" if fmt == "jpeg" else fmt
        stem = _safe_stem(filename)
        in_path = os.path.join(workdir, f"{stem}.{ext}")
        with open(in_path, "wb") as f:
            f.write(raw)
        system = _get_system()
        results = system["pipeline"].run(capability, [in_path], settings or None, None, {"workspace": workdir})
        out_ref = results[0].get("output") or next(iter(results[0]["outputs"].values()))
        with open(out_ref["path"], "rb") as f:
            out_bytes = f.read()
        return out_bytes, str(out_ref.get("format", "png")), dict(out_ref.get("props") or {})


def _tool_annotations(read_only: bool = True) -> types.ToolAnnotations:
    return types.ToolAnnotations(
        readOnlyHint=read_only,
        destructiveHint=False,
        idempotentHint=True,
        openWorldHint=False,
    )


mcp_server = Server("creative-workshop-portrait", instructions=SERVER_INSTRUCTIONS)


@mcp_server.list_tools()
async def handle_list_tools() -> list[types.Tool]:
    return [
        types.Tool(
            name="analyze_photo",
            title="Analyze photo exposure, color, and portrait lighting",
            description=(
                "Analyze an uploaded photo (照片分析 / 测光 / 肤色与色相分布) and store the lossless "
                "original as a reusable `asset_id` (60-minute TTL). Returns exposure, highlight/shadow "
                "clipping, 5 tonal zones, 16-bin luminance histogram, dominant HEX colors, 8-band HSL "
                "hue presence, YuNet portrait skin luminance & face-vs-background contrast, sharpness, "
                "camera EXIF (GPS stripped), and photography notes. Call this FIRST before `render_variants`."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "photo": FILE_PARAM_SCHEMA,
                    "image_url": {"type": "string", "description": "Optional public HTTPS image URL."},
                    "asset_id": {"type": "string", "description": "Optional existing asset_id to re-analyze."},
                },
            },
            annotations=_tool_annotations(True),
            _meta={"openai/fileParams": ["photo"]},
        ),
        types.Tool(
            name="render_variants",
            title="Render multiple editing styles as a numbered contact sheet",
            description=(
                "Generate 1 to 6 distinct photo editing styles in ONE fast call (一次生成多种修图风格对比图) "
                "using deterministic Lightroom Develop + 8-band HSL + face fill light, returning a single "
                "numbered contact sheet (Original, 1, 2, 3, 4) and reusable `recipe_id`s. Ideal when the "
                "user says '帮我修图' or '给我修几张看看'. Pass `asset_id` from `analyze_photo` or attach `photo`."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "asset_id": {"type": "string", "description": "Preferred: asset_id returned by `analyze_photo`."},
                    "photo": FILE_PARAM_SCHEMA,
                    "image_url": {"type": "string", "description": "Optional public HTTPS image URL."},
                    "variants": {
                        "type": "array",
                        "minItems": 1,
                        "maxItems": 6,
                        "description": (
                            "List of style variants to render (omit to use 4 curated portrait/film presets). "
                            "Each item has `name`, `recipe` (Lightroom/HSL/face params), and optional `base_recipe_id`."
                        ),
                        "items": {
                            "type": "object",
                            "properties": {
                                "name": {"type": "string", "description": "Short style label shown on the contact sheet."},
                                "base_recipe_id": {"type": "string", "description": "Optional existing recipe_id to build upon."},
                                "recipe": RECIPE_SCHEMA,
                            },
                            "required": ["name"],
                        },
                    },
                    "preview_size": {
                        "type": "integer",
                        "minimum": 512,
                        "maximum": 1600,
                        "default": 1024,
                        "description": "Long-side preview resolution for fast variant rendering (default 1024).",
                    },
                    "include_original": {"type": "boolean", "default": True},
                    "contact_sheet": {"type": "boolean", "default": True},
                },
            },
            annotations=_tool_annotations(True),
            _meta={"openai/fileParams": ["photo"]},
        ),
        types.Tool(
            name="develop_photo",
            title="Develop and export full-resolution photo with Lightroom + HSL recipe",
            description=(
                "Develop a photo in full resolution from the lossless original using Lightroom-style tone, "
                "white balance, 8-band HSL (单独调红/橙/黄等颜色且默认保护肤色), edge-aware face fill light, "
                "split toning, vignette, clarity, and film grain (精修与无损导出). Accepts `asset_id` (or `photo`) "
                "plus optional `recipe_id` and `recipe`/`overrides` to refine a chosen variant."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "asset_id": {"type": "string", "description": "Preferred: asset_id from `analyze_photo` or `render_variants`."},
                    "photo": FILE_PARAM_SCHEMA,
                    "image_url": {"type": "string", "description": "Optional public HTTPS image URL."},
                    "recipe_id": {"type": "string", "description": "Optional base recipe_id from `render_variants` or `save_recipe`."},
                    "recipe": RECIPE_SCHEMA,
                    "overrides": RECIPE_SCHEMA,
                    "output_format": {
                        "type": "string",
                        "enum": ["png", "jpeg"],
                        "default": "png",
                        "description": "Full-resolution export format: lossless 'png' (default) or high-quality 'jpeg'.",
                    },
                    "max_side": {
                        "type": "integer",
                        "minimum": 512,
                        "maximum": 8000,
                        "description": "Optional max long-side dimension; omit to export full original resolution.",
                    },
                },
            },
            annotations=_tool_annotations(True),
            _meta={"openai/fileParams": ["photo"]},
        ),
        types.Tool(
            name="save_recipe",
            title="Save a reusable color grading recipe",
            description=(
                "Save a photo editing recipe by name (保存调色配方，7天有效，方便整组照片统一风格). "
                "Provide `recipe` directly or promote an existing `recipe_id` with optional `overrides`."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "name": {"type": "string", "description": "Memorable recipe name, e.g. 'Christmas Cinema'."},
                    "recipe_id": {"type": "string", "description": "Optional existing variant recipe_id to save."},
                    "recipe": RECIPE_SCHEMA,
                    "overrides": RECIPE_SCHEMA,
                    "notes": {"type": "string", "description": "Optional notes on when to use this look."},
                },
                "required": ["name"],
            },
            annotations=_tool_annotations(True),
        ),
        types.Tool(
            name="list_recipes",
            title="List saved and recent editing recipes",
            description="List saved and recent `recipe_id`s stored on the server so they can be reused on new photos.",
            inputSchema={
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Optional substring filter on recipe name or notes."},
                },
            },
            annotations=_tool_annotations(True),
        ),
        types.Tool(
            name="brighten_face",
            title="Brighten face in portrait",
            description=(
                "Quick 1-click portrait fill light (人脸自然提亮 / 把模特脸调亮，100% 保留五官和背景像素): "
                "detects faces with YuNet, builds an edge-aware guided-filter mask protecting eyes/eyebrows/lips, "
                "and lifts face luminance in CIELAB."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "asset_id": {"type": "string", "description": "Optional existing asset_id."},
                    "photo": FILE_PARAM_SCHEMA,
                    "image_url": {"type": "string", "description": "Optional public HTTPS image URL."},
                    "amount": {"type": "number", "minimum": 0, "maximum": 1, "default": 0.45},
                    "warmth": {"type": "number", "minimum": -1, "maximum": 1, "default": 0.0},
                    "feather": {"type": "number", "minimum": 0.05, "maximum": 1, "default": 0.35},
                    "protect_features": {"type": "boolean", "default": True},
                    "face": {"type": "string", "default": "all"},
                    "confidence": {"type": "number", "minimum": 0.1, "maximum": 0.99, "default": 0.65},
                },
            },
            annotations=_tool_annotations(True),
            _meta={"openai/fileParams": ["photo"]},
        ),
        types.Tool(
            name="remove_background",
            title="Remove image background",
            description="Remove the background from a portrait or product photo offline (一键抠图 / 去背景), returning a transparent PNG.",
            inputSchema={
                "type": "object",
                "properties": {
                    "asset_id": {"type": "string", "description": "Optional existing asset_id."},
                    "photo": FILE_PARAM_SCHEMA,
                    "image_url": {"type": "string", "description": "Optional public HTTPS image URL."},
                },
            },
            annotations=_tool_annotations(True),
            _meta={"openai/fileParams": ["photo"]},
        ),
        types.Tool(
            name="list_capabilities",
            title="List installed CreativeWorkshop image utilities",
            description="List all installed low-level CreativeWorkshop image utilities (crop, resize, rotate, watermark, border, etc.).",
            inputSchema={
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "include_settings": {"type": "boolean", "default": False},
                },
            },
            annotations=_tool_annotations(True),
        ),
        types.Tool(
            name="run_image_utility",
            title="Run any installed CreativeWorkshop image utility",
            description="Run any installed single-image CreativeWorkshop utility by capability ID (discover with `list_capabilities`).",
            inputSchema={
                "type": "object",
                "properties": {
                    "asset_id": {"type": "string", "description": "Optional existing asset_id."},
                    "photo": FILE_PARAM_SCHEMA,
                    "image_url": {"type": "string", "description": "Optional public HTTPS image URL."},
                    "capability": {"type": "string"},
                    "settings": {"type": "object"},
                },
                "required": ["capability"],
            },
            annotations=_tool_annotations(True),
            _meta={"openai/fileParams": ["photo"]},
        ),
    ]


@mcp_server.call_tool()
async def handle_call_tool(
    name: str,
    arguments: dict[str, Any] | None,
) -> list[types.TextContent | types.ImageContent]:
    try:
        return await _dispatch_tool(name, arguments or {})
    except Exception as exc:
        err = getattr(exc, "error", None)
        if isinstance(err, dict):
            msg = f"{err.get('code', 'error')}: {err.get('message', '')}"
            if err.get("fix"):
                msg += f" ({err['fix']})"
        else:
            detail = str(exc).strip() or repr(exc)
            msg = f"{type(exc).__name__}: {detail}"
        raise RuntimeError(msg) from exc


async def _dispatch_tool(
    name: str,
    args: dict[str, Any],
) -> list[types.TextContent | types.ImageContent]:
    if name == "analyze_photo":
        asset_id, raw, filename = await _resolve_asset(args)
        t0 = time.monotonic()
        async with _RUN_LOCK:
            bgr, _alpha, _icc = await anyio.to_thread.run_sync(darkroom.read_image_bytes, raw)
            report = await anyio.to_thread.run_sync(darkroom.analyze_photo, bgr, raw)
        elapsed = time.monotonic() - t0
        payload = {
            "asset_id": asset_id,
            "filename": filename,
            "seconds": round(elapsed, 3),
            "asset_ttl_minutes": 60,
            **report,
        }
        return [types.TextContent(type="text", text=json.dumps(payload, indent=2, ensure_ascii=False))]

    if name == "render_variants":
        asset_id, raw, filename = await _resolve_asset(args)
        stem = _safe_stem(filename)
        raw_variants = args.get("variants")
        if not raw_variants:
            raw_variants = DEFAULT_VARIANTS
        if not isinstance(raw_variants, list) or not (1 <= len(raw_variants) <= 6):
            raise ValueError("`variants` must be a list of 1 to 6 style entries.")
        preview_size = max(512, min(1600, int(args.get("preview_size", 1024))))
        include_original = bool(args.get("include_original", True))
        make_sheet = bool(args.get("contact_sheet", True))

        # Resolve and validate all recipes up front before touching pixels.
        resolved_specs: list[tuple[int, str, dict[str, Any]]] = []
        for idx, item in enumerate(raw_variants, start=1):
            if not isinstance(item, dict):
                raise ValueError(f"Variant #{idx} must be an object with `name` and optional `recipe`.")
            label = str(item.get("name") or f"Style {idx}").strip()[:48]
            base_recipe: dict[str, Any] | None = None
            base_id = str(item.get("base_recipe_id") or "").strip()
            if base_id:
                base_recipe = _get_recipe_record(base_id)["recipe"]
            merged = darkroom.merge_recipe(base_recipe, item.get("recipe"))
            resolved_specs.append((idx, label, merged))

        def _render_all_sync() -> tuple[bytes | None, list[tuple[int, str, dict[str, Any], bytes]]]:
            bgr, alpha, _icc = darkroom.read_image_bytes(raw)
            prev_bgr = darkroom.resize_preview(bgr, max_side=preview_size)
            prev_alpha = None
            if alpha is not None:
                if prev_bgr.shape[:2] != alpha.shape[:2]:
                    import cv2
                    prev_alpha = cv2.resize(alpha, (prev_bgr.shape[1], prev_bgr.shape[0]), interpolation=cv2.INTER_AREA)
                else:
                    prev_alpha = alpha

            panels: list[tuple[str, Any]] = []
            if include_original:
                panels.append(("Original", prev_bgr))
            rendered: list[tuple[int, str, dict[str, Any], bytes]] = []
            for idx, label, recipe in resolved_specs:
                out_bgr = darkroom.develop_image(prev_bgr, recipe, alpha=prev_alpha)
                panels.append((f"{idx} · {label}", out_bgr))
                jpg_bytes = darkroom.write_image_bytes(out_bgr, None, None, fmt="jpeg", quality=88)
                rendered.append((idx, label, recipe, jpg_bytes))

            sheet_bytes = darkroom.render_contact_sheet(panels, max_cell_side=min(768, preview_size)) if make_sheet else None
            return sheet_bytes, rendered

        t0 = time.monotonic()
        async with _RUN_LOCK:
            sheet_bytes, rendered = await anyio.to_thread.run_sync(_render_all_sync)
        elapsed = time.monotonic() - t0

        variant_summaries = []
        for idx, label, recipe, jpg_bytes in rendered:
            rec = _save_recipe_record(label, recipe, ttl_seconds=VARIANT_RECIPE_TTL_SECONDS, saved=False)
            v_token, v_fname, _mime, _sz = _store_output_bytes(jpg_bytes, stem, f"v{idx}", "jpg")
            variant_summaries.append({
                "index": idx,
                "name": label,
                "recipe_id": rec["recipe_id"],
                "preview_url": _public_file_url(v_token, v_fname),
                "recipe": rec["recipe"],
            })

        content: list[types.TextContent | types.ImageContent] = []
        sheet_url: str | None = None
        if sheet_bytes is not None:
            s_token, s_fname, _mime, s_bytes = _store_output_bytes(sheet_bytes, stem, "variants-sheet", "jpg")
            sheet_url = _public_file_url(s_token, s_fname)

        summary = {
            "asset_id": asset_id,
            "seconds": round(elapsed, 2),
            "contact_sheet_url": sheet_url,
            "variants": variant_summaries,
            "next_step": (
                "Ask the user which numbered style they prefer (or what to tweak), then call "
                "`develop_photo` with `asset_id`, `recipe_id`, and `overrides` for full-res export. "
                "Sandbox tip: fetch `contact_sheet_url` via `curl` into /mnt/data/; never echo base64 in bash."
            ),
        }
        lines = [f"Rendered {len(variant_summaries)} style variants in {elapsed:.2f}s (asset `{asset_id}`)."]
        if sheet_url:
            lines.append(f"Contact sheet (valid ~60 min, download via curl — do not echo base64): {sheet_url}")
            lines.append(f"![Style Comparison]({sheet_url})")
        for v in variant_summaries:
            lines.append(f"- **{v['index']} · {v['name']}** (`{v['recipe_id']}`): {v['preview_url']}")
        lines.append("")
        lines.append(f"```json\n{json.dumps(summary, indent=2, ensure_ascii=False)}\n```")
        content.append(types.TextContent(type="text", text="\n".join(lines)))

        if sheet_bytes is not None:
            content.append(types.ImageContent(
                type="image",
                data=base64.b64encode(sheet_bytes).decode("ascii"),
                mimeType="image/jpeg",
            ))
        else:
            for _idx, _label, _recipe, jpg_bytes in rendered[:4]:
                content.append(_make_preview_from_bytes(jpg_bytes))
        return content

    if name == "develop_photo":
        asset_id, raw, filename = await _resolve_asset(args)
        stem = _safe_stem(filename)
        base_recipe: dict[str, Any] | None = None
        base_name = "Custom Look"
        recipe_id_in = str(args.get("recipe_id") or "").strip()
        if recipe_id_in:
            rec_in = _get_recipe_record(recipe_id_in)
            base_recipe = rec_in["recipe"]
            base_name = rec_in["name"]

        merged = darkroom.merge_recipe(base_recipe, args.get("recipe"))
        merged = darkroom.merge_recipe(merged, args.get("overrides"))

        out_fmt = str(args.get("output_format") or "png").strip().lower()
        if out_fmt not in ("png", "jpeg", "jpg"):
            raise ValueError("`output_format` must be 'png' or 'jpeg'.")
        out_fmt = "jpeg" if out_fmt == "jpg" else out_fmt
        max_side = args.get("max_side")
        max_side_int = int(max_side) if max_side is not None else None

        def _develop_sync() -> tuple[bytes, int, int]:
            bgr, alpha, icc = darkroom.read_image_bytes(raw)
            if max_side_int is not None and max(bgr.shape[:2]) > max_side_int:
                bgr = darkroom.resize_preview(bgr, max_side=max_side_int)
                if alpha is not None:
                    import cv2
                    alpha = cv2.resize(alpha, (bgr.shape[1], bgr.shape[0]), interpolation=cv2.INTER_AREA)
            out_bgr = darkroom.develop_image(bgr, merged, alpha=alpha)
            out_bytes = darkroom.write_image_bytes(
                out_bgr,
                alpha if out_fmt == "png" else None,
                icc,
                fmt=out_fmt,
                quality=94,
            )
            return out_bytes, int(out_bgr.shape[1]), int(out_bgr.shape[0])

        t0 = time.monotonic()
        async with _RUN_LOCK:
            out_bytes, width, height = await anyio.to_thread.run_sync(_develop_sync)
        elapsed = time.monotonic() - t0

        rec_out = _save_recipe_record(base_name, merged, ttl_seconds=VARIANT_RECIPE_TTL_SECONDS, saved=False)
        token, out_fname, _mime, byte_size = _store_output_bytes(out_bytes, stem, "developed", out_fmt)
        download_url = _public_file_url(token, out_fname)
        preview = _make_preview_from_bytes(out_bytes)

        details = {
            "asset_id": asset_id,
            "recipe_id": rec_out["recipe_id"],
            "download_url": download_url,
            "filename": out_fname,
            "format": out_fmt,
            "width": width,
            "height": height,
            "bytes": byte_size,
            "seconds": round(elapsed, 2),
            "recipe": rec_out["recipe"],
            "expires_in_minutes": 60,
        }
        lines = [
            f"Developed full-resolution photo in {elapsed:.2f}s ({width}x{height}, {out_fmt.upper()}).",
            f"Full-resolution download (valid ~60 min, fetch via curl — do not echo base64): {download_url}",
            f"![Developed Photo]({download_url})",
            "",
            f"```json\n{json.dumps(details, indent=2, ensure_ascii=False)}\n```",
        ]
        return [types.TextContent(type="text", text="\n".join(lines)), preview]

    if name == "save_recipe":
        rec_name = str(args.get("name") or "").strip()
        if not rec_name:
            raise ValueError("`name` is required.")
        base_recipe = None
        source_id = str(args.get("recipe_id") or "").strip()
        if source_id:
            base_recipe = _get_recipe_record(source_id)["recipe"]
        merged = darkroom.merge_recipe(base_recipe, args.get("recipe"))
        merged = darkroom.merge_recipe(merged, args.get("overrides"))
        rec = _save_recipe_record(
            rec_name,
            merged,
            notes=str(args.get("notes") or ""),
            ttl_seconds=SAVED_RECIPE_TTL_SECONDS,
            saved=True,
        )
        return [
            types.TextContent(
                type="text",
                text=json.dumps({
                    "recipe_id": rec["recipe_id"],
                    "name": rec["name"],
                    "notes": rec["notes"],
                    "recipe": rec["recipe"],
                    "ttl_days": 7,
                }, indent=2, ensure_ascii=False),
            )
        ]

    if name == "list_recipes":
        _cleanup_expired()
        query = str(args.get("query") or "").strip().lower()
        items = sorted(
            _RECIPES.values(),
            key=lambda r: (not r.get("saved", False), -r["expires_at"]),
        )
        if query:
            items = [
                r for r in items
                if query in r["name"].lower() or query in r.get("notes", "").lower() or query in r["recipe_id"]
            ]
        out = [
            {
                "recipe_id": r["recipe_id"],
                "name": r["name"],
                "saved": bool(r.get("saved", False)),
                "notes": r.get("notes", ""),
                "recipe": r["recipe"],
            }
            for r in items
        ]
        return [types.TextContent(type="text", text=json.dumps({"count": len(out), "recipes": out}, indent=2, ensure_ascii=False))]

    if name == "brighten_face":
        asset_id, raw, filename = await _resolve_asset(args)
        stem = _safe_stem(filename)
        recipe = darkroom.merge_recipe(None, {
            "face_brighten": float(args.get("amount", 0.45)),
            "face_warmth": float(args.get("warmth", 0.0)),
            "face_feather": float(args.get("feather", 0.35)),
            "face_protect_features": bool(args.get("protect_features", True)),
            "face_selector": str(args.get("face", "all")),
            "face_confidence": float(args.get("confidence", 0.65)),
        })

        def _brighten_sync() -> tuple[bytes, int, int]:
            bgr, alpha, icc = darkroom.read_image_bytes(raw)
            out_bgr = darkroom.develop_image(bgr, recipe, alpha=alpha)
            out_bytes = darkroom.write_image_bytes(out_bgr, alpha, icc, fmt="png")
            return out_bytes, int(out_bgr.shape[1]), int(out_bgr.shape[0])

        t0 = time.monotonic()
        async with _RUN_LOCK:
            out_bytes, width, height = await anyio.to_thread.run_sync(_brighten_sync)
        elapsed = time.monotonic() - t0

        token, out_fname, _mime, byte_size = _store_output_bytes(out_bytes, stem, "brighten-faces", "png")
        download_url = _public_file_url(token, out_fname)
        preview = _make_preview_from_bytes(out_bytes)
        details = {
            "capability": "image.adjust.brighten-faces",
            "asset_id": asset_id,
            "download_url": download_url,
            "filename": out_fname,
            "format": "png",
            "width": width,
            "height": height,
            "bytes": byte_size,
            "seconds": round(elapsed, 2),
            "settings": recipe,
            "expires_in_minutes": 60,
        }
        lines = [
            f"Done (`image.adjust.brighten-faces` in {elapsed:.2f}s).",
            f"Full-resolution download (valid ~60 min, fetch via curl — do not echo base64): {download_url}",
            f"![Brightened Portrait]({download_url})",
            "",
            f"```json\n{json.dumps(details, indent=2, ensure_ascii=False)}\n```",
        ]
        return [types.TextContent(type="text", text="\n".join(lines)), preview]

    if name == "remove_background":
        asset_id, raw, filename = await _resolve_asset(args)
        stem = _safe_stem(filename)
        t0 = time.monotonic()
        async with _RUN_LOCK:
            out_bytes, out_fmt, props = await anyio.to_thread.run_sync(
                _run_cw_capability_sync, "image.background.remove", raw, filename, None
            )
        elapsed = time.monotonic() - t0
        token, out_fname, _mime, byte_size = _store_output_bytes(out_bytes, stem, "nobg", out_fmt)
        download_url = _public_file_url(token, out_fname)
        preview = _make_preview_from_bytes(out_bytes, keep_alpha=True)
        details = {
            "capability": "image.background.remove",
            "asset_id": asset_id,
            "download_url": download_url,
            "filename": out_fname,
            "format": out_fmt,
            "bytes": byte_size,
            "seconds": round(elapsed, 2),
            "props": props,
            "expires_in_minutes": 60,
        }
        lines = [
            f"Done (`image.background.remove` in {elapsed:.2f}s).",
            f"Full-resolution transparent PNG (valid ~60 min, fetch via curl — do not echo base64): {download_url}",
            f"![Background Removed]({download_url})",
            "",
            f"```json\n{json.dumps(details, indent=2, ensure_ascii=False)}\n```",
        ]
        return [types.TextContent(type="text", text="\n".join(lines)), preview]

    if name == "list_capabilities":
        query = str(args.get("query") or "").strip().lower()
        include_settings = bool(args.get("include_settings", False))
        blocks = _ready_image_blocks()
        if query:
            blocks = [
                b for b in blocks
                if query in b["id"].lower() or query in (b.get("summary") or "").lower()
            ]
        items = []
        for b in blocks:
            entry: dict[str, Any] = {"id": b["id"], "summary": b.get("summary", "")}
            if include_settings:
                entry["settings"] = b.get("settings") or {}
            items.append(entry)
        return [types.TextContent(type="text", text=json.dumps({"count": len(items), "capabilities": items}, indent=2))]

    if name == "run_image_utility":
        capability = str(args.get("capability") or "").strip()
        ready_ids = {b["id"] for b in _ready_image_blocks()}
        if capability not in ready_ids:
            raise ValueError(
                f"Capability {capability!r} is not installed in this container. "
                "Call `list_capabilities` to see available image utilities."
            )
        settings = args.get("settings")
        if settings is not None and not isinstance(settings, dict):
            raise ValueError("`settings` must be a JSON object.")
        asset_id, raw, filename = await _resolve_asset(args)
        stem = _safe_stem(filename)
        t0 = time.monotonic()
        async with _RUN_LOCK:
            out_bytes, out_fmt, props = await anyio.to_thread.run_sync(
                _run_cw_capability_sync, capability, raw, filename, settings
            )
        elapsed = time.monotonic() - t0
        suffix = capability.rsplit(".", 1)[-1]
        token, out_fname, _mime, byte_size = _store_output_bytes(out_bytes, stem, suffix, out_fmt)
        download_url = _public_file_url(token, out_fname)
        keep_alpha = capability in ("image.background.remove", "image.segment.subject")
        preview = _make_preview_from_bytes(out_bytes, keep_alpha=keep_alpha)
        details = {
            "capability": capability,
            "asset_id": asset_id,
            "download_url": download_url,
            "filename": out_fname,
            "format": out_fmt,
            "bytes": byte_size,
            "seconds": round(elapsed, 2),
            "props": props,
            "settings": settings or {},
            "expires_in_minutes": 60,
        }
        lines = [
            f"Done (`{capability}` in {elapsed:.2f}s).",
            f"Full-resolution download (valid ~60 min): {download_url}",
            f"![Result]({download_url})",
            "",
            f"```json\n{json.dumps(details, indent=2, ensure_ascii=False)}\n```",
        ]
        return [types.TextContent(type="text", text="\n".join(lines)), preview]

    raise ValueError(f"Unknown tool: {name}")


session_manager = StreamableHTTPSessionManager(
    app=mcp_server,
    json_response=True,
    stateless=True,
    security_settings=TransportSecuritySettings(enable_dns_rebinding_protection=False),
)


async def health_endpoint(_request: Request) -> JSONResponse:
    return JSONResponse({
        "ok": True,
        "version": "2.0",
        "providers": sorted(_installed_providers()),
        "capabilities": len(_ready_image_blocks()),
        "darkroom": True,
    })


async def internal_asset_endpoint(request: Request) -> Response:
    _cleanup_expired()
    aid = request.path_params["asset_id"]
    if not _ASSET_ID_RE.match(aid):
        return Response(status_code=400) if request.method == "HEAD" else JSONResponse({"error": "invalid asset_id"}, status_code=400)
    if request.method == "HEAD":
        meta = _ASSET_META.get(aid)
        return Response(status_code=200 if (meta and os.path.isfile(meta["path"])) else 404)
    raw = await request.body()
    if not raw:
        return JSONResponse({"error": "empty body"}, status_code=400)
    if len(raw) > MAX_DOWNLOAD_BYTES:
        return JSONResponse({"error": "input image exceeds size limit"}, status_code=413)
    filename = request.headers.get("x-cw-filename") or "photo.png"
    _save_asset_bytes(raw, filename, asset_id=aid)
    return JSONResponse({"asset_id": aid, "bytes": len(raw)})


async def internal_sync_recipes_endpoint(request: Request) -> JSONResponse:
    _cleanup_expired()
    data = await request.json()
    items = data.get("recipes") if isinstance(data, dict) else []
    count = 0
    now = time.time()
    for item in items or []:
        if not isinstance(item, dict):
            continue
        rid = str(item.get("recipe_id") or "")
        if not _RECIPE_ID_RE.match(rid):
            continue
        recipe_obj = item.get("recipe")
        if not isinstance(recipe_obj, dict):
            try:
                recipe_obj = json.loads(item.get("recipe_json") or "{}")
            except Exception:
                continue
        ttl = int(item.get("ttl_seconds") or VARIANT_RECIPE_TTL_SECONDS)
        _RECIPES[rid] = {
            "recipe_id": rid,
            "name": str(item.get("name") or "Saved Look"),
            "recipe": recipe_obj,
            "notes": str(item.get("notes") or ""),
            "ttl_seconds": ttl,
            "saved": ttl > VARIANT_RECIPE_TTL_SECONDS,
            "expires_at": now + ttl,
        }
        count += 1
    return JSONResponse({"synced": count})


async def internal_get_recipe_endpoint(request: Request) -> JSONResponse:
    _cleanup_expired()
    rid = request.path_params["recipe_id"]
    if not _RECIPE_ID_RE.match(rid):
        return JSONResponse({"error": "invalid recipe_id"}, status_code=400)
    rec = _RECIPES.get(rid)
    if not rec:
        return JSONResponse({"error": "recipe not found"}, status_code=404)
    remaining = max(60, int(rec["expires_at"] - time.time()))
    return JSONResponse({
        "recipe_id": rec["recipe_id"],
        "name": rec["name"],
        "recipe": rec["recipe"],
        "notes": rec.get("notes", ""),
        "ttl_seconds": remaining,
    })


def _serve_stored_file(token: str) -> Response:
    _cleanup_expired()
    if not re.fullmatch(r"[0-9a-f]{32}", token):
        return JSONResponse({"error": "invalid file token"}, status_code=400)
    meta = _FILE_META.get(token)
    if not meta or not os.path.isfile(meta["path"]):
        return JSONResponse({"error": "file not found or expired"}, status_code=404)
    with open(meta["path"], "rb") as f:
        data = f.read()
    headers = {
        "Content-Type": meta["mime"],
        "Content-Disposition": f'inline; filename="{meta["filename"]}"',
        "X-CW-Filename": meta["filename"],
        "Cache-Control": "private, max-age=3600",
    }
    return Response(content=data, headers=headers)


async def internal_file_endpoint(request: Request) -> Response:
    return _serve_stored_file(request.path_params["token"])


async def public_file_endpoint(request: Request) -> Response:
    return _serve_stored_file(request.path_params["token"])


class OriginCaptureASGI:
    def __init__(self, asgi_app: Any):
        self.asgi_app = asgi_app

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        if scope["type"] == "http":
            headers = {k.decode("latin1").lower(): v.decode("latin1") for k, v in scope.get("headers", [])}
            origin = headers.get("x-forwarded-origin")
            if not origin:
                scheme = headers.get("x-forwarded-proto") or scope.get("scheme", "http")
                host = headers.get("x-forwarded-host") or headers.get("host") or f"127.0.0.1:{PORT}"
                origin = f"{scheme}://{host}"
            token = _REQUEST_ORIGIN.set(origin)
            try:
                if scope.get("path") in ("/mcp", "/mcp/"):
                    if scope.get("method") == "GET":
                        resp = Response(
                            content="SSE stream not offered; use POST /mcp.",
                            status_code=405,
                            headers={"Allow": "POST, DELETE, OPTIONS"},
                        )
                        await resp(scope, receive, send)
                    else:
                        await session_manager.handle_request(scope, receive, send)
                else:
                    await self.asgi_app(scope, receive, send)
            finally:
                _REQUEST_ORIGIN.reset(token)
        else:
            await self.asgi_app(scope, receive, send)


@contextlib.asynccontextmanager
async def lifespan(_app: Starlette):
    _get_system()
    async with session_manager.run():
        yield


starlette_app = Starlette(
    routes=[
        Route("/health", health_endpoint, methods=["GET"]),
        Route("/internal/assets/{asset_id}", internal_asset_endpoint, methods=["HEAD", "PUT"]),
        Route("/internal/recipes/sync", internal_sync_recipes_endpoint, methods=["POST"]),
        Route("/internal/recipes/{recipe_id}", internal_get_recipe_endpoint, methods=["GET"]),
        Route("/internal/files/{token}", internal_file_endpoint, methods=["GET"]),
        Route("/files/{token}/{filename:path}", public_file_endpoint, methods=["GET"]),
    ],
    lifespan=lifespan,
)

app = OriginCaptureASGI(starlette_app)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=PORT, log_level="info")
