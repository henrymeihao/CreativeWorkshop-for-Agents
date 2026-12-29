"""Remote Streamable HTTP MCP server wrapping CreativeWorkshop-for-Agents.

Designed for Cloudflare Containers + ChatGPT App (via `openai/fileParams`) and standard
remote MCP clients (Claude, Cursor, etc.). Runs stateless JSON-RPC over Streamable HTTP so
the container can sleep freely between edits without breaking client sessions.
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
from starlette.routing import Mount, Route

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from assembly.compose import compose  # noqa: E402

PORT = int(os.environ.get("PORT", "8080"))
MAX_DOWNLOAD_BYTES = int(os.environ.get("CW_MAX_DOWNLOAD_BYTES", str(20 * 1024 * 1024)))
FILE_TTL_SECONDS = int(os.environ.get("CW_CONTAINER_FILE_TTL_SECONDS", "900"))
PREVIEW_MAX_SIDE = int(os.environ.get("CW_PREVIEW_MAX_SIDE", "1400"))
FILES_ROOT = os.environ.get("CW_FILES_ROOT", os.path.join(tempfile.gettempdir(), "cw_remote_files"))
INPUTS_ROOT = os.environ.get("CW_INPUTS_ROOT", os.path.join(tempfile.gettempdir(), "cw_remote_inputs"))
ALLOW_LOCAL_HTTP = os.environ.get("CW_ALLOW_LOCAL_HTTP", "0") == "1"

os.makedirs(FILES_ROOT, exist_ok=True)
os.makedirs(INPUTS_ROOT, exist_ok=True)

_REQUEST_ORIGIN: contextvars.ContextVar[str] = contextvars.ContextVar("cw_request_origin", default="")
_RUN_LOCK = anyio.Semaphore(1)
_SYSTEM_CACHE: dict[str, Any] | None = None
_FILE_META: dict[str, dict[str, Any]] = {}
_INPUT_META: dict[str, dict[str, Any]] = {}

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


def _extract_image_source(arguments: dict[str, Any]) -> tuple[str, str]:
    photo = arguments.get("photo")
    if isinstance(photo, dict) and photo.get("download_url"):
        return str(photo["download_url"]), str(photo.get("file_name") or "photo.png")
    image_url = arguments.get("image_url")
    if isinstance(image_url, str) and image_url.strip():
        parsed = urllib.parse.urlparse(image_url.strip())
        return image_url.strip(), os.path.basename(parsed.path) or "photo.png"
    raise ValueError("Provide either `photo` (attached image in ChatGPT) or `image_url` (public HTTPS URL).")


def _finalize_image_bytes(raw: bytes, fallback_name: str, dest_dir: str) -> tuple[str, str]:
    try:
        with Image.open(io.BytesIO(raw)) as probe:
            fmt = (probe.format or "PNG").lower()
            probe.verify()
    except Exception as exc:
        raise ValueError(f"Input file is not a supported image: {exc}") from exc

    ext = "jpg" if fmt == "jpeg" else fmt
    stem = _safe_stem(fallback_name)
    in_path = os.path.join(dest_dir, f"{stem}.{ext}")
    with open(in_path, "wb") as f:
        f.write(raw)
    return in_path, stem


async def _download_image(url: str, fallback_name: str, dest_dir: str) -> tuple[str, str]:
    # Fast path: Cloudflare Worker already fetched the image at the edge and staged it locally.
    if url.startswith("internal://input/"):
        token = url.removeprefix("internal://input/").strip()
        if not re.fullmatch(r"[0-9a-f]{32}", token):
            raise ValueError("Invalid staged input token.")
        meta = _INPUT_META.pop(token, None)
        if not meta or not os.path.isfile(meta["path"]):
            raise ValueError("Staged input image not found or already consumed.")
        try:
            with open(meta["path"], "rb") as f:
                raw = f.read()
        finally:
            try:
                os.remove(meta["path"])
            except OSError:
                pass
        return _finalize_image_bytes(raw, meta.get("filename") or fallback_name, dest_dir)

    current = url
    async with httpx.AsyncClient(follow_redirects=False, timeout=httpx.Timeout(45.0, connect=15.0)) as client:
        for _ in range(6):
            _validate_public_url(current)
            async with client.stream("GET", current, headers={"User-Agent": "CreativeWorkshop-MCP/1.0"}) as resp:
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
                raw = b"".join(chunks)
                break
        else:
            raise ValueError("Too many redirects while downloading input image.")

    return _finalize_image_bytes(raw, fallback_name, dest_dir)


def _cleanup_expired_files() -> None:
    now = time.time()
    for token in list(_FILE_META.keys()):
        meta = _FILE_META.get(token)
        if not meta or meta["expires_at"] <= now:
            _FILE_META.pop(token, None)
            shutil.rmtree(os.path.join(FILES_ROOT, token), ignore_errors=True)
    for token in list(_INPUT_META.keys()):
        meta = _INPUT_META.get(token)
        if not meta or meta["expires_at"] <= now:
            _INPUT_META.pop(token, None)
            try:
                if meta and os.path.isfile(meta["path"]):
                    os.remove(meta["path"])
            except OSError:
                pass


def _store_output_file(src_path: str, stem: str, suffix: str, fmt: str) -> tuple[str, str, str, int]:
    _cleanup_expired_files()
    ext = "jpg" if fmt == "jpeg" else fmt.lower().lstrip(".")
    filename = f"{stem}.{suffix}.{ext}"
    token = secrets.token_hex(16)
    folder = os.path.join(FILES_ROOT, token)
    os.makedirs(folder, exist_ok=True)
    dest = os.path.join(folder, filename)
    shutil.copy2(src_path, dest)
    mime = mimetypes.guess_type(filename)[0] or "application/octet-stream"
    size = os.path.getsize(dest)
    _FILE_META[token] = {
        "path": dest,
        "filename": filename,
        "mime": mime,
        "size": size,
        "expires_at": time.time() + FILE_TTL_SECONDS,
    }
    return token, filename, mime, size


def _make_preview_image_content(src_path: str, keep_alpha: bool = False) -> types.ImageContent:
    with Image.open(src_path) as img:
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
    data = base64.b64encode(buf.getvalue()).decode("ascii")
    return types.ImageContent(type="image", data=data, mimeType=mime)


def _run_capability_sync(capability: str, input_path: str, settings: dict[str, Any] | None, workspace: str) -> dict[str, Any]:
    system = _get_system()
    pipeline = system["pipeline"]
    results = pipeline.run(capability, [input_path], settings or None, None, {"workspace": workspace})
    return results[0]


async def _execute_image_tool(
    arguments: dict[str, Any],
    capability: str,
    settings: dict[str, Any] | None,
    suffix: str,
    keep_alpha_preview: bool = False,
) -> list[types.TextContent | types.ImageContent]:
    url, fallback_name = _extract_image_source(arguments)
    origin = _REQUEST_ORIGIN.get() or f"http://127.0.0.1:{PORT}"
    with tempfile.TemporaryDirectory(prefix="cw_job_") as workdir:
        in_path, stem = await _download_image(url, fallback_name, workdir)
        t0 = time.monotonic()
        async with _RUN_LOCK:
            result = await anyio.to_thread.run_sync(
                _run_capability_sync, capability, in_path, settings, workdir
            )
        elapsed = time.monotonic() - t0

        out_ref = result.get("output") or next(iter(result["outputs"].values()))
        out_path = out_ref["path"]
        out_fmt = out_ref.get("format", "png")
        props = out_ref.get("props") or {}

        token, filename, _mime, byte_size = _store_output_file(out_path, stem, suffix, out_fmt)
        download_url = f"{origin.rstrip('/')}/files/{token}/{urllib.parse.quote(filename)}"
        preview = _make_preview_image_content(out_path, keep_alpha=keep_alpha_preview)

        details = {
            "capability": capability,
            "download_url": download_url,
            "filename": filename,
            "format": out_fmt,
            "bytes": byte_size,
            "seconds": round(elapsed, 2),
            "props": props,
            "settings": settings or {},
            "expires_in_minutes": 60,
        }
        summary_lines = [
            f"Done (`{capability}` in {elapsed:.2f}s).",
            f"Full-resolution download (valid ~60 min): {download_url}",
            f"![Result]({download_url})",
            "",
            f"```json\n{json.dumps(details, indent=2)}\n```",
        ]
        return [
            types.TextContent(type="text", text="\n".join(summary_lines)),
            preview,
        ]


mcp_server = Server("creative-workshop-portrait")


@mcp_server.list_tools()
async def handle_list_tools() -> list[types.Tool]:
    return [
        types.Tool(
            name="brighten_face",
            title="Brighten face in portrait",
            description=(
                "Naturally brighten faces in a portrait photo using edge-aware CIELAB fill light "
                "while protecting eyes, eyebrows, lips, highlights, and background pixels."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "photo": FILE_PARAM_SCHEMA,
                    "image_url": {
                        "type": "string",
                        "description": "Optional public HTTPS image URL (fallback when not passing `photo`).",
                    },
                    "amount": {
                        "type": "number",
                        "minimum": 0,
                        "maximum": 1,
                        "default": 0.45,
                        "description": "Face fill-light strength (0 = unchanged, 0.35-0.55 = natural, 0.7-1.0 = strong).",
                    },
                    "warmth": {
                        "type": "number",
                        "minimum": -1,
                        "maximum": 1,
                        "default": 0.0,
                        "description": "Subtle skin warmth shift on brightened faces (-1 cool to +1 warm, 0 neutral).",
                    },
                    "feather": {
                        "type": "number",
                        "minimum": 0.05,
                        "maximum": 1,
                        "default": 0.35,
                        "description": "Edge softness into hair, neck, and background.",
                    },
                    "protect_features": {
                        "type": "boolean",
                        "default": True,
                        "description": "Keep eyes, eyebrows, and lips from looking washed out.",
                    },
                    "face": {
                        "type": "string",
                        "default": "all",
                        "description": "Target face: 'all', 'largest', or a 1-based left-to-right index ('1', '2', ...).",
                    },
                    "confidence": {
                        "type": "number",
                        "minimum": 0.1,
                        "maximum": 0.99,
                        "default": 0.65,
                        "description": "Face detection threshold (lower helps detect very dark or small faces).",
                    },
                },
            },
            annotations=types.ToolAnnotations(
                readOnlyHint=True,
                destructiveHint=False,
                idempotentHint=True,
                openWorldHint=False,
            ),
            _meta={"openai/fileParams": ["photo"]},
        ),
        types.Tool(
            name="remove_background",
            title="Remove image background",
            description="Remove the background from a portrait or product photo offline, returning a transparent PNG.",
            inputSchema={
                "type": "object",
                "properties": {
                    "photo": FILE_PARAM_SCHEMA,
                    "image_url": {
                        "type": "string",
                        "description": "Optional public HTTPS image URL (fallback when not passing `photo`).",
                    },
                },
            },
            annotations=types.ToolAnnotations(
                readOnlyHint=True,
                destructiveHint=False,
                idempotentHint=True,
                openWorldHint=False,
            ),
            _meta={"openai/fileParams": ["photo"]},
        ),
        types.Tool(
            name="list_capabilities",
            title="List installed image capabilities",
            description=(
                "List image editing utilities installed in this CreativeWorkshop server "
                "(white balance, curves, brightness/contrast, sharpen, vignette, crop, resize, etc.) "
                "along with their settings."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Optional search filter, e.g. 'white-balance', 'crop', 'sharpen', 'adjust'.",
                    },
                    "include_settings": {
                        "type": "boolean",
                        "default": False,
                        "description": "When true, include parameter schemas for matching capabilities.",
                    },
                },
            },
            annotations=types.ToolAnnotations(
                readOnlyHint=True,
                destructiveHint=False,
                idempotentHint=True,
                openWorldHint=False,
            ),
        ),
        types.Tool(
            name="run_image_utility",
            title="Run any installed CreativeWorkshop image utility",
            description=(
                "Run any installed single-image CreativeWorkshop utility by capability ID "
                "(discover IDs and settings with `list_capabilities`), e.g. `image.adjust.white-balance`, "
                "`image.adjust.brightness-contrast`, `image.filter.sharpen`, `image.geometry.resize`."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "photo": FILE_PARAM_SCHEMA,
                    "image_url": {
                        "type": "string",
                        "description": "Optional public HTTPS image URL (fallback when not passing `photo`).",
                    },
                    "capability": {
                        "type": "string",
                        "description": "CreativeWorkshop capability ID, e.g. 'image.adjust.white-balance'.",
                    },
                    "settings": {
                        "type": "object",
                        "description": "Optional key-value settings defined by the capability contract.",
                    },
                },
                "required": ["capability"],
            },
            annotations=types.ToolAnnotations(
                readOnlyHint=True,
                destructiveHint=False,
                idempotentHint=True,
                openWorldHint=False,
            ),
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

    if name == "brighten_face":
        settings = {
            "amount": float(args.get("amount", 0.45)),
            "warmth": float(args.get("warmth", 0.0)),
            "feather": float(args.get("feather", 0.35)),
            "protect_features": bool(args.get("protect_features", True)),
            "face": str(args.get("face", "all")),
            "confidence": float(args.get("confidence", 0.65)),
        }
        return await _execute_image_tool(args, "image.adjust.brighten-faces", settings, "brighten-faces")

    if name == "remove_background":
        return await _execute_image_tool(
            args,
            "image.background.remove",
            None,
            "nobg",
            keep_alpha_preview=True,
        )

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
        return [
            types.TextContent(
                type="text",
                text=json.dumps({"count": len(items), "capabilities": items}, indent=2),
            )
        ]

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
        suffix = capability.rsplit(".", 1)[-1]
        return await _execute_image_tool(
            args,
            capability,
            settings,
            suffix,
            keep_alpha_preview=(capability in ("image.background.remove", "image.segment.subject")),
        )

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
        "providers": sorted(_installed_providers()),
        "capabilities": len(_ready_image_blocks()),
    })


def _serve_stored_file(token: str) -> Response:
    _cleanup_expired_files()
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


async def internal_upload_input_endpoint(request: Request) -> JSONResponse:
    _cleanup_expired_files()
    raw = await request.body()
    if not raw:
        return JSONResponse({"error": "empty body"}, status_code=400)
    if len(raw) > MAX_DOWNLOAD_BYTES:
        return JSONResponse({"error": "input image exceeds size limit"}, status_code=413)
    token = secrets.token_hex(16)
    filename = request.headers.get("x-cw-filename") or "photo.png"
    dest = os.path.join(INPUTS_ROOT, f"{token}.bin")
    with open(dest, "wb") as f:
        f.write(raw)
    _INPUT_META[token] = {
        "path": dest,
        "filename": filename,
        "expires_at": time.time() + 300,
    }
    return JSONResponse({"input_id": token, "bytes": len(raw)})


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
    # Pre-load registry metadata at startup so the first MCP call is instant.
    _get_system()
    async with session_manager.run():
        yield


starlette_app = Starlette(
    routes=[
        Route("/health", health_endpoint, methods=["GET"]),
        Route("/internal/inputs", internal_upload_input_endpoint, methods=["POST"]),
        Route("/internal/files/{token}", internal_file_endpoint, methods=["GET"]),
        Route("/files/{token}/{filename:path}", public_file_endpoint, methods=["GET"]),
    ],
    lifespan=lifespan,
)

app = OriginCaptureASGI(starlette_app)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=PORT, log_level="info")
