"""Float32 Lightroom-style photo analysis, development, and contact-sheet rendering.

Pure in-memory OpenCV + NumPy + Pillow pipeline designed for low-latency, deterministic
CPU execution inside Cloudflare Containers (zero subprocesses, zero intermediate 8-bit
quantization). Reuses `providers/opencv/src/portrait.py` and `photos.py` directly for
YuNet face detection, guided-filter skin masking, feature protection, CIELAB fill light,
and ICC profile handling.
"""
from __future__ import annotations

import io
import math
import os
import struct
import sys
import zlib
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_OPENCV_SRC = os.path.join(REPO_ROOT, "providers", "opencv", "src")
if _OPENCV_SRC not in sys.path:
    sys.path.insert(0, _OPENCV_SRC)

import photos  # noqa: E402
import portrait  # noqa: E402

# ---------------------------------------------------------------------------
# Constants & Recipe Schema
# ---------------------------------------------------------------------------

HSL_BANDS: tuple[tuple[str, float], ...] = (
    ("red", 0.0),
    ("orange", 28.0),
    ("yellow", 58.0),
    ("green", 120.0),
    ("aqua", 180.0),
    ("blue", 225.0),
    ("purple", 275.0),
    ("magenta", 320.0),
)
HSL_BAND_NAMES: tuple[str, ...] = tuple(name for name, _ in HSL_BANDS)
_HSL_BAND_ALIASES: dict[str, str] = {"cyan": "aqua"}
_HSL_CHANNEL_ALIASES: dict[str, str] = {"sat": "saturation", "lum": "luminance"}
_HSL_CHANNELS: tuple[str, ...] = ("hue", "saturation", "luminance")

_SCALAR_LIMITS: dict[str, tuple[float, float]] = {
    "exposure": (-2.0, 2.0),
    "contrast": (-100.0, 100.0),
    "highlights": (-100.0, 100.0),
    "shadows": (-100.0, 100.0),
    "whites": (-100.0, 100.0),
    "blacks": (-100.0, 100.0),
    "fade": (0.0, 100.0),
    "temperature": (-100.0, 100.0),
    "tint": (-100.0, 100.0),
    "vibrance": (-100.0, 100.0),
    "saturation": (-100.0, 100.0),
    "clarity": (-100.0, 100.0),
    "texture": (-100.0, 100.0),
    "sharpen": (-100.0, 100.0),
    "vignette": (-100.0, 100.0),
    "face_brighten": (0.0, 1.0),
    "face_warmth": (-1.0, 1.0),
    "face_feather": (0.05, 1.0),
    "face_confidence": (0.1, 0.99),
    "background_exposure": (-1.5, 1.5),
    "grain": (0.0, 100.0),
}

_SPLIT_TONE_LIMITS: dict[str, tuple[float, float]] = {
    "highlights_hue": (0.0, 360.0),
    "highlights_sat": (0.0, 100.0),
    "shadows_hue": (0.0, 360.0),
    "shadows_sat": (0.0, 100.0),
    "balance": (-100.0, 100.0),
}

_BOOL_FIELDS: frozenset[str] = frozenset({"protect_skin_in_hsl", "face_protect_features"})

_GRAIN_SEED = 20260410
_GRAIN_REF_SIDE = 1024

# Precomputed exact IEC 61966-2-1 sRGB -> linear float32 LUT for 8-bit inputs.
_U8_NORM = np.arange(256, dtype=np.float32) / 255.0
_SRGB_U8_TO_LINEAR = np.where(
    _U8_NORM <= 0.04045,
    _U8_NORM / 12.92,
    np.power((_U8_NORM + 0.055) / 1.055, 2.4),
).astype(np.float32)

# Precomputed 4096-step linear -> sRGB LUT for fast, <1e-6 accurate float32 conversion.
_LIN_LUT_SIZE = 4096
_LIN_GRID = np.linspace(0.0, 1.0, _LIN_LUT_SIZE, dtype=np.float32)
_LINEAR_TO_SRGB_LUT = np.where(
    _LIN_GRID <= 0.0031308,
    _LIN_GRID * 12.92,
    1.055 * np.power(_LIN_GRID, 1.0 / 2.4) - 0.055,
).astype(np.float32)

# Precomputed neighbor angular spans for exact piecewise raised-cosine partition of unity.
_HSL_SPANS: list[tuple[str, float, float, float]] = []
for _idx, (_name, _center) in enumerate(HSL_BANDS):
    _prev_center = HSL_BANDS[(_idx - 1) % len(HSL_BANDS)][1]
    _next_center = HSL_BANDS[(_idx + 1) % len(HSL_BANDS)][1]
    _d_left = (_center - _prev_center) % 360.0
    _d_right = (_next_center - _center) % 360.0
    _HSL_SPANS.append((_name, _center, _d_left, _d_right))


# ---------------------------------------------------------------------------
# YuNet Model Resolution & Detector Factory
# ---------------------------------------------------------------------------

def _find_yunet_model() -> str:
    candidates = [
        os.environ.get("CW_YUNET_MODEL", ""),
        os.path.join(os.environ.get("CW_FILES_DIR", ""), "yunet.onnx") if os.environ.get("CW_FILES_DIR") else "",
        os.path.join(REPO_ROOT, ".cw", "envs", "opencv", "files", "yunet.onnx"),
        os.path.join(sys.prefix, "files", "yunet.onnx"),
        "/app/.cw/envs/opencv/files/yunet.onnx",
    ]
    for path in candidates:
        if path and os.path.isfile(path):
            return path
    raise FileNotFoundError(
        "YuNet face model (yunet.onnx) not found in .cw/envs/opencv/files/ or CW_FILES_DIR"
    )


def _detector_factory(size: tuple[int, int], confidence: float) -> Any:
    model_path = _find_yunet_model()
    return cv2.FaceDetectorYN.create(model_path, "", size, float(confidence), 0.3, 200)


# ---------------------------------------------------------------------------
# Image I/O (Bytes <-> BGR uint8 + Alpha + ICC)
# ---------------------------------------------------------------------------

def _get_exif_orientation(raw_bytes: bytes) -> int:
    try:
        with Image.open(io.BytesIO(raw_bytes)) as img:
            return int(img.getexif().get(0x0112, 1))
    except Exception:
        return 1


def _extract_icc(raw_bytes: bytes) -> bytes | None:
    icc = photos.profile(raw_bytes)
    if icc is not None:
        return icc
    try:
        with Image.open(io.BytesIO(raw_bytes)) as img:
            info_icc = img.info.get("icc_profile")
            return bytes(info_icc) if info_icc else None
    except Exception:
        return None


def read_image_bytes(raw: bytes) -> tuple[np.ndarray, np.ndarray | None, bytes | None]:
    """Decode JPEG/PNG/WebP bytes to (bgr uint8, optional alpha uint8, optional ICC bytes).

    Respects EXIF orientation for both RGB and alpha channels.
    """
    if not raw or not isinstance(raw, (bytes, bytearray, memoryview)):
        raise ValueError("Image bytes are empty or invalid")
    raw_bytes = bytes(raw)
    buf = np.frombuffer(raw_bytes, np.uint8)

    # OpenCV 4.11 IMREAD_COLOR automatically applies EXIF orientation.
    bgr = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    alpha: np.ndarray | None = None

    if bgr is not None:
        unchanged = cv2.imdecode(buf, cv2.IMREAD_UNCHANGED)
        if unchanged is not None and unchanged.ndim == 3 and unchanged.shape[2] == 4:
            orientation = _get_exif_orientation(raw_bytes)
            if orientation != 1 or unchanged.shape[:2] != bgr.shape[:2]:
                with Image.open(io.BytesIO(raw_bytes)) as img:
                    transposed = ImageOps.exif_transpose(img).convert("RGBA")
                    rgba = np.asarray(transposed, dtype=np.uint8)
                bgr = np.ascontiguousarray(rgba[..., 2::-1])
                alpha = np.ascontiguousarray(rgba[..., 3])
            else:
                if unchanged.dtype == np.uint16:
                    alpha = np.ascontiguousarray((unchanged[..., 3] >> 8).astype(np.uint8))
                else:
                    alpha = np.ascontiguousarray(unchanged[..., 3].astype(np.uint8))
    else:
        # Fallback to Pillow for formats OpenCV cannot decode directly.
        try:
            with Image.open(io.BytesIO(raw_bytes)) as img:
                transposed = ImageOps.exif_transpose(img)
                has_alpha = "A" in transposed.getbands() or (
                    transposed.mode == "P" and "transparency" in transposed.info
                )
                if has_alpha:
                    rgba = np.asarray(transposed.convert("RGBA"), dtype=np.uint8)
                    bgr = np.ascontiguousarray(rgba[..., 2::-1])
                    alpha = np.ascontiguousarray(rgba[..., 3])
                else:
                    rgb = np.asarray(transposed.convert("RGB"), dtype=np.uint8)
                    bgr = np.ascontiguousarray(rgb[..., ::-1])
        except Exception as exc:
            raise ValueError(f"Unable to decode image bytes: {exc}") from exc

    if bgr is None or bgr.ndim != 3 or bgr.shape[2] != 3 or bgr.size == 0:
        raise ValueError("Decoded image is not a valid 3-channel color image")

    icc = _extract_icc(raw_bytes)
    return np.ascontiguousarray(bgr, dtype=np.uint8), alpha, icc


def write_image_bytes(
    bgr: np.ndarray,
    alpha: np.ndarray | None,
    icc: bytes | None,
    fmt: str = "png",
    quality: int = 92,
) -> bytes:
    """Encode BGR uint8 image (plus optional alpha & ICC) to PNG, JPEG, or WebP bytes."""
    if bgr is None or bgr.ndim != 3 or bgr.shape[2] != 3:
        raise ValueError("bgr must be a 3-channel (H, W, 3) image")
    bgr_u8 = np.ascontiguousarray(np.clip(bgr, 0, 255), dtype=np.uint8)

    norm_fmt = (fmt or "png").strip().lower()
    if norm_fmt == "jpg":
        norm_fmt = "jpeg"
    q = max(1, min(100, int(quality)))

    alpha_u8: np.ndarray | None = None
    if alpha is not None:
        if alpha.shape[:2] != bgr_u8.shape[:2]:
            raise ValueError("alpha dimensions must match bgr dimensions")
        alpha_u8 = np.ascontiguousarray(np.clip(alpha, 0, 255), dtype=np.uint8)

    if norm_fmt == "png":
        img = np.dstack([bgr_u8, alpha_u8]) if alpha_u8 is not None else bgr_u8
        ok, encoded = cv2.imencode(".png", img)
        if not ok:
            raise OSError("Failed to encode image as PNG")
        data = encoded.tobytes()
        if icc and len(icc) >= 20 and icc[16:20] == b"RGB ":
            body = b"icc\0\0" + zlib.compress(icc)
            crc = zlib.crc32(b"iCCP" + body) & 0xFFFFFFFF
            chunk = struct.pack(">I", len(body)) + b"iCCP" + body + struct.pack(">I", crc)
            data = data[:33] + chunk + data[33:]
        return data

    if norm_fmt == "jpeg":
        rgb = cv2.cvtColor(bgr_u8, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(rgb, mode="RGB")
        buf = io.BytesIO()
        save_kwargs: dict[str, Any] = {"format": "JPEG", "quality": q, "optimize": True}
        if q >= 90:
            save_kwargs["subsampling"] = 0
        if icc:
            save_kwargs["icc_profile"] = icc
        pil_img.save(buf, **save_kwargs)
        return buf.getvalue()

    if norm_fmt == "webp":
        if alpha_u8 is not None:
            rgba = np.dstack([cv2.cvtColor(bgr_u8, cv2.COLOR_BGR2RGB), alpha_u8])
            pil_img = Image.fromarray(rgba, mode="RGBA")
        else:
            pil_img = Image.fromarray(cv2.cvtColor(bgr_u8, cv2.COLOR_BGR2RGB), mode="RGB")
        buf = io.BytesIO()
        save_kwargs = {"format": "WEBP", "quality": q}
        if icc:
            save_kwargs["icc_profile"] = icc
        pil_img.save(buf, **save_kwargs)
        return buf.getvalue()

    raise ValueError(f"Unsupported output format {fmt!r}; expected 'png', 'jpeg', or 'webp'")


# ---------------------------------------------------------------------------
# Recipe Validation & Deep Merge
# ---------------------------------------------------------------------------

def _as_finite_float(value: Any, name: str, lo: float, hi: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"Recipe field {name!r} must be a number, got {type(value).__name__}: {value!r}")
    num = float(value)
    if not math.isfinite(num):
        raise ValueError(f"Recipe field {name!r} must be finite, got {value!r}")
    return max(lo, min(hi, num))


def _as_bool(value: Any, name: str) -> bool:
    if isinstance(value, bool):
        return value
    raise ValueError(f"Recipe field {name!r} must be a boolean, got {type(value).__name__}: {value!r}")


def _normalize_face_selector(value: Any) -> str:
    if isinstance(value, bool):
        raise ValueError(f"Recipe field 'face_selector' cannot be boolean: {value!r}")
    if isinstance(value, int):
        if value < 1:
            raise ValueError("Recipe field 'face_selector' index must be >= 1")
        return str(value)
    if isinstance(value, str):
        choice = value.strip().lower()
        if choice in ("all", "largest"):
            return choice
        if choice.isdigit() and int(choice) >= 1:
            return str(int(choice))
        raise ValueError(
            f"Recipe field 'face_selector' must be 'all', 'largest', or a positive integer, got {value!r}"
        )
    raise ValueError(f"Recipe field 'face_selector' must be a string or positive int, got {value!r}")


def _normalize_single_recipe(raw: dict[str, Any] | None) -> dict[str, Any]:
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise ValueError(f"Recipe must be a dict or None, got {type(raw).__name__}")

    out: dict[str, Any] = {}

    # Handle temperature / temperature_shift alias cleanly.
    has_temp = raw.get("temperature") is not None
    has_shift = raw.get("temperature_shift") is not None
    if has_shift and not has_temp:
        shift = _as_finite_float(raw["temperature_shift"], "temperature_shift", -2000.0, 2000.0)
        out["temperature"] = max(-100.0, min(100.0, shift / 20.0))
    elif has_shift and has_temp:
        # Validate both even though explicit `temperature` takes precedence.
        _as_finite_float(raw["temperature_shift"], "temperature_shift", -2000.0, 2000.0)

    for key, value in raw.items():
        if value is None or key == "temperature_shift":
            continue
        if key in _SCALAR_LIMITS:
            lo, hi = _SCALAR_LIMITS[key]
            out[key] = _as_finite_float(value, key, lo, hi)
        elif key in _BOOL_FIELDS:
            out[key] = _as_bool(value, key)
        elif key == "face_selector":
            out[key] = _normalize_face_selector(value)
        elif key == "hsl":
            if not isinstance(value, dict):
                raise ValueError(f"Recipe field 'hsl' must be a dict, got {type(value).__name__}")
            hsl_clean: dict[str, dict[str, float]] = {}
            for raw_band, band_vals in value.items():
                if band_vals is None:
                    continue
                if not isinstance(raw_band, str):
                    raise ValueError(f"HSL band name must be a string, got {raw_band!r}")
                band_key = _HSL_BAND_ALIASES.get(raw_band.strip().lower(), raw_band.strip().lower())
                if band_key not in HSL_BAND_NAMES:
                    raise ValueError(
                        f"Unknown HSL band {raw_band!r}; expected one of {', '.join(HSL_BAND_NAMES)}"
                    )
                if not isinstance(band_vals, dict):
                    raise ValueError(f"HSL band {band_key!r} must be a dict, got {type(band_vals).__name__}")
                band_clean = hsl_clean.setdefault(band_key, {})
                for raw_ch, ch_val in band_vals.items():
                    if ch_val is None:
                        continue
                    if not isinstance(raw_ch, str):
                        raise ValueError(f"HSL channel name must be a string, got {raw_ch!r}")
                    ch_key = _HSL_CHANNEL_ALIASES.get(raw_ch.strip().lower(), raw_ch.strip().lower())
                    if ch_key not in _HSL_CHANNELS:
                        raise ValueError(
                            f"Unknown HSL channel {raw_ch!r} in band {band_key!r}; "
                            f"expected hue, saturation, or luminance"
                        )
                    band_clean[ch_key] = _as_finite_float(ch_val, f"hsl.{band_key}.{ch_key}", -100.0, 100.0)
            hsl_clean = {k: v for k, v in hsl_clean.items() if v}
            if hsl_clean:
                out["hsl"] = hsl_clean
        elif key == "split_tone":
            if not isinstance(value, dict):
                raise ValueError(f"Recipe field 'split_tone' must be a dict, got {type(value).__name__}")
            st_clean: dict[str, float] = {}
            for st_key, st_val in value.items():
                if st_val is None:
                    continue
                if st_key not in _SPLIT_TONE_LIMITS:
                    raise ValueError(
                        f"Unknown split_tone key {st_key!r}; expected one of {', '.join(_SPLIT_TONE_LIMITS)}"
                    )
                lo, hi = _SPLIT_TONE_LIMITS[st_key]
                st_clean[st_key] = _as_finite_float(st_val, f"split_tone.{st_key}", lo, hi)
            if st_clean:
                out["split_tone"] = st_clean
        else:
            raise ValueError(f"Unknown recipe field {key!r}")

    return out


def merge_recipe(base: dict[str, Any] | None, overrides: dict[str, Any] | None) -> dict[str, Any]:
    """Deep-merge `overrides` onto `base`, stripping Nones, mapping aliases, and clamping ranges."""
    norm_base = _normalize_single_recipe(base)
    norm_over = _normalize_single_recipe(overrides)

    merged: dict[str, Any] = {}
    for k, v in norm_base.items():
        if k == "hsl":
            merged["hsl"] = {band: dict(vals) for band, vals in v.items()}
        elif k == "split_tone":
            merged["split_tone"] = dict(v)
        else:
            merged[k] = v

    for k, v in norm_over.items():
        if k == "hsl":
            dst_hsl = merged.setdefault("hsl", {})
            for band, vals in v.items():
                dst_band = dst_hsl.setdefault(band, {})
                dst_band.update(vals)
        elif k == "split_tone":
            dst_st = merged.setdefault("split_tone", {})
            dst_st.update(v)
        else:
            merged[k] = v

    return merged


# ---------------------------------------------------------------------------
# Color-Space & Mathematical Primitives (Pure Float32)
# ---------------------------------------------------------------------------

def _smoothstep(edge0: float, edge1: float, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - edge0) / max(edge1 - edge0, 1e-6), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _rec709_luma_rgb(rgb: np.ndarray) -> np.ndarray:
    return (0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]).astype(np.float32)


def _linear_to_srgb_fast(lin: np.ndarray) -> np.ndarray:
    clipped = np.clip(lin, 0.0, 1.0)
    scaled = clipped * (_LIN_LUT_SIZE - 1)
    idx0 = scaled.astype(np.int32)
    idx1 = np.minimum(idx0 + 1, _LIN_LUT_SIZE - 1)
    frac = scaled - idx0
    return (_LINEAR_TO_SRGB_LUT[idx0] * (1.0 - frac) + _LINEAR_TO_SRGB_LUT[idx1] * frac).astype(np.float32)


def _rgb_to_hsl(rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Float32 RGB [0, 1] -> (H [0, 360), S [0, 1], L [0, 1], C [0, 1])."""
    r = rgb[..., 0]
    g = rgb[..., 1]
    b = rgb[..., 2]
    cmax = np.maximum(np.maximum(r, g), b)
    cmin = np.minimum(np.minimum(r, g), b)
    chroma = cmax - cmin
    lum = 0.5 * (cmax + cmin)

    denom = 1.0 - np.abs(2.0 * lum - 1.0)
    sat = np.where(denom > 1e-6, chroma / np.maximum(denom, 1e-6), 0.0)
    sat = np.clip(sat, 0.0, 1.0).astype(np.float32)

    safe_c = np.where(chroma > 1e-6, chroma, 1.0)
    h = np.zeros(lum.shape, dtype=np.float32)
    has_c = chroma > 1e-6
    mask_r = has_c & (cmax == r)
    mask_g = has_c & (cmax == g) & (~mask_r)
    mask_b = has_c & (~mask_r) & (~mask_g)
    h[mask_r] = 60.0 * (((g[mask_r] - b[mask_r]) / safe_c[mask_r]) % 6.0)
    h[mask_g] = 60.0 * (((b[mask_g] - r[mask_g]) / safe_c[mask_g]) + 2.0)
    h[mask_b] = 60.0 * (((r[mask_b] - g[mask_b]) / safe_c[mask_b]) + 4.0)
    h = np.mod(h, 360.0).astype(np.float32)
    return h, sat, lum.astype(np.float32), chroma.astype(np.float32)


def _hsl_to_rgb(h: np.ndarray, s: np.ndarray, lum: np.ndarray) -> np.ndarray:
    """Branchless float32 HSL (H [0, 360), S [0, 1], L [0, 1]) -> RGB [0, 1]."""
    a = s * np.minimum(lum, 1.0 - lum)
    h30 = np.mod(h, 360.0) * (1.0 / 30.0)

    def _chan(n: float) -> np.ndarray:
        k = np.mod(n + h30, 12.0)
        return lum - a * np.clip(np.minimum(k - 3.0, 9.0 - k), -1.0, 1.0)

    return np.clip(np.stack([_chan(0.0), _chan(8.0), _chan(4.0)], axis=-1), 0.0, 1.0).astype(np.float32)


def _hue_band_weight(hue_deg: np.ndarray, band_idx: int) -> np.ndarray:
    """Piecewise raised-cosine weight for one of the 8 Lightroom hue bands (exact partition of unity)."""
    _, center, d_left, d_right = _HSL_SPANS[band_idx]
    delta = np.mod(hue_deg - center + 180.0, 360.0) - 180.0
    t = np.where(delta <= 0.0, (-delta) / d_left, delta / d_right)
    in_band = t < 1.0
    w = np.zeros_like(hue_deg, dtype=np.float32)
    w[in_band] = 0.5 * (1.0 + np.cos(np.pi * t[in_band]))
    return w


def _hue_to_lab_unit_vector(hue_deg: float) -> tuple[float, float]:
    """Map an HSV hue angle (0..360) to a unit CIELAB (a*, b*) direction vector."""
    hsv_px = np.array([[[float(hue_deg) % 360.0, 1.0, 1.0]]], dtype=np.float32)
    bgr_px = cv2.cvtColor(hsv_px, cv2.COLOR_HSV2BGR)
    lab_px = cv2.cvtColor(bgr_px, cv2.COLOR_BGR2LAB)
    a_val = float(lab_px[0, 0, 1])
    b_val = float(lab_px[0, 0, 2])
    norm = math.hypot(a_val, b_val)
    if norm < 1e-6:
        return 0.0, 0.0
    return a_val / norm, b_val / norm


def _reinhard_shoulder(val: np.ndarray, knee: float) -> np.ndarray:
    """C1-smooth highlight roll-off above `knee` so lifted exposure never hard-clips ugly."""
    above = val > knee
    if not np.any(above):
        return val
    out = val.copy()
    span = max(1.0 - knee, 1e-4)
    u = (val[above] - knee) / span
    out[above] = knee + span * (u / (1.0 + u))
    return out


# ---------------------------------------------------------------------------
# Preview Resizing
# ---------------------------------------------------------------------------

def resize_preview(bgr: np.ndarray, max_side: int = 1024) -> np.ndarray:
    """Clean INTER_AREA downscale when max(h, w) > max_side."""
    if max_side < 1:
        raise ValueError("max_side must be >= 1")
    h, w = bgr.shape[:2]
    longest = max(h, w)
    if longest <= max_side:
        return bgr.copy()
    scale = max_side / float(longest)
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    return cv2.resize(bgr, (new_w, new_h), interpolation=cv2.INTER_AREA)


# ---------------------------------------------------------------------------
# Structured Photo Analysis
# ---------------------------------------------------------------------------

def _safe_exif(raw_bytes: bytes | None) -> dict[str, Any]:
    """Extract safe camera metadata only (NO GPS/location/owner/serial)."""
    if not raw_bytes:
        return {}
    try:
        with Image.open(io.BytesIO(raw_bytes)) as img:
            exif = img.getexif()
            if not exif:
                return {}
            exif_ifd = exif.get_ifd(0x8769) or {}
    except Exception:
        return {}

    def _clean_str(val: Any) -> str | None:
        if val is None:
            return None
        s = str(val).replace("\x00", "").strip()
        return s or None

    def _clean_float(val: Any) -> float | None:
        if val is None:
            return None
        try:
            f = float(val)
            return round(f, 4) if math.isfinite(f) else None
        except Exception:
            return None

    def _format_exposure_time(val: Any) -> str | float | None:
        f = _clean_float(val)
        if f is None or f <= 0.0:
            return None
        if f < 0.5:
            denom = max(1, int(round(1.0 / f)))
            return f"1/{denom}"
        return round(f, 3)

    result: dict[str, Any] = {}
    make = _clean_str(exif.get(0x010F))
    model = _clean_str(exif.get(0x0110))
    lens = _clean_str(exif_ifd.get(0xA434))
    focal = _clean_float(exif_ifd.get(0x920A))
    f_num = _clean_float(exif_ifd.get(0x829D))
    exp_time = _format_exposure_time(exif_ifd.get(0x829A))
    raw_iso = exif_ifd.get(0x8827)
    iso: int | None = None
    if isinstance(raw_iso, (tuple, list)) and raw_iso:
        raw_iso = raw_iso[0]
    if raw_iso is not None:
        try:
            iso = int(raw_iso)
        except Exception:
            iso = None
    date_time = _clean_str(exif_ifd.get(0x9003)) or _clean_str(exif.get(0x0132))

    if make is not None:
        result["make"] = make
    if model is not None:
        result["model"] = model
    if lens is not None:
        result["lens"] = lens
    if focal is not None:
        result["focal_length"] = round(focal, 2)
    if f_num is not None:
        result["f_number"] = round(f_num, 2)
    if exp_time is not None:
        result["exposure_time"] = exp_time
    if iso is not None:
        result["iso"] = iso
    if date_time is not None:
        result["date_time"] = date_time
    return result


def _dominant_colors_kmeans(bgr_small: np.ndarray, k: int = 5) -> list[dict[str, Any]]:
    """Deterministic perceptual Lab k-means returning top dominant hex colors + percentages."""
    h, w = bgr_small.shape[:2]
    scale = min(1.0, 96.0 / max(h, w))
    tiny = bgr_small if scale == 1.0 else cv2.resize(
        bgr_small, (max(1, round(w * scale)), max(1, round(h * scale))), interpolation=cv2.INTER_AREA
    )
    rgb = cv2.cvtColor(tiny, cv2.COLOR_BGR2RGB).reshape(-1, 3).astype(np.float32)
    lab = cv2.cvtColor(tiny.astype(np.float32) / 255.0, cv2.COLOR_BGR2LAB).reshape(-1, 3)
    n_pts = lab.shape[0]
    if n_pts == 0:
        return []

    k_eff = min(k, n_pts)
    # Deterministic initialization: sort by Lab L* and pick evenly spaced quantiles + farthest-point refinement.
    order = np.argsort(lab[:, 0], kind="stable")
    init_idx = [int(order[int(round((i + 0.5) * (n_pts - 1) / k_eff))]) for i in range(k_eff)]
    centers = lab[init_idx].copy()

    labels = np.zeros(n_pts, dtype=np.int32)
    for _ in range(10):
        # Squared Euclidean distance in Lab space: (N, K)
        diff = lab[:, None, :] - centers[None, :, :]
        dists = np.sum(diff * diff, axis=2)
        new_labels = np.argmin(dists, axis=1).astype(np.int32)
        if np.array_equal(new_labels, labels):
            break
        labels = new_labels
        for ci in range(k_eff):
            members = lab[labels == ci]
            if len(members) > 0:
                centers[ci] = members.mean(axis=0)

    counts = np.bincount(labels, minlength=k_eff)
    clusters: list[tuple[int, str]] = []
    for ci in range(k_eff):
        cnt = int(counts[ci])
        if cnt == 0:
            continue
        mean_rgb = np.rint(np.clip(rgb[labels == ci].mean(axis=0), 0.0, 255.0)).astype(np.int32)
        hex_code = f"#{int(mean_rgb[0]):02x}{int(mean_rgb[1]):02x}{int(mean_rgb[2]):02x}"
        clusters.append((cnt, hex_code))

    clusters.sort(key=lambda item: (-item[0], item[1]))
    total = float(n_pts)
    return [
        {"hex": hex_code, "percent": round(100.0 * cnt / total, 1)}
        for cnt, hex_code in clusters
    ]


def analyze_photo(bgr: np.ndarray, raw_bytes: bytes | None = None) -> dict[str, Any]:
    """Fast (<0.5s CPU), deterministic structured photography analysis."""
    if bgr is None or bgr.ndim != 3 or bgr.shape[2] != 3:
        raise ValueError("bgr must be a 3-channel (H, W, 3) uint8 image")

    h, w = bgr.shape[:2]
    dimensions = {
        "width": int(w),
        "height": int(h),
        "aspect_ratio": round(w / float(h), 4),
        "megapixels": round((w * h) / 1_000_000.0, 2),
    }

    # Working copies for fast, resolution-consistent statistics.
    work = resize_preview(bgr, max_side=1024)
    small = resize_preview(work, max_side=320)

    # --- Exposure & Tonal Zones (Rec.709 luminance in [0, 1]) ---
    work_rgb_f = work[..., ::-1].astype(np.float32) * (1.0 / 255.0)
    y_work = _rec709_luma_rgb(work_rgb_f)
    y_u8 = np.rint(np.clip(y_work * 255.0, 0.0, 255.0)).astype(np.uint8)
    hist256 = np.bincount(y_u8.ravel(), minlength=256).astype(np.float64)
    total_px = float(y_u8.size)
    pdf = hist256 / max(total_px, 1.0)
    cdf = np.cumsum(pdf)

    def _percentile(q: float) -> float:
        idx = int(np.searchsorted(cdf, q, side="left"))
        return round(min(idx, 255) / 255.0, 4)

    mean_luma = round(float(y_work.mean()), 4)
    median_luma = _percentile(0.50)
    p05 = _percentile(0.05)
    p95 = _percentile(0.95)
    highlight_clip = round(float(pdf[250:].sum()), 4)
    shadow_clip = round(float(pdf[:6].sum()), 4)

    # 5 Lightroom tonal zones partitioning [0, 255]
    # blacks: <0.12 (0..30), shadows: 0.12..0.35 (31..89), midtones: 0.35..0.68 (90..173),
    # highlights: 0.68..0.90 (174..229), whites: >=0.90 (230..255)
    tone_zones = {
        "blacks": round(float(pdf[:31].sum()), 4),
        "shadows": round(float(pdf[31:90].sum()), 4),
        "midtones": round(float(pdf[90:174].sum()), 4),
        "highlights": round(float(pdf[174:230].sum()), 4),
        "whites": round(float(pdf[230:].sum()), 4),
    }
    hist16 = [round(float(pdf[i * 16:(i + 1) * 16].sum()), 4) for i in range(16)]

    exposure = {
        "mean_luminance": mean_luma,
        "median_luminance": median_luma,
        "p05": p05,
        "p95": p95,
        "highlight_clipping": highlight_clip,
        "shadow_clipping": shadow_clip,
        "tone_zones": tone_zones,
        "luma_histogram_16": hist16,
    }

    # --- Color Analysis ---
    small_bgr_f = small.astype(np.float32) * (1.0 / 255.0)
    small_lab = cv2.cvtColor(small_bgr_f, cv2.COLOR_BGR2LAB)
    small_hsv = cv2.cvtColor(small_bgr_f, cv2.COLOR_BGR2HSV)
    small_rgb_f = small_bgr_f[..., ::-1]
    h_deg, _, _, chroma = _rgb_to_hsl(small_rgb_f)

    # Smooth chroma & value gate so greys/blacks/whites do not falsely populate hue bands.
    band_gate = _smoothstep(0.06, 0.20, chroma) * _smoothstep(0.05, 0.14, small_hsv[..., 2])
    hue_band_presence: dict[str, float] = {}
    for b_idx, (b_name, _) in enumerate(HSL_BANDS):
        w_band = _hue_band_weight(h_deg, b_idx) * band_gate
        hue_band_presence[b_name] = round(float(w_band.mean()), 4)

    warmth = round(float(small_lab[..., 2].mean()), 2)
    tint = round(float(small_lab[..., 1].mean()), 2)
    mean_sat = round(float(small_hsv[..., 1].mean()), 4)
    dominant_colors = _dominant_colors_kmeans(small, k=5)

    color = {
        "dominant_colors": dominant_colors,
        "warmth": warmth,
        "tint": tint,
        "mean_saturation": mean_sat,
        "hue_band_presence": hue_band_presence,
    }

    # --- Portrait Analysis (Reusing portrait.py + YuNet) ---
    threads = cv2.getNumThreads()
    try:
        cv2.setNumThreads(1)
        detected_faces = portrait._detect_faces(work, 0.65, _detector_factory)
    finally:
        cv2.setNumThreads(threads)

    wh, ww = work.shape[:2]
    gray_work_norm = cv2.cvtColor(work, cv2.COLOR_BGR2GRAY).astype(np.float32) * (1.0 / 255.0)
    full_face_mask = np.zeros((wh, ww), dtype=np.float32)
    face_crops: list[tuple[tuple[int, int, int, int], np.ndarray, dict[str, Any]]] = []

    for face in detected_faces:
        box, fmask = portrait._single_face_mask(gray_work_norm, face, feather=0.25, protect_features=True)
        y0, y1, x0, x1 = box
        full_face_mask[y0:y1, x0:x1] = np.maximum(full_face_mask[y0:y1, x0:x1], fmask)
        face_crops.append((box, fmask, face))

    # Measure ambient background luminance excluding faces and immediate torso directly below each face,
    # so dark clothing does not mask true backlit sky/window backgrounds.
    ambient_bg = full_face_mask < 0.05
    if detected_faces:
        torso_excl = np.zeros((wh, ww), dtype=bool)
        for face in detected_faces:
            fx, fy, fw, fh = face["x"], face["y"], face["w"], face["h"]
            tx0 = max(0, int(math.floor(fx - 0.75 * fw)))
            tx1 = min(ww, int(math.ceil(fx + 1.75 * fw)))
            ty0 = max(0, int(math.floor(fy + 0.85 * fh)))
            torso_excl[ty0:wh, tx0:tx1] = True
        refined_bg = ambient_bg & (~torso_excl)
        if int(refined_bg.sum()) >= int(0.15 * wh * ww):
            ambient_bg = refined_bg
    bg_luma = float(y_work[ambient_bg].mean()) if np.any(ambient_bg) else float(y_work.mean())

    subjects: list[dict[str, Any]] = []
    for idx, ((y0, y1, x0, x1), fmask, face) in enumerate(face_crops, start=1):
        crop_bgr_f = work[y0:y1, x0:x1].astype(np.float32) * (1.0 / 255.0)
        crop_y = y_work[y0:y1, x0:x1]
        crop_lab = cv2.cvtColor(crop_bgr_f, cv2.COLOR_BGR2LAB)
        crop_hsv = cv2.cvtColor(crop_bgr_f, cv2.COLOR_BGR2HSV)

        # Concentrate on inner face skin (exclude soft outer feather & protected eyes/lips).
        core_w = np.clip((fmask - 0.30) / 0.70, 0.0, 1.0)
        w_sum = float(core_w.sum())
        if w_sum < 10.0:
            core_w = fmask
            w_sum = float(core_w.sum())
        if w_sum < 1e-3:
            core_w = np.ones_like(crop_y, dtype=np.float32)
            w_sum = float(core_w.size)

        skin_luma = float((crop_y * core_w).sum() / w_sum)
        skin_a = float((crop_lab[..., 1] * core_w).sum() / w_sum)
        skin_b = float((crop_lab[..., 2] * core_w).sum() / w_sum)
        skin_sat = float((crop_hsv[..., 1] * core_w).sum() / w_sum)

        subjects.append({
            "index": idx,
            "bbox_norm": [
                round(face["x"] / float(ww), 4),
                round(face["y"] / float(wh), 4),
                round(face["w"] / float(ww), 4),
                round(face["h"] / float(wh), 4),
            ],
            "skin_luminance": round(skin_luma, 4),
            "skin_a": round(skin_a, 2),
            "skin_b": round(skin_b, 2),
            "skin_saturation": round(skin_sat, 4),
            "face_vs_bg_luma_diff": round(skin_luma - bg_luma, 4),
        })

    portrait_info = {
        "faces": len(subjects),
        "subjects": subjects,
    }

    # --- Sharpness ---
    gray_u8 = cv2.cvtColor(work, cv2.COLOR_BGR2GRAY)
    lap_var = float(cv2.Laplacian(gray_u8, cv2.CV_32F).var())
    if lap_var < 60.0:
        sharp_rating = "soft"
    elif lap_var < 220.0:
        sharp_rating = "moderate"
    else:
        sharp_rating = "sharp"
    sharpness = {
        "laplacian_var": round(lap_var, 2),
        "rating": sharp_rating,
    }

    # --- Safe EXIF ---
    exif_info = _safe_exif(raw_bytes)

    # --- Actionable Notes ---
    notes: list[str] = []
    for subj in subjects:
        diff = subj["face_vs_bg_luma_diff"]
        if diff < -0.03 or (diff < -0.015 and p95 > 0.78):
            notes.append(
                f"Subject {subj['index']} face is backlit/darker than background "
                f"(luma diff {diff:+.2f}, skin {subj['skin_luminance']:.2f}); consider face_brighten."
            )
        elif subj["skin_luminance"] < 0.35:
            notes.append(
                f"Subject {subj['index']} face is underexposed (skin luma {subj['skin_luminance']:.2f}); "
                f"consider face_brighten or lifting shadows."
            )
    if highlight_clip >= 0.02:
        notes.append(
            f"Highlights clipping in {highlight_clip * 100:.1f}% of frame; use negative highlights or exposure."
        )
    if shadow_clip >= 0.05:
        notes.append(
            f"Deep crushed shadows in {shadow_clip * 100:.1f}% of frame; lift shadows or blacks to recover detail."
        )
    if mean_luma < 0.28:
        notes.append("Overall exposure is dark/low-key; consider positive exposure or shadows lift.")
    elif mean_luma > 0.72:
        notes.append("Overall exposure is bright/high-key; watch highlight roll-off.")
    if warmth > 10.0:
        notes.append(f"Warm color balance (Lab b* {warmth:+.1f}); cool via negative temperature if neutral tone desired.")
    elif warmth < -8.0:
        notes.append(f"Cool color cast (Lab b* {warmth:+.1f}); warm via positive temperature.")
    if abs(tint) > 10.0:
        cast_name = "magenta" if tint > 0 else "green"
        notes.append(f"Noticeable {cast_name} tint (Lab a* {tint:+.1f}); counter with tint adjustment.")
    top_band, top_band_val = max(hue_band_presence.items(), key=lambda kv: kv[1])
    if top_band_val >= 0.15:
        notes.append(
            f"Prominent {top_band} presence ({top_band_val * 100:.1f}%); target hsl.{top_band} for selective grading."
        )
    if sharp_rating == "soft":
        notes.append("Image appears soft (low edge acutance); gentle sharpen or texture boost may help.")

    return {
        "dimensions": dimensions,
        "exposure": exposure,
        "color": color,
        "portrait": portrait_info,
        "sharpness": sharpness,
        "exif": exif_info,
        "notes": notes,
    }


# ---------------------------------------------------------------------------
# Float32 Lightroom Develop Pipeline
# ---------------------------------------------------------------------------

def _is_noop_recipe(cfg: dict[str, Any]) -> bool:
    for key in (
        "exposure", "contrast", "highlights", "shadows", "whites", "blacks", "fade",
        "temperature", "tint", "vibrance", "saturation", "clarity", "texture",
        "sharpen", "vignette", "face_brighten", "face_warmth", "background_exposure", "grain",
    ):
        if abs(cfg.get(key, 0.0)) > 1e-6:
            return False
    hsl = cfg.get("hsl") or {}
    for band_vals in hsl.values():
        if any(abs(v) > 1e-6 for v in band_vals.values()):
            return False
    st = cfg.get("split_tone") or {}
    if abs(st.get("highlights_sat", 0.0)) > 1e-6 or abs(st.get("shadows_sat", 0.0)) > 1e-6:
        return False
    return True


def _has_active_band(hsl: dict[str, dict[str, float]], band: str) -> bool:
    vals = hsl.get(band)
    return bool(vals and any(abs(v) > 1e-6 for v in vals.values()))


def _build_subject_shield_mask(
    shape: tuple[int, int],
    faces: list[dict[str, Any]],
    face_mask: np.ndarray,
) -> np.ndarray:
    """Broad soft head+shoulders shield mask for clean background_exposure separation."""
    h, w = shape
    shield = np.zeros((h, w), dtype=np.float32)
    max_dim = 0.0
    for face in faces:
        fx, fy, fw, fh = face["x"], face["y"], face["w"], face["h"]
        max_dim = max(max_dim, fw, fh)
        # Head halo
        portrait._draw_ellipse(shield, (fx + 0.5 * fw, fy + 0.45 * fh), (0.85 * fw, 0.90 * fh), 0.0, 1.0)
        # Neck & upper shoulders below chin so portrait torso stays cleanly lit
        portrait._draw_ellipse(shield, (fx + 0.5 * fw, fy + 1.85 * fh), (1.55 * fw, 1.35 * fh), 0.0, 1.0)
    sigma = max(12.0, 0.55 * max_dim)
    # Blur on half-res for speed on high-res photos
    if max(h, w) > 640:
        half = cv2.resize(shield, (max(2, w // 2), max(2, h // 2)), interpolation=cv2.INTER_AREA)
        half = cv2.GaussianBlur(half, (0, 0), sigmaX=sigma * 0.5, sigmaY=sigma * 0.5)
        shield = cv2.resize(half, (w, h), interpolation=cv2.INTER_LINEAR)
    else:
        shield = cv2.GaussianBlur(shield, (0, 0), sigmaX=sigma, sigmaY=sigma)
    return np.clip(np.maximum(shield, face_mask), 0.0, 1.0)


def _apply_tone_curve(
    rgb: np.ndarray,
    highlights: float,
    shadows: float,
    whites: float,
    blacks: float,
    contrast: float,
    fade: float,
) -> np.ndarray:
    """Smooth, strictly monotonic perceptual luminance tone curve + matte film fade."""
    has_luma_curve = any(abs(x) > 1e-6 for x in (highlights, shadows, whites, blacks, contrast))
    if has_luma_curve:
        y = _rec709_luma_rgb(rgb)
        y_new = y.copy()

        if abs(shadows) > 1e-6:
            s = shadows * 0.01
            if s > 0.0:
                w_sh = (y_new / (y_new + 0.06)) * np.power(1.0 - y_new, 2.2)
                y_new = y_new + s * 0.34 * w_sh
            else:
                y_new = y_new + s * 0.60 * y_new * np.power(1.0 - y_new, 2.0)
            y_new = np.clip(y_new, 0.0, 1.0)

        if abs(highlights) > 1e-6:
            h_amt = highlights * 0.01
            if h_amt < 0.0:
                w_hi = np.power(y_new, 2.1) * (0.25 + 0.75 * (1.0 - y_new) / (1.0 - y_new + 0.05))
                y_new = y_new + h_amt * 0.25 * w_hi
            else:
                y_new = y_new + h_amt * 0.55 * (1.0 - y_new) * (y_new * y_new)
            y_new = np.clip(y_new, 0.0, 1.0)

        if abs(whites) > 1e-6:
            w_amt = whites * 0.01
            if w_amt > 0.0:
                y_new = y_new + w_amt * 0.24 * np.power(y_new, 1.6) * (1.0 - 0.55 * y_new)
            else:
                y_new = y_new + w_amt * 0.18 * np.power(y_new, 1.6)
            y_new = np.clip(y_new, 0.0, 1.0)

        if abs(blacks) > 1e-6:
            b_amt = blacks * 0.01
            if b_amt > 0.0:
                y_new = y_new + b_amt * 0.15 * np.power(1.0 - y_new, 2.2)
            else:
                y_new = y_new + b_amt * 0.45 * y_new * np.power(1.0 - y_new, 2.0)
            y_new = np.clip(y_new, 0.0, 1.0)

        if abs(contrast) > 1e-6:
            c = contrast * 0.01
            y_new = np.clip(y_new - c * 0.11 * np.sin(2.0 * np.pi * y_new), 0.0, 1.0)

        # Luminance-preserving hybrid ratio/additive mapping prevents oversaturation in darks
        # and avoids amplifying deep shadow noise.
        ratio = np.where(y > 1e-4, y_new / np.maximum(y, 1e-4), 1.0)
        ratio = np.clip(ratio, 0.0, 4.0)
        rgb_scaled = rgb * ratio[..., None]
        rgb_added = rgb + (y_new - y)[..., None]
        ratio_weight = (0.75 * np.clip(y / 0.08, 0.0, 1.0))[..., None]
        rgb = np.clip(ratio_weight * rgb_scaled + (1.0 - ratio_weight) * rgb_added, 0.0, 1.0)

    if fade > 1e-6:
        floor = (fade * 0.01) * 0.16
        rgb = np.clip(rgb + floor * np.power(1.0 - rgb, 2.2), 0.0, 1.0)

    return rgb.astype(np.float32)


def _apply_hsl(
    rgb: np.ndarray,
    hsl_cfg: dict[str, dict[str, float]],
    skin_protect_mask: np.ndarray | None,
    protect_skin_in_hsl: bool,
) -> np.ndarray:
    """8-band Lightroom HSL with raised-cosine windows, smooth chroma gate, and face protection."""
    active_bands: list[tuple[int, str, float, float, float]] = []
    for idx, (name, _) in enumerate(HSL_BANDS):
        vals = hsl_cfg.get(name)
        if not vals:
            continue
        dh = float(vals.get("hue", 0.0))
        ds = float(vals.get("saturation", 0.0))
        dl = float(vals.get("luminance", 0.0))
        if abs(dh) > 1e-6 or abs(ds) > 1e-6 or abs(dl) > 1e-6:
            active_bands.append((idx, name, dh, ds, dl))

    if not active_bands:
        return rgb

    h, s, lum, chroma = _rgb_to_hsl(rgb)
    # Smooth chroma gate ensures neutral greys and whites are never tinted or banded.
    chroma_gate = _smoothstep(0.02, 0.14, chroma)

    orange_explicit = _has_active_band(hsl_cfg, "orange")
    skin_atten: np.ndarray | None = None
    if protect_skin_in_hsl and (not orange_explicit) and skin_protect_mask is not None:
        skin_atten = 1.0 - 0.85 * skin_protect_mask

    d_hue = np.zeros_like(h)
    d_sat = np.zeros_like(s)
    d_lum = np.zeros_like(lum)

    for idx, name, dh, ds, dl in active_bands:
        w = _hue_band_weight(h, idx)
        if skin_atten is not None and name in ("red", "yellow"):
            w = w * skin_atten
        if abs(dh) > 1e-6:
            d_hue += w * ((dh * 0.01) * 30.0)
        if abs(ds) > 1e-6:
            d_sat += w * (ds * 0.01)
        if abs(dl) > 1e-6:
            d_lum += w * (dl * 0.01)

    d_hue *= chroma_gate
    d_sat *= chroma_gate
    d_lum *= chroma_gate

    h_new = np.mod(h + d_hue, 360.0)
    s_new = np.where(
        d_sat >= 0.0,
        np.clip(s * (1.0 + d_sat * 0.75) + d_sat * 0.25 * s * (1.0 - s), 0.0, 1.0),
        np.clip(s * (1.0 + d_sat), 0.0, 1.0),
    )
    l_new = np.where(
        d_lum >= 0.0,
        np.clip(lum + 0.55 * d_lum * (1.0 - lum) * np.sqrt(np.clip(lum * 2.0, 0.0, 1.0)), 0.0, 1.0),
        np.clip(lum * (1.0 + 0.65 * d_lum), 0.0, 1.0),
    )
    return _hsl_to_rgb(h_new, s_new, l_new)


def _apply_vibrance_and_saturation(rgb: np.ndarray, vibrance: float, saturation: float) -> np.ndarray:
    if abs(vibrance) > 1e-6:
        v = vibrance * 0.01
        bgr_f = rgb[..., ::-1]
        hsv = cv2.cvtColor(bgr_f, cv2.COLOR_BGR2HSV)
        h_deg = hsv[..., 0]
        s = hsv[..., 1]

        if v > 0.0:
            # Protect skin hues (~15..42 deg) and already-saturated pixels.
            skin_dist = np.abs(np.mod(h_deg - 26.0 + 180.0, 360.0) - 180.0)
            skin_w = 0.5 * (1.0 + np.cos(np.pi * np.clip(skin_dist / 24.0, 0.0, 1.0)))
            skin_atten = 1.0 - 0.65 * skin_w
            sat_room = np.power(1.0 - s, 1.3) * np.clip(s / 0.05, 0.0, 1.0)
            hsv[..., 1] = np.clip(s + v * 0.55 * sat_room * skin_atten, 0.0, 1.0)
        else:
            hsv[..., 1] = np.clip(s * (1.0 + v * 0.65 * (0.4 + 0.6 * s)), 0.0, 1.0)

        rgb = np.clip(cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[..., ::-1], 0.0, 1.0)

    if abs(saturation) > 1e-6:
        sat = saturation * 0.01
        y = _rec709_luma_rgb(rgb)[..., None]
        factor = (1.0 + sat) if sat <= 0.0 else (1.0 + sat * 0.85)
        rgb = np.clip(y + factor * (rgb - y), 0.0, 1.0)

    return rgb.astype(np.float32)


def _apply_lab_stage(
    rgb: np.ndarray,
    split_tone: dict[str, float] | None,
    clarity: float,
    texture: float,
    sharpen: float,
) -> np.ndarray:
    """Shared single CIELAB pass for split toning, clarity, texture, and sharpening."""
    st = split_tone or {}
    hi_sat = float(st.get("highlights_sat", 0.0))
    sh_sat = float(st.get("shadows_sat", 0.0))
    has_split = (hi_sat > 1e-6) or (sh_sat > 1e-6)
    has_clarity = abs(clarity) > 1e-6
    has_texture = abs(texture) > 1e-6
    has_sharpen = abs(sharpen) > 1e-6

    if not (has_split or has_clarity or has_texture or has_sharpen):
        return rgb

    h, w = rgb.shape[:2]
    short_side = float(min(h, w))
    lab = cv2.cvtColor(rgb[..., ::-1], cv2.COLOR_BGR2LAB)
    l_ch = lab[..., 0]
    l_norm = np.clip(l_ch * 0.01, 0.0, 1.0)

    if has_split:
        balance = float(st.get("balance", 0.0)) * 0.01
        mid = max(0.25, min(0.75, 0.5 - balance * 0.20))

        if sh_sat > 1e-6:
            sh_raw = np.clip((mid - l_norm) / max(mid, 1e-4), 0.0, 1.0)
            # Keep pitch-black / dark hair roots neutral so cool shadow toning never tints hair cyan.
            deep_guard = _smoothstep(0.05, 0.22, l_norm)
            w_sh = sh_raw * sh_raw * (3.0 - 2.0 * sh_raw) * deep_guard
            sh_ua, sh_ub = _hue_to_lab_unit_vector(float(st.get("shadows_hue", 210.0)))
            scale_sh = (sh_sat * 0.01) * 18.0
            lab[..., 1] += scale_sh * sh_ua * w_sh
            lab[..., 2] += scale_sh * sh_ub * w_sh

        if hi_sat > 1e-6:
            hi_raw = np.clip((l_norm - mid) / max(1.0 - mid, 1e-4), 0.0, 1.0)
            w_hi = hi_raw * hi_raw * (3.0 - 2.0 * hi_raw) * np.clip((1.0 - l_norm) / 0.04, 0.0, 1.0)
            hi_ua, hi_ub = _hue_to_lab_unit_vector(float(st.get("highlights_hue", 40.0)))
            scale_hi = (hi_sat * 0.01) * 24.0
            lab[..., 1] += scale_hi * hi_ua * w_hi
            lab[..., 2] += scale_hi * hi_ub * w_hi

        lab[..., 1] = np.clip(lab[..., 1], -127.0, 127.0)
        lab[..., 2] = np.clip(lab[..., 2], -127.0, 127.0)

    if has_clarity:
        sigma = max(4.0, 0.025 * short_side)
        if max(h, w) > 512:
            half_l = cv2.resize(l_ch, (max(2, w // 2), max(2, h // 2)), interpolation=cv2.INTER_AREA)
            half_blur = cv2.GaussianBlur(half_l, (0, 0), sigmaX=sigma * 0.5, sigmaY=sigma * 0.5)
            l_blur = cv2.resize(half_blur, (w, h), interpolation=cv2.INTER_LINEAR)
        else:
            l_blur = cv2.GaussianBlur(l_ch, (0, 0), sigmaX=sigma, sigmaY=sigma)
        mid_w = np.clip(4.0 * l_norm * (1.0 - l_norm), 0.0, 1.0)
        l_ch = np.clip(l_ch + (clarity * 0.01) * 0.55 * mid_w * (l_ch - l_blur), 0.0, 100.0)

    if has_texture:
        sigma = max(1.2, 0.004 * short_side)
        l_blur = cv2.GaussianBlur(l_ch, (0, 0), sigmaX=sigma, sigmaY=sigma)
        l_ch = np.clip(l_ch + (texture * 0.01) * 0.50 * (l_ch - l_blur), 0.0, 100.0)

    if has_sharpen:
        sigma = max(0.8, 0.0014 * short_side)
        l_blur = cv2.GaussianBlur(l_ch, (0, 0), sigmaX=sigma, sigmaY=sigma)
        diff = l_ch - l_blur
        if sharpen > 0.0:
            edge_gate = np.clip((np.abs(diff) - 0.8) / 2.2, 0.0, 1.0)
            l_ch = np.clip(l_ch + (sharpen * 0.01) * 0.90 * diff * edge_gate, 0.0, 100.0)
        else:
            l_ch = np.clip(l_ch + (sharpen * 0.01) * 0.70 * diff, 0.0, 100.0)

    lab[..., 0] = l_ch
    out_bgr = np.clip(cv2.cvtColor(lab, cv2.COLOR_LAB2BGR), 0.0, 1.0)
    return out_bgr[..., ::-1].astype(np.float32)


def _apply_vignette(rgb: np.ndarray, vignette: float) -> np.ndarray:
    if abs(vignette) <= 1e-6:
        return rgb
    h, w = rgb.shape[:2]
    yy = np.linspace(-1.0, 1.0, h, dtype=np.float32)[:, None]
    xx = np.linspace(-1.0, 1.0, w, dtype=np.float32)[None, :]
    r2 = (xx * xx + yy * yy) * 0.5
    falloff = np.power(np.clip((r2 - 0.12) / 0.88, 0.0, 1.0), 1.6)
    v = vignette * 0.01
    if v < 0.0:
        gain = 1.0 + v * 0.68 * falloff
        return np.clip(rgb * gain[..., None], 0.0, 1.0).astype(np.float32)
    lift = v * 0.45 * falloff
    return np.clip(rgb + (1.0 - rgb) * lift[..., None], 0.0, 1.0).astype(np.float32)


def _apply_grain(rgb: np.ndarray, grain: float) -> np.ndarray:
    """Deterministic, seeded, resolution-invariant monochrome organic film grain."""
    if grain <= 1e-6:
        return rgb
    h, w = rgb.shape[:2]
    longest = max(h, w)
    if longest > _GRAIN_REF_SIDE:
        scale = _GRAIN_REF_SIDE / float(longest)
        gh = max(2, int(round(h * scale)))
        gw = max(2, int(round(w * scale)))
    else:
        gh, gw = h, w

    rng = np.random.default_rng(_GRAIN_SEED)
    noise = rng.standard_normal((gh, gw), dtype=np.float32)
    # Slight Gaussian clumping emulates organic silver halide rather than harsh digital static.
    noise = cv2.GaussianBlur(noise, (0, 0), sigmaX=0.45, sigmaY=0.45)
    # Re-normalize std to 1.0 after slight blur so amplitude stays exact and consistent.
    std = float(noise.std())
    if std > 1e-6:
        noise *= (1.0 / std)
    if gh != h or gw != w:
        noise = cv2.resize(noise, (w, h), interpolation=cv2.INTER_LINEAR)

    y = _rec709_luma_rgb(rgb)
    env = np.power(np.clip(4.0 * y * (1.0 - y), 0.0, 1.0), 0.55)
    amp = (grain * 0.01) * 0.065
    delta = (noise * amp * env)[..., None]
    return np.clip(rgb + delta, 0.0, 1.0).astype(np.float32)


def develop_image(
    bgr: np.ndarray,
    recipe: dict[str, Any] | None,
    alpha: np.ndarray | None = None,
) -> np.ndarray:
    """Apply a Lightroom-style float32 develop recipe to a BGR uint8 image deterministically."""
    if bgr is None or bgr.ndim != 3 or bgr.shape[2] != 3:
        raise ValueError("bgr must be a 3-channel (H, W, 3) uint8 image")

    cfg = merge_recipe(None, recipe)
    if _is_noop_recipe(cfg):
        return bgr.copy()

    h, w = bgr.shape[:2]
    exposure = cfg.get("exposure", 0.0)
    contrast = cfg.get("contrast", 0.0)
    highlights = cfg.get("highlights", 0.0)
    shadows = cfg.get("shadows", 0.0)
    whites = cfg.get("whites", 0.0)
    blacks = cfg.get("blacks", 0.0)
    fade = cfg.get("fade", 0.0)
    temperature = cfg.get("temperature", 0.0)
    tint = cfg.get("tint", 0.0)
    vibrance = cfg.get("vibrance", 0.0)
    saturation = cfg.get("saturation", 0.0)
    hsl_cfg: dict[str, dict[str, float]] = cfg.get("hsl") or {}
    protect_skin_in_hsl = bool(cfg.get("protect_skin_in_hsl", True))
    split_tone: dict[str, float] | None = cfg.get("split_tone")
    clarity = cfg.get("clarity", 0.0)
    texture = cfg.get("texture", 0.0)
    sharpen = cfg.get("sharpen", 0.0)
    vignette = cfg.get("vignette", 0.0)
    face_brighten = cfg.get("face_brighten", 0.0)
    face_warmth = cfg.get("face_warmth", 0.0)
    face_feather = cfg.get("face_feather", 0.35)
    face_protect_features = bool(cfg.get("face_protect_features", True))
    face_selector = cfg.get("face_selector", "all")
    face_confidence = cfg.get("face_confidence", 0.65)
    background_exposure = cfg.get("background_exposure", 0.0)
    grain = cfg.get("grain", 0.0)

    need_face_fill = (face_brighten > 1e-6) or (abs(face_warmth) > 1e-6)
    need_bg_exposure = abs(background_exposure) > 1e-6
    need_hsl_skin_protect = (
        protect_skin_in_hsl
        and (not _has_active_band(hsl_cfg, "orange"))
        and (_has_active_band(hsl_cfg, "red") or _has_active_band(hsl_cfg, "yellow"))
    )

    all_faces: list[dict[str, Any]] = []
    selected_faces: list[dict[str, Any]] = []
    skin_protect_mask: np.ndarray | None = None
    subject_shield_mask: np.ndarray | None = None
    working_bgr = bgr

    # --- Stage 0: Face detection + portrait.py CIELAB fill light (zero mid-pipeline quantization) ---
    if need_face_fill or need_bg_exposure or need_hsl_skin_protect:
        threads = cv2.getNumThreads()
        try:
            cv2.setNumThreads(1)
            all_faces = portrait._detect_faces(bgr, face_confidence, _detector_factory)
            if need_face_fill or need_bg_exposure:
                selected_faces = portrait._select_faces(all_faces, face_selector)

            gray_norm = (
                cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32) * (1.0 / 255.0)
                if (selected_faces or (need_hsl_skin_protect and all_faces))
                else None
            )
            alpha_norm = (
                alpha.astype(np.float32) * (1.0 / 255.0)
                if (alpha is not None and alpha.shape[:2] == (h, w))
                else None
            )

            selected_mask: np.ndarray | None = None
            if selected_faces and gray_norm is not None:
                selected_mask = np.zeros((h, w), dtype=np.float32)
                for face in selected_faces:
                    (y0, y1, x0, x1), fm = portrait._single_face_mask(
                        gray_norm, face, face_feather, face_protect_features
                    )
                    selected_mask[y0:y1, x0:x1] = np.maximum(selected_mask[y0:y1, x0:x1], fm)
                if alpha_norm is not None:
                    selected_mask *= alpha_norm
                if need_face_fill:
                    working_bgr = portrait._apply_fill_light(working_bgr, selected_mask, face_brighten, face_warmth)
                if need_bg_exposure:
                    subject_shield_mask = _build_subject_shield_mask((h, w), selected_faces, selected_mask)

            if need_hsl_skin_protect and all_faces and gray_norm is not None:
                skin_protect_mask = np.zeros((h, w), dtype=np.float32)
                for face in all_faces:
                    # protect_features=False so cheeks AND lips are protected from red/yellow HSL bleed.
                    (y0, y1, x0, x1), fm = portrait._single_face_mask(gray_norm, face, 0.30, False)
                    skin_protect_mask[y0:y1, x0:x1] = np.maximum(skin_protect_mask[y0:y1, x0:x1], fm)
                if alpha_norm is not None:
                    skin_protect_mask *= alpha_norm
        finally:
            cv2.setNumThreads(threads)

    # Check if any float32 stages remain after portrait fill light.
    has_linear_ops = (
        abs(exposure) > 1e-6
        or abs(temperature) > 1e-6
        or abs(tint) > 1e-6
        or (need_bg_exposure and subject_shield_mask is not None)
    )
    has_post_ops = (
        has_linear_ops
        or any(abs(v) > 1e-6 for v in (contrast, highlights, shadows, whites, blacks, fade))
        or any(_has_active_band(hsl_cfg, b) for b in HSL_BAND_NAMES)
        or abs(vibrance) > 1e-6
        or abs(saturation) > 1e-6
        or bool(split_tone and (split_tone.get("highlights_sat", 0.0) > 1e-6 or split_tone.get("shadows_sat", 0.0) > 1e-6))
        or any(abs(v) > 1e-6 for v in (clarity, texture, sharpen, vignette, grain))
    )
    if not has_post_ops:
        return working_bgr.copy() if working_bgr is bgr else np.ascontiguousarray(working_bgr, dtype=np.uint8)

    # --- Stage 1: Linear-light White Balance, Exposure (with shoulder), Background Exposure ---
    if has_linear_ops:
        # Exact float32 sRGB->linear via 256-entry LUT (BGR -> RGB while indexing)
        lin = _SRGB_U8_TO_LINEAR[working_bgr[..., ::-1]]

        if abs(temperature) > 1e-6 or abs(tint) > 1e-6:
            t_norm = temperature * 0.01
            ti_norm = tint * 0.01
            r_g = 2.0 ** (t_norm * 0.35 + ti_norm * 0.12)
            # Slight Planckian green attenuation on negative temperature avoids cyan-green casts on dark/ash hair.
            g_g = 2.0 ** (-ti_norm * 0.22 + min(0.0, t_norm) * 0.06)
            b_g = 2.0 ** (-t_norm * 0.40 + ti_norm * 0.12)
            luma_norm = 0.2126 * r_g + 0.7152 * g_g + 0.0722 * b_g
            gains = np.array([r_g / luma_norm, g_g / luma_norm, b_g / luma_norm], dtype=np.float32)

            # Attenuate WB tint in near-clipped speculars AND deep darks so pure whites and dark hair stay clean.
            max_ch = np.maximum(np.maximum(lin[..., 0], lin[..., 1]), lin[..., 2])
            spec_fade = 1.0 - 0.65 * np.power(np.clip((max_ch - 0.82) / 0.18, 0.0, 1.0), 2.0)
            shadow_fade = 0.45 + 0.55 * _smoothstep(0.015, 0.14, max_ch)
            wb_weight = spec_fade * shadow_fade
            eff_gains = 1.0 + (gains[None, None, :] - 1.0) * wb_weight[..., None]
            lin = lin * eff_gains

        if abs(exposure) > 1e-6:
            ev_gain = float(2.0 ** exposure)
            if exposure > 0.0:
                y_lin = _rec709_luma_rgb(lin)
                y_lifted = y_lin * ev_gain
                knee = max(0.42, 0.85 - 0.35 * min(exposure, 1.2))
                y_rolled = _reinhard_shoulder(y_lifted, knee)
                scale_y = np.where(y_lin > 1e-6, y_rolled / np.maximum(y_lin, 1e-6), ev_gain)
                lin = lin * scale_y[..., None]
                # Gracefully desaturate any saturated highlight channel exceeding 1.0 toward y_rolled
                # without re-compressing neutral highlights.
                max_c = np.maximum(np.maximum(lin[..., 0], lin[..., 1]), lin[..., 2])
                over = max_c > 1.0
                if np.any(over):
                    y_c = np.clip(y_rolled, 0.0, 0.999)
                    blend = np.where(over, (1.0 - y_c) / np.maximum(max_c - y_c, 1e-5), 1.0)
                    blend = np.clip(blend, 0.0, 1.0)[..., None]
                    lin = y_c[..., None] + blend * (lin - y_c[..., None])
            else:
                lin = lin * ev_gain

        if need_bg_exposure and subject_shield_mask is not None:
            bg_mask = 1.0 - subject_shield_mask
            bg_gain = np.power(2.0, background_exposure * bg_mask).astype(np.float32)
            lin = lin * bg_gain[..., None]
            if background_exposure > 0.0:
                lin = _reinhard_shoulder(lin, 0.86)

        rgb = _linear_to_srgb_fast(lin)
        del lin
    else:
        rgb = working_bgr[..., ::-1].astype(np.float32) * (1.0 / 255.0)

    # --- Stage 2: Tone Curve & Fade ---
    rgb = _apply_tone_curve(rgb, highlights, shadows, whites, blacks, contrast, fade)

    # --- Stage 3: 8-Band Lightroom HSL ---
    if hsl_cfg:
        rgb = _apply_hsl(rgb, hsl_cfg, skin_protect_mask, protect_skin_in_hsl)

    # --- Stage 4: Global Vibrance & Saturation ---
    rgb = _apply_vibrance_and_saturation(rgb, vibrance, saturation)

    # --- Stage 5 & 6: Shared CIELAB Split Tone + Clarity + Texture + Sharpen ---
    rgb = _apply_lab_stage(rgb, split_tone, clarity, texture, sharpen)

    # --- Stage 7: Vignette ---
    rgb = _apply_vignette(rgb, vignette)

    # --- Stage 8: Deterministic Resolution-Invariant Film Grain ---
    rgb = _apply_grain(rgb, grain)

    # Single final 8-bit quantization.
    out_bgr = np.rint(np.clip(rgb[..., ::-1], 0.0, 1.0) * 255.0).astype(np.uint8)
    return np.ascontiguousarray(out_bgr)


# ---------------------------------------------------------------------------
# Editorial Contact Sheet Renderer
# ---------------------------------------------------------------------------

def _load_label_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    font_candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
        "/System/Library/Fonts/HelveticaNeue.ttc",
        "/System/Library/Fonts/SFNS.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
        "/Library/Fonts/Arial.ttf",
    ]
    for path in font_candidates:
        if os.path.isfile(path):
            try:
                return ImageFont.truetype(path, size=size)
            except Exception:
                continue
    return ImageFont.load_default(size=size)


def render_contact_sheet(
    panels: list[tuple[str, np.ndarray]],
    max_cell_side: int = 768,
) -> bytes:
    """Render a crisp numbered comparison grid on dark charcoal (#141416) as JPEG (quality 90)."""
    if not panels:
        raise ValueError("panels must contain at least one (label, bgr) item")
    if max_cell_side < 64:
        raise ValueError("max_cell_side must be >= 64")

    n = len(panels)
    first_h, first_w = panels[0][1].shape[:2]
    aspect = first_w / float(max(first_h, 1))

    if n == 1:
        cols, rows = 1, 1
    elif n == 2:
        cols, rows = 2, 1
    elif n == 3:
        cols, rows = 3, 1
    elif n == 4:
        # Lay out 4 portrait panels as a 4x1 landscape strip so chat UIs render them much larger inline.
        cols, rows = (4, 1) if aspect < 0.85 else (2, 2)
    elif n in (5, 6):
        cols, rows = (2, 3) if aspect > 1.35 else (3, 2)
    else:
        cols = int(math.ceil(math.sqrt(n)))
        rows = int(math.ceil(n / float(cols)))

    # Common cell image box preserving first panel's aspect ratio.
    if first_w >= first_h:
        cell_w = max_cell_side
        cell_h = max(64, int(round(max_cell_side / max(aspect, 1e-3))))
    else:
        cell_h = max_cell_side
        cell_w = max(64, int(round(max_cell_side * aspect)))

    ref_side = max(cell_w, cell_h)
    pad = max(18, int(round(ref_side * 0.032)))
    gap = max(16, int(round(ref_side * 0.024)))
    label_h = max(42, int(round(ref_side * 0.068)))
    font_size = max(16, int(round(label_h * 0.44)))
    font = _load_label_font(font_size)

    card_w = cell_w
    card_h = cell_h + label_h
    canvas_w = pad * 2 + cols * card_w + (cols - 1) * gap
    canvas_h = pad * 2 + rows * card_h + (rows - 1) * gap

    bg_color = (20, 20, 22)          # #141416
    card_bg = (28, 28, 32)           # #1C1C20
    border_color = (46, 46, 52)      # #2E2E34
    text_primary = (242, 242, 246)   # #F2F2F6
    text_muted = (182, 184, 194)     # #B6B8C2

    canvas = Image.new("RGB", (canvas_w, canvas_h), bg_color)
    draw = ImageDraw.Draw(canvas)

    for idx, (label, bgr) in enumerate(panels):
        r = idx // cols
        c = idx % cols
        x0 = pad + c * (card_w + gap)
        y0 = pad + r * (card_h + gap)

        # Card backdrop & subtle hairline frame.
        draw.rectangle([x0 - 1, y0 - 1, x0 + card_w, y0 + card_h], fill=card_bg, outline=border_color, width=1)

        # Aspect-preserving fit inside (cell_w, cell_h).
        ph, pw = bgr.shape[:2]
        scale = min(cell_w / float(pw), cell_h / float(ph))
        tw = max(1, int(round(pw * scale)))
        th = max(1, int(round(ph * scale)))
        interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC
        resized_bgr = cv2.resize(bgr, (tw, th), interpolation=interp)
        rgb = cv2.cvtColor(resized_bgr, cv2.COLOR_BGR2RGB)
        tile = Image.fromarray(rgb, mode="RGB")

        ox = x0 + (cell_w - tw) // 2
        oy = y0 + (cell_h - th) // 2
        canvas.paste(tile, (ox, oy))

        # Clean label strip below the image.
        strip_y0 = y0 + cell_h
        draw.line([(x0, strip_y0), (x0 + card_w - 1, strip_y0)], fill=border_color, width=1)

        text = str(label or "").strip()
        if text:
            # Truncate cleanly if unusually long for cell width.
            max_text_w = card_w - 28
            display_text = text
            bbox = draw.textbbox((0, 0), display_text, font=font)
            while (bbox[2] - bbox[0]) > max_text_w and len(display_text) > 4:
                display_text = display_text[:-2].rstrip() + "…"
                bbox = draw.textbbox((0, 0), display_text, font=font)

            text_h = bbox[3] - bbox[1]
            tx = x0 + 14
            ty = strip_y0 + (label_h - text_h) // 2 - bbox[1]
            fill_col = text_muted if display_text.lower() == "original" else text_primary
            draw.text((tx, ty), display_text, font=font, fill=fill_col)

    out = io.BytesIO()
    canvas.save(out, format="JPEG", quality=90, optimize=True)
    return out.getvalue()
