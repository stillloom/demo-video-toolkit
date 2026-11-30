"""General agent-authored JSON composition engine for Stillloom.

Compiles a declarative JSON composition (canvas geometry, RGBA background,
optional soundtrack path, and ordered timed layers) into a validated spec dict
and a deterministic frame renderer returning straight-alpha RGBA uint8 arrays.

Supported layer types:
- ``solid``: solid RGBA fill (full-canvas by default, or sized box).
- ``rectangle``: anti-aliased rectangle / rounded rectangle with fill and/or stroke.
- ``ellipse``: anti-aliased ellipse / circle with fill and/or stroke.
- ``text``: Unicode text rasterized via Pillow with wrapping, alignment, optional
  background pill, and stroke.
- ``image``: local PNG (with alpha), JPEG, or other Pillow-supported image with
  crop and contain/cover/stretch fitting.
- ``video``: local video clip decoded deterministically via FFmpeg with crop,
  contain/cover/stretch fitting, trim, speed, looping, and optional keyframed
  ``sourceTime`` remapping.

Public contract:
- ``compile_composition(path: Path) -> tuple[dict[str, Any], CompositionRenderer]``
  returns ``(spec, renderer)`` where ``spec`` contains top-level ``width``,
  ``height``, ``fps``, ``duration``, ``frames``, ``background``, ``canvas``,
  ``audio`` (absolute path string or ``None``), and normalized ``layers``.
  ``renderer(frame_index: int, time: float)`` returns a fresh C-contiguous
  ``(height, width, 4)`` ``uint8`` straight-RGBA ``numpy.ndarray``.
  Call ``renderer.close()`` (or use it as a context manager) in a ``finally``
  block to release any open video decoders.
- ``load_composition(path: Path) -> dict[str, Any]`` validates the composition
  and referenced media files and returns the normalized ``spec`` without
  retaining runtime decoders.
"""

from __future__ import annotations

from bisect import bisect_right
from collections import OrderedDict
from dataclasses import dataclass
from functools import lru_cache
import json
import math
from pathlib import Path
import re
import subprocess
import tempfile
from typing import Any, BinaryIO

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

from .blend import MODES as BLEND_MODES, blend_over
from .motion import cubic_bezier
from .media import (
    _display_dimensions,
    _duration_from_tags,
    _duration_from_ts,
    _parse_float,
    _parse_fraction,
    _parse_positive_float,
)
from .project import (
    _reject_duplicate_keys,
    _reject_nonfinite,
    _require_dict,
    _require_int,
    _require_number,
    _require_range,
    _type_name,
)

SCHEMA_VERSION = 1

MIN_DIMENSION = 16
MAX_DIMENSION = 7680
MIN_FPS = 1.0
MAX_FPS = 120.0
MAX_DURATION = 3600.0

DEFAULT_WIDTH = 1280
DEFAULT_HEIGHT = 720
DEFAULT_FPS = 30
DEFAULT_BACKGROUND = (0, 0, 0, 255)

LAYER_TYPES = ("solid", "rectangle", "ellipse", "text", "image", "video")
FIT_MODES = ("contain", "cover", "stretch")
EASING_MODES = ("hold", "linear", "smooth")
TEXT_ALIGNS = ("left", "center", "right")
FONT_FAMILIES = ("sans", "serif", "mono")
FONT_WEIGHTS = ("regular", "bold")

ANCHOR_PRESETS: dict[str, tuple[float, float]] = {
    "center": (0.5, 0.5),
    "top-left": (0.0, 0.0),
    "top": (0.5, 0.0),
    "top-right": (1.0, 0.0),
    "left": (0.0, 0.5),
    "right": (1.0, 0.5),
    "bottom-left": (0.0, 1.0),
    "bottom": (0.5, 1.0),
    "bottom-right": (1.0, 1.0),
}

MIN_SPEED = 0.05
MAX_SPEED = 32.0
MIN_SCALE = -100.0
MAX_SCALE = 100.0

_HEX_RGB_RE = re.compile(r"^#[0-9a-fA-F]{6}$")
_HEX_RGBA_RE = re.compile(r"^#[0-9a-fA-F]{8}$")
_EPS = 1e-9
_PROTOCOL_WHITELIST = "file"
_STDERR_LIMIT = 65536
_VIDEO_CACHE_LIMIT = 48
_VIDEO_FORWARD_SKIP_LIMIT = 45

_ROOT_KEYS = frozenset({"version", "canvas", "layers", "audio"})
_CANVAS_KEYS = frozenset({"width", "height", "fps", "duration", "background"})
_CLIP_KEYS = frozenset({"x", "y", "width", "height", "radius"})
_CROP_PIXEL_KEYS = frozenset({"x", "y", "width", "height"})

_COMMON_LAYER_KEYS = frozenset(
    {
        "type",
        "id",
        "start",
        "end",
        "z",
        "x",
        "y",
        "anchor",
        "scale",
        "scaleX",
        "scaleY",
        "rotation",
        "opacity",
        "blend",
        "clip",
        "keyframes",
    }
)

_KEYS_BY_TYPE: dict[str, frozenset[str]] = {
    "solid": _COMMON_LAYER_KEYS | frozenset({"color", "width", "height"}),
    "rectangle": _COMMON_LAYER_KEYS
    | frozenset({"width", "height", "fill", "stroke", "strokeWidth", "radius"}),
    "ellipse": _COMMON_LAYER_KEYS
    | frozenset({"width", "height", "fill", "stroke", "strokeWidth"}),
    "text": _COMMON_LAYER_KEYS
    | frozenset(
        {
            "text",
            "fontSize",
            "color",
            "font",
            "family",
            "weight",
            "align",
            "lineHeight",
            "maxWidth",
            "width",
            "height",
            "background",
            "padding",
            "radius",
            "stroke",
            "strokeWidth",
        }
    ),
    "image": _COMMON_LAYER_KEYS
    | frozenset({"src", "width", "height", "fit", "crop", "radius"}),
    "video": _COMMON_LAYER_KEYS
    | frozenset(
        {
            "src",
            "width",
            "height",
            "fit",
            "crop",
            "radius",
            "trimStart",
            "trimEnd",
            "speed",
            "loop",
            "sourceTime",
        }
    ),
}

_COMMON_ANIMATABLE_KEYS = frozenset(
    {"x", "y", "scale", "scaleX", "scaleY", "rotation", "opacity", "clip"}
)
_VIDEO_ANIMATABLE_KEYS = _COMMON_ANIMATABLE_KEYS | frozenset({"sourceTime"})


# ---------------------------------------------------------------------------
# Font discovery for Pillow Unicode text rendering
# ---------------------------------------------------------------------------

_FONT_TABLE: dict[tuple[str, str], tuple[tuple[str, int], ...]] = {
    ("sans", "regular"): (
        ("/System/Library/Fonts/HelveticaNeue.ttc", 0),
        ("/System/Library/Fonts/Supplemental/Arial.ttf", 0),
        ("/System/Library/Fonts/SFNS.ttf", 0),
        ("/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf", 0),
        ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 0),
        ("/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf", 0),
        ("/usr/share/fonts/truetype/freefont/FreeSans.ttf", 0),
        ("C:/Windows/Fonts/segoeui.ttf", 0),
        ("C:/Windows/Fonts/arial.ttf", 0),
    ),
    ("sans", "bold"): (
        ("/System/Library/Fonts/HelveticaNeue.ttc", 1),
        ("/System/Library/Fonts/Supplemental/Arial Bold.ttf", 0),
        ("/System/Library/Fonts/SFNS.ttf", 0),
        ("/usr/share/fonts/truetype/noto/NotoSans-Bold.ttf", 0),
        ("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 0),
        ("/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf", 0),
        ("/usr/share/fonts/truetype/freefont/FreeSansBold.ttf", 0),
        ("C:/Windows/Fonts/segoeuib.ttf", 0),
        ("C:/Windows/Fonts/arialbd.ttf", 0),
    ),
    ("serif", "regular"): (
        ("/System/Library/Fonts/Supplemental/Georgia.ttf", 0),
        ("/System/Library/Fonts/Times.ttc", 0),
        ("/usr/share/fonts/truetype/noto/NotoSerif-Regular.ttf", 0),
        ("/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf", 0),
        ("/usr/share/fonts/truetype/liberation/LiberationSerif-Regular.ttf", 0),
        ("C:/Windows/Fonts/georgia.ttf", 0),
        ("C:/Windows/Fonts/times.ttf", 0),
    ),
    ("serif", "bold"): (
        ("/System/Library/Fonts/Supplemental/Georgia Bold.ttf", 0),
        ("/System/Library/Fonts/Times.ttc", 1),
        ("/usr/share/fonts/truetype/noto/NotoSerif-Bold.ttf", 0),
        ("/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf", 0),
        ("/usr/share/fonts/truetype/liberation/LiberationSerif-Bold.ttf", 0),
        ("C:/Windows/Fonts/georgiab.ttf", 0),
        ("C:/Windows/Fonts/timesbd.ttf", 0),
    ),
    ("mono", "regular"): (
        ("/System/Library/Fonts/Menlo.ttc", 0),
        ("/System/Library/Fonts/SFNSMono.ttf", 0),
        ("/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf", 0),
        ("/usr/share/fonts/truetype/liberation/LiberationMono-Regular.ttf", 0),
        ("/usr/share/fonts/truetype/noto/NotoSansMono-Regular.ttf", 0),
        ("C:/Windows/Fonts/consola.ttf", 0),
        ("C:/Windows/Fonts/cour.ttf", 0),
    ),
    ("mono", "bold"): (
        ("/System/Library/Fonts/Menlo.ttc", 1),
        ("/System/Library/Fonts/SFNSMono.ttf", 0),
        ("/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf", 0),
        ("/usr/share/fonts/truetype/liberation/LiberationMono-Bold.ttf", 0),
        ("/usr/share/fonts/truetype/noto/NotoSansMono-Bold.ttf", 0),
        ("C:/Windows/Fonts/consolab.ttf", 0),
        ("C:/Windows/Fonts/courbd.ttf", 0),
    ),
}

_FONT_CANDIDATES_UNICODE: tuple[tuple[str, int], ...] = (
    ("/System/Library/Fonts/Supplemental/Arial Unicode.ttf", 0),
    ("/System/Library/Fonts/Hiragino Sans GB.ttc", 0),
    ("/System/Library/Fonts/AppleSDGothicNeo.ttc", 0),
    ("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc", 0),
    ("/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc", 0),
    ("/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf", 0),
    ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 0),
    ("C:/Windows/Fonts/arialuni.ttf", 0),
    ("C:/Windows/Fonts/msyh.ttc", 0),
)

_COMMON_LATIN_TYPOGRAPHY = frozenset(
    "\u2010\u2011\u2012\u2013\u2014\u2015\u2018\u2019\u201c\u201d\u2022\u2026\u20ac\u00a0\u00a3\u00a5\u00b7\u00d7\u2212"
)


def _needs_unicode_font(text: str) -> bool:
    for ch in text:
        code = ord(ch)
        if code > 0x024F and ch not in _COMMON_LATIN_TYPOGRAPHY:
            return True
    return False


@lru_cache(maxsize=64)
def _load_pillow_font(
    font_path: str | None,
    family: str,
    weight: str,
    size_px: int,
    prefer_unicode: bool,
) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    size = max(4, int(size_px))
    if font_path is not None:
        return ImageFont.truetype(font_path, size)

    candidates: list[tuple[str, int]] = []
    if prefer_unicode:
        candidates.extend(_FONT_CANDIDATES_UNICODE)
    candidates.extend(_FONT_TABLE.get((family, weight), ()))
    candidates.extend(_FONT_TABLE[("sans", "regular")])

    for path_str, index in candidates:
        if Path(path_str).is_file():
            try:
                return ImageFont.truetype(path_str, size, index=index)
            except OSError:
                continue
    return ImageFont.load_default(size=size)


# ---------------------------------------------------------------------------
# Strict validation helpers
# ---------------------------------------------------------------------------


def _require_bool(value: Any, name: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"{name} must be a boolean, got {_type_name(value)}")
    return value


def _require_choice(value: Any, name: str, choices: tuple[str, ...]) -> str:
    if not isinstance(value, str) or value not in choices:
        allowed = ", ".join(repr(c) for c in choices)
        raise ValueError(f"{name} must be one of {allowed}, got {value!r}")
    return value


def _require_nonempty_string(value: Any, name: str, *, allow_newlines: bool = False) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{name} must be a non-empty string, got {_type_name(value)}")
    if "\x00" in value:
        raise ValueError(f"{name} must not contain null bytes")
    if allow_newlines:
        normalized = value.replace("\r\n", "\n").replace("\r", "\n")
        if not normalized.strip():
            raise ValueError(f"{name} must be a non-empty string")
        return normalized
    if any(ord(ch) < 32 for ch in value):
        raise ValueError(f"{name} must not contain control characters")
    stripped = value.strip()
    if not stripped:
        raise ValueError(f"{name} must be a non-empty string")
    return stripped


def _parse_dimension(raw: Any, name: str) -> int:
    dim = _require_int(raw, name)
    if dim < MIN_DIMENSION or dim > MAX_DIMENSION:
        raise ValueError(
            f"{name} must be between {MIN_DIMENSION} and {MAX_DIMENSION}, got {dim}"
        )
    if dim % 2 != 0:
        raise ValueError(f"{name} must be even, got {dim}")
    return dim


def _parse_rgba(raw: Any, name: str) -> list[int]:
    if isinstance(raw, str):
        if _HEX_RGB_RE.match(raw):
            r = int(raw[1:3], 16)
            g = int(raw[3:5], 16)
            b = int(raw[5:7], 16)
            return [r, g, b, 255]
        if _HEX_RGBA_RE.match(raw):
            r = int(raw[1:3], 16)
            g = int(raw[3:5], 16)
            b = int(raw[5:7], 16)
            a = int(raw[7:9], 16)
            return [r, g, b, a]
        raise ValueError(
            f"{name} must be '#RRGGBB', '#RRGGBBAA', or [r, g, b, a] ints in 0..255, got {raw!r}"
        )
    if isinstance(raw, list) and len(raw) in (3, 4):
        channels: list[int] = []
        for idx, ch in enumerate(raw):
            val = _require_int(ch, f"{name}[{idx}]")
            if val < 0 or val > 255:
                raise ValueError(f"{name}[{idx}] must be between 0 and 255, got {val}")
            channels.append(val)
        if len(channels) == 3:
            channels.append(255)
        return channels
    raise ValueError(
        f"{name} must be '#RRGGBB', '#RRGGBBAA', or [r, g, b, a] ints in 0..255, got {_type_name(raw)}"
    )


def _parse_anchor(raw: Any, name: str) -> list[float]:
    if isinstance(raw, str):
        if raw in ANCHOR_PRESETS:
            ax, ay = ANCHOR_PRESETS[raw]
            return [ax, ay]
        allowed = ", ".join(repr(k) for k in sorted(ANCHOR_PRESETS))
        raise ValueError(f"{name} preset must be one of {allowed} or [ax, ay], got {raw!r}")
    if isinstance(raw, list) and len(raw) == 2:
        return [_require_number(raw[0], f"{name}[0]"), _require_number(raw[1], f"{name}[1]")]
    raise ValueError(f"{name} must be [ax, ay] or a named anchor preset, got {_type_name(raw)}")


def _parse_scale_fields(
    obj: dict[str, Any], name: str, *, require_present: bool = False
) -> tuple[float | None, float | None]:
    has_scale = "scale" in obj
    has_sx = "scaleX" in obj
    has_sy = "scaleY" in obj
    if has_scale and (has_sx or has_sy):
        raise ValueError(f"{name} cannot specify both 'scale' and 'scaleX'/'scaleY'")
    if has_scale:
        raw = obj["scale"]
        if isinstance(raw, list):
            if len(raw) != 2:
                raise ValueError(f"{name}.scale must be a number or [sx, sy]")
            sx = _require_range(raw[0], f"{name}.scale[0]", lo=MIN_SCALE, hi=MAX_SCALE)
            sy = _require_range(raw[1], f"{name}.scale[1]", lo=MIN_SCALE, hi=MAX_SCALE)
            return sx, sy
        s = _require_range(raw, f"{name}.scale", lo=MIN_SCALE, hi=MAX_SCALE)
        return s, s
    sx = (
        _require_range(obj["scaleX"], f"{name}.scaleX", lo=MIN_SCALE, hi=MAX_SCALE)
        if has_sx
        else None
    )
    sy = (
        _require_range(obj["scaleY"], f"{name}.scaleY", lo=MIN_SCALE, hi=MAX_SCALE)
        if has_sy
        else None
    )
    if require_present and sx is None and sy is None:
        return 1.0, 1.0
    return sx, sy


def _parse_clip(raw: Any, name: str, *, allow_none: bool = True) -> dict[str, float] | None:
    if raw is None:
        if allow_none:
            return None
        raise ValueError(f"{name} must be [x, y, width, height] or an object, not null")
    if isinstance(raw, list):
        if len(raw) != 4:
            raise ValueError(f"{name} must be [x, y, width, height]")
        x = _require_number(raw[0], f"{name}[0]")
        y = _require_number(raw[1], f"{name}[1]")
        w = _require_range(raw[2], f"{name}[2]", lo=0.0)
        h = _require_range(raw[3], f"{name}[3]", lo=0.0)
        return {"x": x, "y": y, "width": w, "height": h, "radius": 0.0}
    if isinstance(raw, dict):
        obj = _require_dict(raw, name, _CLIP_KEYS)
        for req in ("x", "y", "width", "height"):
            if req not in obj:
                raise ValueError(f"{name}.{req} is required")
        x = _require_number(obj["x"], f"{name}.x")
        y = _require_number(obj["y"], f"{name}.y")
        w = _require_range(obj["width"], f"{name}.width", lo=0.0)
        h = _require_range(obj["height"], f"{name}.height", lo=0.0)
        r = _require_range(obj["radius"], f"{name}.radius", lo=0.0) if "radius" in obj else 0.0
        return {"x": x, "y": y, "width": w, "height": h, "radius": r}
    raise ValueError(f"{name} must be [x, y, width, height] or a clip object, got {_type_name(raw)}")


def _parse_crop(raw: Any, src_w: int, src_h: int, name: str) -> list[float] | None:
    if raw is None:
        return None
    if isinstance(raw, list):
        if len(raw) != 4:
            raise ValueError(f"{name} must be a 4-element normalized [x, y, w, h] array")
        x = _require_range(raw[0], f"{name}[0] (x)", lo=0.0, hi=1.0)
        y = _require_range(raw[1], f"{name}[1] (y)", lo=0.0, hi=1.0)
        w = _require_range(raw[2], f"{name}[2] (w)", lo=0.0, hi=1.0, lo_inclusive=False)
        h = _require_range(raw[3], f"{name}[3] (h)", lo=0.0, hi=1.0, lo_inclusive=False)
        if x + w > 1.0 + _EPS:
            raise ValueError(f"{name} exceeds horizontal bounds: x + w = {x + w:g} > 1")
        if y + h > 1.0 + _EPS:
            raise ValueError(f"{name} exceeds vertical bounds: y + h = {y + h:g} > 1")
        return [x, y, min(w, 1.0 - x), min(h, 1.0 - y)]
    if isinstance(raw, dict):
        obj = _require_dict(raw, name, _CROP_PIXEL_KEYS)
        for req in ("x", "y", "width", "height"):
            if req not in obj:
                raise ValueError(f"{name}.{req} is required")
        px = _require_range(obj["x"], f"{name}.x", lo=0.0, hi=float(src_w))
        py = _require_range(obj["y"], f"{name}.y", lo=0.0, hi=float(src_h))
        pw = _require_range(obj["width"], f"{name}.width", lo=0.0, hi=float(src_w), lo_inclusive=False)
        ph = _require_range(obj["height"], f"{name}.height", lo=0.0, hi=float(src_h), lo_inclusive=False)
        if px + pw > src_w + _EPS:
            raise ValueError(
                f"{name} exceeds source width {src_w}: x + width = {px + pw:g}"
            )
        if py + ph > src_h + _EPS:
            raise ValueError(
                f"{name} exceeds source height {src_h}: y + height = {py + ph:g}"
            )
        return [
            px / src_w,
            py / src_h,
            min(pw / src_w, 1.0 - px / src_w),
            min(ph / src_h, 1.0 - py / src_h),
        ]
    raise ValueError(
        f"{name} must be normalized [x, y, w, h] or pixel {{x, y, width, height}}, got {_type_name(raw)}"
    )


def _resolve_local_file(raw: Any, base_dir: Path, name: str) -> Path:
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError(f"{name} must be a non-empty file path string")
    if "\x00" in raw:
        raise ValueError(f"{name} must not contain null bytes")
    resolved = (base_dir / raw).resolve()
    if not resolved.exists():
        raise ValueError(f"{name} file does not exist: {resolved} (from {raw!r})")
    if not resolved.is_file():
        raise ValueError(f"{name} path is not a file: {resolved}")
    return resolved


# ---------------------------------------------------------------------------
# Media probing (ffprobe only — never FFmpeg encoding)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _VideoInfo:
    path: str
    width: int
    height: int
    duration: float
    video_index: int
    stream_fps: float
    has_alpha: bool


def _run_ffprobe_local(args: list[str], path_str: str, label: str) -> dict[str, Any]:
    cmd = ["ffprobe", "-v", "error", "-protocol_whitelist", _PROTOCOL_WHITELIST, *args, "--", path_str]
    try:
        completed = subprocess.run(
            cmd,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            check=False,
        )
    except FileNotFoundError as exc:
        raise RuntimeError("ffprobe is not installed or not found on PATH") from exc

    if completed.returncode != 0:
        detail = completed.stderr.strip() or f"exit code {completed.returncode}"
        raise ValueError(f"{label} could not be read by ffprobe ({path_str}): {detail}")

    try:
        payload = json.loads(completed.stdout)
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"ffprobe returned invalid JSON for {path_str}") from exc
    if not isinstance(payload, dict):
        raise RuntimeError(f"ffprobe returned unexpected output for {path_str}")
    return payload


def _stream_duration(stream: dict[str, Any], fmt: dict[str, Any]) -> float | None:
    for cand in (
        _duration_from_ts(stream),
        _parse_positive_float(stream.get("duration")),
        _duration_from_tags(stream),
        _parse_positive_float(fmt.get("duration")),
    ):
        if cand is not None:
            return cand
    return None


def _validate_audio_file(path: Path) -> str:
    resolved = str(path.resolve(strict=True))
    data = _run_ffprobe_local(["-show_format", "-show_streams", "-of", "json"], resolved, "audio")
    streams = data.get("streams")
    if not isinstance(streams, list):
        raise ValueError(f"audio file has no readable streams: {resolved}")
    audio_stream: dict[str, Any] | None = None
    for stream in streams:
        if isinstance(stream, dict) and stream.get("codec_type") == "audio":
            audio_stream = stream
            break
    if audio_stream is None:
        raise ValueError(f"audio file contains no audio stream: {resolved}")
    fmt = data.get("format") if isinstance(data.get("format"), dict) else {}
    dur = _stream_duration(audio_stream, fmt)
    if dur is None or dur <= 0.0:
        raise ValueError(f"audio file has invalid or zero duration: {resolved}")
    return resolved


def _inspect_video_file(path: Path, label: str, fallback_fps: float) -> _VideoInfo:
    resolved = str(path.resolve(strict=True))
    data = _run_ffprobe_local(["-show_format", "-show_streams", "-of", "json"], resolved, label)
    streams = data.get("streams")
    if not isinstance(streams, list):
        raise ValueError(f"{label} has no readable streams: {resolved}")

    video_stream: dict[str, Any] | None = None
    for stream in streams:
        if not isinstance(stream, dict) or stream.get("codec_type") != "video":
            continue
        disp = stream.get("disposition")
        if isinstance(disp, dict) and bool(disp.get("attached_pic")):
            continue
        video_stream = stream
        break

    if video_stream is None:
        raise ValueError(f"{label} contains no video stream: {resolved}")
    if "index" not in video_stream:
        raise ValueError(f"{label} video stream missing index: {resolved}")

    width, height = _display_dimensions(video_stream, resolved)
    fmt = data.get("format") if isinstance(data.get("format"), dict) else {}
    duration = _stream_duration(video_stream, fmt)
    if duration is None or duration <= 0.0:
        raise ValueError(f"{label} could not determine positive video duration: {resolved}")

    stream_fps = float(fallback_fps)
    for key in ("avg_frame_rate", "r_frame_rate"):
        frac = _parse_fraction(video_stream.get(key), "/")
        if frac is not None:
            cand = frac[0] / frac[1]
            if MIN_FPS <= cand <= MAX_FPS:
                stream_fps = cand
                break

    pix_fmt = str(video_stream.get("pix_fmt") or "").lower()
    has_alpha = any(
        tok in pix_fmt
        for tok in ("rgba", "bgra", "argb", "abgr", "yuva", "gbra", "ya8", "ya16", "pal8")
    )

    return _VideoInfo(
        path=resolved,
        width=width,
        height=height,
        duration=duration,
        video_index=int(video_stream["index"]),
        stream_fps=stream_fps,
        has_alpha=has_alpha,
    )


def _load_image_rgba(path: Path, label: str) -> np.ndarray:
    """Load an image file via Pillow into a straight-alpha (H, W, 4) uint8 RGBA array."""
    try:
        with Image.open(path) as img:
            img.load()
            transposed = ImageOps.exif_transpose(img)
            rgba = transposed.convert("RGBA")
            arr = np.asarray(rgba, dtype=np.uint8)
    except Exception as exc:
        raise ValueError(f"{label} is not a valid readable image ({path}): {exc}") from exc

    if arr.ndim != 3 or arr.shape[2] != 4 or arr.shape[0] <= 0 or arr.shape[1] <= 0:
        raise ValueError(f"{label} decoded to invalid image shape {arr.shape}: {path}")
    return np.ascontiguousarray(arr)


def _validate_font_file(path: Path, label: str) -> str:
    resolved = str(path.resolve(strict=True))
    try:
        ImageFont.truetype(resolved, 24)
    except Exception as exc:
        raise ValueError(f"{label} is not a valid readable font ({resolved}): {exc}") from exc
    return resolved


# ---------------------------------------------------------------------------
# Keyframe track interpolation (hold / linear / smooth)
# ---------------------------------------------------------------------------


def _smoothstep(u: float) -> float:
    if u <= 0.0:
        return 0.0
    if u >= 1.0:
        return 1.0
    return u * u * (3.0 - 2.0 * u)


Easing = str | list[float]


def _parse_easing(value, name):
    if not isinstance(value, list):
        return _require_choice(value, name, EASING_MODES)
    if len(value) != 4:
        raise ValueError(f"{name} requires four cubic Bezier control coordinates")
    x1, y1, x2, y2 = (_require_number(item, name) for item in value)
    if not (0 <= x1 <= 1 and 0 <= x2 <= 1):
        raise ValueError(f"{name} Bezier x coordinates must lie within [0,1]")
    return [x1, y1, x2, y2]


def _weight(u, easing):
    if isinstance(easing, list):
        return cubic_bezier(u, *easing)
    return _smoothstep(u) if easing == "smooth" else u


class _ScalarTrack:
    """Piecewise scalar track with per-segment hold/linear/smooth easing."""

    def __init__(self, times: list[float], values: list[float], easings: list[Easing]) -> None:
        self.times = times
        self.values = values
        self.easings = easings

    def sample(self, time: float) -> float:
        idx = bisect_right(self.times, time)
        if idx == 0:
            return self.values[0]
        if idx == len(self.times):
            return self.values[-1]
        i = idx - 1
        easing = self.easings[i]
        v0 = self.values[i]
        if easing == "hold":
            return v0
        t0 = self.times[i]
        t1 = self.times[i + 1]
        u = (time - t0) / (t1 - t0)
        w = _weight(u, easing)
        return v0 + (self.values[i + 1] - v0) * w


class _ClipTrack:
    """Piecewise canvas-clip rectangle track with hold/linear/smooth easing."""

    def __init__(
        self,
        times: list[float],
        values: list[tuple[float, float, float, float, float]],
        easings: list[Easing],
    ) -> None:
        self.times = times
        self.values = values
        self.easings = easings

    def sample(self, time: float) -> tuple[float, float, float, float, float]:
        idx = bisect_right(self.times, time)
        if idx == 0:
            return self.values[0]
        if idx == len(self.times):
            return self.values[-1]
        i = idx - 1
        easing = self.easings[i]
        v0 = self.values[i]
        if easing == "hold":
            return v0
        t0 = self.times[i]
        t1 = self.times[i + 1]
        u = (time - t0) / (t1 - t0)
        w = _weight(u, easing)
        v1 = self.values[i + 1]
        return (
            v0[0] + (v1[0] - v0[0]) * w,
            v0[1] + (v1[1] - v0[1]) * w,
            max(0.0, v0[2] + (v1[2] - v0[2]) * w),
            max(0.0, v0[3] + (v1[3] - v0[3]) * w),
            max(0.0, v0[4] + (v1[4] - v0[4]) * w),
        )


def _parse_keyframes(
    raw: Any,
    layer_type: str,
    start: float,
    end: float,
    name: str,
    *,
    trim_start: float = 0.0,
    trim_end: float = 0.0,
) -> list[dict[str, Any]]:
    if not isinstance(raw, list):
        raise ValueError(f"{name}.keyframes must be a JSON array, got {_type_name(raw)}")
    allowed_props = _VIDEO_ANIMATABLE_KEYS if layer_type == "video" else _COMMON_ANIMATABLE_KEYS
    allowed_keys = allowed_props | frozenset({"at", "easing"})

    parsed: list[dict[str, Any]] = []
    prev_at: float | None = None
    for idx, entry in enumerate(raw):
        label = f"{name}.keyframes[{idx}]"
        obj = _require_dict(entry, label, allowed_keys)
        if "at" not in obj:
            raise ValueError(f"{label}.at is required")
        at = _require_range(obj["at"], f"{label}.at", lo=start, hi=end)
        if prev_at is not None and at <= prev_at:
            raise ValueError(
                f"{label}.at ({at:g}) must be strictly greater than previous keyframe ({prev_at:g})"
            )
        prev_at = at

        easing = (
            _parse_easing(obj["easing"], f"{label}.easing")
            if "easing" in obj
            else "linear"
        )

        kf: dict[str, Any] = {"at": at, "easing": easing}
        prop_count = 0

        if "x" in obj:
            kf["x"] = _require_number(obj["x"], f"{label}.x")
            prop_count += 1
        if "y" in obj:
            kf["y"] = _require_number(obj["y"], f"{label}.y")
            prop_count += 1

        sx, sy = _parse_scale_fields(obj, label)
        if sx is not None:
            kf["scaleX"] = sx
            prop_count += 1
        if sy is not None:
            kf["scaleY"] = sy
            prop_count += 1

        if "rotation" in obj:
            kf["rotation"] = _require_number(obj["rotation"], f"{label}.rotation")
            prop_count += 1
        if "opacity" in obj:
            kf["opacity"] = _require_range(obj["opacity"], f"{label}.opacity", lo=0.0, hi=1.0)
            prop_count += 1
        if "clip" in obj:
            clip_val = _parse_clip(obj["clip"], f"{label}.clip", allow_none=False)
            assert clip_val is not None
            kf["clip"] = clip_val
            prop_count += 1
        if "sourceTime" in obj:
            st = _require_range(
                obj["sourceTime"], f"{label}.sourceTime", lo=trim_start, hi=trim_end
            )
            kf["sourceTime"] = st
            prop_count += 1

        if prop_count == 0:
            raise ValueError(f"{label} must animate at least one property")
        parsed.append(kf)

    return parsed


# ---------------------------------------------------------------------------
# Premultiplied-alpha helpers & vector/text/media rasterizers
# ---------------------------------------------------------------------------


def _straight_u8_to_premul_f32(rgba: np.ndarray) -> np.ndarray:
    """Convert straight-alpha uint8 (H, W, 4) to premultiplied float32 (R*a, G*a, B*a, a)."""
    out = np.empty(rgba.shape, dtype=np.float32)
    a = rgba[:, :, 3].astype(np.float32) * (1.0 / 255.0)
    out[:, :, 0] = rgba[:, :, 0].astype(np.float32) * a
    out[:, :, 1] = rgba[:, :, 1].astype(np.float32) * a
    out[:, :, 2] = rgba[:, :, 2].astype(np.float32) * a
    out[:, :, 3] = a
    return out


def _premul_source_over(dst: np.ndarray, src: np.ndarray) -> np.ndarray:
    """Porter-Duff source-over on premultiplied float32 (H, W, 4) buffers."""
    inv_a = 1.0 - src[:, :, 3:4]
    return src + dst * inv_a


def _rounded_rect_sdf(width: int, height: int, radius: float) -> np.ndarray:
    r = min(max(0.0, float(radius)), 0.5 * width, 0.5 * height)
    hw = 0.5 * width
    hh = 0.5 * height
    px = np.abs((np.arange(width, dtype=np.float32) + 0.5) - hw) - (hw - r)
    py = np.abs((np.arange(height, dtype=np.float32) + 0.5) - hh) - (hh - r)
    qx = np.maximum(px, 0.0)
    qy = np.maximum(py, 0.0)
    outside = np.sqrt(qy[:, None] * qy[:, None] + qx[None, :] * qx[None, :])
    inside = np.minimum(np.maximum(py[:, None], px[None, :]), 0.0)
    return (outside + inside - r).astype(np.float32, copy=False)


def _rounded_rect_alpha(width: int, height: int, radius: float) -> np.ndarray:
    r = min(max(0.0, float(radius)), 0.5 * width, 0.5 * height)
    if r <= 0.0:
        return np.ones((height, width), dtype=np.float32)
    sd = _rounded_rect_sdf(width, height, r)
    return np.clip(0.5 - sd, 0.0, 1.0).astype(np.float32, copy=False)


def _ellipse_sdf(width: int, height: int, rx: float, ry: float) -> np.ndarray:
    """First-order Euclidean signed distance to an axis-aligned ellipse centered in (W, H)."""
    if rx <= 0.0 or ry <= 0.0:
        return np.full((height, width), 1e6, dtype=np.float32)
    cx = 0.5 * width
    cy = 0.5 * height
    x = (np.arange(width, dtype=np.float32) + 0.5) - cx
    y = (np.arange(height, dtype=np.float32) + 0.5) - cy
    nx = x / float(rx)
    ny = y / float(ry)
    f = (ny[:, None] * ny[:, None] + nx[None, :] * nx[None, :]) - 1.0
    gx = x / float(rx * rx)
    gy = y / float(ry * ry)
    grad = np.sqrt(gy[:, None] * gy[:, None] + gx[None, :] * gx[None, :])
    safe_grad = np.where(grad > 1e-8, grad, 1.0)
    sd = np.where(grad > 1e-8, 0.5 * f / safe_grad, -min(rx, ry))
    return sd.astype(np.float32, copy=False)


def _color_premul_layer(color: list[int], alpha_mask: np.ndarray) -> np.ndarray:
    """Create a premultiplied float32 (H, W, 4) patch from RGBA color and coverage mask."""
    a = np.clip(alpha_mask, 0.0, 1.0) * (color[3] / 255.0)
    out = np.empty((a.shape[0], a.shape[1], 4), dtype=np.float32)
    out[:, :, 0] = color[0] * a
    out[:, :, 1] = color[1] * a
    out[:, :, 2] = color[2] * a
    out[:, :, 3] = a
    return out


def _render_solid_premul(width: int, height: int, color: list[int]) -> np.ndarray:
    a = color[3] / 255.0
    pixel = np.array([color[0] * a, color[1] * a, color[2] * a, a], dtype=np.float32)
    return np.broadcast_to(pixel, (height, width, 4)).copy()


def _render_rectangle_premul(
    width: int,
    height: int,
    fill: list[int] | None,
    stroke: list[int] | None,
    stroke_width: float,
    radius: float,
) -> np.ndarray:
    sd = _rounded_rect_sdf(width, height, radius)
    outer_a = np.clip(0.5 - sd, 0.0, 1.0)
    out = np.zeros((height, width, 4), dtype=np.float32)
    if fill is not None:
        out = _color_premul_layer(fill, outer_a)
    if stroke is not None and stroke_width > 0.0:
        inner_a = np.clip(0.5 - (sd + float(stroke_width)), 0.0, 1.0)
        border_a = np.clip(outer_a - inner_a, 0.0, 1.0)
        stroke_patch = _color_premul_layer(stroke, border_a)
        out = _premul_source_over(out, stroke_patch)
    return out


def _render_ellipse_premul(
    width: int,
    height: int,
    fill: list[int] | None,
    stroke: list[int] | None,
    stroke_width: float,
) -> np.ndarray:
    rx = 0.5 * width
    ry = 0.5 * height
    outer_sd = _ellipse_sdf(width, height, rx, ry)
    outer_a = np.clip(0.5 - outer_sd, 0.0, 1.0)
    out = np.zeros((height, width, 4), dtype=np.float32)
    if fill is not None:
        out = _color_premul_layer(fill, outer_a)
    if stroke is not None and stroke_width > 0.0:
        irx = max(0.0, rx - float(stroke_width))
        iry = max(0.0, ry - float(stroke_width))
        if irx > 0.0 and iry > 0.0:
            inner_a = np.clip(0.5 - _ellipse_sdf(width, height, irx, iry), 0.0, 1.0)
        else:
            inner_a = np.zeros((height, width), dtype=np.float32)
        border_a = np.clip(outer_a - inner_a, 0.0, 1.0)
        stroke_patch = _color_premul_layer(stroke, border_a)
        out = _premul_source_over(out, stroke_patch)
    return out


def _measure_text_width(
    draw: ImageDraw.ImageDraw,
    text: str,
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    stroke_w: int,
) -> float:
    if not text:
        return 0.0
    bbox = draw.textbbox((0, 0), text, font=font, stroke_width=stroke_w)
    return float(max(0, bbox[2] - bbox[0]))


def _break_long_token_pillow(
    draw: ImageDraw.ImageDraw,
    token: str,
    max_width: float,
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    stroke_w: int,
) -> list[str]:
    pieces: list[str] = []
    cur = ""
    for ch in token:
        cand = cur + ch
        if cur and _measure_text_width(draw, cand, font, stroke_w) > max_width:
            pieces.append(cur)
            cur = ch
        else:
            cur = cand
    if cur:
        pieces.append(cur)
    return pieces or [token]


def _wrap_text_pillow(
    draw: ImageDraw.ImageDraw,
    text: str,
    max_width: float | None,
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    stroke_w: int,
) -> list[str]:
    paragraphs = text.split("\n")
    if max_width is None:
        return paragraphs

    limit = max(4.0, float(max_width))
    lines: list[str] = []
    for paragraph in paragraphs:
        if not paragraph.strip():
            lines.append("")
            continue
        if _measure_text_width(draw, paragraph, font, stroke_w) <= limit:
            lines.append(paragraph)
            continue
        words = paragraph.split()
        cur = ""
        for word in words:
            if not cur:
                if _measure_text_width(draw, word, font, stroke_w) <= limit:
                    cur = word
                else:
                    parts = _break_long_token_pillow(draw, word, limit, font, stroke_w)
                    lines.extend(parts[:-1])
                    cur = parts[-1]
            else:
                cand = f"{cur} {word}"
                if _measure_text_width(draw, cand, font, stroke_w) <= limit:
                    cur = cand
                else:
                    lines.append(cur)
                    if _measure_text_width(draw, word, font, stroke_w) <= limit:
                        cur = word
                    else:
                        parts = _break_long_token_pillow(draw, word, limit, font, stroke_w)
                        lines.extend(parts[:-1])
                        cur = parts[-1]
        if cur:
            lines.append(cur)
    return lines or [""]


def _render_text_premul(spec: dict[str, Any]) -> tuple[np.ndarray, float, float]:
    """Rasterize Unicode text via Pillow into a premultiplied float32 RGBA patch."""
    text = spec["text"]
    font_size = float(spec["fontSize"])
    font_px = max(4, int(round(font_size)))
    font = _load_pillow_font(
        spec["font"],
        spec["family"],
        spec["weight"],
        font_px,
        _needs_unicode_font(text),
    )

    stroke_color = spec["stroke"]
    stroke_w = int(round(spec["strokeWidth"])) if (stroke_color is not None and spec["strokeWidth"] > 0) else 0
    pad_x, pad_y = float(spec["padding"][0]), float(spec["padding"][1])
    explicit_w: float | None = spec["width"]
    explicit_h: float | None = spec["height"]
    max_width: float | None = spec["maxWidth"]
    if max_width is None and explicit_w is not None:
        max_width = max(4.0, explicit_w - 2.0 * pad_x)

    dummy = Image.new("RGBA", (4, 4), (0, 0, 0, 0))
    dummy_draw = ImageDraw.Draw(dummy)
    lines = _wrap_text_pillow(dummy_draw, text, max_width, font, stroke_w)

    line_step = max(1, int(round(font_size * float(spec["lineHeight"]))))
    bboxes: list[tuple[int, int, int, int]] = []
    for line in lines:
        if line:
            bboxes.append(dummy_draw.textbbox((0, 0), line, font=font, stroke_width=stroke_w))
        else:
            bboxes.append((0, 0, 0, int(round(font_size))))

    line_widths = [max(0, b[2] - b[0]) for b in bboxes]
    min_top = min(idx * line_step + b[1] for idx, b in enumerate(bboxes))
    max_bottom = max(idx * line_step + b[3] for idx, b in enumerate(bboxes))
    text_w = max(1, max(line_widths, default=1))
    text_h = max(1, max_bottom - min_top)

    # Small safety margin prevents anti-aliased edge pixels from clipping on tight boxes.
    ink_margin = max(2, stroke_w + 2)
    auto_w = text_w + 2.0 * pad_x + (0.0 if pad_x >= ink_margin else 2.0 * (ink_margin - pad_x))
    auto_h = text_h + 2.0 * pad_y + (0.0 if pad_y >= ink_margin else 2.0 * (ink_margin - pad_y))

    box_w_f = explicit_w if explicit_w is not None else auto_w
    box_h_f = explicit_h if explicit_h is not None else auto_h
    box_w = max(1, int(math.ceil(box_w_f)))
    box_h = max(1, int(math.ceil(box_h_f)))

    inner_x0 = pad_x if explicit_w is not None else (box_w - text_w) * 0.5
    inner_w = max(1.0, (box_w - 2.0 * pad_x) if explicit_w is not None else float(text_w))
    base_y = (box_h - text_h) * 0.5 - min_top

    img = Image.new("RGBA", (box_w, box_h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    fill_rgba = tuple(spec["color"])
    stroke_rgba = tuple(stroke_color) if stroke_color is not None else None
    align = spec["align"]

    for idx, (line, bbox, lw) in enumerate(zip(lines, bboxes, line_widths)):
        if not line:
            continue
        if align == "center":
            lx = inner_x0 + (inner_w - lw) * 0.5 - bbox[0]
        elif align == "right":
            lx = inner_x0 + (inner_w - lw) - bbox[0]
        else:
            lx = inner_x0 - bbox[0]
        ly = base_y + idx * line_step
        draw.text(
            (lx, ly),
            line,
            font=font,
            fill=fill_rgba,
            stroke_width=stroke_w,
            stroke_fill=stroke_rgba,
        )

    text_premul = _straight_u8_to_premul_f32(np.asarray(img, dtype=np.uint8))
    bg_color = spec["background"]
    if bg_color is not None:
        bg_alpha = _rounded_rect_alpha(box_w, box_h, float(spec["radius"]))
        bg_premul = _color_premul_layer(bg_color, bg_alpha)
        combined = _premul_source_over(bg_premul, text_premul)
    else:
        combined = text_premul

    return combined, float(box_w), float(box_h)


def _resize_premul(src: np.ndarray, dst_w: int, dst_h: int) -> np.ndarray:
    sh, sw = src.shape[:2]
    if sw == dst_w and sh == dst_h:
        return src.copy()
    interp = cv2.INTER_AREA if (sw > dst_w or sh > dst_h) else cv2.INTER_LINEAR
    return cv2.resize(src, (dst_w, dst_h), interpolation=interp)


def _fit_media_premul(
    src_premul: np.ndarray,
    box_w: int,
    box_h: int,
    fit: str,
    crop: list[float] | None,
    radius: float,
) -> np.ndarray:
    """Apply optional normalized crop, contain/cover/stretch fit, and rounded mask."""
    sh, sw = src_premul.shape[:2]
    if crop is not None:
        cx, cy, cw, ch = crop
        ix0 = max(0, min(sw - 1, int(round(cx * sw))))
        iy0 = max(0, min(sh - 1, int(round(cy * sh))))
        ix1 = max(ix0 + 1, min(sw, int(round((cx + cw) * sw))))
        iy1 = max(iy0 + 1, min(sh, int(round((cy + ch) * sh))))
        cropped = src_premul[iy0:iy1, ix0:ix1]
    else:
        cropped = src_premul

    ch_px, cw_px = cropped.shape[:2]

    if fit == "stretch":
        fitted = _resize_premul(cropped, box_w, box_h)
    elif fit == "contain":
        scale = min(box_w / cw_px, box_h / ch_px)
        rw = max(1, min(box_w, int(round(cw_px * scale))))
        rh = max(1, min(box_h, int(round(ch_px * scale))))
        resized = _resize_premul(cropped, rw, rh)
        if rw == box_w and rh == box_h:
            fitted = resized
        else:
            fitted = np.zeros((box_h, box_w, 4), dtype=np.float32)
            ox = (box_w - rw) // 2
            oy = (box_h - rh) // 2
            fitted[oy : oy + rh, ox : ox + rw] = resized
    else:  # cover
        src_ratio = cw_px / ch_px
        dst_ratio = box_w / box_h
        if abs(src_ratio - dst_ratio) <= 1e-6:
            fitted = _resize_premul(cropped, box_w, box_h)
        else:
            if src_ratio > dst_ratio:
                sub_w = ch_px * dst_ratio
                sub_h = float(ch_px)
            else:
                sub_w = float(cw_px)
                sub_h = cw_px / dst_ratio
            sx0 = 0.5 * (cw_px - sub_w)
            sy0 = 0.5 * (ch_px - sub_h)

            work = cropped
            scale_x_pyr = 1.0
            scale_y_pyr = 1.0
            while sub_w * scale_x_pyr > 2.0 * box_w and sub_h * scale_y_pyr > 2.0 * box_h:
                if work.shape[1] < 4 or work.shape[0] < 4:
                    break
                work = cv2.pyrDown(work)
                scale_x_pyr = work.shape[1] / float(cw_px)
                scale_y_pyr = work.shape[0] / float(ch_px)

            sx = (sub_w * scale_x_pyr) / float(box_w)
            sy = (sub_h * scale_y_pyr) / float(box_h)
            tx = sx0 * scale_x_pyr + 0.5 * sx - 0.5
            ty = sy0 * scale_y_pyr + 0.5 * sy - 0.5
            inv_m = np.array([[sx, 0.0, tx], [0.0, sy, ty]], dtype=np.float32)
            fitted = cv2.warpAffine(
                work,
                inv_m,
                (box_w, box_h),
                flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                borderMode=cv2.BORDER_REPLICATE,
            )

    if radius > 0.0:
        mask = _rounded_rect_alpha(box_w, box_h, radius)
        fitted = fitted * mask[:, :, None]
    return fitted


# ---------------------------------------------------------------------------
# Deterministic FFmpeg video decoder (sequential + random/out-of-order access)
# ---------------------------------------------------------------------------


def _format_fps(fps: float) -> str:
    if float(fps).is_integer():
        return str(int(fps))
    return f"{fps:.6f}".rstrip("0").rstrip(".")


def _read_exact(stream: BinaryIO, size: int) -> bytes:
    buf = bytearray()
    while len(buf) < size:
        chunk = stream.read(size - len(buf))
        if not chunk:
            break
        buf.extend(chunk)
    return bytes(buf)


def _read_stderr_file(err_file: BinaryIO) -> str:
    try:
        err_file.flush()
        err_file.seek(0)
        raw = err_file.read(_STDERR_LIMIT)
    except OSError:
        return ""
    return raw.decode("utf-8", errors="replace").strip()


def _terminate_process(proc: subprocess.Popen[bytes] | None) -> None:
    if proc is None:
        return
    if proc.poll() is None:
        try:
            proc.terminate()
            proc.wait(timeout=3.0)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        except OSError:
            pass


class _VideoClipDecoder:
    """Deterministic FFmpeg decoder supporting fast sequential reads and bit-exact seeks.

    Keeps a persistent decoder pipe open for sequential playback, caches recently
    decoded frames in a bounded LRU cache, and restarts cleanly at
    ``select=gte(n\\,target)`` for backward or long forward jumps so out-of-order
    frames match sequential frames bit-for-bit.
    """

    def __init__(self, info: _VideoInfo) -> None:
        self.info = info
        self.channels = 4 if info.has_alpha else 3
        self.pix_fmt = "rgba" if info.has_alpha else "rgb24"
        self.frame_bytes = info.width * info.height * self.channels
        self.fps_str = _format_fps(info.stream_fps)
        self.total_frames = max(1, math.ceil(info.duration * info.stream_fps - 1e-9))

        self._proc: subprocess.Popen[bytes] | None = None
        self._err_file: Any = None
        self._next_index: int | None = None
        self._cache: OrderedDict[int, np.ndarray] = OrderedDict()
        self._eof_last_index: int | None = None
        self._eof_last_frame: np.ndarray | None = None
        self._closed = False

    def _close_stream(self) -> None:
        if self._proc is not None:
            if self._proc.stdout is not None and not self._proc.stdout.closed:
                try:
                    self._proc.stdout.close()
                except OSError:
                    pass
            _terminate_process(self._proc)
            self._proc = None
        if self._err_file is not None:
            try:
                self._err_file.close()
            except OSError:
                pass
            self._err_file = None
        self._next_index = None

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._close_stream()
        self._cache.clear()
        self._eof_last_frame = None

    def _cache_put(self, index: int, frame: np.ndarray) -> None:
        self._cache[index] = frame
        self._cache.move_to_end(index)
        while len(self._cache) > _VIDEO_CACHE_LIMIT:
            self._cache.popitem(last=False)

    def _open_stream(self, start_index: int) -> None:
        self._close_stream()
        parts = [
            "setpts=PTS-STARTPTS",
            f"fps={self.fps_str}:start_time=0:eof_action=pass",
        ]
        if start_index > 0:
            parts.append(f"select=gte(n\\,{start_index})")
        parts.append(f"scale={self.info.width}:{self.info.height}:flags=lanczos")
        parts.append("setsar=1")

        cmd = [
            "ffmpeg",
            "-nostdin",
            "-hide_banner",
            "-v",
            "error",
            "-xerror",
            "-protocol_whitelist",
            _PROTOCOL_WHITELIST,
            "-i",
            self.info.path,
            "-map",
            f"0:{self.info.video_index}",
            "-vf",
            ",".join(parts),
            "-fps_mode",
            "passthrough",
            "-pix_fmt",
            self.pix_fmt,
            "-f",
            "rawvideo",
            "pipe:1",
        ]
        err_file = tempfile.TemporaryFile()
        try:
            proc = subprocess.Popen(
                cmd,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=err_file,
            )
        except FileNotFoundError as exc:
            err_file.close()
            raise RuntimeError("ffmpeg is not installed or not found on PATH") from exc
        except Exception:
            err_file.close()
            raise

        self._proc = proc
        self._err_file = err_file
        self._next_index = start_index

    def _read_next_frame(self) -> np.ndarray | None:
        assert self._proc is not None and self._proc.stdout is not None
        assert self._next_index is not None
        raw = _read_exact(self._proc.stdout, self.frame_bytes)
        if not raw:
            err_text = _read_stderr_file(self._err_file) if self._err_file is not None else ""
            rc = self._proc.wait()
            self._close_stream()
            if rc != 0:
                detail = err_text or f"exit code {rc}"
                raise RuntimeError(f"ffmpeg failed decoding {self.info.path}: {detail}")
            return None
        if len(raw) != self.frame_bytes:
            err_text = _read_stderr_file(self._err_file) if self._err_file is not None else ""
            self._close_stream()
            suffix = f": {err_text}" if err_text else ""
            raise RuntimeError(
                f"truncated video frame decoded from {self.info.path} "
                f"({len(raw)} of {self.frame_bytes} bytes){suffix}"
            )
        arr = np.frombuffer(raw, dtype=np.uint8).reshape(
            (self.info.height, self.info.width, self.channels)
        )
        if self.channels == 3:
            rgba = np.empty((self.info.height, self.info.width, 4), dtype=np.uint8)
            rgba[:, :, :3] = arr
            rgba[:, :, 3] = 255
        else:
            rgba = arr.copy()
        idx = self._next_index
        self._next_index = idx + 1
        return rgba

    def get_frame(self, target_index: int) -> np.ndarray:
        if self._closed:
            raise RuntimeError("video decoder has been closed")
        idx = max(0, int(target_index))
        if self._eof_last_index is not None and idx >= self._eof_last_index:
            assert self._eof_last_frame is not None
            return self._eof_last_frame

        cached = self._cache.get(idx)
        if cached is not None:
            self._cache.move_to_end(idx)
            return cached

        need_open = (
            self._proc is None
            or self._next_index is None
            or idx < self._next_index
            or (idx - self._next_index) > _VIDEO_FORWARD_SKIP_LIMIT
        )
        if need_open:
            self._open_stream(idx)

        last_frame: np.ndarray | None = None
        last_idx: int | None = None
        while self._next_index is not None and self._next_index <= idx:
            cur_idx = self._next_index
            frame = self._read_next_frame()
            if frame is None:
                # Reached stream EOF before idx.
                if last_frame is not None and last_idx is not None:
                    self._eof_last_index = last_idx
                    self._eof_last_frame = last_frame
                    return last_frame
                if idx > 0:
                    # Target started past actual stream EOF: scan from 0 to find true last frame.
                    self._open_stream(0)
                    scan_last: np.ndarray | None = None
                    scan_idx = -1
                    while True:
                        f = self._read_next_frame()
                        if f is None:
                            break
                        scan_idx += 1
                        scan_last = f
                    if scan_last is not None:
                        self._eof_last_index = scan_idx
                        self._eof_last_frame = scan_last
                        self._cache_put(scan_idx, scan_last)
                        return scan_last
                raise RuntimeError(f"video produced no decodable frames: {self.info.path}")
            last_frame = frame
            last_idx = cur_idx
            # Cache frames near the target so reverse/repeat lookups stay fast.
            if idx - cur_idx <= 8:
                self._cache_put(cur_idx, frame)

        assert last_frame is not None
        return last_frame


# ---------------------------------------------------------------------------
# Compiled layer & affine ROI compositing
# ---------------------------------------------------------------------------


@dataclass
class _CompiledLayer:
    spec: dict[str, Any]
    layer_type: str
    start: float
    end: float
    z: float
    order: int
    box_w: float
    box_h: float
    anchor_x: float
    anchor_y: float
    base_x: float
    base_y: float
    base_sx: float
    base_sy: float
    base_rot: float
    base_opacity: float
    base_clip: tuple[float, float, float, float, float] | None
    tracks: dict[str, _ScalarTrack]
    clip_track: _ClipTrack | None
    static_premul: np.ndarray | None = None
    video_decoder: _VideoClipDecoder | None = None
    video_trim_start: float = 0.0
    video_trim_end: float = 0.0
    video_speed: float = 1.0
    video_loop: bool = False
    video_base_source_time: float | None = None
    video_fit: str = "contain"
    video_crop: list[float] | None = None
    video_radius: float = 0.0
    video_fitted_cache: OrderedDict[int, np.ndarray] | None = None

    def sample_state(
        self, time: float
    ) -> tuple[float, float, float, float, float, float, tuple[float, float, float, float, float] | None]:
        tracks = self.tracks
        x = tracks["x"].sample(time) if "x" in tracks else self.base_x
        y = tracks["y"].sample(time) if "y" in tracks else self.base_y
        sx = tracks["scaleX"].sample(time) if "scaleX" in tracks else self.base_sx
        sy = tracks["scaleY"].sample(time) if "scaleY" in tracks else self.base_sy
        rot = tracks["rotation"].sample(time) if "rotation" in tracks else self.base_rot
        opacity = tracks["opacity"].sample(time) if "opacity" in tracks else self.base_opacity
        opacity = max(0.0, min(1.0, opacity))
        clip = self.clip_track.sample(time) if self.clip_track is not None else self.base_clip
        return x, y, sx, sy, rot, opacity, clip

    def sample_premul(self, time: float) -> np.ndarray:
        if self.static_premul is not None:
            return self.static_premul
        assert self.video_decoder is not None
        dec = self.video_decoder
        fps = dec.info.stream_fps

        if "sourceTime" in self.tracks:
            src_t = self.tracks["sourceTime"].sample(time)
        elif self.video_base_source_time is not None:
            src_t = self.video_base_source_time
        else:
            local_t = max(0.0, time - self.start)
            clip_span = self.video_trim_end - self.video_trim_start
            elapsed = local_t * self.video_speed
            if self.video_loop and clip_span > 0.0:
                mod = elapsed % clip_span
                if clip_span - mod <= _EPS:
                    mod = 0.0
                src_t = self.video_trim_start + mod
            else:
                src_t = self.video_trim_start + elapsed

        max_trim_idx = max(
            0, min(dec.total_frames - 1, math.ceil(self.video_trim_end * fps - 1e-9) - 1)
        )
        min_trim_idx = max(0, min(max_trim_idx, math.floor(self.video_trim_start * fps + 1e-9)))
        raw_idx = math.floor(src_t * fps + 1e-9)
        frame_idx = max(min_trim_idx, min(max_trim_idx, raw_idx))

        assert self.video_fitted_cache is not None
        cached = self.video_fitted_cache.get(frame_idx)
        if cached is not None:
            self.video_fitted_cache.move_to_end(frame_idx)
            return cached

        raw_rgba = dec.get_frame(frame_idx)
        premul = _straight_u8_to_premul_f32(raw_rgba)
        target_w = max(1, int(round(self.box_w)))
        target_h = max(1, int(round(self.box_h)))
        fitted = _fit_media_premul(
            premul, target_w, target_h, self.video_fit, self.video_crop, self.video_radius
        )
        self.video_fitted_cache[frame_idx] = fitted
        self.video_fitted_cache.move_to_end(frame_idx)
        while len(self.video_fitted_cache) > _VIDEO_CACHE_LIMIT:
            self.video_fitted_cache.popitem(last=False)
        return fitted


def _clip_mask_roi(
    rx0: int,
    ry0: int,
    rw: int,
    rh: int,
    clip_rect: tuple[float, float, float, float, float],
) -> np.ndarray | None:
    """Return an anti-aliased clip alpha mask (rh, rw) for fractional/rounded clip, or None if exact integer rect."""
    cx, cy, cw, ch, radius = clip_rect
    is_int_rect = (
        radius <= 0.0
        and abs(cx - round(cx)) <= 1e-6
        and abs(cy - round(cy)) <= 1e-6
        and abs((cx + cw) - round(cx + cw)) <= 1e-6
        and abs((cy + ch) - round(cy + ch)) <= 1e-6
    )
    if is_int_rect:
        return None

    r = min(max(0.0, radius), 0.5 * cw, 0.5 * ch)
    hw = 0.5 * cw
    hh = 0.5 * ch
    mid_x = cx + hw
    mid_y = cy + hh
    xs = (np.arange(rx0, rx0 + rw, dtype=np.float32) + 0.5) - mid_x
    ys = (np.arange(ry0, ry0 + rh, dtype=np.float32) + 0.5) - mid_y
    px = np.abs(xs) - (hw - r)
    py = np.abs(ys) - (hh - r)
    qx = np.maximum(px, 0.0)
    qy = np.maximum(py, 0.0)
    outside = np.sqrt(qy[:, None] * qy[:, None] + qx[None, :] * qx[None, :])
    inside = np.minimum(np.maximum(py[:, None], px[None, :]), 0.0)
    sd = outside + inside - r
    return np.clip(0.5 - sd, 0.0, 1.0).astype(np.float32, copy=False)


def _composite_layer_onto(
    canvas_premul: np.ndarray,
    src_premul: np.ndarray,
    box_w: float,
    box_h: float,
    anchor_x: float,
    anchor_y: float,
    x: float,
    y: float,
    sx: float,
    sy: float,
    rotation_deg: float,
    opacity: float,
    clip_rect: tuple[float, float, float, float, float] | None,
    blend: str = "normal",
) -> None:
    """Transform, clip, and source-over composite a premultiplied layer onto canvas_premul in place."""
    if opacity <= 0.0 or abs(sx) < 1e-6 or abs(sy) < 1e-6:
        return

    canvas_h, canvas_w = canvas_premul.shape[:2]
    lh, lw = src_premul.shape[:2]
    if lw <= 0 or lh <= 0:
        return

    # Clipping bounds on canvas.
    clip_x0 = 0
    clip_y0 = 0
    clip_x1 = canvas_w
    clip_y1 = canvas_h
    if clip_rect is not None:
        cx, cy, cw, ch, _ = clip_rect
        if cw <= 0.0 or ch <= 0.0:
            return
        clip_x0 = max(clip_x0, int(math.floor(cx)))
        clip_y0 = max(clip_y0, int(math.floor(cy)))
        clip_x1 = min(clip_x1, int(math.ceil(cx + cw)))
        clip_y1 = min(clip_y1, int(math.ceil(cy + ch)))
        if clip_x1 <= clip_x0 or clip_y1 <= clip_y0:
            return

    # Edge-coordinate affine transform from local [0, lw] x [0, lh] to canvas pixels.
    sx_eff = sx * (box_w / float(lw))
    sy_eff = sy * (box_h / float(lh))
    theta = math.radians(rotation_deg)
    cos_t = math.cos(theta)
    sin_t = math.sin(theta)

    a = cos_t * sx_eff
    b = -sin_t * sy_eff
    c = sin_t * sx_eff
    d = cos_t * sy_eff
    ax_r = anchor_x * lw
    ay_r = anchor_y * lh
    tx = x - (a * ax_r + b * ay_r)
    ty = y - (c * ax_r + d * ay_r)

    # Tight axis-aligned canvas bounding box of transformed corners.
    corners_x = (tx, tx + a * lw, tx + b * lh, tx + a * lw + b * lh)
    corners_y = (ty, ty + c * lw, ty + d * lh, ty + c * lw + d * lh)
    rx0 = max(clip_x0, int(math.floor(min(corners_x))) - 1)
    ry0 = max(clip_y0, int(math.floor(min(corners_y))) - 1)
    rx1 = min(clip_x1, int(math.ceil(max(corners_x))) + 1)
    ry1 = min(clip_y1, int(math.ceil(max(corners_y))) + 1)
    if rx1 <= rx0 or ry1 <= ry0:
        return

    rw = rx1 - rx0
    rh = ry1 - ry0

    # Fast path for exact integer identity transform.
    is_identity = (
        abs(rotation_deg) <= 1e-7
        and abs(sx_eff - 1.0) <= 1e-6
        and abs(sy_eff - 1.0) <= 1e-6
        and abs(tx - round(tx)) <= 1e-6
        and abs(ty - round(ty)) <= 1e-6
    )

    if is_identity:
        ix = int(round(tx))
        iy = int(round(ty))
        dx0 = max(clip_x0, ix)
        dy0 = max(clip_y0, iy)
        dx1 = min(clip_x1, ix + lw)
        dy1 = min(clip_y1, iy + lh)
        if dx1 <= dx0 or dy1 <= dy0:
            return
        patch = src_premul[dy0 - iy : dy1 - iy, dx0 - ix : dx1 - ix]
        rx0, ry0, rx1, ry1 = dx0, dy0, dx1, dy1
        rw, rh = rx1 - rx0, ry1 - ry0
        if opacity < 1.0:
            patch = patch * float(opacity)
    else:
        work = src_premul
        pyr_x = 1.0
        pyr_y = 1.0
        eff_sx_mag = math.hypot(a, c)
        eff_sy_mag = math.hypot(b, d)
        while eff_sx_mag / pyr_x < 0.5 and eff_sy_mag / pyr_y < 0.5:
            if work.shape[1] < 4 or work.shape[0] < 4:
                break
            work = cv2.pyrDown(work)
            pyr_x = work.shape[1] / float(lw)
            pyr_y = work.shape[0] / float(lh)

        wa = a / pyr_x
        wb = b / pyr_y
        wc = c / pyr_x
        wd = d / pyr_y
        tx_cv = (tx + 0.5 * wa + 0.5 * wb - 0.5) - rx0
        ty_cv = (ty + 0.5 * wc + 0.5 * wd - 0.5) - ry0
        mat = np.array([[wa, wb, tx_cv], [wc, wd, ty_cv]], dtype=np.float32)
        patch = cv2.warpAffine(
            work,
            mat,
            (rw, rh),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(0.0, 0.0, 0.0, 0.0),
        )
        if opacity < 1.0:
            patch = patch * float(opacity)

    if clip_rect is not None:
        clip_mask = _clip_mask_roi(rx0, ry0, rw, rh, clip_rect)
        if clip_mask is not None:
            patch = patch * clip_mask[:, :, None]

    dst_roi = canvas_premul[ry0:ry1, rx0:rx1]
    dst_roi[:] = blend_over(dst_roi, patch, blend)


# ---------------------------------------------------------------------------
# Composition parsing, validation, and compilation
# ---------------------------------------------------------------------------


def _build_tracks(
    keyframes: list[dict[str, Any]],
) -> tuple[dict[str, _ScalarTrack], _ClipTrack | None]:
    scalar_data: dict[str, tuple[list[float], list[float], list[Easing]]] = {}
    clip_times: list[float] = []
    clip_vals: list[tuple[float, float, float, float, float]] = []
    clip_easings: list[Easing] = []

    for kf in keyframes:
        at = float(kf["at"])
        easing = kf["easing"]
        for prop in ("x", "y", "scaleX", "scaleY", "rotation", "opacity", "sourceTime"):
            if prop in kf:
                bucket = scalar_data.setdefault(prop, ([], [], []))
                bucket[0].append(at)
                bucket[1].append(float(kf[prop]))
                bucket[2].append(easing)
        if "clip" in kf:
            c = kf["clip"]
            clip_times.append(at)
            clip_vals.append((c["x"], c["y"], c["width"], c["height"], c["radius"]))
            clip_easings.append(easing)

    tracks = {
        prop: _ScalarTrack(ts, vs, es) for prop, (ts, vs, es) in scalar_data.items()
    }
    clip_track = _ClipTrack(clip_times, clip_vals, clip_easings) if clip_times else None
    return tracks, clip_track


def _resolve_media_box(
    src_w: int,
    src_h: int,
    crop: list[float] | None,
    raw_w: float | None,
    raw_h: float | None,
) -> tuple[float, float]:
    eff_w = src_w * crop[2] if crop is not None else float(src_w)
    eff_h = src_h * crop[3] if crop is not None else float(src_h)
    if raw_w is not None and raw_h is not None:
        return raw_w, raw_h
    if raw_w is not None:
        return raw_w, max(1.0, raw_w * (eff_h / max(1e-6, eff_w)))
    if raw_h is not None:
        return max(1.0, raw_h * (eff_w / max(1e-6, eff_h))), raw_h
    return max(1.0, eff_w), max(1.0, eff_h)


def _parse_and_build(
    path: Path, *, build_runtime: bool
) -> tuple[dict[str, Any], list[_CompiledLayer]]:
    comp_path = Path(path)
    if not comp_path.exists():
        raise FileNotFoundError(f"composition file not found: {comp_path}")
    if not comp_path.is_file():
        raise ValueError(f"composition path is not a file: {comp_path}")

    try:
        text = comp_path.read_text(encoding="utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError(f"composition file is not valid UTF-8 ({comp_path}): {exc}") from exc

    try:
        raw = json.loads(
            text,
            parse_constant=_reject_nonfinite,
            object_pairs_hook=_reject_duplicate_keys,
        )
    except json.JSONDecodeError as exc:
        raise ValueError(
            f"invalid JSON in {comp_path}: {exc.msg} (line {exc.lineno}, column {exc.colno})"
        ) from exc

    root = _require_dict(raw, "composition", _ROOT_KEYS)
    if "version" not in root:
        raise ValueError("composition.version is required")
    version = _require_int(root["version"], "composition.version")
    if version != SCHEMA_VERSION:
        raise ValueError(
            f"unsupported composition.version {version} (expected {SCHEMA_VERSION})"
        )

    if "canvas" not in root:
        raise ValueError("composition.canvas is required")
    canvas_obj = _require_dict(root["canvas"], "canvas", _CANVAS_KEYS)
    width = (
        _parse_dimension(canvas_obj["width"], "canvas.width")
        if "width" in canvas_obj
        else DEFAULT_WIDTH
    )
    height = (
        _parse_dimension(canvas_obj["height"], "canvas.height")
        if "height" in canvas_obj
        else DEFAULT_HEIGHT
    )
    if "fps" in canvas_obj:
        fps_val = _require_range(canvas_obj["fps"], "canvas.fps", lo=MIN_FPS, hi=MAX_FPS)
        fps_out: int | float = int(fps_val) if float(fps_val).is_integer() else fps_val
    else:
        fps_out = DEFAULT_FPS
    fps_float = float(fps_out)

    if "duration" not in canvas_obj:
        raise ValueError("canvas.duration is required")
    duration = _require_range(
        canvas_obj["duration"],
        "canvas.duration",
        lo=0.0,
        hi=MAX_DURATION,
        lo_inclusive=False,
    )
    background = (
        _parse_rgba(canvas_obj["background"], "canvas.background")
        if "background" in canvas_obj
        else list(DEFAULT_BACKGROUND)
    )

    base_dir = comp_path.resolve().parent

    audio_abs: str | None = None
    if "audio" in root and root["audio"] is not None:
        audio_path = _resolve_local_file(root["audio"], base_dir, "audio")
        audio_abs = _validate_audio_file(audio_path)

    if "layers" not in root:
        raise ValueError("composition.layers is required")
    raw_layers = root["layers"]
    if not isinstance(raw_layers, list):
        raise ValueError(f"composition.layers must be a JSON array, got {_type_name(raw_layers)}")

    seen_ids: set[str] = set()
    normalized_layers: list[dict[str, Any]] = []
    compiled_layers: list[_CompiledLayer] = []

    for idx, entry in enumerate(raw_layers):
        name = f"layers[{idx}]"
        if not isinstance(entry, dict):
            raise ValueError(f"{name} must be a JSON object, got {_type_name(entry)}")
        if "type" not in entry:
            raise ValueError(f"{name}.type is required")
        layer_type = _require_choice(entry["type"], f"{name}.type", LAYER_TYPES)
        obj = _require_dict(entry, name, _KEYS_BY_TYPE[layer_type])

        layer_id: str | None = None
        if "id" in obj and obj["id"] is not None:
            layer_id = _require_nonempty_string(obj["id"], f"{name}.id")
            if layer_id in seen_ids:
                raise ValueError(f"duplicate layer id {layer_id!r} at {name}")
            seen_ids.add(layer_id)

        start = _require_range(obj["start"], f"{name}.start", lo=0.0) if "start" in obj else 0.0
        end = _require_number(obj["end"], f"{name}.end") if "end" in obj else duration
        if end <= start:
            raise ValueError(f"{name}.end ({end:g}) must be greater than {name}.start ({start:g})")
        if end > duration + _EPS:
            raise ValueError(
                f"{name}.end ({end:g}s) exceeds canvas.duration ({duration:g}s)"
            )
        end = min(end, duration)

        z = _require_number(obj["z"], f"{name}.z") if "z" in obj else 0.0
        x = _require_number(obj["x"], f"{name}.x") if "x" in obj else width / 2.0
        y = _require_number(obj["y"], f"{name}.y") if "y" in obj else height / 2.0
        anchor = _parse_anchor(obj["anchor"], f"{name}.anchor") if "anchor" in obj else [0.5, 0.5]
        sx_opt, sy_opt = _parse_scale_fields(obj, name)
        sx = 1.0 if sx_opt is None else sx_opt
        sy = 1.0 if sy_opt is None else sy_opt
        rotation = _require_number(obj["rotation"], f"{name}.rotation") if "rotation" in obj else 0.0
        opacity = (
            _require_range(obj["opacity"], f"{name}.opacity", lo=0.0, hi=1.0)
            if "opacity" in obj
            else 1.0
        )
        clip_dict = _parse_clip(obj["clip"], f"{name}.clip") if "clip" in obj else None
        base_clip_tuple = (
            (clip_dict["x"], clip_dict["y"], clip_dict["width"], clip_dict["height"], clip_dict["radius"])
            if clip_dict is not None
            else None
        )

        common_spec: dict[str, Any] = {
            "type": layer_type,
            **({"id": layer_id} if layer_id is not None else {}),
            "start": start,
            "end": end,
            "z": z,
            "x": x,
            "y": y,
            "anchor": anchor,
            "scale": [sx, sy],
            "rotation": rotation,
            "opacity": opacity,
            "clip": clip_dict,
            "blend": _require_choice(obj.get("blend", "normal"), f"{name}.blend", BLEND_MODES),
        }

        static_premul: np.ndarray | None = None
        video_decoder: _VideoClipDecoder | None = None
        video_trim_start = 0.0
        video_trim_end = 0.0
        video_speed = 1.0
        video_loop = False
        video_base_source_time: float | None = None
        video_fit = "contain"
        video_crop: list[float] | None = None
        video_radius = 0.0
        box_w = 0.0
        box_h = 0.0

        if layer_type == "solid":
            if "color" not in obj:
                raise ValueError(f"{name}.color is required")
            color = _parse_rgba(obj["color"], f"{name}.color")
            box_w = (
                _require_range(obj["width"], f"{name}.width", lo=0.0, hi=MAX_DIMENSION, lo_inclusive=False)
                if "width" in obj
                else float(width)
            )
            box_h = (
                _require_range(obj["height"], f"{name}.height", lo=0.0, hi=MAX_DIMENSION, lo_inclusive=False)
                if "height" in obj
                else float(height)
            )
            keyframes = (
                _parse_keyframes(obj["keyframes"], layer_type, start, end, name)
                if "keyframes" in obj
                else []
            )
            layer_spec = {
                **common_spec,
                "color": color,
                "width": box_w,
                "height": box_h,
                "keyframes": keyframes,
            }
            if build_runtime:
                static_premul = _render_solid_premul(
                    max(1, int(round(box_w))), max(1, int(round(box_h))), color
                )

        elif layer_type == "rectangle":
            if "width" not in obj:
                raise ValueError(f"{name}.width is required")
            if "height" not in obj:
                raise ValueError(f"{name}.height is required")
            box_w = _require_range(obj["width"], f"{name}.width", lo=0.0, hi=MAX_DIMENSION, lo_inclusive=False)
            box_h = _require_range(obj["height"], f"{name}.height", lo=0.0, hi=MAX_DIMENSION, lo_inclusive=False)
            fill = _parse_rgba(obj["fill"], f"{name}.fill") if ("fill" in obj and obj["fill"] is not None) else None
            stroke = (
                _parse_rgba(obj["stroke"], f"{name}.stroke")
                if ("stroke" in obj and obj["stroke"] is not None)
                else None
            )
            default_sw = 2.0 if stroke is not None else 0.0
            stroke_w = (
                _require_range(obj["strokeWidth"], f"{name}.strokeWidth", lo=0.0, hi=MAX_DIMENSION)
                if "strokeWidth" in obj
                else default_sw
            )
            radius = (
                _require_range(obj["radius"], f"{name}.radius", lo=0.0, hi=MAX_DIMENSION)
                if "radius" in obj
                else 0.0
            )
            if fill is None and (stroke is None or stroke_w <= 0.0):
                raise ValueError(f"{name} rectangle requires 'fill' or a positive-width 'stroke'")
            keyframes = (
                _parse_keyframes(obj["keyframes"], layer_type, start, end, name)
                if "keyframes" in obj
                else []
            )
            layer_spec = {
                **common_spec,
                "width": box_w,
                "height": box_h,
                "fill": fill,
                "stroke": stroke,
                "strokeWidth": stroke_w,
                "radius": radius,
                "keyframes": keyframes,
            }
            if build_runtime:
                static_premul = _render_rectangle_premul(
                    max(1, int(round(box_w))),
                    max(1, int(round(box_h))),
                    fill,
                    stroke,
                    stroke_w,
                    radius,
                )

        elif layer_type == "ellipse":
            if "width" not in obj:
                raise ValueError(f"{name}.width is required")
            if "height" not in obj:
                raise ValueError(f"{name}.height is required")
            box_w = _require_range(obj["width"], f"{name}.width", lo=0.0, hi=MAX_DIMENSION, lo_inclusive=False)
            box_h = _require_range(obj["height"], f"{name}.height", lo=0.0, hi=MAX_DIMENSION, lo_inclusive=False)
            fill = _parse_rgba(obj["fill"], f"{name}.fill") if ("fill" in obj and obj["fill"] is not None) else None
            stroke = (
                _parse_rgba(obj["stroke"], f"{name}.stroke")
                if ("stroke" in obj and obj["stroke"] is not None)
                else None
            )
            default_sw = 2.0 if stroke is not None else 0.0
            stroke_w = (
                _require_range(obj["strokeWidth"], f"{name}.strokeWidth", lo=0.0, hi=MAX_DIMENSION)
                if "strokeWidth" in obj
                else default_sw
            )
            if fill is None and (stroke is None or stroke_w <= 0.0):
                raise ValueError(f"{name} ellipse requires 'fill' or a positive-width 'stroke'")
            keyframes = (
                _parse_keyframes(obj["keyframes"], layer_type, start, end, name)
                if "keyframes" in obj
                else []
            )
            layer_spec = {
                **common_spec,
                "width": box_w,
                "height": box_h,
                "fill": fill,
                "stroke": stroke,
                "strokeWidth": stroke_w,
                "keyframes": keyframes,
            }
            if build_runtime:
                static_premul = _render_ellipse_premul(
                    max(1, int(round(box_w))),
                    max(1, int(round(box_h))),
                    fill,
                    stroke,
                    stroke_w,
                )

        elif layer_type == "text":
            if "text" not in obj:
                raise ValueError(f"{name}.text is required")
            text_val = _require_nonempty_string(obj["text"], f"{name}.text", allow_newlines=True)
            font_size = (
                _require_range(obj["fontSize"], f"{name}.fontSize", lo=4.0, hi=1000.0)
                if "fontSize" in obj
                else 48.0
            )
            color = _parse_rgba(obj["color"], f"{name}.color") if "color" in obj else [255, 255, 255, 255]
            font_abs: str | None = None
            if "font" in obj and obj["font"] is not None:
                font_file = _resolve_local_file(obj["font"], base_dir, f"{name}.font")
                font_abs = _validate_font_file(font_file, f"{name}.font")
            family = (
                _require_choice(obj["family"], f"{name}.family", FONT_FAMILIES)
                if "family" in obj
                else "sans"
            )
            weight = (
                _require_choice(obj["weight"], f"{name}.weight", FONT_WEIGHTS)
                if "weight" in obj
                else "regular"
            )
            align = (
                _require_choice(obj["align"], f"{name}.align", TEXT_ALIGNS)
                if "align" in obj
                else "left"
            )
            line_height = (
                _require_range(obj["lineHeight"], f"{name}.lineHeight", lo=0.5, hi=4.0)
                if "lineHeight" in obj
                else 1.25
            )
            max_w = (
                _require_range(obj["maxWidth"], f"{name}.maxWidth", lo=0.0, hi=MAX_DIMENSION, lo_inclusive=False)
                if ("maxWidth" in obj and obj["maxWidth"] is not None)
                else None
            )
            explicit_w = (
                _require_range(obj["width"], f"{name}.width", lo=0.0, hi=MAX_DIMENSION, lo_inclusive=False)
                if ("width" in obj and obj["width"] is not None)
                else None
            )
            explicit_h = (
                _require_range(obj["height"], f"{name}.height", lo=0.0, hi=MAX_DIMENSION, lo_inclusive=False)
                if ("height" in obj and obj["height"] is not None)
                else None
            )
            bg_color = (
                _parse_rgba(obj["background"], f"{name}.background")
                if ("background" in obj and obj["background"] is not None)
                else None
            )
            if "padding" in obj:
                raw_pad = obj["padding"]
                if isinstance(raw_pad, list):
                    if len(raw_pad) != 2:
                        raise ValueError(f"{name}.padding must be a number or [px, py]")
                    pad = [
                        _require_range(raw_pad[0], f"{name}.padding[0]", lo=0.0, hi=MAX_DIMENSION),
                        _require_range(raw_pad[1], f"{name}.padding[1]", lo=0.0, hi=MAX_DIMENSION),
                    ]
                else:
                    p = _require_range(raw_pad, f"{name}.padding", lo=0.0, hi=MAX_DIMENSION)
                    pad = [p, p]
            else:
                pad = [0.0, 0.0]
            radius = (
                _require_range(obj["radius"], f"{name}.radius", lo=0.0, hi=MAX_DIMENSION)
                if "radius" in obj
                else 0.0
            )
            stroke = (
                _parse_rgba(obj["stroke"], f"{name}.stroke")
                if ("stroke" in obj and obj["stroke"] is not None)
                else None
            )
            stroke_w = (
                _require_range(obj["strokeWidth"], f"{name}.strokeWidth", lo=0.0, hi=100.0)
                if "strokeWidth" in obj
                else (2.0 if stroke is not None else 0.0)
            )
            keyframes = (
                _parse_keyframes(obj["keyframes"], layer_type, start, end, name)
                if "keyframes" in obj
                else []
            )
            layer_spec = {
                **common_spec,
                "text": text_val,
                "fontSize": font_size,
                "color": color,
                "font": font_abs,
                "family": family,
                "weight": weight,
                "align": align,
                "lineHeight": line_height,
                "maxWidth": max_w,
                "width": explicit_w,
                "height": explicit_h,
                "background": bg_color,
                "padding": pad,
                "radius": radius,
                "stroke": stroke,
                "strokeWidth": stroke_w,
                "keyframes": keyframes,
            }
            if build_runtime:
                static_premul, box_w, box_h = _render_text_premul(layer_spec)

        elif layer_type == "image":
            if "src" not in obj:
                raise ValueError(f"{name}.src is required")
            img_path = _resolve_local_file(obj["src"], base_dir, f"{name}.src")
            raw_rgba = _load_image_rgba(img_path, f"{name}.src")
            src_h, src_w = raw_rgba.shape[:2]
            crop = _parse_crop(obj.get("crop"), src_w, src_h, f"{name}.crop")
            fit = _require_choice(obj["fit"], f"{name}.fit", FIT_MODES) if "fit" in obj else "contain"
            raw_w = (
                _require_range(obj["width"], f"{name}.width", lo=0.0, hi=MAX_DIMENSION, lo_inclusive=False)
                if ("width" in obj and obj["width"] is not None)
                else None
            )
            raw_h = (
                _require_range(obj["height"], f"{name}.height", lo=0.0, hi=MAX_DIMENSION, lo_inclusive=False)
                if ("height" in obj and obj["height"] is not None)
                else None
            )
            box_w, box_h = _resolve_media_box(src_w, src_h, crop, raw_w, raw_h)
            radius = (
                _require_range(obj["radius"], f"{name}.radius", lo=0.0, hi=MAX_DIMENSION)
                if "radius" in obj
                else 0.0
            )
            keyframes = (
                _parse_keyframes(obj["keyframes"], layer_type, start, end, name)
                if "keyframes" in obj
                else []
            )
            layer_spec = {
                **common_spec,
                "src": str(img_path),
                "width": box_w,
                "height": box_h,
                "fit": fit,
                "crop": crop,
                "radius": radius,
                "keyframes": keyframes,
            }
            if build_runtime:
                premul = _straight_u8_to_premul_f32(raw_rgba)
                static_premul = _fit_media_premul(
                    premul,
                    max(1, int(round(box_w))),
                    max(1, int(round(box_h))),
                    fit,
                    crop,
                    radius,
                )

        else:  # video
            if "src" not in obj:
                raise ValueError(f"{name}.src is required")
            vid_path = _resolve_local_file(obj["src"], base_dir, f"{name}.src")
            vid_info = _inspect_video_file(vid_path, f"{name}.src", fps_float)
            crop = _parse_crop(obj.get("crop"), vid_info.width, vid_info.height, f"{name}.crop")
            fit = _require_choice(obj["fit"], f"{name}.fit", FIT_MODES) if "fit" in obj else "contain"
            raw_w = (
                _require_range(obj["width"], f"{name}.width", lo=0.0, hi=MAX_DIMENSION, lo_inclusive=False)
                if ("width" in obj and obj["width"] is not None)
                else None
            )
            raw_h = (
                _require_range(obj["height"], f"{name}.height", lo=0.0, hi=MAX_DIMENSION, lo_inclusive=False)
                if ("height" in obj and obj["height"] is not None)
                else None
            )
            box_w, box_h = _resolve_media_box(vid_info.width, vid_info.height, crop, raw_w, raw_h)
            radius = (
                _require_range(obj["radius"], f"{name}.radius", lo=0.0, hi=MAX_DIMENSION)
                if "radius" in obj
                else 0.0
            )
            trim_start = (
                _require_range(obj["trimStart"], f"{name}.trimStart", lo=0.0)
                if ("trimStart" in obj and obj["trimStart"] is not None)
                else 0.0
            )
            if trim_start >= vid_info.duration - _EPS:
                raise ValueError(
                    f"{name}.trimStart ({trim_start:g}s) must be less than video duration ({vid_info.duration:g}s)"
                )
            if "trimEnd" in obj and obj["trimEnd"] is not None:
                trim_end = _require_number(obj["trimEnd"], f"{name}.trimEnd")
                if trim_end <= trim_start:
                    raise ValueError(
                        f"{name}.trimEnd ({trim_end:g}s) must be greater than {name}.trimStart ({trim_start:g}s)"
                    )
                if trim_end > vid_info.duration + 1e-6:
                    raise ValueError(
                        f"{name}.trimEnd ({trim_end:g}s) exceeds video duration ({vid_info.duration:g}s)"
                    )
                trim_end = min(trim_end, vid_info.duration)
            else:
                trim_end = vid_info.duration

            speed = (
                _require_range(obj["speed"], f"{name}.speed", lo=MIN_SPEED, hi=MAX_SPEED)
                if "speed" in obj
                else 1.0
            )
            loop = _require_bool(obj["loop"], f"{name}.loop") if "loop" in obj else False
            base_source_time: float | None = None
            if "sourceTime" in obj and obj["sourceTime"] is not None:
                base_source_time = _require_range(
                    obj["sourceTime"], f"{name}.sourceTime", lo=trim_start, hi=trim_end
                )

            keyframes = (
                _parse_keyframes(
                    obj["keyframes"],
                    layer_type,
                    start,
                    end,
                    name,
                    trim_start=trim_start,
                    trim_end=trim_end,
                )
                if "keyframes" in obj
                else []
            )
            layer_spec = {
                **common_spec,
                "src": vid_info.path,
                "width": box_w,
                "height": box_h,
                "fit": fit,
                "crop": crop,
                "radius": radius,
                "trimStart": trim_start,
                "trimEnd": trim_end,
                "speed": speed,
                "loop": loop,
                "sourceTime": base_source_time,
                "keyframes": keyframes,
            }
            video_trim_start = trim_start
            video_trim_end = trim_end
            video_speed = speed
            video_loop = loop
            video_base_source_time = base_source_time
            video_fit = fit
            video_crop = crop
            video_radius = radius
            if build_runtime:
                video_decoder = _VideoClipDecoder(vid_info)

        normalized_layers.append(layer_spec)
        if build_runtime:
            tracks, clip_track = _build_tracks(layer_spec["keyframes"])
            compiled_layers.append(
                _CompiledLayer(
                    spec=layer_spec,
                    layer_type=layer_type,
                    start=start,
                    end=end,
                    z=z,
                    order=idx,
                    box_w=box_w,
                    box_h=box_h,
                    anchor_x=anchor[0],
                    anchor_y=anchor[1],
                    base_x=x,
                    base_y=y,
                    base_sx=sx,
                    base_sy=sy,
                    base_rot=rotation,
                    base_opacity=opacity,
                    base_clip=base_clip_tuple,
                    tracks=tracks,
                    clip_track=clip_track,
                    static_premul=static_premul,
                    video_decoder=video_decoder,
                    video_trim_start=video_trim_start,
                    video_trim_end=video_trim_end,
                    video_speed=video_speed,
                    video_loop=video_loop,
                    video_base_source_time=video_base_source_time,
                    video_fit=video_fit,
                    video_crop=video_crop,
                    video_radius=video_radius,
                    video_fitted_cache=OrderedDict() if video_decoder is not None else None,
                )
            )

    total_frames = max(1, math.ceil(duration * fps_float - 1e-9))
    spec: dict[str, Any] = {
        "version": version,
        "width": width,
        "height": height,
        "fps": fps_out,
        "duration": duration,
        "frames": total_frames,
        "background": background,
        "canvas": {
            "width": width,
            "height": height,
            "fps": fps_out,
            "duration": duration,
            "background": list(background),
        },
        "audio": audio_abs,
        "layers": normalized_layers,
    }
    return spec, compiled_layers


# ---------------------------------------------------------------------------
# Callable CompositionRenderer & public entry points
# ---------------------------------------------------------------------------


class CompositionRenderer:
    """Deterministic callable frame renderer returning straight-alpha RGBA uint8 frames.

    Invoke as ``renderer(frame_index, time)`` to render a canvas frame. Always
    call ``renderer.close()`` (or use ``with renderer:``) when finished so any
    open video decoders are cleanly terminated.
    """

    def __init__(self, spec: dict[str, Any], layers: list[_CompiledLayer]) -> None:
        self.spec = spec
        self.width = int(spec["width"])
        self.height = int(spec["height"])
        self.fps = float(spec["fps"])
        self.duration = float(spec["duration"])
        self._layers = sorted(layers, key=lambda layer: (layer.z, layer.order))
        self._bg_premul = _render_solid_premul(self.width, self.height, spec["background"])
        self._closed = False

    def __call__(self, frame_index: int, time: float) -> np.ndarray:
        if self._closed:
            raise RuntimeError("composition renderer has been closed")
        if isinstance(frame_index, bool) or not isinstance(frame_index, int) or frame_index < 0:
            raise ValueError(f"frame_index must be a non-negative integer, got {frame_index!r}")
        t = _require_range(time, "time", lo=0.0)

        canvas_premul = self._bg_premul.copy()
        for layer in self._layers:
            if t < layer.start or t >= layer.end:
                continue
            x, y, sx, sy, rot, opacity, clip_rect = layer.sample_state(t)
            if opacity <= 0.0 or abs(sx) < 1e-6 or abs(sy) < 1e-6:
                continue
            src_premul = layer.sample_premul(t)
            _composite_layer_onto(
                canvas_premul,
                src_premul,
                layer.box_w,
                layer.box_h,
                layer.anchor_x,
                layer.anchor_y,
                x,
                y,
                sx,
                sy,
                rot,
                opacity,
                clip_rect,
                layer.spec["blend"],
            )

        # Unpremultiply to straight RGBA uint8.
        alpha = np.clip(canvas_premul[:, :, 3], 0.0, 1.0)
        out = np.empty((self.height, self.width, 4), dtype=np.uint8)
        safe_a = np.where(alpha > 1e-6, alpha, 1.0)
        rgb = np.where(
            alpha[:, :, None] > 1e-6,
            canvas_premul[:, :, :3] / safe_a[:, :, None],
            0.0,
        )
        out[:, :, :3] = np.clip(np.rint(rgb), 0.0, 255.0).astype(np.uint8)
        out[:, :, 3] = np.clip(np.rint(alpha * 255.0), 0.0, 255.0).astype(np.uint8)
        return np.ascontiguousarray(out)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        for layer in self._layers:
            if layer.video_decoder is not None:
                layer.video_decoder.close()
            if layer.video_fitted_cache is not None:
                layer.video_fitted_cache.clear()

    def __enter__(self) -> CompositionRenderer:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


def load_composition(path: Path) -> dict[str, Any]:
    """Validate a composition JSON file and referenced media, returning the normalized spec."""
    spec, _ = _parse_and_build(Path(path), build_runtime=False)
    return spec


def compile_composition(path: Path) -> tuple[dict[str, Any], CompositionRenderer]:
    """Compile a composition JSON file into ``(spec, renderer)``.

    Returns:
        spec: Validated JSON-serializable specification including ``width``,
            ``height``, ``fps``, ``duration``, ``frames``, ``background``,
            ``canvas``, ``audio`` (absolute path string or ``None``), and
            normalized ``layers``.
        renderer: Callable ``CompositionRenderer`` taking ``(frame_index, time)``
            and returning a straight-alpha ``(height, width, 4)`` ``uint8`` RGBA
            ``numpy.ndarray``. Exposes ``.close()`` for deterministic cleanup of
            any video clip decoders.
    """
    spec, compiled_layers = _parse_and_build(Path(path), build_runtime=True)
    return spec, CompositionRenderer(spec, compiled_layers)
