"""Timed source-space and canvas-space overlay layers for Stillloom videos.

Supports six declarative layer types:
- ``caption``: lower-third, top, or centered subtitle pill (default ``canvas``).
- ``title``: full-frame or bounded title card with optional subtitle (default ``canvas``).
- ``callout``: annotated text card with optional target leader line (default ``source``).
- ``arrow``: straight or curved anti-aliased pointer arrow (default ``source``).
- ``redaction``: privacy mask using Gaussian blur or solid fill (default ``source``).
- ``ripple``: expanding concentric click-feedback rings (default ``source``).

Pipeline contract:
- ``parse_overlays(raw)`` validates and normalizes a JSON array of overlays into
  JSON-serializable dicts, each with explicit ``type``, ``space``, ``start``,
  ``end``, and geometry/style fields.
- ``draw_source(image, overlays, t)`` renders active ``space == "source"`` layers
  onto a fresh copy of the source frame before zoom, spotlights, and fly-in.
- ``draw_canvas(image, overlays, t)`` renders active ``space == "canvas"`` layers
  onto a fresh copy of the composited output canvas after camera and fly-in.
"""

from __future__ import annotations

import ctypes
from functools import lru_cache
import math
from pathlib import Path
import re
import sys
from typing import Any
import unicodedata

import cv2
import numpy as np

OVERLAY_TYPES = ("caption", "title", "callout", "arrow", "redaction", "ripple")
OVERLAY_SPACES = ("source", "canvas")
CAPTION_POSITIONS = ("bottom", "top", "center")
TEXT_ALIGNS = ("left", "center", "right")
REDACTION_MODES = ("blur", "solid")

DEFAULT_SPACE_BY_TYPE: dict[str, str] = {
    "caption": "canvas",
    "title": "canvas",
    "callout": "source",
    "arrow": "source",
    "redaction": "source",
    "ripple": "source",
}

DEFAULT_EASE_BY_TYPE: dict[str, float] = {
    "caption": 0.2,
    "title": 0.3,
    "callout": 0.2,
    "arrow": 0.2,
    "redaction": 0.0,
}

DEFAULT_TEXT_COLOR = "#f8fafc"
DEFAULT_SURFACE_COLOR = "#0f172a"
DEFAULT_CALLOUT_BG = "#111827"
DEFAULT_ACCENT_COLOR = "#38bdf8"
DEFAULT_ARROW_COLOR = "#f97316"
DEFAULT_OUTLINE_COLOR = "#0f172a"

_HEX_COLOR_RE = re.compile(r"^#[0-9a-fA-F]{6}$")
_EPS = 1e-12

_CAPTION_KEYS = frozenset(
    {
        "type",
        "space",
        "start",
        "end",
        "ease",
        "text",
        "position",
        "safeRect",
        "size",
        "color",
        "background",
        "opacity",
        "maxWidth",
        "align",
    }
)
_TITLE_KEYS = frozenset(
    {
        "type",
        "space",
        "start",
        "end",
        "ease",
        "text",
        "subtitle",
        "rect",
        "size",
        "color",
        "background",
        "opacity",
        "align",
    }
)
_CALLOUT_KEYS = frozenset(
    {
        "type",
        "space",
        "start",
        "end",
        "ease",
        "text",
        "at",
        "rect",
        "target",
        "size",
        "color",
        "background",
        "borderColor",
        "opacity",
        "maxWidth",
        "align",
    }
)
_ARROW_KEYS = frozenset(
    {
        "type",
        "space",
        "start",
        "end",
        "ease",
        "from",
        "to",
        "color",
        "outline",
        "thickness",
        "headSize",
        "curve",
        "opacity",
    }
)
_REDACTION_KEYS = frozenset(
    {
        "type",
        "space",
        "start",
        "end",
        "ease",
        "rect",
        "mode",
        "color",
        "blur",
        "radius",
    }
)
_RIPPLE_KEYS = frozenset(
    {
        "type",
        "space",
        "start",
        "end",
        "at",
        "radius",
        "color",
        "thickness",
        "rings",
        "opacity",
    }
)

_KEYS_BY_TYPE: dict[str, frozenset[str]] = {
    "caption": _CAPTION_KEYS,
    "title": _TITLE_KEYS,
    "callout": _CALLOUT_KEYS,
    "arrow": _ARROW_KEYS,
    "redaction": _REDACTION_KEYS,
    "ripple": _RIPPLE_KEYS,
}


# ---------------------------------------------------------------------------
# Validation helpers (consistent with stillloom_video.project)
# ---------------------------------------------------------------------------


def _type_name(value: Any) -> str:
    if value is None:
        return "null"
    return type(value).__name__


def _require_dict(value: Any, name: str, allowed: frozenset[str] | None = None) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(f"{name} must be a JSON object, got {_type_name(value)}")
    if allowed is not None:
        unknown = sorted(set(value) - allowed)
        if unknown:
            keys = ", ".join(repr(k) for k in unknown)
            expected = ", ".join(sorted(allowed))
            raise ValueError(f"unknown key(s) in {name}: {keys} (allowed: {expected})")
    return value


def _require_int(value: Any, name: str, *, lo: int | None = None, hi: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer, got {_type_name(value)}")
    if lo is not None and value < lo:
        raise ValueError(f"{name} must be >= {lo}, got {value}")
    if hi is not None and value > hi:
        raise ValueError(f"{name} must be <= {hi}, got {value}")
    return value


def _require_number(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number, got {_type_name(value)}")
    try:
        number = float(value)
    except OverflowError as exc:
        raise ValueError(f"{name} exceeds the finite numeric range") from exc
    if not math.isfinite(number):
        raise ValueError(f"{name} must be a finite number, got {value!r}")
    return 0.0 if number == 0.0 else number


def _require_range(
    value: Any,
    name: str,
    *,
    lo: float | None = None,
    hi: float | None = None,
    lo_inclusive: bool = True,
    hi_inclusive: bool = True,
) -> float:
    number = _require_number(value, name)
    if lo is not None:
        if lo_inclusive and number < lo:
            raise ValueError(f"{name} must be >= {lo:g}, got {number:g}")
        if not lo_inclusive and number <= lo:
            raise ValueError(f"{name} must be > {lo:g}, got {number:g}")
    if hi is not None:
        if hi_inclusive and number > hi:
            raise ValueError(f"{name} must be <= {hi:g}, got {number:g}")
        if not hi_inclusive and number >= hi:
            raise ValueError(f"{name} must be < {hi:g}, got {number:g}")
    return number


def _require_choice(value: Any, name: str, choices: tuple[str, ...]) -> str:
    if not isinstance(value, str) or value not in choices:
        allowed = ", ".join(repr(c) for c in choices)
        raise ValueError(f"{name} must be one of {allowed}, got {value!r}")
    return value


def _require_hex_color(value: Any, name: str) -> str:
    if not isinstance(value, str) or not _HEX_COLOR_RE.match(value):
        raise ValueError(f"{name} must be a 6-digit hex color like '#0f172a', got {value!r}")
    return value.lower()


def _require_text(value: Any, name: str) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{name} must be a non-empty string, got {_type_name(value)}")
    if "\x00" in value:
        raise ValueError(f"{name} must not contain null bytes")
    normalized = value.replace("\r\n", "\n").replace("\r", "\n")
    if not normalized.strip():
        raise ValueError(f"{name} must be a non-empty string")
    return normalized


def _parse_time_interval(obj: dict[str, Any], name: str) -> tuple[float, float, float]:
    if "start" not in obj:
        raise ValueError(f"{name}.start is required")
    if "end" not in obj:
        raise ValueError(f"{name}.end is required")
    start = _require_range(obj["start"], f"{name}.start", lo=0.0)
    end = _require_number(obj["end"], f"{name}.end")
    if end <= start:
        raise ValueError(f"{name}.end ({end:g}) must be greater than {name}.start ({start:g})")
    return start, end, end - start


def _parse_ease(obj: dict[str, Any], span: float, default: float, name: str) -> float:
    max_ease = span / 2.0
    if "ease" not in obj:
        return min(default, max_ease)
    ease = _require_number(obj["ease"], f"{name}.ease")
    if ease < 0.0:
        raise ValueError(f"{name}.ease must be >= 0, got {ease:g}")
    if ease > max_ease + _EPS:
        raise ValueError(
            f"{name}.ease ({ease:g}s) must be <= half the interval span ({max_ease:g}s)"
        )
    return min(ease, max_ease)


def _parse_point(value: Any, name: str) -> list[float]:
    if not isinstance(value, list) or len(value) != 2:
        raise ValueError(f"{name} must be a 2-element [x, y] array")
    x = _require_range(value[0], f"{name}[0]", lo=0.0, hi=1.0)
    y = _require_range(value[1], f"{name}[1]", lo=0.0, hi=1.0)
    return [x, y]


def _parse_rect(value: Any, name: str) -> list[float]:
    if not isinstance(value, list) or len(value) != 4:
        raise ValueError(f"{name} must be a 4-element [x, y, w, h] array")
    x = _require_range(value[0], f"{name}[0] (x)", lo=0.0, hi=1.0)
    y = _require_range(value[1], f"{name}[1] (y)", lo=0.0, hi=1.0)
    w = _require_range(value[2], f"{name}[2] (w)", lo=0.0, hi=1.0, lo_inclusive=False)
    h = _require_range(value[3], f"{name}[3] (h)", lo=0.0, hi=1.0, lo_inclusive=False)
    if x + w > 1.0 + _EPS:
        raise ValueError(f"{name} exceeds horizontal bounds: x + w = {x + w:g} > 1")
    if y + h > 1.0 + _EPS:
        raise ValueError(f"{name} exceeds vertical bounds: y + h = {y + h:g} > 1")
    w = min(w, 1.0 - x)
    h = min(h, 1.0 - y)
    return [x, y, w, h]


def _parse_space(obj: dict[str, Any], overlay_type: str, name: str) -> str:
    if "space" not in obj:
        return DEFAULT_SPACE_BY_TYPE[overlay_type]
    return _require_choice(obj["space"], f"{name}.space", OVERLAY_SPACES)


def _parse_overlay_entry(raw: Any, idx: int) -> dict[str, Any]:
    name = f"overlays[{idx}]"
    obj = _require_dict(raw, name)
    if "type" not in obj:
        raise ValueError(f"{name}.type is required")
    overlay_type = _require_choice(obj["type"], f"{name}.type", OVERLAY_TYPES)
    _require_dict(obj, name, _KEYS_BY_TYPE[overlay_type])

    space = _parse_space(obj, overlay_type, name)
    start, end, span = _parse_time_interval(obj, name)

    if overlay_type == "caption":
        if "text" not in obj:
            raise ValueError(f"{name}.text is required")
        text = _require_text(obj["text"], f"{name}.text")
        position = (
            _require_choice(obj["position"], f"{name}.position", CAPTION_POSITIONS)
            if "position" in obj
            else "bottom"
        )
        size = (
            _require_range(obj["size"], f"{name}.size", lo=0.015, hi=0.25)
            if "size" in obj
            else 0.042
        )
        color = _require_hex_color(obj["color"], f"{name}.color") if "color" in obj else DEFAULT_TEXT_COLOR
        background = (
            _require_hex_color(obj["background"], f"{name}.background")
            if "background" in obj
            else DEFAULT_SURFACE_COLOR
        )
        opacity = (
            _require_range(obj["opacity"], f"{name}.opacity", lo=0.0, hi=1.0)
            if "opacity" in obj
            else 0.86
        )
        max_width = (
            _require_range(obj["maxWidth"], f"{name}.maxWidth", lo=0.1, hi=0.96, lo_inclusive=False)
            if "maxWidth" in obj
            else 0.84
        )
        align = (
            _require_choice(obj["align"], f"{name}.align", TEXT_ALIGNS)
            if "align" in obj
            else "center"
        )
        ease = _parse_ease(obj, span, DEFAULT_EASE_BY_TYPE["caption"], name)
        return {
            "type": "caption",
            "space": space,
            "start": start,
            "end": end,
            "ease": ease,
            "text": text,
            "position": position,
            **({"safeRect": _parse_rect(obj["safeRect"], f"{name}.safeRect")} if "safeRect" in obj else {}),
            "size": size,
            "color": color,
            "background": background,
            "opacity": opacity,
            "maxWidth": max_width,
            "align": align,
        }

    if overlay_type == "title":
        if "text" not in obj:
            raise ValueError(f"{name}.text is required")
        text = _require_text(obj["text"], f"{name}.text")
        subtitle: str | None = None
        if "subtitle" in obj and obj["subtitle"] is not None:
            subtitle = _require_text(obj["subtitle"], f"{name}.subtitle")
        rect: list[float] | None = None
        if "rect" in obj and obj["rect"] is not None:
            rect = _parse_rect(obj["rect"], f"{name}.rect")
        size = (
            _require_range(obj["size"], f"{name}.size", lo=0.02, hi=0.30)
            if "size" in obj
            else 0.075
        )
        color = _require_hex_color(obj["color"], f"{name}.color") if "color" in obj else DEFAULT_TEXT_COLOR
        background = (
            _require_hex_color(obj["background"], f"{name}.background")
            if "background" in obj
            else DEFAULT_SURFACE_COLOR
        )
        opacity = (
            _require_range(obj["opacity"], f"{name}.opacity", lo=0.0, hi=1.0)
            if "opacity" in obj
            else 0.94
        )
        align = (
            _require_choice(obj["align"], f"{name}.align", TEXT_ALIGNS)
            if "align" in obj
            else "center"
        )
        ease = _parse_ease(obj, span, DEFAULT_EASE_BY_TYPE["title"], name)
        return {
            "type": "title",
            "space": space,
            "start": start,
            "end": end,
            "ease": ease,
            "text": text,
            "subtitle": subtitle,
            "rect": rect,
            "size": size,
            "color": color,
            "background": background,
            "opacity": opacity,
            "align": align,
        }

    if overlay_type == "callout":
        if "text" not in obj:
            raise ValueError(f"{name}.text is required")
        text = _require_text(obj["text"], f"{name}.text")
        raw_at = obj.get("at")
        raw_rect = obj.get("rect")
        if raw_at is not None and raw_rect is not None:
            raise ValueError(f"{name} callout cannot specify both 'at' and 'rect'")
        if raw_at is None and raw_rect is None:
            raise ValueError(f"{name} callout requires either 'at' or 'rect'")
        at = _parse_point(raw_at, f"{name}.at") if raw_at is not None else None
        rect = _parse_rect(raw_rect, f"{name}.rect") if raw_rect is not None else None
        target: list[float] | None = None
        if "target" in obj and obj["target"] is not None:
            target = _parse_point(obj["target"], f"{name}.target")
        size = (
            _require_range(obj["size"], f"{name}.size", lo=0.015, hi=0.20)
            if "size" in obj
            else 0.036
        )
        color = _require_hex_color(obj["color"], f"{name}.color") if "color" in obj else DEFAULT_TEXT_COLOR
        background = (
            _require_hex_color(obj["background"], f"{name}.background")
            if "background" in obj
            else DEFAULT_CALLOUT_BG
        )
        border_color = (
            _require_hex_color(obj["borderColor"], f"{name}.borderColor")
            if "borderColor" in obj
            else DEFAULT_ACCENT_COLOR
        )
        opacity = (
            _require_range(obj["opacity"], f"{name}.opacity", lo=0.0, hi=1.0)
            if "opacity" in obj
            else 0.92
        )
        max_width = (
            _require_range(obj["maxWidth"], f"{name}.maxWidth", lo=0.1, hi=0.96, lo_inclusive=False)
            if "maxWidth" in obj
            else 0.42
        )
        align = (
            _require_choice(obj["align"], f"{name}.align", TEXT_ALIGNS)
            if "align" in obj
            else "left"
        )
        ease = _parse_ease(obj, span, DEFAULT_EASE_BY_TYPE["callout"], name)
        return {
            "type": "callout",
            "space": space,
            "start": start,
            "end": end,
            "ease": ease,
            "text": text,
            "at": at,
            "rect": rect,
            "target": target,
            "size": size,
            "color": color,
            "background": background,
            "borderColor": border_color,
            "opacity": opacity,
            "maxWidth": max_width,
            "align": align,
        }

    if overlay_type == "arrow":
        if "from" not in obj:
            raise ValueError(f"{name}.from is required")
        if "to" not in obj:
            raise ValueError(f"{name}.to is required")
        pt_from = _parse_point(obj["from"], f"{name}.from")
        pt_to = _parse_point(obj["to"], f"{name}.to")
        if math.hypot(pt_to[0] - pt_from[0], pt_to[1] - pt_from[1]) <= 1e-6:
            raise ValueError(f"{name}.from and {name}.to must not be the same point")
        color = _require_hex_color(obj["color"], f"{name}.color") if "color" in obj else DEFAULT_ARROW_COLOR
        outline: str | None
        if "outline" in obj:
            outline = None if obj["outline"] is None else _require_hex_color(obj["outline"], f"{name}.outline")
        else:
            outline = DEFAULT_OUTLINE_COLOR
        thickness = (
            _require_range(obj["thickness"], f"{name}.thickness", lo=0.0, hi=0.08, lo_inclusive=False)
            if "thickness" in obj
            else 0.008
        )
        head_size = (
            _require_range(obj["headSize"], f"{name}.headSize", lo=0.0, hi=0.25, lo_inclusive=False)
            if "headSize" in obj
            else 0.032
        )
        curve = (
            _require_range(obj["curve"], f"{name}.curve", lo=-0.5, hi=0.5)
            if "curve" in obj
            else 0.0
        )
        opacity = (
            _require_range(obj["opacity"], f"{name}.opacity", lo=0.0, hi=1.0)
            if "opacity" in obj
            else 1.0
        )
        ease = _parse_ease(obj, span, DEFAULT_EASE_BY_TYPE["arrow"], name)
        return {
            "type": "arrow",
            "space": space,
            "start": start,
            "end": end,
            "ease": ease,
            "from": pt_from,
            "to": pt_to,
            "color": color,
            "outline": outline,
            "thickness": thickness,
            "headSize": head_size,
            "curve": curve,
            "opacity": opacity,
        }

    if overlay_type == "redaction":
        if "rect" not in obj:
            raise ValueError(f"{name}.rect is required")
        rect = _parse_rect(obj["rect"], f"{name}.rect")
        mode = (
            _require_choice(obj["mode"], f"{name}.mode", REDACTION_MODES)
            if "mode" in obj
            else "blur"
        )
        color = (
            _require_hex_color(obj["color"], f"{name}.color")
            if "color" in obj
            else DEFAULT_SURFACE_COLOR
        )
        blur = (
            _require_range(obj["blur"], f"{name}.blur", lo=0.0, hi=0.25, lo_inclusive=False)
            if "blur" in obj
            else 0.035
        )
        radius = (
            _require_range(obj["radius"], f"{name}.radius", lo=0.0, hi=0.25)
            if "radius" in obj
            else 0.008
        )
        ease = _parse_ease(obj, span, DEFAULT_EASE_BY_TYPE["redaction"], name)
        return {
            "type": "redaction",
            "space": space,
            "start": start,
            "end": end,
            "ease": ease,
            "rect": rect,
            "mode": mode,
            "color": color,
            "blur": blur,
            "radius": radius,
        }

    # ripple
    if "at" not in obj:
        raise ValueError(f"{name}.at is required")
    at = _parse_point(obj["at"], f"{name}.at")
    radius = (
        _require_range(obj["radius"], f"{name}.radius", lo=0.0, hi=0.5, lo_inclusive=False)
        if "radius" in obj
        else 0.065
    )
    color = _require_hex_color(obj["color"], f"{name}.color") if "color" in obj else DEFAULT_ACCENT_COLOR
    thickness = (
        _require_range(obj["thickness"], f"{name}.thickness", lo=0.0, hi=0.08, lo_inclusive=False)
        if "thickness" in obj
        else 0.006
    )
    rings = _require_int(obj["rings"], f"{name}.rings", lo=1, hi=4) if "rings" in obj else 2
    opacity = (
        _require_range(obj["opacity"], f"{name}.opacity", lo=0.0, hi=1.0)
        if "opacity" in obj
        else 0.9
    )
    return {
        "type": "ripple",
        "space": space,
        "start": start,
        "end": end,
        "at": at,
        "radius": radius,
        "color": color,
        "thickness": thickness,
        "rings": rings,
        "opacity": opacity,
    }


def parse_overlays(raw: Any) -> list[dict[str, Any]]:
    """Validate and normalize a JSON array of timed overlay definitions.

    Does not mutate ``raw`` or any nested objects. Every returned dict is
    JSON-serializable and contains explicit ``type``, ``space``, ``start``,
    and ``end`` fields.
    """
    if not isinstance(raw, list):
        raise ValueError(f"overlays must be a JSON array, got {_type_name(raw)}")
    return [_parse_overlay_entry(entry, idx) for idx, entry in enumerate(raw)]


# ---------------------------------------------------------------------------
# Color, timing, and analytical geometry helpers
# ---------------------------------------------------------------------------


def _hex_to_bgr(color: str) -> tuple[float, float, float]:
    raw = color[1:]
    r = int(raw[0:2], 16)
    g = int(raw[2:4], 16)
    b = int(raw[4:6], 16)
    return (float(b), float(g), float(r))


def _smootherstep(u: float) -> float:
    if u <= 0.0:
        return 0.0
    if u >= 1.0:
        return 1.0
    return u * u * u * (u * (6.0 * u - 15.0) + 10.0)


def _window_envelope(time: float, start: float, end: float, ease: float) -> float:
    duration = end - start
    if duration <= 0.0:
        return 0.0
    eff_ease = min(max(0.0, ease), 0.5 * duration)
    if eff_ease <= 0.0:
        return 1.0 if (start <= time < end) else 0.0
    if time <= start or time >= end:
        return 0.0
    if time < start + eff_ease:
        return _smootherstep((time - start) / eff_ease)
    if time > end - eff_ease:
        return _smootherstep((end - time) / eff_ease)
    return 1.0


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


def _rounded_rect_border_alpha(
    width: int, height: int, radius: float, stroke_width: float
) -> np.ndarray:
    if stroke_width <= 0.0:
        return np.zeros((height, width), dtype=np.float32)
    sd = _rounded_rect_sdf(width, height, radius)
    outer = np.clip(0.5 - sd, 0.0, 1.0)
    inner = np.clip(0.5 - (sd + float(stroke_width)), 0.0, 1.0)
    return np.clip(outer - inner, 0.0, 1.0).astype(np.float32, copy=False)


def _paint_over(
    dst_bgr: np.ndarray,
    dst_a: np.ndarray,
    src_bgr: tuple[float, float, float] | np.ndarray,
    src_a: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Porter-Duff source-over compositing on straight-alpha float32 patches."""
    sa = np.clip(src_a, 0.0, 1.0)
    out_a = sa + dst_a * (1.0 - sa)
    if isinstance(src_bgr, tuple):
        sb = np.array(src_bgr, dtype=np.float32).reshape(1, 1, 3)
    else:
        sb = src_bgr
    num = sb * sa[:, :, None] + dst_bgr * (dst_a * (1.0 - sa))[:, :, None]
    safe_a = np.where(out_a > 1e-6, out_a, 1.0)
    out_bgr = np.where(out_a[:, :, None] > 1e-6, num / safe_a[:, :, None], 0.0)
    return out_bgr.astype(np.float32, copy=False), out_a.astype(np.float32, copy=False)


def _blend_patch(
    canvas: np.ndarray,
    x0: int,
    y0: int,
    patch_bgr: np.ndarray,
    patch_a: np.ndarray,
    opacity_scale: float = 1.0,
) -> None:
    """Alpha-blend a local float32 BGR + alpha patch onto ``canvas`` with clipping."""
    if opacity_scale <= 0.0:
        return
    ch, cw = canvas.shape[:2]
    ph, pw = patch_a.shape[:2]
    if ph <= 0 or pw <= 0:
        return

    cx0 = max(0, x0)
    cy0 = max(0, y0)
    cx1 = min(cw, x0 + pw)
    cy1 = min(ch, y0 + ph)
    if cx1 <= cx0 or cy1 <= cy0:
        return

    px0 = cx0 - x0
    py0 = cy0 - y0
    px1 = px0 + (cx1 - cx0)
    py1 = py0 + (cy1 - cy0)

    a = patch_a[py0:py1, px0:px1]
    if opacity_scale < 1.0:
        a = a * float(opacity_scale)
    a3 = np.clip(a, 0.0, 1.0)[:, :, None]
    dst = canvas[cy0:cy1, cx0:cx1].astype(np.float32)
    src = patch_bgr[py0:py1, px0:px1]
    blended = src * a3 + dst * (1.0 - a3)
    canvas[cy0:cy1, cx0:cx1] = np.clip(np.rint(blended), 0.0, 255.0).astype(np.uint8)


def _rect_to_pixel_bounds(rect: list[float], width: int, height: int) -> tuple[int, int, int, int]:
    x, y, w, h = rect
    x0 = max(0, min(width - 1, int(round(x * width))))
    y0 = max(0, min(height - 1, int(round(y * height))))
    x1 = max(x0 + 1, min(width, int(round((x + w) * width))))
    y1 = max(y0 + 1, min(height, int(round((y + h) * height))))
    return x0, y0, x1, y1


# ---------------------------------------------------------------------------
# Multi-backend Unicode-capable text renderer (CoreText -> Pillow -> cv2)
# ---------------------------------------------------------------------------

_ASCII_REPLACEMENTS: dict[str, str] = {
    "\u2014": "--",  # em dash
    "\u2013": "-",  # en dash
    "\u2212": "-",  # minus sign
    "\u2018": "'",
    "\u2019": "'",
    "\u201c": '"',
    "\u201d": '"',
    "\u2026": "...",
    "\u2192": "->",
    "\u2190": "<-",
    "\u00d7": "x",
    "\u00b7": ".",
    "\u2022": "*",
    "\u00a0": " ",
    "\u20ac": "EUR",
    "\u00a3": "GBP",
    "\u00a5": "JPY",
    "\u20b9": "INR",
}

_FONT_CANDIDATES_REGULAR = (
    "/System/Library/Fonts/SFNS.ttf",
    "/System/Library/Fonts/HelveticaNeue.ttc",
    "/System/Library/Fonts/Supplemental/Arial Unicode.ttf",
    "/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    "/usr/share/fonts/truetype/freefont/FreeSans.ttf",
    "C:/Windows/Fonts/segoeui.ttf",
    "C:/Windows/Fonts/arial.ttf",
)

_FONT_CANDIDATES_BOLD = (
    "/System/Library/Fonts/SFNS.ttf",
    "/System/Library/Fonts/HelveticaNeue.ttc",
    "/System/Library/Fonts/Supplemental/Arial Unicode.ttf",
    "/usr/share/fonts/truetype/noto/NotoSans-Bold.ttf",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    "/usr/share/fonts/truetype/freefont/FreeSansBold.ttf",
    "C:/Windows/Fonts/segoeuib.ttf",
    "C:/Windows/Fonts/arialbd.ttf",
)

_FONT_CANDIDATES_UNICODE = (
    "/System/Library/Fonts/Supplemental/Arial Unicode.ttf",
    "/System/Library/Fonts/Hiragino Sans GB.ttc",
    "/System/Library/Fonts/AppleSDGothicNeo.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "C:/Windows/Fonts/msyh.ttc",
    "C:/Windows/Fonts/arialuni.ttf",
)


class _CoreTextEngine:
    """Zero-dependency macOS CoreText + CoreGraphics rasterizer with full script fallback."""

    _UTF8 = 0x08000100
    _ALPHA_PREMUL_LAST = 1
    _UI_FONT_SYSTEM = 2
    _UI_FONT_EMPHASIZED = 3

    def __init__(self) -> None:
        c_void_p = ctypes.c_void_p
        c_size_t = ctypes.c_size_t
        c_double = ctypes.c_double
        c_uint32 = ctypes.c_uint32
        c_long = ctypes.c_long
        c_char_p = ctypes.c_char_p

        cf = ctypes.CDLL("/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation")
        cg = ctypes.CDLL("/System/Library/Frameworks/CoreGraphics.framework/CoreGraphics")
        ct = ctypes.CDLL("/System/Library/Frameworks/CoreText.framework/CoreText")

        cf.CFStringCreateWithCString.argtypes = [c_void_p, c_char_p, c_uint32]
        cf.CFStringCreateWithCString.restype = c_void_p
        cf.CFRelease.argtypes = [c_void_p]
        cf.CFRelease.restype = None
        cf.CFDictionaryCreate.argtypes = [
            c_void_p,
            ctypes.POINTER(c_void_p),
            ctypes.POINTER(c_void_p),
            c_long,
            c_void_p,
            c_void_p,
        ]
        cf.CFDictionaryCreate.restype = c_void_p
        cf.CFAttributedStringCreate.argtypes = [c_void_p, c_void_p, c_void_p]
        cf.CFAttributedStringCreate.restype = c_void_p

        ct.CTFontCreateUIFontForLanguage.argtypes = [c_uint32, c_double, c_void_p]
        ct.CTFontCreateUIFontForLanguage.restype = c_void_p
        ct.CTLineCreateWithAttributedString.argtypes = [c_void_p]
        ct.CTLineCreateWithAttributedString.restype = c_void_p
        ct.CTLineGetTypographicBounds.argtypes = [
            c_void_p,
            ctypes.POINTER(c_double),
            ctypes.POINTER(c_double),
            ctypes.POINTER(c_double),
        ]
        ct.CTLineGetTypographicBounds.restype = c_double
        ct.CTLineDraw.argtypes = [c_void_p, c_void_p]
        ct.CTLineDraw.restype = None

        cg.CGColorSpaceCreateDeviceRGB.argtypes = []
        cg.CGColorSpaceCreateDeviceRGB.restype = c_void_p
        cg.CGColorSpaceRelease.argtypes = [c_void_p]
        cg.CGColorSpaceRelease.restype = None
        cg.CGColorCreate.argtypes = [c_void_p, ctypes.POINTER(c_double)]
        cg.CGColorCreate.restype = c_void_p
        cg.CGColorRelease.argtypes = [c_void_p]
        cg.CGColorRelease.restype = None
        cg.CGBitmapContextCreate.argtypes = [
            c_void_p,
            c_size_t,
            c_size_t,
            c_size_t,
            c_size_t,
            c_void_p,
            c_uint32,
        ]
        cg.CGBitmapContextCreate.restype = c_void_p
        cg.CGContextRelease.argtypes = [c_void_p]
        cg.CGContextRelease.restype = None
        cg.CGContextSetTextPosition.argtypes = [c_void_p, c_double, c_double]
        cg.CGContextSetTextPosition.restype = None
        cg.CGContextSetShouldAntialias.argtypes = [c_void_p, ctypes.c_bool]
        cg.CGContextSetShouldAntialias.restype = None
        cg.CGContextSetAllowsFontSmoothing.argtypes = [c_void_p, ctypes.c_bool]
        cg.CGContextSetAllowsFontSmoothing.restype = None

        self._cf = cf
        self._cg = cg
        self._ct = ct
        self._k_font = c_void_p.in_dll(ct, "kCTFontAttributeName").value
        self._k_color = c_void_p.in_dll(ct, "kCTForegroundColorAttributeName").value
        self._key_cb = ctypes.addressof(c_void_p.in_dll(cf, "kCFTypeDictionaryKeyCallBacks"))
        self._val_cb = ctypes.addressof(c_void_p.in_dll(cf, "kCFTypeDictionaryValueCallBacks"))

        # Smoke-test creation once so initialization fails fast if unsupported.
        test_font = ct.CTFontCreateUIFontForLanguage(self._UI_FONT_SYSTEM, 16.0, None)
        if not test_font:
            raise RuntimeError("CoreText UI font unavailable")
        cf.CFRelease(test_font)

    def _create_line(self, text: str, size_px: float, bold: bool) -> tuple[Any, ...]:
        c_void_p = ctypes.c_void_p
        c_double = ctypes.c_double
        cs = self._cg.CGColorSpaceCreateDeviceRGB()
        color = None
        font = None
        cf_text = None
        attrs = None
        attr_str = None
        line = None
        try:
            rgba = (c_double * 4)(1.0, 1.0, 1.0, 1.0)
            color = self._cg.CGColorCreate(cs, rgba)
            ui_type = self._UI_FONT_EMPHASIZED if bold else self._UI_FONT_SYSTEM
            font = self._ct.CTFontCreateUIFontForLanguage(ui_type, float(size_px), None)
            if not font:
                raise RuntimeError("CTFontCreateUIFontForLanguage returned null")
            cf_text = self._cf.CFStringCreateWithCString(
                None, text.encode("utf-8"), self._UTF8
            )
            if not cf_text:
                raise RuntimeError("CFStringCreateWithCString returned null")
            keys = (c_void_p * 2)(self._k_font, self._k_color)
            vals = (c_void_p * 2)(font, color)
            attrs = self._cf.CFDictionaryCreate(None, keys, vals, 2, self._key_cb, self._val_cb)
            attr_str = self._cf.CFAttributedStringCreate(None, cf_text, attrs)
            line = self._ct.CTLineCreateWithAttributedString(attr_str)
            if not line:
                raise RuntimeError("CTLineCreateWithAttributedString returned null")
            return (cs, color, font, cf_text, attrs, attr_str, line)
        except Exception:
            for ref in (line, attr_str, attrs, cf_text, font):
                if ref:
                    self._cf.CFRelease(ref)
            if color:
                self._cg.CGColorRelease(color)
            if cs:
                self._cg.CGColorSpaceRelease(cs)
            raise

    def _release_line(self, handles: tuple[Any, ...]) -> None:
        cs, color, font, cf_text, attrs, attr_str, line = handles
        for ref in (line, attr_str, attrs, cf_text, font):
            if ref:
                self._cf.CFRelease(ref)
        if color:
            self._cg.CGColorRelease(color)
        if cs:
            self._cg.CGColorSpaceRelease(cs)

    def measure(self, text: str, size_px: float, bold: bool) -> float:
        if not text:
            return 0.0
        handles = self._create_line(text, size_px, bold)
        try:
            asc = ctypes.c_double(0.0)
            desc = ctypes.c_double(0.0)
            lead = ctypes.c_double(0.0)
            width = self._ct.CTLineGetTypographicBounds(
                handles[-1], ctypes.byref(asc), ctypes.byref(desc), ctypes.byref(lead)
            )
            return max(0.0, float(width))
        finally:
            self._release_line(handles)

    def render_alpha(self, text: str, size_px: float, bold: bool) -> tuple[np.ndarray, float, float]:
        if not text:
            h = max(1, int(math.ceil(size_px)))
            return np.zeros((h, 1), dtype=np.float32), 0.0, float(h)
        handles = self._create_line(text, size_px, bold)
        ctx = None
        try:
            cs = handles[0]
            line = handles[-1]
            asc = ctypes.c_double(0.0)
            desc = ctypes.c_double(0.0)
            lead = ctypes.c_double(0.0)
            width = float(
                self._ct.CTLineGetTypographicBounds(
                    line, ctypes.byref(asc), ctypes.byref(desc), ctypes.byref(lead)
                )
            )
            pad_x = max(2, int(math.ceil(size_px * 0.14)))
            pad_y = max(2, int(math.ceil(size_px * 0.10)))
            w = max(1, int(math.ceil(max(width, 1.0))) + 2 * pad_x)
            h = max(1, int(math.ceil(max(asc.value + desc.value, size_px))) + 2 * pad_y)
            buf = np.zeros((h, w, 4), dtype=np.uint8)
            ctx = self._cg.CGBitmapContextCreate(
                buf.ctypes.data,
                w,
                h,
                8,
                w * 4,
                cs,
                self._ALPHA_PREMUL_LAST,
            )
            if not ctx:
                raise RuntimeError("CGBitmapContextCreate returned null")
            self._cg.CGContextSetShouldAntialias(ctx, True)
            self._cg.CGContextSetAllowsFontSmoothing(ctx, False)
            self._cg.CGContextSetTextPosition(ctx, float(pad_x), float(desc.value + pad_y))
            self._ct.CTLineDraw(line, ctx)
            alpha = (buf[:, :, 3].astype(np.float32)) / 255.0
            # Trim excess horizontal padding while keeping tight ink bounds.
            return alpha, max(width, float(w - 2 * pad_x)), float(asc.value + desc.value)
        finally:
            if ctx:
                self._cg.CGContextRelease(ctx)
            self._release_line(handles)


@lru_cache(maxsize=1)
def _get_coretext_engine() -> _CoreTextEngine | None:
    if sys.platform != "darwin":
        return None
    try:
        return _CoreTextEngine()
    except Exception:
        return None


def _find_font_file(candidates: tuple[str, ...]) -> str | None:
    for path_str in candidates:
        if Path(path_str).is_file():
            return path_str
    return None


def _has_non_latin(text: str) -> bool:
    for ch in text:
        if ord(ch) > 0x024F:
            return True
    return False


@lru_cache(maxsize=1)
def _get_pillow_fonts() -> tuple[Any, Any, str | None, str | None, str | None] | None:
    try:
        from PIL import Image, ImageDraw, ImageFont  # type: ignore[import-not-found]
    except Exception:
        return None
    reg = _find_font_file(_FONT_CANDIDATES_REGULAR)
    bold = _find_font_file(_FONT_CANDIDATES_BOLD) or reg
    uni = _find_font_file(_FONT_CANDIDATES_UNICODE) or reg
    if reg is None and uni is None:
        return None
    return (Image, ImageDraw, ImageFont), reg, bold, uni


def _pillow_font(size_px: float, bold: bool, prefer_unicode: bool) -> Any:
    info = _get_pillow_fonts()
    assert info is not None
    (_, _, ImageFont), reg, bold_path, uni = info
    chosen = uni if (prefer_unicode and uni is not None) else (bold_path if bold else reg)
    if chosen is None:
        return ImageFont.load_default()
    return ImageFont.truetype(chosen, max(8, int(round(size_px))))


def _render_line_pillow(text: str, size_px: float, bold: bool) -> tuple[np.ndarray, float, float]:
    info = _get_pillow_fonts()
    assert info is not None
    (Image, ImageDraw, _), _, _, _ = info
    font = _pillow_font(size_px, bold, _has_non_latin(text))
    dummy = Image.new("L", (4, 4), 0)
    draw = ImageDraw.Draw(dummy)
    bbox = draw.textbbox((0, 0), text, font=font)
    left, top, right, bottom = bbox
    pad = max(2, int(math.ceil(size_px * 0.12)))
    w = max(1, int(math.ceil(right - left)) + 2 * pad)
    h = max(1, int(math.ceil(max(bottom - top, size_px))) + 2 * pad)
    img = Image.new("L", (w, h), 0)
    draw = ImageDraw.Draw(img)
    draw.text((pad - left, pad - top), text, fill=255, font=font)
    alpha = np.asarray(img, dtype=np.float32) / 255.0
    return alpha, float(max(0, right - left)), float(max(bottom - top, size_px))


def _measure_line_pillow(text: str, size_px: float, bold: bool) -> float:
    if not text:
        return 0.0
    info = _get_pillow_fonts()
    assert info is not None
    (Image, ImageDraw, _), _, _, _ = info
    font = _pillow_font(size_px, bold, _has_non_latin(text))
    dummy = Image.new("L", (4, 4), 0)
    draw = ImageDraw.Draw(dummy)
    bbox = draw.textbbox((0, 0), text, font=font)
    return float(max(0, bbox[2] - bbox[0]))


def _sanitize_hershey_text(text: str) -> str:
    """Convert Unicode typography and accented Latin text cleanly for OpenCV Hershey fallback."""
    out: list[str] = []
    for ch in text:
        if ch in _ASCII_REPLACEMENTS:
            out.append(_ASCII_REPLACEMENTS[ch])
        elif 32 <= ord(ch) <= 126:
            out.append(ch)
        else:
            decomposed = unicodedata.normalize("NFKD", ch)
            ascii_chars = "".join(c for c in decomposed if 32 <= ord(c) <= 126)
            if ascii_chars:
                out.append(ascii_chars)
            elif not unicodedata.category(ch).startswith("C"):
                out.append("?")
    return "".join(out) or "?"


def _hershey_params(size_px: float, bold: bool) -> tuple[int, float, int]:
    font_face = cv2.FONT_HERSHEY_DUPLEX if bold else cv2.FONT_HERSHEY_SIMPLEX
    scale = max(0.32, float(size_px) / 28.0)
    thickness = max(1, int(round(scale * (2.2 if bold else 1.6))))
    return font_face, scale, thickness


def _measure_line_opencv(text: str, size_px: float, bold: bool) -> float:
    if not text:
        return 0.0
    safe = _sanitize_hershey_text(text)
    font_face, scale, thickness = _hershey_params(size_px, bold)
    (w, _), _ = cv2.getTextSize(safe, font_face, scale, thickness)
    return float(w)


def _render_line_opencv(text: str, size_px: float, bold: bool) -> tuple[np.ndarray, float, float]:
    if not text:
        h = max(1, int(math.ceil(size_px)))
        return np.zeros((h, 1), dtype=np.float32), 0.0, float(h)
    safe = _sanitize_hershey_text(text)
    font_face, scale, thickness = _hershey_params(size_px, bold)
    (tw, th), baseline = cv2.getTextSize(safe, font_face, scale, thickness)
    pad = max(2, thickness + 2)
    w = max(1, tw + 2 * pad)
    h = max(1, th + baseline + 2 * pad)
    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.putText(
        mask,
        safe,
        (pad, pad + th),
        font_face,
        scale,
        255,
        thickness,
        cv2.LINE_AA,
    )
    return (mask.astype(np.float32) / 255.0), float(tw), float(th + baseline)


def _active_text_backend() -> str:
    if _get_coretext_engine() is not None:
        return "coretext"
    if _get_pillow_fonts() is not None:
        return "pillow"
    return "opencv"


@lru_cache(maxsize=512)
def _measure_line_cached(text: str, size_q: int, bold: bool, backend: str) -> float:
    size_px = size_q / 2.0
    if backend == "coretext":
        engine = _get_coretext_engine()
        if engine is not None:
            return engine.measure(text, size_px, bold)
    if backend == "pillow" and _get_pillow_fonts() is not None:
        return _measure_line_pillow(text, size_px, bold)
    return _measure_line_opencv(text, size_px, bold)


@lru_cache(maxsize=512)
def _render_line_cached(
    text: str, size_q: int, bold: bool, backend: str
) -> tuple[np.ndarray, float, float]:
    size_px = size_q / 2.0
    if backend == "coretext":
        engine = _get_coretext_engine()
        if engine is not None:
            alpha, w, h = engine.render_alpha(text, size_px, bold)
            alpha.setflags(write=False)
            return alpha, w, h
    if backend == "pillow" and _get_pillow_fonts() is not None:
        alpha, w, h = _render_line_pillow(text, size_px, bold)
        alpha.setflags(write=False)
        return alpha, w, h
    alpha, w, h = _render_line_opencv(text, size_px, bold)
    alpha.setflags(write=False)
    return alpha, w, h


def _quantize_size(size_px: float) -> int:
    return max(16, int(round(max(8.0, float(size_px)) * 2.0)))


def _measure_line(text: str, size_px: float, bold: bool, backend: str | None = None) -> float:
    b = backend or _active_text_backend()
    return _measure_line_cached(text, _quantize_size(size_px), bold, b)


def _render_line(
    text: str, size_px: float, bold: bool, backend: str | None = None
) -> tuple[np.ndarray, float, float]:
    b = backend or _active_text_backend()
    return _render_line_cached(text, _quantize_size(size_px), bold, b)


def _break_long_token(
    token: str, max_width: float, size_px: float, bold: bool, backend: str
) -> list[str]:
    pieces: list[str] = []
    cur = ""
    for ch in token:
        cand = cur + ch
        if cur and _measure_line(cand, size_px, bold, backend) > max_width:
            pieces.append(cur)
            cur = ch
        else:
            cur = cand
    if cur:
        pieces.append(cur)
    return pieces or [token]


def _wrap_text(
    text: str, max_width: float, size_px: float, bold: bool, backend: str | None = None
) -> list[str]:
    b = backend or _active_text_backend()
    limit = max(12.0, float(max_width))
    lines: list[str] = []

    for paragraph in text.split("\n"):
        stripped = paragraph.strip()
        if not stripped:
            if lines:
                lines.append("")
            continue
        if _measure_line(stripped, size_px, bold, b) <= limit:
            lines.append(stripped)
            continue

        words = stripped.split()
        cur = ""
        for word in words:
            if not cur:
                if _measure_line(word, size_px, bold, b) <= limit:
                    cur = word
                else:
                    parts = _break_long_token(word, limit, size_px, bold, b)
                    lines.extend(parts[:-1])
                    cur = parts[-1]
            else:
                cand = f"{cur} {word}"
                if _measure_line(cand, size_px, bold, b) <= limit:
                    cur = cand
                else:
                    lines.append(cur)
                    if _measure_line(word, size_px, bold, b) <= limit:
                        cur = word
                    else:
                        parts = _break_long_token(word, limit, size_px, bold, b)
                        lines.extend(parts[:-1])
                        cur = parts[-1]
        if cur:
            lines.append(cur)

    return lines or [text.strip()]


def _render_text_block(
    lines: list[str],
    size_px: float,
    bold: bool,
    align: str,
    line_spacing: float = 1.28,
    backend: str | None = None,
) -> np.ndarray:
    """Render wrapped lines into a single float32 alpha mask (H, W) in [0, 1]."""
    b = backend or _active_text_backend()
    rendered = [_render_line(line, size_px, bold, b) for line in lines]
    max_w = max((r[0].shape[1] for r in rendered), default=1)
    step = max(1, int(round(size_px * line_spacing)))

    if len(rendered) == 1:
        return rendered[0][0].copy()

    total_h = step * (len(rendered) - 1) + rendered[-1][0].shape[0]
    for idx, (mask, _, _) in enumerate(rendered):
        total_h = max(total_h, idx * step + mask.shape[0])

    block = np.zeros((max(1, total_h), max(1, max_w)), dtype=np.float32)
    for idx, (mask, _, _) in enumerate(rendered):
        mh, mw = mask.shape
        y = idx * step
        if align == "center":
            x = (max_w - mw) // 2
        elif align == "right":
            x = max_w - mw
        else:
            x = 0
        block[y : y + mh, x : x + mw] = np.maximum(block[y : y + mh, x : x + mw], mask)
    return block


def _fit_text_block(
    text: str,
    max_w: float,
    max_h: float,
    target_size: float,
    bold: bool,
    align: str,
    *,
    min_size: float = 9.0,
    line_spacing: float = 1.28,
    backend: str | None = None,
) -> tuple[np.ndarray, float]:
    """Wrap and render text, shrinking font size smoothly if needed to fit ``max_w x max_h``."""
    b = backend or _active_text_backend()
    size = max(min_size, float(target_size))
    best_block: np.ndarray | None = None
    best_size = size

    for _ in range(12):
        lines = _wrap_text(text, max_w, size, bold, b)
        block = _render_text_block(lines, size, bold, align, line_spacing=line_spacing, backend=b)
        best_block = block
        best_size = size
        if block.shape[1] <= max_w + 1 and block.shape[0] <= max_h + 1:
            break
        if size <= min_size + 0.25:
            break
        scale_w = max_w / max(1.0, float(block.shape[1]))
        scale_h = max_h / max(1.0, float(block.shape[0]))
        factor = min(0.86, max(0.55, min(scale_w, scale_h) * 0.94))
        size = max(min_size, size * factor)

    assert best_block is not None
    # If the frame itself is tiny and even min_size overflows, cleanly scale down the alpha mask.
    bh, bw = best_block.shape
    lim_w = max(1, int(math.floor(max_w)))
    lim_h = max(1, int(math.floor(max_h)))
    if bw > lim_w or bh > lim_h:
        ratio = min(lim_w / bw, lim_h / bh)
        nw = max(1, int(round(bw * ratio)))
        nh = max(1, int(round(bh * ratio)))
        best_block = np.clip(
            cv2.resize(best_block, (nw, nh), interpolation=cv2.INTER_AREA), 0.0, 1.0
        )
    return best_block, best_size


# ---------------------------------------------------------------------------
# Per-layer renderers
# ---------------------------------------------------------------------------


def _draw_redaction(canvas: np.ndarray, ov: dict[str, Any], time: float) -> None:
    env = _window_envelope(time, ov["start"], ov["end"], ov["ease"])
    if env <= 0.0:
        return

    h, w = canvas.shape[:2]
    min_dim = float(min(w, h))
    x0, y0, x1, y1 = _rect_to_pixel_bounds(ov["rect"], w, h)
    rw, rh = x1 - x0, y1 - y0
    radius_px = ov["radius"] * min_dim
    mask = _rounded_rect_alpha(rw, rh, radius_px) * float(env)

    roi = canvas[y0:y1, x0:x1]
    if ov["mode"] == "solid":
        color_bgr = np.array(_hex_to_bgr(ov["color"]), dtype=np.float32).reshape(1, 1, 3)
        blended = color_bgr * mask[:, :, None] + roi.astype(np.float32) * (1.0 - mask[:, :, None])
        canvas[y0:y1, x0:x1] = np.clip(np.rint(blended), 0.0, 255.0).astype(np.uint8)
        return

    # Blur mode: blur strictly inside the ROI with BORDER_REPLICATE so surrounding
    # pixels never bleed in and sensitive details inside the ROI are thoroughly obscured.
    sigma = max(1.0, ov["blur"] * min_dim)
    if sigma > 8.0 and rw >= 12 and rh >= 12:
        factor = min(4.0, sigma / 4.0)
        sw = max(2, int(round(rw / factor)))
        sh = max(2, int(round(rh / factor)))
        small = cv2.resize(roi, (sw, sh), interpolation=cv2.INTER_AREA)
        sig_x = max(0.8, sigma * (sw / rw))
        sig_y = max(0.8, sigma * (sh / rh))
        small_blur = cv2.GaussianBlur(
            small, (0, 0), sigmaX=sig_x, sigmaY=sig_y, borderType=cv2.BORDER_REPLICATE
        )
        blurred = cv2.resize(small_blur, (rw, rh), interpolation=cv2.INTER_LINEAR)
    else:
        blurred = cv2.GaussianBlur(
            roi, (0, 0), sigmaX=sigma, sigmaY=sigma, borderType=cv2.BORDER_REPLICATE
        )

    blended = blurred.astype(np.float32) * mask[:, :, None] + roi.astype(np.float32) * (
        1.0 - mask[:, :, None]
    )
    canvas[y0:y1, x0:x1] = np.clip(np.rint(blended), 0.0, 255.0).astype(np.uint8)


def _draw_ripple(canvas: np.ndarray, ov: dict[str, Any], time: float) -> None:
    start = ov["start"]
    end = ov["end"]
    if not (start <= time < end):
        return
    u = (time - start) / (end - start)
    peak_opacity = ov["opacity"]
    if peak_opacity <= 0.0:
        return

    h, w = canvas.shape[:2]
    min_dim = float(min(w, h))
    cx = ov["at"][0] * w - 0.5
    cy = ov["at"][1] * h - 0.5
    max_r = max(2.0, ov["radius"] * min_dim)
    stroke = max(1.2, ov["thickness"] * min_dim)
    rings = int(ov["rings"])
    color_bgr = _hex_to_bgr(ov["color"])
    halo_bgr = (15.0, 23.0, 42.0)

    pad = stroke + 4.0
    rx0 = max(0, int(math.floor(cx - max_r - pad)))
    ry0 = max(0, int(math.floor(cy - max_r - pad)))
    rx1 = min(w, int(math.ceil(cx + max_r + pad)) + 1)
    ry1 = min(h, int(math.ceil(cy + max_r + pad)) + 1)
    if rx1 <= rx0 or ry1 <= ry0:
        return

    xs = np.arange(rx0, rx1, dtype=np.float32)
    ys = np.arange(ry0, ry1, dtype=np.float32)
    dist = np.sqrt((ys[:, None] - cy) ** 2 + (xs[None, :] - cx) ** 2)

    layer_bgr = np.zeros((ry1 - ry0, rx1 - rx0, 3), dtype=np.float32)
    layer_a = np.zeros((ry1 - ry0, rx1 - rx0), dtype=np.float32)

    # Brief center click pulse during the first 35% of the ripple duration.
    if u < 0.35:
        dot_u = u / 0.35
        dot_r = max(1.8, (0.13 + 0.08 * dot_u) * max_r)
        dot_fade = (1.0 - _smootherstep(dot_u)) * 0.72 * peak_opacity
        dot_mask = np.clip(dot_r + 0.5 - dist, 0.0, 1.0) * dot_fade
        layer_bgr, layer_a = _paint_over(layer_bgr, layer_a, color_bgr, dot_mask)

    # Expanding staggered concentric rings.
    stagger = 0.28 / max(1, rings)
    for ring_idx in range(rings):
        ring_start = ring_idx * stagger
        if u <= ring_start:
            continue
        local_u = (u - ring_start) / (1.0 - ring_start)
        if local_u >= 1.0:
            continue

        ease_r = 1.0 - (1.0 - local_u) ** 2.2
        r_cur = (0.12 + 0.88 * ease_r) * max_r
        cur_stroke = stroke * (1.1 - 0.35 * local_u)
        half_w = max(0.75, 0.5 * cur_stroke)

        fade_in = _smootherstep(min(1.0, local_u / 0.12))
        fade_out = 1.0 - _smootherstep(max(0.0, (local_u - 0.18) / 0.82))
        ring_opacity = fade_in * fade_out * peak_opacity * (0.95 ** ring_idx)
        if ring_opacity <= 1e-4:
            continue

        # Subtle dark contrast halo so rings stay legible on bright white UIs.
        halo_sd = np.abs(dist - r_cur) - (half_w + 1.1)
        halo_a = np.clip(0.5 - halo_sd, 0.0, 1.0) * (ring_opacity * 0.35)
        layer_bgr, layer_a = _paint_over(layer_bgr, layer_a, halo_bgr, halo_a)

        ring_sd = np.abs(dist - r_cur) - half_w
        ring_a = np.clip(0.5 - ring_sd, 0.0, 1.0) * ring_opacity
        layer_bgr, layer_a = _paint_over(layer_bgr, layer_a, color_bgr, ring_a)

    _blend_patch(canvas, rx0, ry0, layer_bgr, layer_a)


def _draw_arrow(canvas: np.ndarray, ov: dict[str, Any], time: float) -> None:
    env = _window_envelope(time, ov["start"], ov["end"], ov["ease"])
    eff_opacity = env * ov["opacity"]
    if eff_opacity <= 0.0:
        return

    h, w = canvas.shape[:2]
    min_dim = float(min(w, h))
    p0 = np.array([ov["from"][0] * w - 0.5, ov["from"][1] * h - 0.5], dtype=np.float64)
    p2 = np.array([ov["to"][0] * w - 0.5, ov["to"][1] * h - 0.5], dtype=np.float64)
    delta = p2 - p0
    length = float(np.hypot(delta[0], delta[1]))
    if length <= 1e-3:
        return

    thickness = max(1.5, ov["thickness"] * min_dim)
    head_len = min(max(thickness * 2.1, ov["headSize"] * min_dim), length * 0.72)
    head_half_w = head_len * 0.58

    curve = float(ov["curve"])
    mid = 0.5 * (p0 + p2)
    perp = np.array([-delta[1], delta[0]], dtype=np.float64) / length
    p1 = mid + perp * (curve * length)

    # Sample quadratic Bezier curve from p0 to p2.
    n_steps = 48 if abs(curve) > 1e-5 else 8
    ts = np.linspace(0.0, 1.0, n_steps, dtype=np.float64)
    one_m = 1.0 - ts
    pts = (
        (one_m * one_m)[:, None] * p0[None, :]
        + (2.0 * one_m * ts)[:, None] * p1[None, :]
        + (ts * ts)[:, None] * p2[None, :]
    )

    # Tangent at tip p2: derivative of quadratic Bezier at t=1 is 2*(p2 - p1).
    tangent = p2 - p1
    t_len = float(np.hypot(tangent[0], tangent[1]))
    if t_len <= 1e-6:
        tangent = delta / length
    else:
        tangent = tangent / t_len
    normal = np.array([-tangent[1], tangent[0]], dtype=np.float64)

    # Trim shaft slightly inside arrowhead base so thick stroke never protrudes past tip.
    trim_dist = head_len * 0.68
    seg_lens = np.hypot(np.diff(pts[:, 0]), np.diff(pts[:, 1]))
    cum_from_end = np.concatenate([np.cumsum(seg_lens[::-1])[::-1], [0.0]])
    shaft_pts = pts[cum_from_end >= trim_dist]
    shaft_end = p2 - tangent * trim_dist
    if len(shaft_pts) == 0:
        shaft_pts = np.vstack([p0, shaft_end])
    else:
        shaft_pts = np.vstack([shaft_pts, shaft_end])

    # Arrowhead polygon (sleek slightly notched chevron).
    base_center = p2 - tangent * head_len
    notch = p2 - tangent * (head_len * 0.78)
    wing_l = base_center + normal * head_half_w
    wing_r = base_center - normal * head_half_w
    head_poly = np.vstack([p2, wing_l, notch, wing_r])

    # Compute local clipped bounding box with generous padding for outline and supersampling.
    all_pts = np.vstack([pts, head_poly])
    outline_extra = max(2.0, thickness * 0.45) if ov["outline"] is not None else 0.0
    pad = int(math.ceil(thickness + outline_extra + 6.0))
    bx0 = max(0, int(math.floor(all_pts[:, 0].min())) - pad)
    by0 = max(0, int(math.floor(all_pts[:, 1].min())) - pad)
    bx1 = min(w, int(math.ceil(all_pts[:, 0].max())) + pad + 1)
    by1 = min(h, int(math.ceil(all_pts[:, 1].max())) + pad + 1)
    if bx1 <= bx0 or by1 <= by0:
        return

    rw, rh = bx1 - bx0, by1 - by0
    ss = 2  # 2x supersampling for crisp anti-aliased strokes and sharp chevron tips.
    sw, sh = rw * ss, rh * ss

    def _to_ss(points: np.ndarray) -> np.ndarray:
        shifted = (points - np.array([bx0, by0], dtype=np.float64)) * ss
        return np.rint(shifted).astype(np.int32)

    shaft_ss = _to_ss(shaft_pts).reshape((-1, 1, 2))
    head_ss = _to_ss(head_poly).reshape((-1, 1, 2))

    layer_bgr = np.zeros((rh, rw, 3), dtype=np.float32)
    layer_a = np.zeros((rh, rw), dtype=np.float32)

    if ov["outline"] is not None:
        outline_mask_ss = np.zeros((sh, sw), dtype=np.uint8)
        out_thick = max(2, int(round((thickness + 2.0 * outline_extra) * ss)))
        cv2.polylines(outline_mask_ss, [shaft_ss], False, 255, out_thick, cv2.LINE_AA)
        cv2.fillPoly(outline_mask_ss, [head_ss], 255, cv2.LINE_AA)
        cv2.polylines(
            outline_mask_ss,
            [head_ss],
            True,
            255,
            max(2, int(round(outline_extra * 2.0 * ss))),
            cv2.LINE_AA,
        )
        outline_a = cv2.resize(outline_mask_ss, (rw, rh), interpolation=cv2.INTER_AREA).astype(
            np.float32
        ) / 255.0
        layer_bgr, layer_a = _paint_over(
            layer_bgr, layer_a, _hex_to_bgr(ov["outline"]), outline_a * 0.85
        )

    fill_mask_ss = np.zeros((sh, sw), dtype=np.uint8)
    cv2.polylines(
        fill_mask_ss, [shaft_ss], False, 255, max(2, int(round(thickness * ss))), cv2.LINE_AA
    )
    cv2.fillPoly(fill_mask_ss, [head_ss], 255, cv2.LINE_AA)
    fill_a = cv2.resize(fill_mask_ss, (rw, rh), interpolation=cv2.INTER_AREA).astype(
        np.float32
    ) / 255.0
    layer_bgr, layer_a = _paint_over(layer_bgr, layer_a, _hex_to_bgr(ov["color"]), fill_a)

    _blend_patch(canvas, bx0, by0, layer_bgr, layer_a, opacity_scale=eff_opacity)


def _draw_caption(canvas: np.ndarray, ov: dict[str, Any], time: float) -> None:
    env = _window_envelope(time, ov["start"], ov["end"], ov["ease"])
    if env <= 0.0:
        return

    h, w = canvas.shape[:2]
    min_dim = float(min(w, h))
    if "safeRect" in ov:
        left, top, right, bottom = _rect_to_pixel_bounds(ov["safeRect"], w, h)
        canvas = canvas[top:bottom, left:right]
        h, w = canvas.shape[:2]
    target_size = max(10.0, ov["size"] * min_dim)
    margin_x = max(4, int(round(w * 0.04)))
    margin_y = max(4, int(round(h * 0.065)))

    pad_x = max(6, int(round(target_size * 0.65)))
    pad_y = max(4, int(round(target_size * 0.42)))
    max_box_w = max(16.0, min(w - 2.0 * margin_x, ov["maxWidth"] * w))
    max_box_h = max(16.0, h - 2.0 * margin_y)
    inner_w = max(8.0, max_box_w - 2.0 * pad_x)
    inner_h = max(8.0, max_box_h - 2.0 * pad_y)

    text_mask, used_size = _fit_text_block(
        ov["text"],
        inner_w,
        inner_h,
        target_size,
        bold=False,
        align=ov["align"],
    )
    pad_x = max(4, min(int(round(used_size * 0.65)), max(4, (w - text_mask.shape[1]) // 2)))
    pad_y = max(3, min(int(round(used_size * 0.40)), max(3, (h - text_mask.shape[0]) // 2)))

    box_w = min(w, text_mask.shape[1] + 2 * pad_x)
    box_h = min(h, text_mask.shape[0] + 2 * pad_y)

    x0 = max(0, min(w - box_w, (w - box_w) // 2))
    pos = ov["position"]
    if pos == "top":
        y0 = max(0, min(h - box_h, margin_y))
    elif pos == "center":
        y0 = max(0, min(h - box_h, (h - box_h) // 2))
    else:  # bottom
        y0 = max(0, min(h - box_h, h - margin_y - box_h))

    radius = min(max(4.0, used_size * 0.36), 0.5 * box_w, 0.5 * box_h)
    bg_alpha = _rounded_rect_alpha(box_w, box_h, radius) * float(ov["opacity"])
    border_alpha = _rounded_rect_border_alpha(box_w, box_h, radius, 1.2) * (
        0.22 * float(ov["opacity"])
    )

    layer_bgr = np.zeros((box_h, box_w, 3), dtype=np.float32)
    layer_a = np.zeros((box_h, box_w), dtype=np.float32)
    layer_bgr, layer_a = _paint_over(layer_bgr, layer_a, _hex_to_bgr(ov["background"]), bg_alpha)
    layer_bgr, layer_a = _paint_over(layer_bgr, layer_a, (255.0, 255.0, 255.0), border_alpha)

    full_text_a = np.zeros((box_h, box_w), dtype=np.float32)
    th, tw = text_mask.shape
    tx = max(0, (box_w - tw) // 2)
    ty = max(0, (box_h - th) // 2)
    cw_copy = min(tw, box_w - tx)
    ch_copy = min(th, box_h - ty)
    full_text_a[ty : ty + ch_copy, tx : tx + cw_copy] = text_mask[:ch_copy, :cw_copy]

    layer_bgr, layer_a = _paint_over(layer_bgr, layer_a, _hex_to_bgr(ov["color"]), full_text_a)
    _blend_patch(canvas, x0, y0, layer_bgr, layer_a, opacity_scale=env)


def _draw_title(canvas: np.ndarray, ov: dict[str, Any], time: float) -> None:
    env = _window_envelope(time, ov["start"], ov["end"], ov["ease"])
    if env <= 0.0:
        return

    h, w = canvas.shape[:2]
    min_dim = float(min(w, h))
    rect = ov["rect"]
    if rect is None:
        x0, y0, x1, y1 = 0, 0, w, h
        is_full_frame = True
    else:
        x0, y0, x1, y1 = _rect_to_pixel_bounds(rect, w, h)
        is_full_frame = (x0 == 0 and y0 == 0 and x1 == w and y1 == h)

    box_w = x1 - x0
    box_h = y1 - y0
    radius = 0.0 if is_full_frame else min(max(6.0, 0.025 * min_dim), 0.35 * min(box_w, box_h))

    bg_alpha = _rounded_rect_alpha(box_w, box_h, radius) * float(ov["opacity"])
    layer_bgr = np.zeros((box_h, box_w, 3), dtype=np.float32)
    layer_a = np.zeros((box_h, box_w), dtype=np.float32)
    layer_bgr, layer_a = _paint_over(layer_bgr, layer_a, _hex_to_bgr(ov["background"]), bg_alpha)

    if not is_full_frame:
        border_a = _rounded_rect_border_alpha(box_w, box_h, radius, 1.5) * (
            0.28 * float(ov["opacity"])
        )
        layer_bgr, layer_a = _paint_over(layer_bgr, layer_a, (255.0, 255.0, 255.0), border_a)

    pad_x = max(6, int(round(box_w * 0.08)))
    pad_y = max(6, int(round(box_h * 0.10)))
    inner_w = max(8.0, box_w - 2.0 * pad_x)
    inner_h = max(8.0, box_h - 2.0 * pad_y)

    target_head = max(12.0, ov["size"] * min_dim)
    subtitle = ov["subtitle"]
    align = ov["align"]
    text_bgr = _hex_to_bgr(ov["color"])

    if subtitle is None:
        head_mask, _ = _fit_text_block(
            ov["text"], inner_w, inner_h, target_head, bold=True, align=align
        )
        sub_mask: np.ndarray | None = None
        gap = 0
    else:
        gap = max(4, int(round(target_head * 0.35)))
        head_max_h = max(8.0, (inner_h - gap) * 0.62)
        head_mask, used_head = _fit_text_block(
            ov["text"], inner_w, head_max_h, target_head, bold=True, align=align
        )
        gap = max(4, int(round(used_head * 0.32)))
        sub_max_h = max(8.0, inner_h - head_mask.shape[0] - gap)
        sub_target = max(10.0, used_head * 0.56)
        sub_mask, _ = _fit_text_block(
            subtitle, inner_w, sub_max_h, sub_target, bold=False, align=align
        )

    total_text_h = head_mask.shape[0] + (gap + sub_mask.shape[0] if sub_mask is not None else 0)
    cur_y = max(0, (box_h - total_text_h) // 2)

    def _place_x(mask_w: int) -> int:
        if align == "left":
            return max(0, min(box_w - mask_w, pad_x))
        if align == "right":
            return max(0, min(box_w - mask_w, box_w - pad_x - mask_w))
        return max(0, (box_w - mask_w) // 2)

    head_full = np.zeros((box_h, box_w), dtype=np.float32)
    hh, hw = head_mask.shape
    hx = _place_x(hw)
    ch_copy = min(hh, box_h - cur_y)
    cw_copy = min(hw, box_w - hx)
    if ch_copy > 0 and cw_copy > 0:
        head_full[cur_y : cur_y + ch_copy, hx : hx + cw_copy] = head_mask[:ch_copy, :cw_copy]
    layer_bgr, layer_a = _paint_over(layer_bgr, layer_a, text_bgr, head_full)

    if sub_mask is not None:
        sub_y = cur_y + hh + gap
        sub_full = np.zeros((box_h, box_w), dtype=np.float32)
        sh, sw = sub_mask.shape
        sx = _place_x(sw)
        sh_copy = min(sh, max(0, box_h - sub_y))
        sw_copy = min(sw, max(0, box_w - sx))
        if sh_copy > 0 and sw_copy > 0:
            sub_full[sub_y : sub_y + sh_copy, sx : sx + sw_copy] = (
                sub_mask[:sh_copy, :sw_copy] * 0.84
            )
        layer_bgr, layer_a = _paint_over(layer_bgr, layer_a, text_bgr, sub_full)

    _blend_patch(canvas, x0, y0, layer_bgr, layer_a, opacity_scale=env)


def _box_edge_anchor(
    bx0: float, by0: float, bx1: float, by1: float, tx: float, ty: float
) -> tuple[float, float] | None:
    """Return intersection of ray from box center to (tx, ty) with the box boundary."""
    cx = 0.5 * (bx0 + bx1)
    cy = 0.5 * (by0 + by1)
    if bx0 <= tx <= bx1 and by0 <= ty <= by1:
        return None
    dx = tx - cx
    dy = ty - cy
    hw = max(1e-3, 0.5 * (bx1 - bx0))
    hh = max(1e-3, 0.5 * (by1 - by0))
    scale_x = abs(dx) / hw if abs(dx) > 1e-6 else 0.0
    scale_y = abs(dy) / hh if abs(dy) > 1e-6 else 0.0
    denom = max(scale_x, scale_y, 1e-6)
    return (cx + dx / denom, cy + dy / denom)


def _draw_callout(canvas: np.ndarray, ov: dict[str, Any], time: float) -> None:
    env = _window_envelope(time, ov["start"], ov["end"], ov["ease"])
    if env <= 0.0:
        return

    h, w = canvas.shape[:2]
    min_dim = float(min(w, h))
    target_size = max(10.0, ov["size"] * min_dim)
    align = ov["align"]

    if ov["rect"] is not None:
        bx0, by0, bx1, by1 = _rect_to_pixel_bounds(ov["rect"], w, h)
        box_w, box_h = bx1 - bx0, by1 - by0
        pad_x = max(4, min(int(round(target_size * 0.55)), max(4, box_w // 6)))
        pad_y = max(3, min(int(round(target_size * 0.38)), max(3, box_h // 6)))
        inner_w = max(6.0, box_w - 2.0 * pad_x)
        inner_h = max(6.0, box_h - 2.0 * pad_y)
        text_mask, used_size = _fit_text_block(
            ov["text"], inner_w, inner_h, target_size, bold=False, align=align
        )
    else:
        assert ov["at"] is not None
        margin = max(4, int(round(min_dim * 0.025)))
        pad_x = max(6, int(round(target_size * 0.60)))
        pad_y = max(4, int(round(target_size * 0.42)))
        max_box_w = max(16.0, min(w - 2.0 * margin, ov["maxWidth"] * w))
        max_box_h = max(16.0, h - 2.0 * margin)
        inner_w = max(8.0, max_box_w - 2.0 * pad_x)
        inner_h = max(8.0, max_box_h - 2.0 * pad_y)
        text_mask, used_size = _fit_text_block(
            ov["text"], inner_w, inner_h, target_size, bold=False, align=align
        )
        pad_x = max(4, min(int(round(used_size * 0.60)), max(4, (w - text_mask.shape[1]) // 2)))
        pad_y = max(3, min(int(round(used_size * 0.42)), max(3, (h - text_mask.shape[0]) // 2)))
        box_w = min(w, text_mask.shape[1] + 2 * pad_x)
        box_h = min(h, text_mask.shape[0] + 2 * pad_y)
        cx = int(round(ov["at"][0] * w))
        cy = int(round(ov["at"][1] * h))
        bx0 = max(margin, min(w - margin - box_w, cx - box_w // 2))
        by0 = max(margin, min(h - margin - box_h, cy - box_h // 2))
        bx0 = max(0, min(w - box_w, bx0))
        by0 = max(0, min(h - box_h, by0))
        bx1 = bx0 + box_w
        by1 = by0 + box_h

    border_bgr = _hex_to_bgr(ov["borderColor"])
    bg_bgr = _hex_to_bgr(ov["background"])
    text_bgr = _hex_to_bgr(ov["color"])
    border_w = max(1.5, min_dim * 0.0035)
    radius = min(max(4.0, used_size * 0.34), 0.45 * box_w, 0.45 * box_h)

    # Determine unified local layer bounds (box + optional leader line & target dot).
    lx0, ly0, lx1, ly1 = bx0, by0, bx1, by1
    anchor_pt: tuple[float, float] | None = None
    tx = ty = 0.0
    dot_r = max(3.5, min_dim * 0.0085)
    if ov["target"] is not None:
        tx = ov["target"][0] * w - 0.5
        ty = ov["target"][1] * h - 0.5
        anchor_pt = _box_edge_anchor(float(bx0), float(by0), float(bx1), float(by1), tx, ty)
        if anchor_pt is not None:
            pad_t = int(math.ceil(dot_r + border_w + 5.0))
            lx0 = max(0, min(lx0, int(math.floor(tx)) - pad_t))
            ly0 = max(0, min(ly0, int(math.floor(ty)) - pad_t))
            lx1 = min(w, max(lx1, int(math.ceil(tx)) + pad_t + 1))
            ly1 = min(h, max(ly1, int(math.ceil(ty)) + pad_t + 1))

    lw, lh = lx1 - lx0, ly1 - ly0
    layer_bgr = np.zeros((lh, lw, 3), dtype=np.float32)
    layer_a = np.zeros((lh, lw), dtype=np.float32)

    # Draw leader line & target dot underneath the callout box.
    if anchor_pt is not None:
        ss = 2
        sw, sh = lw * ss, lh * ss
        p_a = (int(round((anchor_pt[0] - lx0) * ss)), int(round((anchor_pt[1] - ly0) * ss)))
        p_t = (int(round((tx - lx0) * ss)), int(round((ty - ly0) * ss)))
        line_thick = max(2, int(round(border_w * ss)))
        dot_ss = max(3, int(round(dot_r * ss)))

        halo_ss = np.zeros((sh, sw), dtype=np.uint8)
        cv2.line(halo_ss, p_a, p_t, 255, line_thick + 4, cv2.LINE_AA)
        cv2.circle(halo_ss, p_t, dot_ss + 2, 255, -1, cv2.LINE_AA)
        halo_a = (
            cv2.resize(halo_ss, (lw, lh), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
        )
        layer_bgr, layer_a = _paint_over(layer_bgr, layer_a, (15.0, 23.0, 42.0), halo_a * 0.72)

        lead_ss = np.zeros((sh, sw), dtype=np.uint8)
        cv2.line(lead_ss, p_a, p_t, 255, line_thick, cv2.LINE_AA)
        cv2.circle(lead_ss, p_t, dot_ss, 255, -1, cv2.LINE_AA)
        lead_a = (
            cv2.resize(lead_ss, (lw, lh), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
        )
        layer_bgr, layer_a = _paint_over(layer_bgr, layer_a, border_bgr, lead_a)

        center_ss = np.zeros((sh, sw), dtype=np.uint8)
        cv2.circle(center_ss, p_t, max(1, dot_ss // 2), 255, -1, cv2.LINE_AA)
        center_a = (
            cv2.resize(center_ss, (lw, lh), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
        )
        layer_bgr, layer_a = _paint_over(layer_bgr, layer_a, text_bgr, center_a * 0.95)

    # Draw callout rounded box + accent border + text.
    ox = bx0 - lx0
    oy = by0 - ly0
    sub_bgr = layer_bgr[oy : oy + box_h, ox : ox + box_w]
    sub_a = layer_a[oy : oy + box_h, ox : ox + box_w]

    bg_alpha = _rounded_rect_alpha(box_w, box_h, radius) * float(ov["opacity"])
    border_alpha = _rounded_rect_border_alpha(box_w, box_h, radius, border_w)
    sub_bgr, sub_a = _paint_over(sub_bgr, sub_a, bg_bgr, bg_alpha)
    sub_bgr, sub_a = _paint_over(sub_bgr, sub_a, border_bgr, border_alpha)

    th, tw = text_mask.shape
    if align == "left":
        tx_box = max(0, min(box_w - tw, pad_x))
    elif align == "right":
        tx_box = max(0, min(box_w - tw, box_w - pad_x - tw))
    else:
        tx_box = max(0, (box_w - tw) // 2)
    ty_box = max(0, (box_h - th) // 2)

    full_text_a = np.zeros((box_h, box_w), dtype=np.float32)
    ch_copy = min(th, box_h - ty_box)
    cw_copy = min(tw, box_w - tx_box)
    if ch_copy > 0 and cw_copy > 0:
        full_text_a[ty_box : ty_box + ch_copy, tx_box : tx_box + cw_copy] = text_mask[
            :ch_copy, :cw_copy
        ]
    sub_bgr, sub_a = _paint_over(sub_bgr, sub_a, text_bgr, full_text_a)

    layer_bgr[oy : oy + box_h, ox : ox + box_w] = sub_bgr
    layer_a[oy : oy + box_h, ox : ox + box_w] = sub_a

    _blend_patch(canvas, lx0, ly0, layer_bgr, layer_a, opacity_scale=env)


_DRAW_HANDLERS = {
    "caption": _draw_caption,
    "title": _draw_title,
    "callout": _draw_callout,
    "arrow": _draw_arrow,
    "redaction": _draw_redaction,
    "ripple": _draw_ripple,
}


# ---------------------------------------------------------------------------
# Public rendering entry points
# ---------------------------------------------------------------------------


def _validate_image(image: Any) -> np.ndarray:
    if not isinstance(image, np.ndarray) or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("image must be a 3-channel (H, W, 3) BGR ndarray")
    if image.shape[0] <= 0 or image.shape[1] <= 0:
        raise ValueError("image dimensions must be positive")
    if image.dtype != np.uint8:
        return np.clip(image, 0, 255).astype(np.uint8)
    return image.copy()


def _validate_time(t: Any) -> float:
    return _require_number(t, "time")


def _draw_space(image: np.ndarray, overlays: Any, t: float, space: str) -> np.ndarray:
    out = _validate_image(image)
    time_val = _validate_time(t)
    if isinstance(overlays, tuple):
        overlays = list(overlays)
    normalized = parse_overlays(overlays)
    if time_val < 0.0 or not normalized:
        return out
    for ov in normalized:
        if ov["space"] != space:
            continue
        if time_val < ov["start"] or time_val >= ov["end"]:
            continue
        _DRAW_HANDLERS[ov["type"]](out, ov, time_val)
    return out


def draw_source(image: np.ndarray, overlays: Any, t: float) -> np.ndarray:
    """Render active source-space overlays onto a fresh BGR uint8 copy of ``image``.

    Intended to run before camera zoom, spotlights, and fly-in so source-pinned
    overlays (redactions, click ripples, arrows, callouts) stay locked to the video.
    """
    return _draw_space(image, overlays, t, "source")


def draw_canvas(image: np.ndarray, overlays: Any, t: float) -> np.ndarray:
    """Render active canvas-space overlays onto a fresh BGR uint8 copy of ``image``.

    Intended to run after camera zoom, spotlights, and fly-in so frame-pinned
    overlays (captions, title cards, canvas callouts/arrows) stay crisp and upright.
    """
    return _draw_space(image, overlays, t, "canvas")
