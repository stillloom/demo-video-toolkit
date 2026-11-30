"""Declarative headless Chromium scenario capture for Stillloom demos.

Runs a declarative JSON capture recipe in headless Chromium (via the optional
Playwright Python package), records a frame-accurate constant-FPS H.264 source
video, writes timestamped normalized element rectangles to ``actions.json``,
and compiles a validated Stillloom ``project.json`` with timed zooms and
spotlights.
"""

from __future__ import annotations

import base64
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import time
from typing import Any
from urllib.parse import unquote, urlparse

import cv2
import numpy as np

from .media import probe
from .project import (
    DEFAULT_BACKGROUND,
    DEFAULT_EASE,
    DEFAULT_FLY_IN_FROM,
    DEFAULT_FLY_IN_TILT,
    DEFAULT_FPS,
    DEFAULT_HEIGHT,
    DEFAULT_PADDING,
    DEFAULT_RADIUS,
    DEFAULT_SPOTLIGHT_DIM,
    DEFAULT_SPOTLIGHT_FEATHER,
    DEFAULT_WIDTH,
    FLY_IN_SIDES,
    MAX_DIMENSION,
    MAX_FLY_IN_TILT,
    MAX_FPS,
    MAX_PADDING,
    MAX_ZOOM_SCALE,
    MIN_DIMENSION,
    MIN_FPS,
    MIN_ZOOM_SCALE,
    SCHEMA_VERSION,
    load_project,
    validate_duration,
)

CAPTURE_SCHEMA_VERSION = 1

DEFAULT_VIEWPORT_WIDTH = DEFAULT_WIDTH
DEFAULT_VIEWPORT_HEIGHT = DEFAULT_HEIGHT
DEFAULT_TIMEOUT = 10.0
MAX_TIMEOUT = 120.0
DEFAULT_LEAD_IN = 0.5
DEFAULT_TAIL = 0.5
MAX_PAUSE = 60.0
MAX_ELEMENT_PADDING = 0.25

DEFAULT_CLICK_HOLD = 0.5
DEFAULT_FILL_HOLD = 0.4
DEFAULT_HOVER_HOLD = 0.5
DEFAULT_PRESS_HOLD = 0.3
DEFAULT_NAVIGATE_HOLD = 0.5
DEFAULT_RESULT_DURATION = 2.0

DEFAULT_CLICK_ZOOM_SCALE = 1.5
DEFAULT_CLICK_ZOOM_DURATION = 1.4
DEFAULT_CLICK_ZOOM_LEAD = 0.2
DEFAULT_RESULT_ZOOM_SCALE = 1.35
DEFAULT_RESULT_SPOTLIGHT_EASE = 0.25
DEFAULT_ELEMENT_PADDING = 0.01
DEFAULT_RESULT_PADDING = 0.014

_MIN_EFFECT_SPAN = 1e-3
_TIME_PRECISION = 10_000
_RECT_DIGITS = 6
_STDERR_LIMIT = 65536
_HEX_COLOR_RE = re.compile(r"^#[0-9a-fA-F]{6}$")

_SCENARIO_KEYS = frozenset(
    {
        "version",
        "url",
        "viewport",
        "fps",
        "timeout",
        "leadIn",
        "tail",
        "canvas",
        "flyIn",
        "steps",
    }
)
_VIEWPORT_KEYS = frozenset({"width", "height"})
_CANVAS_KEYS = frozenset({"width", "height", "fps", "padding", "background", "radius"})
_FLY_IN_KEYS = frozenset({"start", "duration", "from", "tilt"})
_ZOOM_OPT_KEYS = frozenset({"scale", "ease", "lead", "duration"})
_SPOTLIGHT_OPT_KEYS = frozenset({"dim", "feather", "ease", "duration"})

_STEP_ALLOWED_KEYS: dict[str, frozenset[str]] = {
    "wait": frozenset({"action", "duration"}),
    "navigate": frozenset({"action", "url", "hold", "timeout"}),
    "click": frozenset({"action", "selector", "hold", "timeout", "zoom", "spotlight", "padding"}),
    "fill": frozenset(
        {"action", "selector", "text", "clear", "hold", "timeout", "zoom", "spotlight", "padding"}
    ),
    "hover": frozenset({"action", "selector", "hold", "timeout", "zoom", "spotlight", "padding"}),
    "press": frozenset(
        {"action", "key", "selector", "hold", "timeout", "zoom", "spotlight", "padding"}
    ),
    "result": frozenset(
        {"action", "selector", "duration", "timeout", "zoom", "spotlight", "padding", "scroll"}
    ),
}
_ALLOWED_ACTIONS = tuple(sorted(_STEP_ALLOWED_KEYS))
_ALLOWED_WEB_SCHEMES = frozenset({"http", "https"})
_DISALLOWED_URL_SCHEMES = frozenset(
    {"javascript", "data", "blob", "about", "chrome", "chrome-extension", "view-source", "ftp"}
)


def _type_name(value: Any) -> str:
    if value is None:
        return "null"
    return type(value).__name__


def _reject_nonfinite(token: str) -> Any:
    raise ValueError(f"non-finite JSON number {token!r} is not allowed")


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    obj: dict[str, Any] = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError(f"duplicate JSON key {key!r}")
        obj[key] = value
    return obj


def _require_dict(value: Any, name: str, allowed: frozenset[str]) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(f"{name} must be a JSON object, got {_type_name(value)}")
    unknown = sorted(set(value) - allowed)
    if unknown:
        keys = ", ".join(repr(k) for k in unknown)
        expected = ", ".join(sorted(allowed))
        raise ValueError(f"unknown key(s) in {name}: {keys} (allowed: {expected})")
    return value


def _require_bool(value: Any, name: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"{name} must be a boolean, got {_type_name(value)}")
    return value


def _require_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer, got {_type_name(value)}")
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


def _require_nonempty_string(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")
    if "\x00" in value:
        raise ValueError(f"{name} must not contain null bytes")
    return value


def _parse_dimension(raw: Any, name: str) -> int:
    dim = _require_int(raw, name)
    if dim < MIN_DIMENSION or dim > MAX_DIMENSION:
        raise ValueError(f"{name} must be between {MIN_DIMENSION} and {MAX_DIMENSION}, got {dim}")
    if dim % 2 != 0:
        raise ValueError(f"{name} must be even, got {dim}")
    return dim


def _floor_time(value: float) -> float:
    return math.floor(max(0.0, value) * _TIME_PRECISION) / _TIME_PRECISION


def _round_time(value: float) -> float:
    return round(max(0.0, value), 4)


def _resolve_target_url(raw: Any, base_dir: Path, name: str) -> str:
    text = _require_nonempty_string(raw, name).strip()
    parsed = urlparse(text)
    scheme = parsed.scheme.lower()

    if scheme in _ALLOWED_WEB_SCHEMES:
        if not parsed.hostname:
            raise ValueError(f"{name} must include a hostname: {text!r}")
        return text

    if scheme == "file":
        if parsed.netloc not in ("", "localhost"):
            raise ValueError(f"{name} file URL must point to a local file: {text!r}")
        local_path = Path(unquote(parsed.path)).resolve()
        if not local_path.exists():
            raise FileNotFoundError(f"{name} local file does not exist: {local_path}")
        if not local_path.is_file():
            raise ValueError(f"{name} local path is not a file: {local_path}")
        return local_path.as_uri()

    if scheme in _DISALLOWED_URL_SCHEMES or (scheme and len(scheme) > 1):
        raise ValueError(
            f"{name} uses unsupported URL scheme {scheme!r} "
            "(use http://, https://, file://, or a local file path)"
        )

    candidate = Path(text)
    if not candidate.is_absolute():
        candidate = (base_dir / candidate).resolve()
    else:
        candidate = candidate.resolve()
    if not candidate.exists():
        raise FileNotFoundError(f"{name} local file does not exist: {candidate} (from {text!r})")
    if not candidate.is_file():
        raise ValueError(f"{name} local path is not a file: {candidate}")
    return candidate.as_uri()


def _parse_viewport(raw: Any) -> dict[str, int]:
    obj = _require_dict(raw, "viewport", _VIEWPORT_KEYS)
    width = (
        _parse_dimension(obj["width"], "viewport.width")
        if "width" in obj
        else DEFAULT_VIEWPORT_WIDTH
    )
    height = (
        _parse_dimension(obj["height"], "viewport.height")
        if "height" in obj
        else DEFAULT_VIEWPORT_HEIGHT
    )
    return {"width": width, "height": height}


def _parse_canvas_config(raw: Any, default_fps: int) -> dict[str, Any]:
    obj = _require_dict(raw, "canvas", _CANVAS_KEYS)
    width = _parse_dimension(obj["width"], "canvas.width") if "width" in obj else DEFAULT_WIDTH
    height = _parse_dimension(obj["height"], "canvas.height") if "height" in obj else DEFAULT_HEIGHT

    if "fps" in obj:
        fps = _require_int(obj["fps"], "canvas.fps")
        if fps < MIN_FPS or fps > MAX_FPS:
            raise ValueError(f"canvas.fps must be between {MIN_FPS} and {MAX_FPS}, got {fps}")
    else:
        fps = default_fps

    padding = (
        _require_range(obj["padding"], "canvas.padding", lo=0.0, hi=MAX_PADDING)
        if "padding" in obj
        else DEFAULT_PADDING
    )

    if "background" in obj:
        bg_raw = obj["background"]
        if not isinstance(bg_raw, list) or len(bg_raw) != 2:
            raise ValueError(
                "canvas.background must be a 2-color hex list like ['#14283d', '#86aaa9']"
            )
        background: list[str] = []
        for idx, color in enumerate(bg_raw):
            if not isinstance(color, str) or not _HEX_COLOR_RE.match(color):
                raise ValueError(
                    f"canvas.background[{idx}] must be a 6-digit hex color like '#14283d', "
                    f"got {color!r}"
                )
            background.append(color.lower())
    else:
        background = list(DEFAULT_BACKGROUND)

    max_radius = min(width, height) / 2.0
    if "radius" in obj:
        raw_radius = obj["radius"]
        radius_val = _require_range(raw_radius, "canvas.radius", lo=0.0, hi=max_radius)
        radius: int | float = (
            raw_radius
            if isinstance(raw_radius, int) and not isinstance(raw_radius, bool)
            else radius_val
        )
    else:
        radius = DEFAULT_RADIUS

    return {
        "width": width,
        "height": height,
        "fps": fps,
        "padding": padding,
        "background": background,
        "radius": radius,
    }


def _parse_fly_in_config(raw: Any) -> dict[str, Any] | None:
    if raw is None:
        return None
    obj = _require_dict(raw, "flyIn", _FLY_IN_KEYS)
    if "duration" not in obj:
        raise ValueError("flyIn.duration is required")
    start = _require_range(obj["start"], "flyIn.start", lo=0.0) if "start" in obj else 0.0
    duration = _require_range(obj["duration"], "flyIn.duration", lo=0.0, lo_inclusive=False)

    if "from" in obj:
        side = obj["from"]
        if not isinstance(side, str) or side not in FLY_IN_SIDES:
            allowed = ", ".join(repr(s) for s in FLY_IN_SIDES)
            raise ValueError(f"flyIn.from must be one of {allowed}, got {side!r}")
    else:
        side = DEFAULT_FLY_IN_FROM

    tilt = (
        _require_range(obj["tilt"], "flyIn.tilt", lo=0.0, hi=MAX_FLY_IN_TILT)
        if "tilt" in obj
        else DEFAULT_FLY_IN_TILT
    )
    return {"start": start, "duration": duration, "from": side, "tilt": tilt}


def _parse_zoom_option(
    raw: Any,
    name: str,
    *,
    default_enabled: bool,
    default_scale: float,
    default_lead: float,
    default_duration: float | None,
) -> dict[str, Any] | None:
    if raw is None:
        if not default_enabled:
            return None
        return {
            "scale": default_scale,
            "ease": DEFAULT_EASE,
            "lead": default_lead,
            "duration": default_duration,
        }
    if isinstance(raw, bool):
        if not raw:
            return None
        return {
            "scale": default_scale,
            "ease": DEFAULT_EASE,
            "lead": default_lead,
            "duration": default_duration,
        }
    obj = _require_dict(raw, name, _ZOOM_OPT_KEYS)
    scale = (
        _require_range(obj["scale"], f"{name}.scale", lo=MIN_ZOOM_SCALE, hi=MAX_ZOOM_SCALE)
        if "scale" in obj
        else default_scale
    )
    ease = (
        _require_range(obj["ease"], f"{name}.ease", lo=0.0, hi=MAX_PAUSE)
        if "ease" in obj
        else DEFAULT_EASE
    )
    lead = (
        _require_range(obj["lead"], f"{name}.lead", lo=0.0, hi=10.0)
        if "lead" in obj
        else default_lead
    )
    duration = (
        _require_range(obj["duration"], f"{name}.duration", lo=0.0, hi=MAX_PAUSE, lo_inclusive=False)
        if "duration" in obj
        else default_duration
    )
    return {"scale": scale, "ease": ease, "lead": lead, "duration": duration}


def _parse_spotlight_option(
    raw: Any,
    name: str,
    *,
    default_enabled: bool,
) -> dict[str, Any] | None:
    if raw is None:
        if not default_enabled:
            return None
        return {
            "dim": DEFAULT_SPOTLIGHT_DIM,
            "feather": DEFAULT_SPOTLIGHT_FEATHER,
            "ease": DEFAULT_RESULT_SPOTLIGHT_EASE,
            "duration": None,
        }
    if isinstance(raw, bool):
        if not raw:
            return None
        return {
            "dim": DEFAULT_SPOTLIGHT_DIM,
            "feather": DEFAULT_SPOTLIGHT_FEATHER,
            "ease": DEFAULT_RESULT_SPOTLIGHT_EASE,
            "duration": None,
        }
    obj = _require_dict(raw, name, _SPOTLIGHT_OPT_KEYS)
    dim = (
        _require_range(obj["dim"], f"{name}.dim", lo=0.0, hi=1.0)
        if "dim" in obj
        else DEFAULT_SPOTLIGHT_DIM
    )
    feather = (
        _require_range(obj["feather"], f"{name}.feather", lo=0.0, hi=1.0)
        if "feather" in obj
        else DEFAULT_SPOTLIGHT_FEATHER
    )
    ease = (
        _require_range(obj["ease"], f"{name}.ease", lo=0.0, hi=MAX_PAUSE)
        if "ease" in obj
        else DEFAULT_RESULT_SPOTLIGHT_EASE
    )
    duration = (
        _require_range(obj["duration"], f"{name}.duration", lo=0.0, hi=MAX_PAUSE, lo_inclusive=False)
        if "duration" in obj
        else None
    )
    return {"dim": dim, "feather": feather, "ease": ease, "duration": duration}


def _parse_step(raw: Any, idx: int, base_dir: Path, default_timeout: float) -> dict[str, Any]:
    name = f"steps[{idx}]"
    if not isinstance(raw, dict):
        raise ValueError(f"{name} must be a JSON object, got {_type_name(raw)}")
    if "action" not in raw:
        raise ValueError(f"{name}.action is required")
    action = raw["action"]
    if not isinstance(action, str) or action not in _STEP_ALLOWED_KEYS:
        allowed = ", ".join(repr(a) for a in _ALLOWED_ACTIONS)
        raise ValueError(f"{name}.action must be one of {allowed}, got {action!r}")

    obj = _require_dict(raw, name, _STEP_ALLOWED_KEYS[action])

    if action == "wait":
        if "duration" not in obj:
            raise ValueError(f"{name}.duration is required")
        duration = _require_range(
            obj["duration"], f"{name}.duration", lo=0.0, hi=MAX_PAUSE, lo_inclusive=False
        )
        return {"action": "wait", "duration": duration}

    timeout = (
        _require_range(obj["timeout"], f"{name}.timeout", lo=0.0, hi=MAX_TIMEOUT, lo_inclusive=False)
        if "timeout" in obj
        else default_timeout
    )

    if action == "navigate":
        if "url" not in obj:
            raise ValueError(f"{name}.url is required")
        resolved_url = _resolve_target_url(obj["url"], base_dir, f"{name}.url")
        hold = (
            _require_range(obj["hold"], f"{name}.hold", lo=0.0, hi=MAX_PAUSE)
            if "hold" in obj
            else DEFAULT_NAVIGATE_HOLD
        )
        return {"action": "navigate", "url": resolved_url, "hold": hold, "timeout": timeout}

    if action == "press":
        if "key" not in obj:
            raise ValueError(f"{name}.key is required")
        key = _require_nonempty_string(obj["key"], f"{name}.key")
        selector = (
            _require_nonempty_string(obj["selector"], f"{name}.selector")
            if "selector" in obj
            else None
        )
        hold = (
            _require_range(obj["hold"], f"{name}.hold", lo=0.0, hi=MAX_PAUSE)
            if "hold" in obj
            else DEFAULT_PRESS_HOLD
        )
        padding = (
            _require_range(obj["padding"], f"{name}.padding", lo=0.0, hi=MAX_ELEMENT_PADDING)
            if "padding" in obj
            else DEFAULT_ELEMENT_PADDING
        )
        zoom = _parse_zoom_option(
            obj.get("zoom"),
            f"{name}.zoom",
            default_enabled=False,
            default_scale=DEFAULT_CLICK_ZOOM_SCALE,
            default_lead=DEFAULT_CLICK_ZOOM_LEAD,
            default_duration=DEFAULT_CLICK_ZOOM_DURATION,
        )
        spotlight = _parse_spotlight_option(
            obj.get("spotlight"),
            f"{name}.spotlight",
            default_enabled=False,
        )
        if selector is None and (zoom is not None or spotlight is not None):
            raise ValueError(f"{name} requires selector when zoom or spotlight is enabled")
        return {
            "action": "press",
            "key": key,
            "selector": selector,
            "hold": hold,
            "timeout": timeout,
            "padding": padding,
            "zoom": zoom,
            "spotlight": spotlight,
        }

    if "selector" not in obj:
        raise ValueError(f"{name}.selector is required")
    selector = _require_nonempty_string(obj["selector"], f"{name}.selector")

    if action == "result":
        duration = (
            _require_range(
                obj["duration"], f"{name}.duration", lo=0.0, hi=MAX_PAUSE, lo_inclusive=False
            )
            if "duration" in obj
            else DEFAULT_RESULT_DURATION
        )
        padding = (
            _require_range(obj["padding"], f"{name}.padding", lo=0.0, hi=MAX_ELEMENT_PADDING)
            if "padding" in obj
            else DEFAULT_RESULT_PADDING
        )
        scroll = _require_bool(obj["scroll"], f"{name}.scroll") if "scroll" in obj else False
        zoom = _parse_zoom_option(
            obj.get("zoom"),
            f"{name}.zoom",
            default_enabled=True,
            default_scale=DEFAULT_RESULT_ZOOM_SCALE,
            default_lead=0.0,
            default_duration=None,
        )
        spotlight = _parse_spotlight_option(
            obj.get("spotlight"),
            f"{name}.spotlight",
            default_enabled=True,
        )
        return {
            "action": "result",
            "selector": selector,
            "duration": duration,
            "timeout": timeout,
            "padding": padding,
            "scroll": scroll,
            "zoom": zoom,
            "spotlight": spotlight,
        }

    default_holds = {
        "click": DEFAULT_CLICK_HOLD,
        "fill": DEFAULT_FILL_HOLD,
        "hover": DEFAULT_HOVER_HOLD,
    }
    hold = (
        _require_range(obj["hold"], f"{name}.hold", lo=0.0, hi=MAX_PAUSE)
        if "hold" in obj
        else default_holds[action]
    )
    padding = (
        _require_range(obj["padding"], f"{name}.padding", lo=0.0, hi=MAX_ELEMENT_PADDING)
        if "padding" in obj
        else DEFAULT_ELEMENT_PADDING
    )
    zoom = _parse_zoom_option(
        obj.get("zoom"),
        f"{name}.zoom",
        default_enabled=(action in ("click", "fill")),
        default_scale=DEFAULT_CLICK_ZOOM_SCALE,
        default_lead=DEFAULT_CLICK_ZOOM_LEAD,
        default_duration=DEFAULT_CLICK_ZOOM_DURATION,
    )
    spotlight = _parse_spotlight_option(
        obj.get("spotlight"),
        f"{name}.spotlight",
        default_enabled=False,
    )

    step: dict[str, Any] = {
        "action": action,
        "selector": selector,
        "hold": hold,
        "timeout": timeout,
        "padding": padding,
        "zoom": zoom,
        "spotlight": spotlight,
    }
    if action == "fill":
        if "text" not in obj:
            raise ValueError(f"{name}.text is required")
        if not isinstance(obj["text"], str):
            raise ValueError(f"{name}.text must be a string, got {_type_name(obj['text'])}")
        if "\x00" in obj["text"]:
            raise ValueError(f"{name}.text must not contain null bytes")
        step["text"] = obj["text"]
        step["clear"] = _require_bool(obj["clear"], f"{name}.clear") if "clear" in obj else True
    return step


def load_scenario(path: Path) -> dict[str, Any]:
    """Load, validate, and normalize a declarative Stillloom capture recipe."""
    scenario_path = Path(path)
    if not scenario_path.exists():
        raise FileNotFoundError(f"capture scenario file not found: {scenario_path}")
    if not scenario_path.is_file():
        raise ValueError(f"capture scenario path is not a file: {scenario_path}")

    resolved_scenario = scenario_path.resolve(strict=True)
    text = resolved_scenario.read_text(encoding="utf-8")
    try:
        raw = json.loads(
            text,
            parse_constant=_reject_nonfinite,
            object_pairs_hook=_reject_duplicate_keys,
        )
    except json.JSONDecodeError as exc:
        raise ValueError(
            f"invalid JSON in {scenario_path}: {exc.msg} (line {exc.lineno}, column {exc.colno})"
        ) from exc

    root = _require_dict(raw, "scenario", _SCENARIO_KEYS)

    if "version" not in root:
        raise ValueError("scenario.version is required")
    version = _require_int(root["version"], "scenario.version")
    if version != CAPTURE_SCHEMA_VERSION:
        raise ValueError(
            f"unsupported scenario.version {version} (expected {CAPTURE_SCHEMA_VERSION})"
        )

    if "url" not in root:
        raise ValueError("scenario.url is required")
    target_url = _resolve_target_url(root["url"], resolved_scenario.parent, "scenario.url")

    viewport = _parse_viewport(root["viewport"]) if "viewport" in root else _parse_viewport({})

    if "fps" in root:
        fps = _require_int(root["fps"], "scenario.fps")
        if fps < MIN_FPS or fps > MAX_FPS:
            raise ValueError(f"scenario.fps must be between {MIN_FPS} and {MAX_FPS}, got {fps}")
    else:
        fps = DEFAULT_FPS

    timeout = (
        _require_range(root["timeout"], "scenario.timeout", lo=0.0, hi=MAX_TIMEOUT, lo_inclusive=False)
        if "timeout" in root
        else DEFAULT_TIMEOUT
    )
    lead_in = (
        _require_range(root["leadIn"], "scenario.leadIn", lo=0.0, hi=30.0)
        if "leadIn" in root
        else DEFAULT_LEAD_IN
    )
    tail = (
        _require_range(root["tail"], "scenario.tail", lo=0.0, hi=30.0)
        if "tail" in root
        else DEFAULT_TAIL
    )

    canvas = (
        _parse_canvas_config(root["canvas"], default_fps=fps)
        if "canvas" in root
        else _parse_canvas_config({}, default_fps=fps)
    )
    if "flyIn" in root:
        fly_in = _parse_fly_in_config(root["flyIn"])
    else:
        fly_in = {
            "start": 0.0,
            "duration": 0.85,
            "from": DEFAULT_FLY_IN_FROM,
            "tilt": DEFAULT_FLY_IN_TILT,
        }

    if "steps" not in root:
        raise ValueError("scenario.steps is required")
    steps_raw = root["steps"]
    if not isinstance(steps_raw, list) or not steps_raw:
        raise ValueError("scenario.steps must be a non-empty JSON array")

    steps = [
        _parse_step(entry, idx, resolved_scenario.parent, default_timeout=timeout)
        for idx, entry in enumerate(steps_raw)
    ]

    return {
        "version": version,
        "scenarioPath": str(resolved_scenario),
        "scenarioName": resolved_scenario.name,
        "url": target_url,
        "viewport": viewport,
        "fps": fps,
        "timeout": timeout,
        "leadIn": lead_in,
        "tail": tail,
        "canvas": canvas,
        "flyIn": fly_in,
        "steps": steps,
    }


def _normalize_clipped_box(
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    viewport_width: int,
    viewport_height: int,
) -> list[float]:
    nx = round(max(0.0, min(1.0, x0 / viewport_width)), _RECT_DIGITS)
    ny = round(max(0.0, min(1.0, y0 / viewport_height)), _RECT_DIGITS)
    nw = round(max(0.0, min(1.0 - nx, (x1 - x0) / viewport_width)), _RECT_DIGITS)
    nh = round(max(0.0, min(1.0 - ny, (y1 - y0) / viewport_height)), _RECT_DIGITS)

    if nx + nw > 1.0:
        nw = math.floor((1.0 - nx) * (10**_RECT_DIGITS)) / (10**_RECT_DIGITS)
    if ny + nh > 1.0:
        nh = math.floor((1.0 - ny) * (10**_RECT_DIGITS)) / (10**_RECT_DIGITS)

    if nw <= 0.0 or nh <= 0.0:
        raise ValueError("visible element region collapsed to zero area after viewport clipping")
    return [nx, ny, nw, nh]


def clip_rect_to_viewport(
    box: dict[str, Any] | None,
    viewport_width: int,
    viewport_height: int,
    *,
    padding: float = 0.0,
) -> dict[str, Any]:
    """Clip a DOM bounding box to the viewport and normalize to Stillloom [0, 1] space."""
    if viewport_width <= 0 or viewport_height <= 0:
        raise ValueError("viewport dimensions must be positive")
    if not isinstance(box, dict):
        raise ValueError("element has no visible bounding box")

    rx = _require_number(box.get("x"), "box.x")
    ry = _require_number(box.get("y"), "box.y")
    rw = _require_number(box.get("width"), "box.width")
    rh = _require_number(box.get("height"), "box.height")
    if rw <= 0.0 or rh <= 0.0:
        raise ValueError(f"element bounding box has non-positive size ({rw:g}x{rh:g})")

    rx0 = rx
    ry0 = ry
    rx1 = rx + rw
    ry1 = ry + rh

    vw = float(viewport_width)
    vh = float(viewport_height)

    cx0 = max(0.0, min(vw, rx0))
    cy0 = max(0.0, min(vh, ry0))
    cx1 = max(0.0, min(vw, rx1))
    cy1 = max(0.0, min(vh, ry1))

    if cx1 <= cx0 or cy1 <= cy0:
        raise ValueError(
            f"element box ({rx0:g}, {ry0:g}, {rw:g}, {rh:g}) lies completely outside "
            f"viewport {viewport_width}x{viewport_height}"
        )

    clipped = (cx0 > rx0) or (cy0 > ry0) or (cx1 < rx1) or (cy1 < ry1)
    rect = _normalize_clipped_box(cx0, cy0, cx1, cy1, viewport_width, viewport_height)

    pad_px = max(0.0, float(padding)) * min(vw, vh)
    px0 = max(0.0, cx0 - pad_px)
    py0 = max(0.0, cy0 - pad_px)
    px1 = min(vw, cx1 + pad_px)
    py1 = min(vh, cy1 + pad_px)
    padded_rect = _normalize_clipped_box(px0, py0, px1, py1, viewport_width, viewport_height)

    center_x = round(max(0.0, min(1.0, rect[0] + 0.5 * rect[2])), _RECT_DIGITS)
    center_y = round(max(0.0, min(1.0, rect[1] + 0.5 * rect[3])), _RECT_DIGITS)

    return {
        "rect": rect,
        "paddedRect": padded_rect,
        "center": [center_x, center_y],
        "clipped": clipped,
        "visibleCenterPx": (0.5 * (cx0 + cx1), 0.5 * (cy0 + cy1)),
    }


def _resolve_zooms(
    proposals: list[dict[str, Any]],
    max_duration: float,
) -> list[dict[str, Any]]:
    limit = _floor_time(max_duration)
    if limit <= _MIN_EFFECT_SPAN:
        return []

    cleaned: list[dict[str, Any]] = []
    for item in proposals:
        start = _round_time(max(0.0, min(limit, float(item["start"]))))
        end = _floor_time(min(limit, float(item["end"])))
        if end - start <= _MIN_EFFECT_SPAN:
            continue
        cleaned.append(
            {
                "start": start,
                "end": end,
                "scale": float(item["scale"]),
                "center": list(item["center"]),
                "ease": max(0.0, float(item["ease"])),
            }
        )

    cleaned.sort(key=lambda z: (z["start"], z["end"]))

    resolved: list[dict[str, Any]] = []
    for curr in cleaned:
        while resolved and curr["start"] < resolved[-1]["end"]:
            prev = resolved[-1]
            trimmed_end = _floor_time(min(prev["end"], curr["start"]))
            if trimmed_end - prev["start"] <= _MIN_EFFECT_SPAN:
                resolved.pop()
            else:
                prev["end"] = trimmed_end
                break
        resolved.append(curr)

    final_zooms: list[dict[str, Any]] = []
    for z in resolved:
        span = z["end"] - z["start"]
        if span <= _MIN_EFFECT_SPAN:
            continue
        ease = _floor_time(min(z["ease"], 0.5 * span))
        final_zooms.append(
            {
                "start": z["start"],
                "end": z["end"],
                "scale": round(z["scale"], 4),
                "center": z["center"],
                "ease": ease,
            }
        )
    return final_zooms


def _resolve_spotlights(
    proposals: list[dict[str, Any]],
    max_duration: float,
) -> list[dict[str, Any]]:
    limit = _floor_time(max_duration)
    if limit <= _MIN_EFFECT_SPAN:
        return []

    final_spots: list[dict[str, Any]] = []
    for sp in proposals:
        start = _round_time(max(0.0, min(limit, float(sp["start"]))))
        end = _floor_time(min(limit, float(sp["end"])))
        span = end - start
        if span <= _MIN_EFFECT_SPAN:
            continue
        ease = _floor_time(min(max(0.0, float(sp["ease"])), 0.5 * span))
        final_spots.append(
            {
                "start": start,
                "end": end,
                "rect": list(sp["rect"]),
                "dim": round(float(sp["dim"]), 4),
                "feather": round(float(sp["feather"]), 4),
                "ease": ease,
            }
        )
    return final_spots


def build_project(
    scenario: dict[str, Any],
    actions: list[dict[str, Any]],
    duration: float,
    *,
    source: str = "source.mp4",
) -> dict[str, Any]:
    """Compile a validated Stillloom v1 project dictionary from recorded actions."""
    total_duration = _require_range(duration, "duration", lo=0.0, lo_inclusive=False)
    limit = _floor_time(total_duration)

    fly_in_cfg = scenario.get("flyIn")
    fly_in: dict[str, Any] | None = None
    fly_end = 0.0
    if fly_in_cfg is not None:
        fly_start = _round_time(float(fly_in_cfg["start"]))
        if fly_start < limit - _MIN_EFFECT_SPAN:
            fly_dur = _floor_time(min(float(fly_in_cfg["duration"]), limit - fly_start))
            if fly_dur > _MIN_EFFECT_SPAN:
                fly_in = {
                    "start": fly_start,
                    "duration": fly_dur,
                    "from": fly_in_cfg["from"],
                    "tilt": fly_in_cfg["tilt"],
                }
                fly_end = fly_start + fly_dur

    zoom_proposals: list[dict[str, Any]] = []
    spotlight_proposals: list[dict[str, Any]] = []

    for entry in actions:
        t_start = float(entry["time"])
        t_end = float(entry["end"])
        step_span = max(t_end - t_start, _MIN_EFFECT_SPAN)

        zoom_cfg = entry.get("_zoom")
        if zoom_cfg is not None:
            lead = float(zoom_cfg["lead"])
            z_start = max(0.0, t_start - lead)
            if fly_in is not None and t_start >= fly_end:
                z_start = max(fly_end, z_start)
            z_dur = zoom_cfg.get("duration")
            if z_dur is not None:
                z_end = max(t_end, t_start + float(z_dur))
            else:
                z_end = t_start + step_span
            zoom_proposals.append(
                {
                    "start": z_start,
                    "end": z_end,
                    "scale": float(zoom_cfg["scale"]),
                    "center": list(entry["center"]),
                    "ease": float(zoom_cfg["ease"]),
                }
            )

        spot_cfg = entry.get("_spotlight")
        if spot_cfg is not None:
            s_dur = spot_cfg.get("duration")
            s_end = t_start + float(s_dur) if s_dur is not None else t_end
            spotlight_proposals.append(
                {
                    "start": t_start,
                    "end": s_end,
                    "rect": list(entry.get("_spotlightRect", entry["rect"])),
                    "dim": float(spot_cfg["dim"]),
                    "feather": float(spot_cfg["feather"]),
                    "ease": float(spot_cfg["ease"]),
                }
            )

    zooms = _resolve_zooms(zoom_proposals, total_duration)
    spotlights = _resolve_spotlights(spotlight_proposals, total_duration)

    return {
        "version": SCHEMA_VERSION,
        "source": source,
        "canvas": dict(scenario["canvas"]),
        "flyIn": fly_in,
        "zooms": zooms,
        "spotlights": spotlights,
    }


def _import_playwright() -> Any:
    try:
        from playwright.sync_api import sync_playwright
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "Playwright is required for browser capture. Install the optional capture "
            "dependency and Chromium browser (for example: "
            "pip install 'stillloom-video[capture]' && playwright install chromium)."
        ) from exc
    return sync_playwright


def _read_stderr_file(err_file: Any) -> str:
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


def _decode_png_frame(png_bytes: bytes, width: int, height: int) -> np.ndarray:
    buf = np.frombuffer(png_bytes, dtype=np.uint8)
    img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if img is None:
        raise RuntimeError("failed to decode captured browser frame PNG")
    if img.shape[1] != width or img.shape[0] != height:
        img = cv2.resize(img, (width, height), interpolation=cv2.INTER_AREA)
    return np.ascontiguousarray(img)


def _encode_source_mp4(
    frames: list[tuple[float, bytes]],
    output_path: Path,
    width: int,
    height: int,
    fps: int,
    duration: float,
) -> int:
    if not frames:
        raise RuntimeError("browser capture produced no video frames")

    ordered = sorted(frames, key=lambda item: item[0])
    total_frames = max(1, math.ceil(max(duration, 1.0 / fps) * fps))

    cmd = [
        "ffmpeg",
        "-nostdin",
        "-hide_banner",
        "-v",
        "error",
        "-xerror",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-s",
        f"{width}x{height}",
        "-r",
        str(fps),
        "-i",
        "pipe:0",
        "-an",
        "-c:v",
        "libx264",
        "-preset",
        "fast",
        "-crf",
        "18",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        "-f",
        "mp4",
        str(output_path),
    ]

    proc: subprocess.Popen[bytes] | None = None
    err_file = tempfile.TemporaryFile()
    try:
        try:
            proc = subprocess.Popen(
                cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL,
                stderr=err_file,
            )
        except FileNotFoundError as exc:
            raise RuntimeError("ffmpeg is not installed or not found on PATH") from exc

        assert proc.stdin is not None
        idx = 0
        current_bytes = _decode_png_frame(ordered[0][1], width, height).tobytes()
        pipe_error: OSError | None = None

        for frame_i in range(total_frames):
            t_i = frame_i / float(fps)
            advanced = False
            while idx + 1 < len(ordered) and ordered[idx + 1][0] <= t_i + 1e-6:
                idx += 1
                advanced = True
            if advanced:
                current_bytes = _decode_png_frame(ordered[idx][1], width, height).tobytes()
            try:
                proc.stdin.write(current_bytes)
            except (BrokenPipeError, OSError) as exc:
                pipe_error = exc
                break

        try:
            proc.stdin.close()
        except (BrokenPipeError, OSError) as exc:
            if pipe_error is None:
                pipe_error = exc

        rc = proc.wait()
        err_text = _read_stderr_file(err_file)
        if pipe_error is not None or rc != 0:
            detail = err_text or f"exit code {rc}"
            raise RuntimeError(f"ffmpeg failed encoding captured source video: {detail}")
    finally:
        if proc is not None and proc.stdin is not None and not proc.stdin.closed:
            try:
                proc.stdin.close()
            except OSError:
                pass
        _terminate_process(proc)
        err_file.close()

    return total_frames


def _navigate_page(page: Any, url: str, timeout_s: float) -> None:
    timeout_ms = max(1, int(round(timeout_s * 1000.0)))
    try:
        response = page.goto(url, wait_until="load", timeout=timeout_ms)
    except Exception as exc:
        raise RuntimeError(f"failed to load {url}: {exc}") from exc

    parsed = urlparse(url)
    if parsed.scheme in _ALLOWED_WEB_SCHEMES and response is not None and response.status >= 400:
        raise RuntimeError(f"navigation to {url} returned HTTP {response.status}")


def _capture_browser_session(
    scenario: dict[str, Any],
) -> tuple[list[tuple[float, bytes]], list[dict[str, Any]], float]:
    sync_playwright = _import_playwright()
    vw = scenario["viewport"]["width"]
    vh = scenario["viewport"]["height"]
    fps = scenario["fps"]

    frames: list[tuple[float, bytes]] = []
    actions: list[dict[str, Any]] = []
    recording_active = False
    t0 = 0.0

    def _snapshot(page_obj: Any) -> bytes:
        try:
            return bytes(page_obj.screenshot(type="png", animations="allow"))
        except Exception as exc:
            raise RuntimeError(f"failed to capture browser frame screenshot: {exc}") from exc

    def _aligned_time(raw_t: float) -> float:
        frame_idx = math.ceil(max(0.0, raw_t) * fps - 1e-9)
        return math.ceil((frame_idx / float(fps)) * _TIME_PRECISION) / _TIME_PRECISION

    with sync_playwright() as playwright:
        browser = None
        context = None
        cdp = None
        try:
            try:
                browser = playwright.chromium.launch(headless=True)
            except Exception as exc:
                raise RuntimeError(
                    "failed to launch headless Chromium via Playwright "
                    "(run `playwright install chromium` if browsers are not installed): "
                    f"{exc}"
                ) from exc

            context = browser.new_context(
                viewport={"width": vw, "height": vh},
                device_scale_factor=1,
            )
            page = context.new_page()
            _navigate_page(page, scenario["url"], scenario["timeout"])

            cdp = context.new_cdp_session(page)

            def _on_screencast_frame(params: dict[str, Any]) -> None:
                if recording_active:
                    rel_t = max(0.0, time.monotonic() - t0)
                    frames.append((rel_t, base64.b64decode(params["data"])))
                try:
                    cdp.send("Page.screencastFrameAck", {"sessionId": params["sessionId"]})
                except Exception:
                    pass

            cdp.on("Page.screencastFrame", _on_screencast_frame)

            initial_png = _snapshot(page)
            t0 = time.monotonic()
            frames.append((0.0, initial_png))
            recording_active = True
            cdp.send(
                "Page.startScreencast",
                {
                    "format": "png",
                    "maxWidth": vw,
                    "maxHeight": vh,
                    "everyNthFrame": 1,
                },
            )

            if scenario["leadIn"] > 0.0:
                page.wait_for_timeout(scenario["leadIn"] * 1000.0)

            action_index = 0
            for step_idx, step in enumerate(scenario["steps"]):
                kind = step["action"]

                if kind == "wait":
                    page.wait_for_timeout(step["duration"] * 1000.0)
                    continue

                if kind == "navigate":
                    _navigate_page(page, step["url"], step["timeout"])
                    frames.append((max(0.0, time.monotonic() - t0), _snapshot(page)))
                    if step["hold"] > 0.0:
                        page.wait_for_timeout(step["hold"] * 1000.0)
                    continue

                timeout_ms = max(1, int(round(step["timeout"] * 1000.0)))
                selector = step.get("selector")

                if kind == "press" and selector is None:
                    try:
                        page.keyboard.press(step["key"])
                    except Exception as exc:
                        raise RuntimeError(
                            f"step {step_idx} (press {step['key']!r}) failed: {exc}"
                        ) from exc
                    frames.append((max(0.0, time.monotonic() - t0), _snapshot(page)))
                    if step["hold"] > 0.0:
                        page.wait_for_timeout(step["hold"] * 1000.0)
                    continue

                assert selector is not None
                locator = page.locator(selector).first
                try:
                    locator.wait_for(state="visible", timeout=timeout_ms)
                except Exception as exc:
                    raise RuntimeError(
                        f"step {step_idx} ({kind}): selector {selector!r} did not become "
                        f"visible within {step['timeout']:g}s: {exc}"
                    ) from exc

                should_scroll = (kind in ("click", "fill", "hover", "press")) or bool(
                    step.get("scroll", False)
                )
                if should_scroll:
                    try:
                        locator.scroll_into_view_if_needed(timeout=timeout_ms)
                    except Exception as exc:
                        raise RuntimeError(
                            f"step {step_idx} ({kind}): failed scrolling {selector!r} into view: {exc}"
                        ) from exc

                visible_t = max(0.0, time.monotonic() - t0)

                try:
                    raw_box = locator.bounding_box(timeout=timeout_ms)
                except Exception as exc:
                    raise RuntimeError(
                        f"step {step_idx} ({kind}): failed measuring {selector!r}: {exc}"
                    ) from exc

                try:
                    geom = clip_rect_to_viewport(
                        raw_box,
                        vw,
                        vh,
                        padding=step["padding"],
                    )
                except ValueError as exc:
                    raise ValueError(
                        f"step {step_idx} ({kind}) selector {selector!r}: {exc}"
                    ) from exc

                if kind == "result":
                    frames.append((visible_t, _snapshot(page)))
                    t_start = _aligned_time(visible_t)
                    page.wait_for_timeout(step["duration"] * 1000.0)
                    t_end = _round_time(max(t_start + step["duration"], time.monotonic() - t0))
                else:
                    vis_cx, vis_cy = geom["visibleCenterPx"]
                    t_start = _round_time(max(0.0, time.monotonic() - t0))
                    try:
                        if kind == "click":
                            if geom["clipped"]:
                                assert raw_box is not None
                                locator.click(
                                    position={
                                        "x": vis_cx - float(raw_box["x"]),
                                        "y": vis_cy - float(raw_box["y"]),
                                    },
                                    timeout=timeout_ms,
                                )
                            else:
                                locator.click(timeout=timeout_ms)
                        elif kind == "fill":
                            if step["clear"]:
                                locator.fill(step["text"], timeout=timeout_ms)
                            else:
                                locator.click(timeout=timeout_ms)
                                page.keyboard.type(step["text"])
                        elif kind == "hover":
                            if geom["clipped"]:
                                assert raw_box is not None
                                locator.hover(
                                    position={
                                        "x": vis_cx - float(raw_box["x"]),
                                        "y": vis_cy - float(raw_box["y"]),
                                    },
                                    timeout=timeout_ms,
                                )
                            else:
                                locator.hover(timeout=timeout_ms)
                        elif kind == "press":
                            locator.press(step["key"], timeout=timeout_ms)
                    except Exception as exc:
                        raise RuntimeError(
                            f"step {step_idx} ({kind}) on {selector!r} failed: {exc}"
                        ) from exc

                    frames.append((max(0.0, time.monotonic() - t0), _snapshot(page)))
                    if step["hold"] > 0.0:
                        page.wait_for_timeout(step["hold"] * 1000.0)
                    t_end = _round_time(max(t_start, time.monotonic() - t0))

                actions.append(
                    {
                        "index": action_index,
                        "action": kind,
                        "selector": selector,
                        "time": t_start,
                        "end": t_end,
                        "rect": geom["rect"],
                        "center": geom["center"],
                        "clipped": geom["clipped"],
                        "_spotlightRect": geom["paddedRect"],
                        "_zoom": step["zoom"],
                        "_spotlight": step["spotlight"],
                    }
                )
                action_index += 1

            if scenario["tail"] > 0.0:
                page.wait_for_timeout(scenario["tail"] * 1000.0)

            end_t = max(1.0 / fps, time.monotonic() - t0)
            frames.append((end_t, _snapshot(page)))
            recording_active = False
            try:
                cdp.send("Page.stopScreencast")
            except Exception:
                pass
            return frames, actions, end_t
        finally:
            recording_active = False
            if cdp is not None:
                try:
                    cdp.send("Page.stopScreencast")
                except Exception:
                    pass
                try:
                    cdp.detach()
                except Exception:
                    pass
            if context is not None:
                try:
                    context.close()
                except Exception:
                    pass
            if browser is not None:
                try:
                    browser.close()
                except Exception:
                    pass


def _public_action_record(entry: dict[str, Any]) -> dict[str, Any]:
    return {
        "index": entry["index"],
        "action": entry["action"],
        "selector": entry["selector"],
        "time": entry["time"],
        "end": entry["end"],
        "rect": entry["rect"],
        "center": entry["center"],
        "clipped": entry["clipped"],
    }


def capture(scenario: Path, output: Path) -> dict[str, Any]:
    """Capture a declarative browser scenario into a new Stillloom project directory.

    Writes ``source.mp4``, ``actions.json``, and a validated Stillloom
    ``project.json`` into the new ``output`` directory. Fails cleanly without
    creating or modifying ``output`` if validation, browser automation, or
    encoding fails.
    """
    output_path = Path(output)
    if not str(output_path).strip():
        raise ValueError("output directory path must be non-empty")
    if output_path.exists() or output_path.is_symlink():
        raise FileExistsError(f"output directory already exists: {output_path}")

    parsed = load_scenario(Path(scenario))
    frames, raw_actions, recorded_duration = _capture_browser_session(parsed)

    output_parent = output_path.resolve().parent
    output_parent.mkdir(parents=True, exist_ok=True)
    staging_dir = Path(
        tempfile.mkdtemp(prefix=f".{output_path.name}.", suffix=".tmp", dir=output_parent)
    )
    published = False
    try:
        source_path = staging_dir / "source.mp4"
        _encode_source_mp4(
            frames=frames,
            output_path=source_path,
            width=parsed["viewport"]["width"],
            height=parsed["viewport"]["height"],
            fps=parsed["fps"],
            duration=recorded_duration,
        )

        media_info = probe(str(source_path))
        actual_duration = float(media_info["duration"])
        max_time = _floor_time(actual_duration)

        public_actions: list[dict[str, Any]] = []
        for entry in raw_actions:
            entry["time"] = _round_time(min(float(entry["time"]), max_time))
            entry["end"] = _floor_time(min(max(float(entry["end"]), entry["time"]), max_time))
            public_actions.append(_public_action_record(entry))

        actions_payload = {
            "version": CAPTURE_SCHEMA_VERSION,
            "scenario": parsed["scenarioName"],
            "url": parsed["url"],
            "source": "source.mp4",
            "viewport": dict(parsed["viewport"]),
            "fps": parsed["fps"],
            "duration": actual_duration,
            "actions": public_actions,
        }
        actions_path = staging_dir / "actions.json"
        actions_path.write_text(json.dumps(actions_payload, indent=2) + "\n", encoding="utf-8")

        project_data = build_project(
            parsed,
            raw_actions,
            actual_duration,
            source="source.mp4",
        )
        project_path = staging_dir / "project.json"
        project_path.write_text(json.dumps(project_data, indent=2) + "\n", encoding="utf-8")

        validated_project = load_project(project_path)
        validate_duration(validated_project, actual_duration)

        if output_path.exists() or output_path.is_symlink():
            raise FileExistsError(f"output directory already exists: {output_path}")
        os.rename(staging_dir, output_path)
        published = True
    finally:
        if not published:
            shutil.rmtree(staging_dir, ignore_errors=True)

    resolved_out = output_path.resolve()
    return {
        "output": str(resolved_out),
        "source": str((resolved_out / "source.mp4").resolve()),
        "actions": str((resolved_out / "actions.json").resolve()),
        "project": str((resolved_out / "project.json").resolve()),
        "media": media_info,
        "viewport": dict(parsed["viewport"]),
        "action_count": len(public_actions),
        "zoom_count": len(project_data["zooms"]),
        "spotlight_count": len(project_data["spotlights"]),
    }
