"""Validated JSON project loading and timeline checks."""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any

SCHEMA_VERSION = 1

MIN_DIMENSION = 64
MAX_DIMENSION = 7680
MIN_FPS = 1
MAX_FPS = 120
MAX_PADDING = 0.4

DEFAULT_WIDTH = 1280
DEFAULT_HEIGHT = 720
DEFAULT_FPS = 30
DEFAULT_PADDING = 0.065
DEFAULT_BACKGROUND = ("#14283d", "#86aaa9")
DEFAULT_RADIUS = 16

FLY_IN_SIDES = ("left", "right", "bottom")
DEFAULT_FLY_IN_FROM = "left"
DEFAULT_FLY_IN_TILT = 24.0
MAX_FLY_IN_TILT = 65.0

MIN_ZOOM_SCALE = 1.0
MAX_ZOOM_SCALE = 8.0
DEFAULT_EASE = 0.35

DEFAULT_SPOTLIGHT_DIM = 0.64
DEFAULT_SPOTLIGHT_FEATHER = 0.016

_ROOT_KEYS = frozenset({"version", "source", "canvas", "flyIn", "zooms", "spotlights", "overlays", "cursor", "loupes", "poses"})
_CANVAS_KEYS = frozenset({"width", "height", "fps", "padding", "background", "radius", "fit", "frame", "windowAspect"})
_FLY_IN_KEYS = frozenset({"start", "duration", "from", "tilt"})
_ZOOM_KEYS = frozenset({"start", "end", "scale", "center", "ease", "keyframes"})
_SPOTLIGHT_KEYS = frozenset({"start", "end", "rect", "dim", "feather", "ease", "keyframes"})

_HEX_COLOR_RE = re.compile(r"^#[0-9a-fA-F]{6}$")
_EPS = 1e-12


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


def _require_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer, got {_type_name(value)}")
    return value


def _require_number(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number, got {_type_name(value)}")
    try:
        number = float(value)
    except OverflowError as error:
        raise ValueError(f"{name} exceeds the finite numeric range") from error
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


def _parse_source(raw: Any, project_path: Path) -> str:
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError("source must be a non-empty file path string")
    if "\x00" in raw:
        raise ValueError("source path must not contain null bytes")
    source_path = (project_path.resolve().parent / raw).resolve()
    if not source_path.exists():
        raise ValueError(f"source file does not exist: {source_path} (from {raw!r})")
    if not source_path.is_file():
        raise ValueError(f"source path is not a file: {source_path}")
    return str(source_path)


def _parse_dimension(raw: Any, name: str) -> int:
    dim = _require_int(raw, name)
    if dim < MIN_DIMENSION or dim > MAX_DIMENSION:
        raise ValueError(
            f"{name} must be between {MIN_DIMENSION} and {MAX_DIMENSION}, got {dim}"
        )
    if dim % 2 != 0:
        raise ValueError(f"{name} must be even, got {dim}")
    return dim


def _parse_background(raw: Any) -> list[str]:
    if not isinstance(raw, list) or len(raw) != 2:
        raise ValueError(
            "canvas.background must be a 2-color hex list like ['#14283d', '#86aaa9']"
        )
    colors: list[str] = []
    for idx, color in enumerate(raw):
        if not isinstance(color, str) or not _HEX_COLOR_RE.match(color):
            raise ValueError(
                f"canvas.background[{idx}] must be a 6-digit hex color like '#14283d', got {color!r}"
            )
        colors.append(color.lower())
    return colors


def _parse_canvas(raw: Any) -> dict[str, Any]:
    obj = _require_dict(raw, "canvas", _CANVAS_KEYS)
    width = _parse_dimension(obj["width"], "canvas.width") if "width" in obj else DEFAULT_WIDTH
    height = _parse_dimension(obj["height"], "canvas.height") if "height" in obj else DEFAULT_HEIGHT

    if "fps" in obj:
        fps = _require_int(obj["fps"], "canvas.fps")
        if fps < MIN_FPS or fps > MAX_FPS:
            raise ValueError(f"canvas.fps must be between {MIN_FPS} and {MAX_FPS}, got {fps}")
    else:
        fps = DEFAULT_FPS

    if "padding" in obj:
        padding = _require_range(
            obj["padding"],
            "canvas.padding",
            lo=0.0,
            hi=MAX_PADDING,
        )
    else:
        padding = DEFAULT_PADDING

    background = _parse_background(obj["background"]) if "background" in obj else list(DEFAULT_BACKGROUND)

    frame = obj.get("frame", "plain")
    if frame not in ("plain", "browser", "device"):
        raise ValueError("canvas.frame must be plain, browser or device")
    fit = obj.get("fit", "contain")
    if fit not in ("contain", "cover"):
        raise ValueError("canvas.fit must be contain or cover")

    max_radius = min(width, height) / 2.0
    if "radius" in obj:
        raw_radius = obj["radius"]
        radius_val = _require_range(raw_radius, "canvas.radius", lo=0.0, hi=max_radius)
        radius: int | float = raw_radius if isinstance(raw_radius, int) and not isinstance(raw_radius, bool) else radius_val
    else:
        radius = DEFAULT_RADIUS

    return {
        "width": width,
        "height": height,
        "fps": fps,
        "padding": padding,
        "background": background,
        "radius": radius,
        "fit": fit,
        "frame": frame,
        **({"windowAspect": _require_range(obj["windowAspect"], "canvas.windowAspect",
                                         lo=.05, hi=20)} if "windowAspect" in obj else {}),
    }


def _parse_fly_in(raw: Any) -> dict[str, Any] | None:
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

    return {
        "start": start,
        "duration": duration,
        "from": side,
        "tilt": tilt,
    }


def _parse_time_interval(obj: dict[str, Any], name: str) -> tuple[float, float, float]:
    if "start" not in obj:
        raise ValueError(f"{name}.start is required")
    if "end" not in obj:
        raise ValueError(f"{name}.end is required")
    start = _require_range(obj["start"], f"{name}.start", lo=0.0)
    end = _require_number(obj["end"], f"{name}.end")
    if end <= start:
        raise ValueError(
            f"{name}.end ({end:g}) must be greater than {name}.start ({start:g})"
        )
    return start, end, end - start


def _parse_ease(obj: dict[str, Any], span: float, name: str) -> float:
    max_ease = span / 2.0
    if "ease" not in obj:
        return min(DEFAULT_EASE, max_ease)
    ease = _require_number(obj["ease"], f"{name}.ease")
    if ease < 0.0:
        raise ValueError(f"{name}.ease must be >= 0, got {ease:g}")
    if ease > max_ease + _EPS:
        raise ValueError(
            f"{name}.ease ({ease:g}s) must be <= half the interval span ({max_ease:g}s)"
        )
    return min(ease, max_ease)


def _parse_keys(obj, name, field, initial, start, end):
    """A cue begins at its base target and can subsequently follow new targets."""
    raw = obj.get("keyframes", [])
    if not isinstance(raw, list):
        raise ValueError(f"{name}.keyframes must be an array")
    keys = []
    previous = start
    for index, item in enumerate(raw):
        label = f"{name}.keyframes[{index}]"
        item = _require_dict(item, label, frozenset({"at", field}))
        at = _require_range(item.get("at"), f"{label}.at", lo=previous, lo_inclusive=False, hi=end)
        values = item.get(field)
        if not isinstance(values, list) or len(values) != len(initial):
            raise ValueError(f"{label}.{field} requires {len(initial)} coordinates")
        coords = [_require_range(v, f"{label}.{field}", lo=0, hi=1) for v in values]
        if field == "rect":
            x, y, w, h = coords
            if min(w, h) <= 0 or x + w > 1 + _EPS or y + h > 1 + _EPS:
                raise ValueError(f"{label}.rect must have positive area and stay inside the source")
        keys.append({"at": at, field: coords})
        previous = at
    return keys


def _parse_zooms(raw: Any) -> list[dict[str, Any]]:
    if not isinstance(raw, list):
        raise ValueError(f"zooms must be a JSON array, got {_type_name(raw)}")

    parsed: list[tuple[int, dict[str, Any]]] = []
    for idx, entry in enumerate(raw):
        name = f"zooms[{idx}]"
        obj = _require_dict(entry, name, _ZOOM_KEYS)
        start, end, span = _parse_time_interval(obj, name)

        if "scale" not in obj:
            raise ValueError(f"{name}.scale is required")
        scale = _require_range(
            obj["scale"],
            f"{name}.scale",
            lo=MIN_ZOOM_SCALE,
            hi=MAX_ZOOM_SCALE,
        )

        if "center" not in obj:
            raise ValueError(f"{name}.center is required")
        center_raw = obj["center"]
        if not isinstance(center_raw, list) or len(center_raw) != 2:
            raise ValueError(f"{name}.center must be a 2-element [x, y] array")
        cx = _require_range(center_raw[0], f"{name}.center[0]", lo=0.0, hi=1.0)
        cy = _require_range(center_raw[1], f"{name}.center[1]", lo=0.0, hi=1.0)

        ease = _parse_ease(obj, span, name)
        parsed.append(
            (
                idx,
                {
                    "start": start,
                    "end": end,
                    "scale": scale,
                    "center": [cx, cy],
                    "keyframes": _parse_keys(obj, name, "center", [cx, cy], start, end),
                    "ease": ease,
                },
            )
        )

    ordered = sorted(parsed, key=lambda pair: (pair[1]["start"], pair[1]["end"]))
    for (prev_idx, prev), (curr_idx, curr) in zip(ordered, ordered[1:]):
        if curr["start"] < prev["end"]:
            raise ValueError(
                f"zooms[{prev_idx}] ([{prev['start']:g}, {prev['end']:g})) "
                f"overlaps zooms[{curr_idx}] ([{curr['start']:g}, {curr['end']:g}))"
            )

    return [zoom for _, zoom in ordered]


def _parse_spotlights(raw: Any) -> list[dict[str, Any]]:
    if not isinstance(raw, list):
        raise ValueError(f"spotlights must be a JSON array, got {_type_name(raw)}")

    spotlights: list[dict[str, Any]] = []
    for idx, entry in enumerate(raw):
        name = f"spotlights[{idx}]"
        obj = _require_dict(entry, name, _SPOTLIGHT_KEYS)
        start, end, span = _parse_time_interval(obj, name)

        if "rect" not in obj:
            raise ValueError(f"{name}.rect is required")
        rect_raw = obj["rect"]
        if not isinstance(rect_raw, list) or len(rect_raw) != 4:
            raise ValueError(f"{name}.rect must be a 4-element [x, y, w, h] array")

        x = _require_range(rect_raw[0], f"{name}.rect[0] (x)", lo=0.0, hi=1.0)
        y = _require_range(rect_raw[1], f"{name}.rect[1] (y)", lo=0.0, hi=1.0)
        w = _require_range(rect_raw[2], f"{name}.rect[2] (w)", lo=0.0, hi=1.0, lo_inclusive=False)
        h = _require_range(rect_raw[3], f"{name}.rect[3] (h)", lo=0.0, hi=1.0, lo_inclusive=False)

        if x + w > 1.0 + _EPS:
            raise ValueError(
                f"{name}.rect exceeds horizontal bounds: x + w = {x + w:g} > 1"
            )
        if y + h > 1.0 + _EPS:
            raise ValueError(
                f"{name}.rect exceeds vertical bounds: y + h = {y + h:g} > 1"
            )
        w = min(w, 1.0 - x)
        h = min(h, 1.0 - y)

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
        ease = _parse_ease(obj, span, name)

        spotlights.append(
            {
                "start": start,
                "end": end,
                "rect": [x, y, w, h],
                "keyframes": _parse_keys(obj, name, "rect", [x, y, w, h], start, end),
                "dim": dim,
                "feather": feather,
                "ease": ease,
            }
        )

    return spotlights


def _point(raw, label):
    if not isinstance(raw, list) or len(raw) != 2:
        raise ValueError(f"{label} must be [x, y]")
    return [_require_range(v, label, lo=0, hi=1) for v in raw]


def _parse_cursor(raw):
    if raw is None:
        return None
    obj = _require_dict(raw, "cursor", frozenset({"start", "end", "size", "keyframes"}))
    start, end, _ = _parse_time_interval(obj, "cursor")
    keys = obj.get("keyframes")
    if not isinstance(keys, list) or not keys:
        raise ValueError("cursor.keyframes requires at least one point")
    result = []
    for idx, key in enumerate(keys):
        label = f"cursor.keyframes[{idx}]"
        key = _require_dict(key, label, frozenset({"at", "point", "click"}))
        at = _require_range(key.get("at"), label + ".at", lo=start, hi=end)
        if result and at <= result[-1]["at"]:
            raise ValueError(f"{label}.at must increase")
        click = key.get("click", False)
        if not isinstance(click, bool):
            raise ValueError(f"{label}.click must be a boolean")
        result.append({"at": at, "point": _point(key.get("point"), label + ".point"), "click": click})
    return {"start": start, "end": end, "keyframes": result,
            "size": _require_range(obj.get("size", .045), "cursor.size", lo=.005, hi=.25)}


def _parse_loupes(raw):
    if not isinstance(raw, list):
        raise ValueError("loupes must be an array")
    cues = []
    for idx, cue in enumerate(raw):
        label = f"loupes[{idx}]"
        cue = _require_dict(cue, label, frozenset({"start", "end", "center", "scale", "radius"}))
        start, end, _ = _parse_time_interval(cue, label)
        cues.append({"start": start, "end": end, "center": _point(cue.get("center"), label + ".center"),
                     "radius": _require_range(cue.get("radius", .15), label + ".radius", lo=.01, hi=.5),
                     "scale": _require_range(cue.get("scale", 2), label + ".scale", lo=1, hi=8)})
    return cues


def _parse_poses(raw):
    if not isinstance(raw, list):
        raise ValueError("poses must be an array")
    props = {"x": (0, -2, 2), "y": (0, -2, 2), "pitch": (0, -75, 75),
             "yaw": (0, -75, 75), "roll": (0, -180, 180),
             "scale": (1, .05, 8), "opacity": (1, 0, 1)}
    keys = []
    for idx, key in enumerate(raw):
        label = f"poses[{idx}]"
        key = _require_dict(key, label, frozenset({"at", *props}))
        at = _require_range(key.get("at"), label + ".at", lo=0)
        if keys and at <= keys[-1]["at"]:
            raise ValueError(f"{label}.at must increase")
        values = {k: _require_range(key.get(k, default), label + "." + k, lo=lo, hi=hi)
                  for k, (default, lo, hi) in props.items()}
        keys.append({"at": at, **values})
    return keys


def load_project(path: Path) -> dict[str, Any]:
    """Load, validate, and normalize a Stillloom JSON project file."""
    project_path = Path(path)
    text = project_path.read_text(encoding="utf-8")
    try:
        raw = json.loads(
            text,
            parse_constant=_reject_nonfinite,
            object_pairs_hook=_reject_duplicate_keys,
        )
    except json.JSONDecodeError as exc:
        raise ValueError(
            f"invalid JSON in {project_path}: {exc.msg} (line {exc.lineno}, column {exc.colno})"
        ) from exc

    root = _require_dict(raw, "project", _ROOT_KEYS)

    if "version" not in root:
        raise ValueError("project.version is required")
    version = _require_int(root["version"], "project.version")
    if version != SCHEMA_VERSION:
        raise ValueError(f"unsupported project.version {version} (expected {SCHEMA_VERSION})")

    if "source" not in root:
        raise ValueError("project.source is required")
    source = _parse_source(root["source"], project_path)

    canvas = _parse_canvas(root["canvas"]) if "canvas" in root else _parse_canvas({})
    fly_in = _parse_fly_in(root["flyIn"]) if "flyIn" in root else None
    zooms = _parse_zooms(root["zooms"]) if "zooms" in root else []
    spotlights = _parse_spotlights(root["spotlights"]) if "spotlights" in root else []

    overlays = []
    if "overlays" in root:
        from .overlays import parse_overlays
        overlays = parse_overlays(root["overlays"])
    return {
        "version": version,
        "source": source,
        "canvas": canvas,
        "flyIn": fly_in,
        "zooms": zooms,
        "spotlights": spotlights,
        "overlays": overlays,
        "cursor": _parse_cursor(root.get("cursor")),
        "loupes": _parse_loupes(root.get("loupes", [])),
        "poses": _parse_poses(root.get("poses", [])),
    }


def validate_duration(project: dict[str, Any], duration: float) -> None:
    """Ensure all timeline effects fit within the half-open source range [0, duration)."""
    total = _require_range(duration, "source duration", lo=0.0, lo_inclusive=False)

    fly_in = project.get("flyIn")
    if fly_in is not None:
        fly_start = _require_range(fly_in["start"], "flyIn.start", lo=0.0)
        fly_dur = _require_range(fly_in["duration"], "flyIn.duration", lo=0.0, lo_inclusive=False)
        fly_end = fly_start + fly_dur
        if fly_end > total + _EPS:
            raise ValueError(
                f"flyIn ends at {fly_end:g}s, past source duration {total:g}s"
            )

    if project.get("poses") and project["poses"][-1]["at"] > total + _EPS:
        raise ValueError("last pose is past the source duration")
    if project.get("cursor") and project["cursor"]["end"] > total + _EPS:
        raise ValueError("cursor ends past the source duration")

    for group in ("zooms", "spotlights", "overlays", "loupes"):
        for idx, effect in enumerate(project.get(group, [])):
            end = _require_number(effect["end"], f"{group}[{idx}].end")
            if end > total + _EPS:
                raise ValueError(f"{group}[{idx}] ends at {end:g}s, past source duration {total:g}s")


def source_plate(project: dict[str, Any], media: dict[str, Any]) -> dict[str, Any]:
    """Display raw source pixels at the timeline frame rate, without edit layers."""
    return {"version": 1, "source": project["source"],
            "canvas": {"width": media["width"] + media["width"] % 2,
                       "height": media["height"] + media["height"] % 2,
                       "fps": project["canvas"]["fps"], "radius": 0, "padding": 0,
                       "background": ["#000000", "#000000"]}}
