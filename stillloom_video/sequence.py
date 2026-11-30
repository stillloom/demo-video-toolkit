"""Multi-scene launch movie assembly for Stillloom videos.

Assembles an ordered sequence of named scenes—each referencing either a local
video file or an existing Stillloom JSON project—into a single normalized
H.264/AAC MP4 with trims, speed changes, last-frame holds, and optional
narration and music audio overlays.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import re
import statistics
import subprocess
import tempfile
from typing import Any

from .media import render
from .project import load_project, validate_duration

SCHEMA_VERSION = 1

MIN_DIMENSION = 64
MAX_DIMENSION = 7680
MIN_FPS = 1
MAX_FPS = 120

DEFAULT_WIDTH = 1280
DEFAULT_HEIGHT = 720
DEFAULT_FPS = 30
DEFAULT_FIT = "contain"
DEFAULT_BACKGROUND = "#000000"
FIT_MODES = ("contain", "cover")

MIN_SAMPLE_RATE = 8000
MAX_SAMPLE_RATE = 192000
DEFAULT_SAMPLE_RATE = 48000
DEFAULT_CHANNELS = 2
ALLOWED_CHANNELS = (1, 2)

MIN_SPEED = 0.25
MAX_SPEED = 8.0
DEFAULT_SPEED = 1.0
MAX_HOLD_LAST = 300.0
MAX_GAIN = 8.0
DEFAULT_GAIN = 1.0

_ROOT_KEYS = frozenset({"version", "canvas", "audio", "scenes"})
_CANVAS_KEYS = frozenset({"width", "height", "fps", "fit", "background"})
_AUDIO_KEYS = frozenset({"sampleRate", "channels", "narration", "music"})
_OVERLAY_KEYS = frozenset(
    {"source", "gain", "start", "trimStart", "trimEnd", "loop", "fadeIn", "fadeOut"}
)
_SCENE_KEYS = frozenset(
    {"name", "file", "project", "trimStart", "trimEnd", "speed", "holdLast", "gain", "fit", "transition"}
)

_HEX_COLOR_RE = re.compile(r"^#[0-9a-fA-F]{6}$")
_HMS_RE = re.compile(r"^(?P<h>\d+):(?P<m>\d{2}):(?P<s>\d+(?:\.\d+)?)$")
_EPS = 1e-6
_OFFSET_EPS = 1e-3
_PROTOCOL_WHITELIST = "file"


@dataclass(frozen=True)
class _VideoMediaInfo:
    path: str
    width: int
    height: int
    duration: float
    has_audio: bool
    video_index: int
    audio_index: int | None
    video_start: float
    audio_start: float | None


@dataclass(frozen=True)
class _AudioMediaInfo:
    path: str
    duration: float
    audio_index: int
    sample_rate: int | None
    channels: int | None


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


def _require_bool(value: Any, name: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"{name} must be a boolean, got {_type_name(value)}")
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


def _parse_dimension(raw: Any, name: str) -> int:
    dim = _require_int(raw, name)
    if dim < MIN_DIMENSION or dim > MAX_DIMENSION:
        raise ValueError(
            f"{name} must be between {MIN_DIMENSION} and {MAX_DIMENSION}, got {dim}"
        )
    if dim % 2 != 0:
        raise ValueError(f"{name} must be even, got {dim}")
    return dim


def _parse_fit(raw: Any, name: str) -> str:
    if not isinstance(raw, str) or raw not in FIT_MODES:
        allowed = ", ".join(repr(mode) for mode in FIT_MODES)
        raise ValueError(f"{name} must be one of {allowed}, got {raw!r}")
    return raw


def _parse_hex_color(raw: Any, name: str) -> str:
    if not isinstance(raw, str) or not _HEX_COLOR_RE.match(raw):
        raise ValueError(f"{name} must be a 6-digit hex color like '#000000', got {raw!r}")
    return raw.lower()


def _parse_local_file(raw: Any, base_dir: Path, name: str) -> str:
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError(f"{name} must be a non-empty file path string")
    if "\x00" in raw:
        raise ValueError(f"{name} must not contain null bytes")
    resolved = (base_dir / raw).resolve()
    if not resolved.exists():
        raise ValueError(f"{name} file does not exist: {resolved} (from {raw!r})")
    if not resolved.is_file():
        raise ValueError(f"{name} path is not a file: {resolved}")
    return str(resolved)


def _parse_trim_bounds(obj: dict[str, Any], name: str) -> tuple[float, float | None]:
    trim_start = (
        _require_range(obj["trimStart"], f"{name}.trimStart", lo=0.0)
        if "trimStart" in obj and obj["trimStart"] is not None
        else 0.0
    )
    trim_end: float | None
    if "trimEnd" in obj and obj["trimEnd"] is not None:
        trim_end = _require_number(obj["trimEnd"], f"{name}.trimEnd")
        if trim_end <= trim_start:
            raise ValueError(
                f"{name}.trimEnd ({trim_end:g}) must be greater than "
                f"{name}.trimStart ({trim_start:g})"
            )
    else:
        trim_end = None
    return trim_start, trim_end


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
    fit = _parse_fit(obj["fit"], "canvas.fit") if "fit" in obj else DEFAULT_FIT
    background = (
        _parse_hex_color(obj["background"], "canvas.background")
        if "background" in obj
        else DEFAULT_BACKGROUND
    )
    return {
        "width": width,
        "height": height,
        "fps": fps,
        "fit": fit,
        "background": background,
    }


def _parse_overlay(raw: Any, base_dir: Path, name: str) -> dict[str, Any] | None:
    if raw is None:
        return None
    obj = _require_dict(raw, name, _OVERLAY_KEYS)
    if "source" not in obj:
        raise ValueError(f"{name}.source is required")
    source = _parse_local_file(obj["source"], base_dir, f"{name}.source")
    gain = (
        _require_range(obj["gain"], f"{name}.gain", lo=0.0, hi=MAX_GAIN)
        if "gain" in obj
        else DEFAULT_GAIN
    )
    start = (
        _require_range(obj["start"], f"{name}.start", lo=0.0)
        if "start" in obj
        else 0.0
    )
    trim_start, trim_end = _parse_trim_bounds(obj, name)
    loop = _require_bool(obj["loop"], f"{name}.loop") if "loop" in obj else False
    fade_in = (
        _require_range(obj["fadeIn"], f"{name}.fadeIn", lo=0.0)
        if "fadeIn" in obj
        else 0.0
    )
    fade_out = (
        _require_range(obj["fadeOut"], f"{name}.fadeOut", lo=0.0)
        if "fadeOut" in obj
        else 0.0
    )
    return {
        "source": source,
        "gain": gain,
        "start": start,
        "trimStart": trim_start,
        "trimEnd": trim_end,
        "loop": loop,
        "fadeIn": fade_in,
        "fadeOut": fade_out,
    }


def _parse_audio(raw: Any, base_dir: Path) -> dict[str, Any]:
    if raw is None:
        obj: dict[str, Any] = {}
    else:
        obj = _require_dict(raw, "audio", _AUDIO_KEYS)

    if "sampleRate" in obj:
        sample_rate = _require_int(obj["sampleRate"], "audio.sampleRate")
        if sample_rate < MIN_SAMPLE_RATE or sample_rate > MAX_SAMPLE_RATE:
            raise ValueError(
                f"audio.sampleRate must be between {MIN_SAMPLE_RATE} and "
                f"{MAX_SAMPLE_RATE}, got {sample_rate}"
            )
    else:
        sample_rate = DEFAULT_SAMPLE_RATE

    if "channels" in obj:
        channels = _require_int(obj["channels"], "audio.channels")
        if channels not in ALLOWED_CHANNELS:
            raise ValueError(f"audio.channels must be 1 or 2, got {channels}")
    else:
        channels = DEFAULT_CHANNELS

    narration = (
        _parse_overlay(obj["narration"], base_dir, "audio.narration")
        if "narration" in obj
        else None
    )
    music = (
        _parse_overlay(obj["music"], base_dir, "audio.music")
        if "music" in obj
        else None
    )
    return {
        "sampleRate": sample_rate,
        "channels": channels,
        "narration": narration,
        "music": music,
    }


def _parse_scene_name(raw: Any, idx: int) -> str:
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError(f"scenes[{idx}].name must be a non-empty string")
    if any(ord(ch) < 32 for ch in raw):
        raise ValueError(f"scenes[{idx}].name must not contain control characters")
    return raw.strip()


def _parse_scenes(raw: Any, base_dir: Path, default_fit: str) -> list[dict[str, Any]]:
    if not isinstance(raw, list):
        raise ValueError(f"scenes must be a JSON array, got {_type_name(raw)}")
    if not raw:
        raise ValueError("scenes must contain at least one scene")

    seen_names: set[str] = set()
    scenes: list[dict[str, Any]] = []
    for idx, entry in enumerate(raw):
        label = f"scenes[{idx}]"
        obj = _require_dict(entry, label, _SCENE_KEYS)
        if "name" not in obj:
            raise ValueError(f"{label}.name is required")
        scene_name = _parse_scene_name(obj["name"], idx)
        if scene_name in seen_names:
            raise ValueError(f"duplicate scene name {scene_name!r}")
        seen_names.add(scene_name)

        has_file = "file" in obj and obj["file"] is not None
        has_project = "project" in obj and obj["project"] is not None
        if has_file == has_project:
            raise ValueError(
                f"{label} ({scene_name!r}) must specify exactly one of 'file' or 'project'"
            )

        file_path: str | None = None
        project_path: str | None = None
        if has_file:
            file_path = _parse_local_file(obj["file"], base_dir, f"{label}.file")
        else:
            project_path = _parse_local_file(obj["project"], base_dir, f"{label}.project")
            try:
                load_project(Path(project_path))
            except ValueError as exc:
                raise ValueError(f"{label} ({scene_name!r}) invalid project: {exc}") from exc

        trim_start, trim_end = _parse_trim_bounds(obj, f"{label} ({scene_name!r})")
        speed = (
            _require_range(
                obj["speed"],
                f"{label}.speed",
                lo=MIN_SPEED,
                hi=MAX_SPEED,
            )
            if "speed" in obj
            else DEFAULT_SPEED
        )
        hold_last = (
            _require_range(
                obj["holdLast"],
                f"{label}.holdLast",
                lo=0.0,
                hi=MAX_HOLD_LAST,
            )
            if "holdLast" in obj
            else 0.0
        )
        gain = (
            _require_range(obj["gain"], f"{label}.gain", lo=0.0, hi=MAX_GAIN)
            if "gain" in obj
            else DEFAULT_GAIN
        )
        fit = _parse_fit(obj["fit"], f"{label}.fit") if "fit" in obj else default_fit

        transition = None
        if "transition" in obj:
            trans = _require_dict(obj["transition"], label + ".transition", frozenset({"type", "duration"}))
            if idx == 0:
                raise ValueError("a transition belongs on the incoming scene, after the first scene")
            if trans.get("type") not in ("fade", "wipeleft", "wiperight", "slideleft", "slideright",
                                        "smoothup", "circleopen", "dissolve", "fadeblack"):
                raise ValueError(f"{label}.transition.type is unsupported")
            transition = {"type": trans["type"], "duration": _require_range(
                trans.get("duration"), label + ".transition.duration", lo=0, lo_inclusive=False)}

        scenes.append(
            {
                "name": scene_name,
                "file": file_path,
                "project": project_path,
                "trimStart": trim_start,
                "trimEnd": trim_end,
                "speed": speed,
                "holdLast": hold_last,
                "transition": transition,
                "gain": gain,
                "fit": fit,
            }
        )

    return scenes


def load_sequence(path: Path) -> dict[str, Any]:
    """Load, validate, and normalize a Stillloom multi-scene sequence JSON file."""
    seq_path = Path(path)
    text = seq_path.read_text(encoding="utf-8")
    try:
        raw = json.loads(
            text,
            parse_constant=_reject_nonfinite,
            object_pairs_hook=_reject_duplicate_keys,
        )
    except json.JSONDecodeError as exc:
        raise ValueError(
            f"invalid JSON in {seq_path}: {exc.msg} (line {exc.lineno}, column {exc.colno})"
        ) from exc

    root = _require_dict(raw, "sequence", _ROOT_KEYS)
    if "version" not in root:
        raise ValueError("sequence.version is required")
    version = _require_int(root["version"], "sequence.version")
    if version != SCHEMA_VERSION:
        raise ValueError(f"unsupported sequence.version {version} (expected {SCHEMA_VERSION})")

    base_dir = seq_path.resolve().parent
    canvas = _parse_canvas(root["canvas"]) if "canvas" in root else _parse_canvas({})
    audio = _parse_audio(root["audio"], base_dir) if "audio" in root else _parse_audio({}, base_dir)

    if "scenes" not in root:
        raise ValueError("sequence.scenes is required")
    scenes = _parse_scenes(root["scenes"], base_dir, canvas["fit"])

    return {
        "version": version,
        "canvas": canvas,
        "audio": audio,
        "scenes": scenes,
    }


def _run_ffprobe(args: list[str], source: str) -> dict[str, Any]:
    cmd = ["ffprobe", "-v", "error", "-protocol_whitelist", _PROTOCOL_WHITELIST, *args]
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
        raise RuntimeError(f"ffprobe failed for {source}: {detail}")

    try:
        payload = json.loads(completed.stdout)
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"ffprobe returned invalid JSON for {source}") from exc

    if not isinstance(payload, dict):
        raise RuntimeError(f"ffprobe returned unexpected output for {source}")
    return payload


def _parse_fraction(value: Any, sep: str) -> tuple[int, int] | None:
    if not isinstance(value, str) or sep not in value:
        return None
    left, right = value.split(sep, 1)
    try:
        num = int(left.strip())
        den = int(right.strip())
    except ValueError:
        return None
    if num <= 0 or den <= 0:
        return None
    return num, den


def _parse_float(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        num = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(num):
        return None
    return num


def _parse_positive_float(value: Any) -> float | None:
    num = _parse_float(value)
    if num is None or num <= 0.0:
        return None
    return num


def _parse_hms_duration(value: Any) -> float | None:
    if not isinstance(value, str):
        return _parse_positive_float(value)
    text = value.strip()
    match = _HMS_RE.match(text)
    if match:
        total = (
            int(match.group("h")) * 3600.0
            + int(match.group("m")) * 60.0
            + float(match.group("s"))
        )
        return total if math.isfinite(total) and total > 0.0 else None
    return _parse_positive_float(text)


def _parse_rotation(stream: dict[str, Any]) -> float:
    for item in stream.get("side_data_list") or ():
        if isinstance(item, dict) and "rotation" in item:
            rot = _parse_float(item["rotation"])
            if rot is not None:
                return rot
    tags = stream.get("tags")
    if isinstance(tags, dict):
        for key, value in tags.items():
            if isinstance(key, str) and key.lower() == "rotate":
                rot = _parse_float(value)
                if rot is not None:
                    return rot
    return 0.0


def _display_dimensions(stream: dict[str, Any], source: str) -> tuple[int, int]:
    try:
        raw_w = int(stream["width"])
        raw_h = int(stream["height"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"missing video dimensions in {source}") from exc

    if raw_w <= 0 or raw_h <= 0:
        raise ValueError(f"invalid video dimensions {raw_w}x{raw_h} in {source}")

    sar = _parse_fraction(stream.get("sample_aspect_ratio"), ":") or (1, 1)
    rotation = _parse_rotation(stream)
    transposed = abs((abs(rotation) % 180.0) - 90.0) < 1.0

    if transposed:
        w, h = raw_h, raw_w
        sar_num, sar_den = sar[1], sar[0]
    else:
        w, h = raw_w, raw_h
        sar_num, sar_den = sar

    if sar_num > sar_den:
        disp_w = max(1, int(round(w * sar_num / sar_den)))
        disp_h = h
    elif sar_num < sar_den:
        disp_w = w
        disp_h = max(1, int(round(h * sar_den / sar_num)))
    else:
        disp_w, disp_h = w, h

    return disp_w, disp_h


def _duration_from_ts(stream: dict[str, Any]) -> float | None:
    dur_ts = stream.get("duration_ts")
    if isinstance(dur_ts, bool) or dur_ts is None:
        return None
    try:
        ts_val = int(dur_ts)
    except (TypeError, ValueError):
        return None
    if ts_val <= 0:
        return None
    tb = _parse_fraction(stream.get("time_base"), "/")
    if tb is None:
        return None
    dur = ts_val * tb[0] / tb[1]
    return dur if math.isfinite(dur) and dur > 0.0 else None


def _duration_from_tags(stream: dict[str, Any]) -> float | None:
    tags = stream.get("tags")
    if not isinstance(tags, dict):
        return None
    for key, value in tags.items():
        if isinstance(key, str):
            low = key.lower()
            if low == "duration" or low.startswith("duration-"):
                dur = _parse_hms_duration(value)
                if dur is not None:
                    return dur
    return None


def _duration_from_packets(
    path: str, stream_index: int, stream: dict[str, Any]
) -> float | None:
    payload = _run_ffprobe(
        [
            "-select_streams",
            str(stream_index),
            "-show_entries",
            "packet=pts_time,dts_time,duration_time",
            "-of",
            "json",
            "--",
            path,
        ],
        path,
    )
    packets = payload.get("packets")
    if not isinstance(packets, list) or not packets:
        return None

    times: list[float] = []
    max_end: float | None = None
    for pkt in packets:
        if not isinstance(pkt, dict):
            continue
        t = _parse_float(pkt.get("pts_time"))
        if t is None:
            t = _parse_float(pkt.get("dts_time"))
        if t is None:
            continue
        times.append(t)
        d = _parse_positive_float(pkt.get("duration_time"))
        if d is not None:
            end = t + d
            if max_end is None or end > max_end:
                max_end = end

    if not times:
        return None

    min_t = min(times)
    max_t = max(times)
    if max_end is None or max_end <= max_t:
        frame_dur: float | None = None
        if len(times) >= 2:
            ordered = sorted(times)
            deltas = [b - a for a, b in zip(ordered, ordered[1:]) if b > a]
            if deltas:
                frame_dur = statistics.median(deltas)
        if frame_dur is None:
            for rate_key in ("r_frame_rate", "avg_frame_rate"):
                rate = _parse_fraction(stream.get(rate_key), "/")
                if rate is not None:
                    frame_dur = rate[1] / rate[0]
                    break
        if frame_dur is not None and frame_dur > 0.0:
            est_end = max_t + frame_dur
            if max_end is None or est_end > max_end:
                max_end = est_end

    if max_end is None:
        return None
    total = max_end - min_t
    return total if math.isfinite(total) and total > 0.0 else None


def _stream_duration(path: str, stream: dict[str, Any], fmt: dict[str, Any]) -> float:
    for candidate in (
        _duration_from_ts(stream),
        _parse_positive_float(stream.get("duration")),
        _duration_from_tags(stream),
    ):
        if candidate is not None:
            return candidate

    pkt_dur = _duration_from_packets(path, int(stream["index"]), stream)
    if pkt_dur is not None:
        return pkt_dur

    fmt_dur = _parse_positive_float(fmt.get("duration"))
    if fmt_dur is not None:
        return fmt_dur

    raise ValueError(f"could not determine stream duration for {path}")


def _probe_raw(path: str) -> tuple[str, dict[str, Any]]:
    source_path = Path(path)
    if not source_path.exists():
        raise FileNotFoundError(f"media file not found: {path}")
    if not source_path.is_file():
        raise ValueError(f"media path is not a file: {path}")
    resolved = str(source_path.resolve(strict=True))
    data = _run_ffprobe(
        ["-show_format", "-show_streams", "-of", "json", "--", resolved],
        resolved,
    )
    return resolved, data


def _find_streams(
    data: dict[str, Any], resolved: str
) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    streams = data.get("streams")
    if not isinstance(streams, list):
        raise RuntimeError(f"ffprobe returned no streams list for {resolved}")

    video_stream: dict[str, Any] | None = None
    audio_stream: dict[str, Any] | None = None
    for stream in streams:
        if not isinstance(stream, dict):
            continue
        codec_type = stream.get("codec_type")
        if codec_type == "video" and video_stream is None:
            disposition = stream.get("disposition")
            attached = isinstance(disposition, dict) and bool(disposition.get("attached_pic"))
            if not attached:
                video_stream = stream
        elif codec_type == "audio" and audio_stream is None:
            audio_stream = stream
    return video_stream, audio_stream


def _probe_video(path: str) -> _VideoMediaInfo:
    resolved, data = _probe_raw(path)
    video_stream, audio_stream = _find_streams(data, resolved)
    if video_stream is None:
        raise ValueError(f"no video stream found in {resolved}")
    if "index" not in video_stream:
        raise RuntimeError(f"video stream missing index in {resolved}")

    video_index = int(video_stream["index"])
    audio_index = (
        int(audio_stream["index"])
        if audio_stream is not None and "index" in audio_stream
        else None
    )
    width, height = _display_dimensions(video_stream, resolved)
    fmt = data.get("format") if isinstance(data.get("format"), dict) else {}
    duration = _stream_duration(resolved, video_stream, fmt)

    video_start = _parse_float(video_stream.get("start_time"))
    if video_start is None:
        video_start = 0.0
    audio_start = (
        _parse_float(audio_stream.get("start_time")) if audio_stream is not None else None
    )
    return _VideoMediaInfo(
        path=resolved,
        width=width,
        height=height,
        duration=duration,
        has_audio=audio_index is not None,
        video_index=video_index,
        audio_index=audio_index,
        video_start=video_start,
        audio_start=audio_start,
    )


def _probe_audio(path: str) -> _AudioMediaInfo:
    resolved, data = _probe_raw(path)
    _, audio_stream = _find_streams(data, resolved)
    if audio_stream is None:
        raise ValueError(f"no audio stream found in {resolved}")
    if "index" not in audio_stream:
        raise RuntimeError(f"audio stream missing index in {resolved}")

    audio_index = int(audio_stream["index"])
    fmt = data.get("format") if isinstance(data.get("format"), dict) else {}
    duration = _stream_duration(resolved, audio_stream, fmt)

    sr_raw = audio_stream.get("sample_rate")
    sample_rate: int | None = None
    if sr_raw is not None:
        try:
            sr_val = int(sr_raw)
            if sr_val > 0:
                sample_rate = sr_val
        except (TypeError, ValueError):
            sample_rate = None

    ch_raw = audio_stream.get("channels")
    channels: int | None = None
    if ch_raw is not None and not isinstance(ch_raw, bool):
        try:
            ch_val = int(ch_raw)
            if ch_val > 0:
                channels = ch_val
        except (TypeError, ValueError):
            channels = None

    return _AudioMediaInfo(
        path=resolved,
        duration=duration,
        audio_index=audio_index,
        sample_rate=sample_rate,
        channels=channels,
    )


def _validate_output_path(output: Path, protected_inputs: set[Path]) -> Path:
    output_path = Path(output)
    if not str(output_path).strip():
        raise ValueError("output path must be non-empty")
    if "\x00" in str(output_path):
        raise ValueError("output path must not contain null bytes")
    if output_path.suffix.lower() != ".mp4":
        raise ValueError("sequence output must end in .mp4")
    if output_path.exists() and output_path.is_dir():
        raise ValueError(f"output path is a directory: {output_path}")

    output_resolved = output_path.resolve()
    for protected in protected_inputs:
        if output_resolved == protected:
            raise ValueError(f"output path must not overwrite input file: {output_path}")
        for candidate in (output_path, output_resolved):
            if candidate.exists() and protected.exists():
                try:
                    if os.path.samefile(candidate, protected):
                        raise ValueError(
                            f"output path must not overwrite input file: {output_path}"
                        )
                except OSError:
                    pass

    return output_path


def _atempo_filters(speed: float) -> list[str]:
    filters: list[str] = []
    rem = speed
    while rem < 0.5:
        filters.append("atempo=0.5")
        rem /= 0.5
    while rem > 2.0:
        filters.append("atempo=2.0")
        rem /= 2.0
    if abs(rem - 1.0) > 1e-9:
        filters.append(f"atempo={rem:.9f}")
    return filters


def _spatial_filters(
    disp_w: int,
    disp_h: int,
    out_w: int,
    out_h: int,
    fit: str,
    background: str,
) -> list[str]:
    if fit == "contain":
        scale_factor = min(out_w / disp_w, out_h / disp_h)
        scaled_w = max(1, min(out_w, int(round(disp_w * scale_factor))))
        scaled_h = max(1, min(out_h, int(round(disp_h * scale_factor))))
        parts = [f"scale={scaled_w}:{scaled_h}:flags=lanczos", "setsar=1"]
        if scaled_w != out_w or scaled_h != out_h:
            pad_x = (out_w - scaled_w) // 2
            pad_y = (out_h - scaled_h) // 2
            hex_color = background.lstrip("#")
            parts.append(f"pad={out_w}:{out_h}:{pad_x}:{pad_y}:color=0x{hex_color}")
        return parts

    # fit == "cover"
    scale_factor = max(out_w / disp_w, out_h / disp_h)
    scaled_w = max(out_w, int(round(disp_w * scale_factor)))
    scaled_h = max(out_h, int(round(disp_h * scale_factor)))
    parts = [f"scale={scaled_w}:{scaled_h}:flags=lanczos", "setsar=1"]
    if scaled_w != out_w or scaled_h != out_h:
        crop_x = (scaled_w - out_w) // 2
        crop_y = (scaled_h - out_h) // 2
        parts.append(f"crop={out_w}:{out_h}:{crop_x}:{crop_y}")
    return parts


def _build_scene_video_filter(
    input_idx: int,
    media: _VideoMediaInfo,
    *,
    trim_start: float,
    trim_end: float | None,
    speed: float,
    played_frames: int,
    hold_frames: int,
    out_w: int,
    out_h: int,
    fps: int,
    fit: str,
    background: str,
    out_label: str,
) -> str:
    total_frames = played_frames + hold_frames
    chain: list[str] = ["setpts=PTS-STARTPTS"]

    if trim_end is not None:
        chain.append(f"trim=start={trim_start:.6f}:end={trim_end:.6f}")
        chain.append("setpts=PTS-STARTPTS")
    elif trim_start > 0.0:
        chain.append(f"trim=start={trim_start:.6f}")
        chain.append("setpts=PTS-STARTPTS")

    if abs(speed - 1.0) > 1e-9:
        chain.append(f"setpts=PTS/{speed:.9f}")

    chain.append(f"fps={fps}:start_time=0:eof_action=pass")
    chain.append(f"trim=end_frame={played_frames}")
    chain.extend(_spatial_filters(media.width, media.height, out_w, out_h, fit, background))
    chain.append("format=yuv420p")
    # Clone the last frame enough to cover holdLast plus a small cushion for rounding.
    chain.append(f"tpad=stop_mode=clone:stop={hold_frames + 4}")
    chain.append(f"trim=end_frame={total_frames}")
    chain.append(f"setpts=N/({fps}*TB)")
    return f"[{input_idx}:{media.video_index}]{','.join(chain)}[{out_label}]"


def _build_scene_audio_filter(
    input_idx: int,
    media: _VideoMediaInfo,
    *,
    trim_start: float,
    trim_end: float,
    speed: float,
    gain: float,
    played_samples: int,
    scene_samples: int,
    sample_rate: int,
    channel_layout: str,
    out_label: str,
) -> str:
    if not media.has_audio or media.audio_index is None or gain <= 0.0:
        return (
            f"anullsrc=r={sample_rate}:cl={channel_layout},"
            f"atrim=end_sample={scene_samples},asetpts=PTS-STARTPTS[{out_label}]"
        )

    a_start = media.audio_start if media.audio_start is not None else media.video_start
    offset = a_start - media.video_start
    chain: list[str] = ["asetpts=PTS-STARTPTS"]
    if offset < -_OFFSET_EPS:
        chain.append(f"atrim=start={-offset:.6f}")
        chain.append("asetpts=PTS-STARTPTS")
    elif offset > _OFFSET_EPS:
        delay_ms = round(offset * 1000.0)
        if delay_ms > 0:
            chain.append(f"adelay={delay_ms}:all=1")
            chain.append("asetpts=PTS-STARTPTS")

    # Pad before trimming so clips whose audio ends slightly before video never fail.
    chain.append("apad")
    chain.append(f"atrim=start={trim_start:.6f}:end={trim_end:.6f}")
    chain.append("asetpts=PTS-STARTPTS")
    chain.extend(_atempo_filters(speed))
    if abs(gain - 1.0) > 1e-9:
        chain.append(f"volume={gain:.9f}")

    chain.append(f"aresample={sample_rate}")
    chain.append(
        f"aformat=sample_fmts=fltp:sample_rates={sample_rate}:channel_layouts={channel_layout}"
    )
    chain.append(f"atrim=end_sample={played_samples}")
    chain.append("apad")
    chain.append(f"atrim=end_sample={scene_samples}")
    chain.append("asetpts=PTS-STARTPTS")
    return f"[{input_idx}:{media.audio_index}]{','.join(chain)}[{out_label}]"


def _build_overlay_audio_filter(
    input_idx: int,
    media: _AudioMediaInfo,
    overlay: dict[str, Any],
    *,
    total_movie_dur: float,
    total_movie_samples: int,
    sample_rate: int,
    channel_layout: str,
    out_label: str,
) -> str:
    trim_start = overlay["trimStart"]
    trim_end = overlay["trimEnd"]
    start = overlay["start"]
    gain = overlay["gain"]
    loop = overlay["loop"]
    fade_in = overlay["fadeIn"]
    fade_out = overlay["fadeOut"]

    resolved_end = trim_end if trim_end is not None else media.duration
    raw_seg_dur = resolved_end - trim_start
    available_window = total_movie_dur - start
    effective_dur = available_window if loop else min(raw_seg_dur, available_window)

    chain: list[str] = ["asetpts=PTS-STARTPTS"]
    if trim_end is not None:
        chain.append(f"atrim=start={trim_start:.6f}:end={trim_end:.6f}")
        chain.append("asetpts=PTS-STARTPTS")
    elif trim_start > 0.0:
        chain.append(f"atrim=start={trim_start:.6f}")
        chain.append("asetpts=PTS-STARTPTS")

    chain.append(f"aresample={sample_rate}")
    chain.append(
        f"aformat=sample_fmts=fltp:sample_rates={sample_rate}:channel_layouts={channel_layout}"
    )

    if loop and raw_seg_dur < available_window:
        loop_count = max(1, math.ceil(available_window / raw_seg_dur))
        loop_size = max(1, math.ceil(raw_seg_dur * sample_rate) + sample_rate)
        chain.append(f"aloop=loop={loop_count}:size={loop_size}")

    chain.append(f"atrim=end={available_window:.9f}")
    chain.append("asetpts=PTS-STARTPTS")

    if fade_in > 0.0:
        chain.append(f"afade=t=in:st=0:d={fade_in:.6f}")
    if fade_out > 0.0:
        fade_out_start = max(0.0, effective_dur - fade_out)
        chain.append(f"afade=t=out:st={fade_out_start:.6f}:d={fade_out:.6f}")

    if abs(gain - 1.0) > 1e-9:
        chain.append(f"volume={gain:.9f}")

    if start > _EPS:
        delay_ms = round(start * 1000.0)
        if delay_ms > 0:
            chain.append(f"adelay={delay_ms}:all=1")

    chain.append("apad")
    chain.append(f"atrim=end_sample={total_movie_samples}")
    chain.append("asetpts=PTS-STARTPTS")
    return f"[{input_idx}:{media.audio_index}]{','.join(chain)}[{out_label}]"


def _run_ffmpeg(cmd: list[str]) -> None:
    try:
        completed = subprocess.run(
            cmd,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            check=False,
        )
    except FileNotFoundError as exc:
        raise RuntimeError("ffmpeg is not installed or not found on PATH") from exc

    if completed.returncode != 0:
        detail = completed.stderr.strip() or f"exit code {completed.returncode}"
        raise RuntimeError(f"ffmpeg assembly failed: {detail}")


def _verify_output(
    path: Path,
    *,
    expected_width: int,
    expected_height: int,
    expected_fps: int,
    expected_frames: int,
    expected_duration: float,
    expected_has_audio: bool,
    expected_sample_rate: int,
    expected_channels: int,
) -> tuple[int, float]:
    if not path.exists() or not path.is_file():
        raise RuntimeError(f"assembled output file was not created: {path}")
    if path.stat().st_size <= 0:
        raise RuntimeError(f"assembled output file is empty: {path}")

    resolved, data = _probe_raw(str(path))
    video_stream, audio_stream = _find_streams(data, resolved)
    if video_stream is None:
        raise RuntimeError(f"assembled output contains no video stream: {resolved}")

    width, height = _display_dimensions(video_stream, resolved)
    if width != expected_width or height != expected_height:
        raise RuntimeError(
            f"assembled output dimensions {width}x{height} do not match "
            f"expected {expected_width}x{expected_height}"
        )

    fmt = data.get("format") if isinstance(data.get("format"), dict) else {}
    video_duration = _stream_duration(resolved, video_stream, fmt)
    video_tol = max(2.0 / expected_fps, 0.05)
    if abs(video_duration - expected_duration) > video_tol:
        raise RuntimeError(
            f"assembled video duration {video_duration:.3f}s does not match "
            f"expected {expected_duration:.3f}s"
        )

    nb_frames_raw = video_stream.get("nb_frames")
    verified_frames = expected_frames
    if nb_frames_raw is not None:
        try:
            nb_frames = int(nb_frames_raw)
        except (TypeError, ValueError):
            nb_frames = -1
        if nb_frames <= 0:
            raise RuntimeError(f"assembled output has invalid frame count: {nb_frames_raw!r}")
        if abs(nb_frames - expected_frames) > 1:
            raise RuntimeError(
                f"assembled video frame count {nb_frames} does not match "
                f"expected {expected_frames}"
            )
        verified_frames = nb_frames

    if expected_has_audio:
        if audio_stream is None:
            raise RuntimeError("assembled output is missing expected audio stream")
        sr = int(audio_stream["sample_rate"]) if audio_stream.get("sample_rate") else None
        ch = int(audio_stream["channels"]) if audio_stream.get("channels") else None
        if sr != expected_sample_rate:
            raise RuntimeError(
                f"assembled audio sample rate {sr} does not match expected {expected_sample_rate}"
            )
        if ch != expected_channels:
            raise RuntimeError(
                f"assembled audio channels {ch} does not match expected {expected_channels}"
            )
        audio_duration = _stream_duration(resolved, audio_stream, fmt)
        audio_tol = max(0.15, 2.0 / expected_fps)
        if abs(audio_duration - expected_duration) > audio_tol:
            raise RuntimeError(
                f"assembled audio duration {audio_duration:.3f}s does not match "
                f"expected {expected_duration:.3f}s"
            )
    else:
        if audio_stream is not None:
            raise RuntimeError("assembled output unexpectedly contains an audio stream")

    return verified_frames, video_duration


def _validate_scene_timing(
    scene: dict[str, Any], clip_duration: float, fps: int
) -> tuple[float, float, int, int]:
    name = scene["name"]
    trim_start = scene["trimStart"]
    trim_end = scene["trimEnd"]
    speed = scene["speed"]
    hold_last = scene["holdLast"]

    if trim_start >= clip_duration - _EPS:
        raise ValueError(
            f"scene {name!r} trimStart ({trim_start:g}s) is at or past "
            f"clip duration ({clip_duration:g}s)"
        )
    if trim_end is not None and trim_end > clip_duration + _EPS:
        raise ValueError(
            f"scene {name!r} trimEnd ({trim_end:g}s) exceeds "
            f"clip duration ({clip_duration:g}s)"
        )

    effective_end = min(trim_end, clip_duration) if trim_end is not None else clip_duration
    seg_dur = effective_end - trim_start
    played_dur = seg_dur / speed
    min_frame_dur = 1.0 / fps
    if played_dur < min_frame_dur - 1e-9:
        raise ValueError(
            f"scene {name!r} duration after trim and speed ({played_dur:g}s) "
            f"is shorter than one frame at {fps} fps ({min_frame_dur:g}s)"
        )

    played_frames = max(1, round(played_dur * fps))
    hold_frames = round(hold_last * fps)
    return trim_start, effective_end, played_frames, hold_frames


def assemble(sequence: Path, output: Path) -> dict[str, Any]:
    """Assemble a multi-scene JSON sequence into a verified H.264/AAC MP4."""
    sequence_path = Path(sequence)
    spec = load_sequence(sequence_path)
    canvas = spec["canvas"]
    audio_cfg = spec["audio"]
    scenes = spec["scenes"]

    out_w: int = canvas["width"]
    out_h: int = canvas["height"]
    fps: int = canvas["fps"]
    background: str = canvas["background"]
    sample_rate: int = audio_cfg["sampleRate"]
    channels: int = audio_cfg["channels"]
    channel_layout = "mono" if channels == 1 else "stereo"

    # Collect every referenced input path so output can never overwrite any input.
    protected_inputs: set[Path] = {sequence_path.resolve()}
    loaded_projects: dict[str, dict[str, Any]] = {}
    for scene in scenes:
        if scene["file"] is not None:
            protected_inputs.add(Path(scene["file"]).resolve())
        else:
            proj_path_str = scene["project"]
            assert proj_path_str is not None
            proj_path = Path(proj_path_str).resolve()
            protected_inputs.add(proj_path)
            if proj_path_str not in loaded_projects:
                proj_dict = load_project(proj_path)
                loaded_projects[proj_path_str] = proj_dict
                protected_inputs.add(Path(proj_dict["source"]).resolve())

    for overlay_key in ("narration", "music"):
        overlay = audio_cfg[overlay_key]
        if overlay is not None:
            protected_inputs.add(Path(overlay["source"]).resolve())

    output_path = _validate_output_path(Path(output), protected_inputs)

    # Pre-validate all file scenes, project timelines, and audio overlays before rendering.
    file_media_cache: dict[str, _VideoMediaInfo] = {}
    project_expected_dur: dict[str, float] = {}
    for scene in scenes:
        if scene["file"] is not None:
            file_path = scene["file"]
            if file_path not in file_media_cache:
                file_media_cache[file_path] = _probe_video(file_path)
            _validate_scene_timing(scene, file_media_cache[file_path].duration, fps)
        else:
            proj_path_str = scene["project"]
            assert proj_path_str is not None
            if proj_path_str not in project_expected_dur:
                proj_dict = loaded_projects[proj_path_str]
                src_info = _probe_video(proj_dict["source"])
                validate_duration(proj_dict, src_info.duration)
                proj_fps = float(proj_dict["canvas"]["fps"])
                proj_frames = max(1, math.ceil(src_info.duration * proj_fps - 1e-9))
                project_expected_dur[proj_path_str] = proj_frames / proj_fps
            _validate_scene_timing(scene, project_expected_dur[proj_path_str], fps)

    overlay_media: dict[str, _AudioMediaInfo] = {}
    for overlay_key in ("narration", "music"):
        overlay = audio_cfg[overlay_key]
        if overlay is None:
            continue
        info = _probe_audio(overlay["source"])
        if overlay["trimStart"] >= info.duration - _EPS:
            raise ValueError(
                f"audio.{overlay_key}.trimStart ({overlay['trimStart']:g}s) is at or past "
                f"audio duration ({info.duration:g}s)"
            )
        if overlay["trimEnd"] is not None and overlay["trimEnd"] > info.duration + _EPS:
            raise ValueError(
                f"audio.{overlay_key}.trimEnd ({overlay['trimEnd']:g}s) exceeds "
                f"audio duration ({info.duration:g}s)"
            )
        overlay_media[overlay_key] = info

    # Render referenced Stillloom projects into an isolated temporary workspace.
    with tempfile.TemporaryDirectory(prefix="stillloom-seq-") as work_dir_str:
        work_dir = Path(work_dir_str)
        rendered_project_media: dict[str, _VideoMediaInfo] = {}
        for proj_idx, (proj_path_str, proj_dict) in enumerate(loaded_projects.items()):
            rendered_mp4 = work_dir / f"project_{proj_idx}.mp4"
            render(proj_dict, rendered_mp4)
            rendered_project_media[proj_path_str] = _probe_video(str(rendered_mp4))

        # Resolve per-scene media and exact frame timings.
        resolved_scenes: list[dict[str, Any]] = []
        total_frames = 0
        for scene in scenes:
            if scene["file"] is not None:
                media = file_media_cache[scene["file"]]
                source_type = "file"
                source_ref = scene["file"]
            else:
                assert scene["project"] is not None
                media = rendered_project_media[scene["project"]]
                source_type = "project"
                source_ref = scene["project"]

            trim_start, effective_end, played_frames, hold_frames = _validate_scene_timing(
                scene, media.duration, fps
            )
            scene_frames = played_frames + hold_frames
            overlap = 0
            if scene["transition"]:
                overlap = max(1, round(scene["transition"]["duration"] * fps))
                prev = resolved_scenes[-1]
                if overlap >= scene_frames or overlap >= prev["frames"] - prev["overlap"]:
                    raise ValueError("transition must leave at least one non-overlapping frame in each scene")
            scene_start_frame = total_frames - overlap
            total_frames += scene_frames - overlap
            resolved_scenes.append(
                {
                    "scene": scene,
                    "media": media,
                    "sourceType": source_type,
                    "source": source_ref,
                    "trimStart": trim_start,
                    "trimEnd": effective_end,
                    "playedFrames": played_frames,
                    "holdFrames": hold_frames,
                    "frames": scene_frames,
                    "startFrame": scene_start_frame,
                    "overlap": overlap,
                    "endFrame": total_frames,
                }
            )

        total_movie_dur = total_frames / fps
        total_movie_samples = round(total_movie_dur * sample_rate)

        # Validate overlay timeline placement and fades against exact assembled duration.
        for overlay_key in ("narration", "music"):
            overlay = audio_cfg[overlay_key]
            if overlay is None:
                continue
            info = overlay_media[overlay_key]
            if overlay["start"] >= total_movie_dur - _EPS:
                raise ValueError(
                    f"audio.{overlay_key}.start ({overlay['start']:g}s) is at or past "
                    f"assembled duration ({total_movie_dur:g}s)"
                )
            resolved_end = (
                overlay["trimEnd"] if overlay["trimEnd"] is not None else info.duration
            )
            raw_seg_dur = resolved_end - overlay["trimStart"]
            available_window = total_movie_dur - overlay["start"]
            effective_dur = (
                available_window if overlay["loop"] else min(raw_seg_dur, available_window)
            )
            if overlay["fadeIn"] + overlay["fadeOut"] > effective_dur + _EPS:
                raise ValueError(
                    f"audio.{overlay_key} fadeIn ({overlay['fadeIn']:g}s) + fadeOut "
                    f"({overlay['fadeOut']:g}s) exceeds active overlay duration "
                    f"({effective_dur:g}s)"
                )

        any_scene_audio = any(item["media"].has_audio for item in resolved_scenes)
        has_overlays = bool(overlay_media)
        has_audio = any_scene_audio or has_overlays

        # Build safe local FFmpeg command and complex filtergraph.
        ffmpeg_inputs: list[str] = []
        filter_parts: list[str] = []
        concat_inputs: list[str] = []

        input_idx = 0
        for idx, item in enumerate(resolved_scenes):
            scene = item["scene"]
            media: _VideoMediaInfo = item["media"]
            ffmpeg_inputs.extend(["-protocol_whitelist", _PROTOCOL_WHITELIST, "-i", media.path])

            v_label = f"v{idx}"
            filter_parts.append(
                _build_scene_video_filter(
                    input_idx,
                    media,
                    trim_start=item["trimStart"],
                    trim_end=scene["trimEnd"],
                    speed=scene["speed"],
                    played_frames=item["playedFrames"],
                    hold_frames=item["holdFrames"],
                    out_w=out_w,
                    out_h=out_h,
                    fps=fps,
                    fit=scene["fit"],
                    background=background,
                    out_label=v_label,
                )
            )
            concat_inputs.append(f"[{v_label}]")

            if has_audio:
                a_label = f"a{idx}"
                played_samples = round((item["playedFrames"] / fps) * sample_rate)
                scene_samples = round((item["frames"] / fps) * sample_rate)
                filter_parts.append(
                    _build_scene_audio_filter(
                        input_idx,
                        media,
                        trim_start=item["trimStart"],
                        trim_end=item["trimEnd"],
                        speed=scene["speed"],
                        gain=scene["gain"],
                        played_samples=played_samples,
                        scene_samples=scene_samples,
                        sample_rate=sample_rate,
                        channel_layout=channel_layout,
                        out_label=a_label,
                    )
                )
                concat_inputs.append(f"[{a_label}]")

            input_idx += 1

        bed_label = "abed" if has_overlays else "aout"
        if any(item["overlap"] for item in resolved_scenes):
            prev_v, prev_a = "v0", "a0"
            for idx, item in enumerate(resolved_scenes[1:], 1):
                last = idx == len(resolved_scenes) - 1
                out_v, out_a = ("vout", bed_label) if last else (f"joinv{idx}", f"joina{idx}")
                overlap = item["overlap"]
                if overlap:
                    seconds = overlap / fps
                    offset = item["startFrame"] / fps
                    mode = item["scene"]["transition"]["type"]
                    filter_parts.extend([
                        f"[{prev_v}]fps={fps},settb=1/{fps}[left{idx}]",
                        f"[v{idx}]fps={fps},settb=1/{fps}[right{idx}]",
                        f"[left{idx}][right{idx}]xfade=transition={mode}:duration={seconds:.9f}:offset={offset:.9f}[{out_v}]",
                    ])
                    if has_audio:
                        filter_parts.append(f"[{prev_a}][a{idx}]acrossfade=d={seconds:.9f}[{out_a}]")
                else:
                    filter_parts.append(f"[{prev_v}][v{idx}]concat=n=2:v=1:a=0[{out_v}]")
                    if has_audio:
                        filter_parts.append(f"[{prev_a}][a{idx}]concat=n=2:v=0:a=1[{out_a}]")
                prev_v, prev_a = out_v, out_a
        else:
            outputs = f"[vout][{bed_label}]" if has_audio else "[vout]"
            filter_parts.append(
                f"{''.join(concat_inputs)}concat=n={len(resolved_scenes)}:v=1:a={int(has_audio)}{outputs}")
        if has_audio:
            if has_overlays:
                mix_labels = [f"[{bed_label}]"]
                for overlay_key in ("narration", "music"):
                    overlay = audio_cfg[overlay_key]
                    if overlay is None:
                        continue
                    ov_info = overlay_media[overlay_key]
                    ffmpeg_inputs.extend(
                        ["-protocol_whitelist", _PROTOCOL_WHITELIST, "-i", ov_info.path]
                    )
                    ov_label = f"a_{overlay_key}"
                    filter_parts.append(
                        _build_overlay_audio_filter(
                            input_idx,
                            ov_info,
                            overlay,
                            total_movie_dur=total_movie_dur,
                            total_movie_samples=total_movie_samples,
                            sample_rate=sample_rate,
                            channel_layout=channel_layout,
                            out_label=ov_label,
                        )
                    )
                    mix_labels.append(f"[{ov_label}]")
                    input_idx += 1

                filter_parts.append(
                    f"{''.join(mix_labels)}amix=inputs={len(mix_labels)}:"
                    f"duration=first:dropout_transition=0:normalize=0,"
                    f"atrim=end_sample={total_movie_samples},asetpts=PTS-STARTPTS[aout]"
                )
        filter_complex = ";".join(filter_parts)

        output_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path: Path | None = None
        replaced = False
        try:
            with tempfile.NamedTemporaryFile(
                dir=output_path.parent,
                prefix=f".{output_path.name}.",
                suffix=".tmp.mp4",
                delete=False,
            ) as tmp_file:
                tmp_path = Path(tmp_file.name)

            cmd: list[str] = [
                "ffmpeg",
                "-nostdin",
                "-hide_banner",
                "-v",
                "error",
                "-xerror",
                "-y",
                *ffmpeg_inputs,
                "-filter_complex",
                filter_complex,
                "-map",
                "[vout]",
            ]
            if has_audio:
                cmd.extend(["-map", "[aout]"])
            else:
                cmd.append("-an")

            cmd.extend(
                [
                    "-fps_mode",
                    "cfr",
                    "-r",
                    str(fps),
                    "-c:v",
                    "libx264",
                    "-preset",
                    "medium",
                    "-crf",
                    "18",
                    "-pix_fmt",
                    "yuv420p",
                    "-movflags",
                    "+faststart",
                ]
            )
            if has_audio:
                cmd.extend(["-c:a", "aac", "-b:a", "192k"])
            cmd.extend(["-f", "mp4", str(tmp_path)])

            _run_ffmpeg(cmd)

            verified_frames, verified_duration = _verify_output(
                tmp_path,
                expected_width=out_w,
                expected_height=out_h,
                expected_fps=fps,
                expected_frames=total_frames,
                expected_duration=total_movie_dur,
                expected_has_audio=has_audio,
                expected_sample_rate=sample_rate,
                expected_channels=channels,
            )

            os.replace(tmp_path, output_path)
            replaced = True
        finally:
            if tmp_path is not None and not replaced:
                tmp_path.unlink(missing_ok=True)

    scene_summaries = [
        {
            "name": item["scene"]["name"],
            "sourceType": item["sourceType"],
            "source": item["source"],
            "start": item["startFrame"] / fps,
            "end": item["endFrame"] / fps,
            "duration": item["frames"] / fps,
            "trimStart": item["trimStart"],
            "trimEnd": item["trimEnd"],
            "speed": item["scene"]["speed"],
            "holdLast": item["scene"]["holdLast"],
            "frames": item["frames"],
            "has_audio": item["media"].has_audio,
        }
        for item in resolved_scenes
    ]

    return {
        "output": str(output_path.resolve()),
        "format": "mp4",
        "width": out_w,
        "height": out_h,
        "fps": fps,
        "frames": verified_frames,
        "duration": verified_duration,
        "has_audio": has_audio,
        "audio": (
            {
                "sampleRate": sample_rate,
                "channels": channels,
                "narration": audio_cfg["narration"] is not None,
                "music": audio_cfg["music"] is not None,
            }
            if has_audio
            else None
        ),
        "scenes": scene_summaries,
    }
