"""Manual shared-cue camera angle synchronization for Stillloom sequences.

Aligns two or more camera takes on one shared cue/slate timestamp per camera,
computes their common overlap window, and emits a validated, editable Stillloom
sequence JSON with angle switches ready for ``assemble``.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
from typing import Any

from .audio import _canvas_dim, _probe_fps
from .media import _inspect
from .project import (
    _parse_dimension,
    _require_dict,
    _require_int,
    _require_number,
    _require_range,
    load_project,
    validate_duration,
)
from .sequence import (
    DEFAULT_BACKGROUND,
    DEFAULT_FIT,
    MAX_FPS,
    MIN_FPS,
    SCHEMA_VERSION,
    _EPS,
    _parse_fit,
    _parse_hex_color,
    _probe_audio,
    _validate_scene_timing,
    load_sequence,
)
from .subtitles import _check_separate_output, _write_text_atomic

_CAMERA_KEYS = frozenset({"name", "source", "cue", "fit"})
_SWITCH_KEYS = frozenset({"camera", "at", "name"})


@dataclass(frozen=True)
class _CameraTake:
    name: str
    source_path: Path
    source_type: str  # "file" or "project"
    media_path: Path
    rebased_source: str
    rebased_media: str
    cue: float
    duration: float
    width: int
    height: int
    fps: int
    has_audio: bool
    audio_delay: float
    fit: str | None


def _parse_label(raw: Any, field: str) -> str:
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError(f"{field} must be a non-empty string")
    if any(ord(ch) < 32 for ch in raw):
        raise ValueError(f"{field} must not contain control characters")
    return raw.strip()


def _rebase_path(target: Path, base_dir: Path) -> str:
    try:
        return os.path.relpath(target, base_dir)
    except ValueError:  # Windows paths on different drives
        return str(target)


def _round_start(value: float) -> float:
    rounded = round(max(0.0, value), 6)
    return 0.0 if rounded == 0.0 else rounded


def _clamp_trim_end(value: float, limit: float, start: float) -> float:
    bounded = min(value, limit)
    rounded = round(bounded, 6)
    if rounded <= limit:
        if rounded > start:
            return rounded
        return bounded
    floored = math.floor(limit * 1_000_000.0) / 1_000_000.0
    if floored > start:
        return floored
    return bounded


def _load_camera(raw: Any, idx: int, output_dir: Path) -> tuple[_CameraTake, list[tuple[Path, str]]]:
    label = f"cameras[{idx}]"
    obj = _require_dict(raw, label, _CAMERA_KEYS)
    if "name" not in obj:
        raise ValueError(f"{label}.name is required")
    if "source" not in obj:
        raise ValueError(f"{label}.source is required")
    if "cue" not in obj:
        raise ValueError(f"{label}.cue is required")

    name = _parse_label(obj["name"], f"{label}.name")

    raw_source = obj["source"]
    if not isinstance(raw_source, (str, Path)) or not str(raw_source).strip():
        raise ValueError(f"{label}.source must be a non-empty file path")
    if "\x00" in str(raw_source):
        raise ValueError(f"{label}.source must not contain null bytes")

    source_path = Path(raw_source).resolve()
    if not source_path.exists():
        raise ValueError(f"{label}.source file does not exist: {source_path}")
    if not source_path.is_file():
        raise ValueError(f"{label}.source path is not a file: {source_path}")

    fit = _parse_fit(obj["fit"], f"{label}.fit") if obj.get("fit") is not None else None

    protected: list[tuple[Path, str]] = [(source_path, f"camera {name!r} source")]
    if source_path.suffix.lower() == ".json":
        project = load_project(source_path)
        media = _inspect(project["source"])
        validate_duration(project, media.duration)
        media_path = Path(media.path)
        protected.append((media_path, f"camera {name!r} project source"))
        proj_fps = int(project["canvas"]["fps"])
        proj_frames = max(1, math.ceil(media.duration * float(proj_fps) - 1e-9))
        duration = proj_frames / float(proj_fps)
        cam_w = int(project["canvas"]["width"])
        cam_h = int(project["canvas"]["height"])
        cam_fps = proj_fps
        source_type = "project"
    else:
        media = _inspect(source_path)
        media_path = Path(media.path)
        duration = media.duration
        cam_w = _canvas_dim(media.width)
        cam_h = _canvas_dim(media.height)
        cam_fps = _probe_fps(media)
        source_type = "file"

    cue = _require_range(obj["cue"], f"{label}.cue", lo=0.0)
    if cue > duration + _EPS:
        raise ValueError(
            f"{label}.cue ({cue:g}s) exceeds camera {name!r} duration ({duration:g}s)"
        )
    cue = min(cue, duration)

    return (
        _CameraTake(
            name=name,
            source_path=source_path,
            source_type=source_type,
            media_path=media_path,
            rebased_source=_rebase_path(source_path, output_dir),
            rebased_media=_rebase_path(media_path, output_dir),
            cue=cue,
            duration=duration,
            width=cam_w,
            height=cam_h,
            fps=cam_fps,
            has_audio=media.has_audio,
            audio_delay=media.audio_start - media.video_start if media.audio_start is not None else 0.0,
            fit=fit,
        ),
        protected,
    )


def _resolve_switches(
    switches: list[dict[str, Any]] | None,
    camera_map: dict[str, _CameraTake],
    default_camera: str,
    window_start: float,
    window_end: float,
) -> list[dict[str, Any]]:
    if switches is None:
        return [{"camera": default_camera, "at": window_start, "name": None}]

    if not isinstance(switches, list) or not switches:
        raise ValueError(
            "switches must be a non-empty list of {camera, at} objects, or omitted to use the first camera"
        )

    parsed: list[dict[str, Any]] = []
    for idx, entry in enumerate(switches):
        label = f"switches[{idx}]"
        obj = _require_dict(entry, label, _SWITCH_KEYS)
        if "camera" not in obj:
            raise ValueError(f"{label}.camera is required")
        if "at" not in obj:
            raise ValueError(f"{label}.at is required")

        cam_name = _parse_label(obj["camera"], f"{label}.camera")
        if cam_name not in camera_map:
            known = ", ".join(repr(name) for name in camera_map)
            raise ValueError(f"{label}.camera {cam_name!r} is unknown (available: {known})")

        at = _require_number(obj["at"], f"{label}.at")
        if at < window_start - _EPS:
            raise ValueError(
                f"{label}.at ({at:g}s) is before the synced window start ({window_start:g}s)"
            )
        if at >= window_end - _EPS:
            raise ValueError(
                f"{label}.at ({at:g}s) must be before the synced window end ({window_end:g}s)"
            )
        if abs(at - window_start) <= _EPS:
            at = window_start

        custom_name = (
            _parse_label(obj["name"], f"{label}.name")
            if obj.get("name") is not None
            else None
        )

        if parsed:
            prev = parsed[-1]
            if at <= prev["at"] + _EPS:
                raise ValueError(
                    f"{label}.at ({at:g}s) must be strictly greater than "
                    f"switches[{idx - 1}].at ({prev['at']:g}s)"
                )
            if cam_name == prev["camera"]:
                raise ValueError(
                    f"{label}.camera repeats consecutive camera {cam_name!r}"
                )

        parsed.append({"camera": cam_name, "at": at, "name": custom_name})

    if parsed[0]["at"] > window_start + _EPS:
        if parsed[0]["camera"] == default_camera:
            raise ValueError(
                f"switches[0].at ({parsed[0]['at']:g}s) selects the default opening camera "
                f"{default_camera!r}; set start={parsed[0]['at']:g} or start at {window_start:g}s"
            )
        parsed.insert(0, {"camera": default_camera, "at": window_start, "name": None})

    return parsed


def sync_cameras(
    cameras: list[dict[str, Any]],
    output: Path,
    switches: list[dict[str, Any]] | None = None,
    start: float = 0.0,
    end: float | None = None,
    audio: str | None = None,
    width: int | None = None,
    height: int | None = None,
    fps: int | None = None,
    fit: str = DEFAULT_FIT,
    background: str = DEFAULT_BACKGROUND,
) -> dict[str, Any]:
    """Align multiple camera takes on a shared cue and write an editable sequence JSON.

    Each entry in ``cameras`` provides ``{"name", "source", "cue"}`` (plus
    optional ``"fit"``), where ``cue`` is the timestamp in seconds of a shared
    visual or audible event on that camera's source clock. Common overlap across
    all takes defines the synced timeline ``[0, overlap_duration]`` with the
    shared cue at ``overlap["cue_at"]``.

    Optional ``switches`` is an ordered list of ``{"camera", "at"}`` dicts on
    the synced timeline (plus optional scene ``"name"``). When omitted, a single
    scene covering the synced window on the first camera is emitted. Optional
    ``audio`` names one camera whose continuous audio track plays across all
    angle switches.
    """
    output_path = Path(output)
    if not str(output_path).strip():
        raise ValueError("output path must be non-empty")
    if "\x00" in str(output_path):
        raise ValueError("output path must not contain null bytes")
    if output_path.suffix.lower() != ".json":
        raise ValueError("sync-cameras output must end in .json")

    if not isinstance(cameras, list) or len(cameras) < 2:
        raise ValueError("cameras must be a list of at least two camera definitions")

    output_dir = output_path.parent.resolve()
    takes: list[_CameraTake] = []
    camera_map: dict[str, _CameraTake] = {}
    protected: list[tuple[Path, str]] = []
    for idx, raw_cam in enumerate(cameras):
        take, cam_protected = _load_camera(raw_cam, idx, output_dir)
        if take.name in camera_map:
            raise ValueError(f"duplicate camera name {take.name!r}")
        camera_map[take.name] = take
        takes.append(take)
        protected.extend(cam_protected)

    _check_separate_output(output_path, protected)

    primary = takes[0]
    out_w = _parse_dimension(width, "width") if width is not None else primary.width
    out_h = _parse_dimension(height, "height") if height is not None else primary.height
    if fps is not None:
        out_fps = _require_int(fps, "fps")
        if out_fps < MIN_FPS or out_fps > MAX_FPS:
            raise ValueError(f"fps must be between {MIN_FPS} and {MAX_FPS}, got {out_fps}")
    else:
        out_fps = primary.fps
    canvas_fit = _parse_fit(fit, "fit")
    canvas_bg = _parse_hex_color(background, "background")

    before_cue = min(take.cue for take in takes)
    after_cue = min(take.duration - take.cue for take in takes)
    overlap_duration = before_cue + after_cue
    min_frame_dur = 1.0 / out_fps
    if overlap_duration < min_frame_dur - 1e-9:
        raise ValueError(
            f"cameras have less than one frame of common overlap at {out_fps} fps "
            f"(overlap={overlap_duration:g}s)"
        )

    window_start = _require_range(start, "start", lo=0.0)
    if window_start >= overlap_duration - _EPS:
        raise ValueError(
            f"start ({window_start:g}s) must be less than common overlap duration "
            f"({overlap_duration:g}s)"
        )
    if end is not None:
        window_end = _require_number(end, "end")
        if window_end <= window_start:
            raise ValueError(
                f"end ({window_end:g}s) must be greater than start ({window_start:g}s)"
            )
        if window_end > overlap_duration + _EPS:
            raise ValueError(
                f"end ({window_end:g}s) exceeds common overlap duration "
                f"({overlap_duration:g}s)"
            )
        window_end = min(window_end, overlap_duration)
    else:
        window_end = overlap_duration

    if window_end - window_start < min_frame_dur - 1e-9:
        raise ValueError(
            f"synced window duration ({window_end - window_start:g}s) is shorter than "
            f"one frame at {out_fps} fps ({min_frame_dur:g}s)"
        )

    offsets = {take.name: take.cue - before_cue for take in takes}
    resolved_switches = _resolve_switches(
        switches, camera_map, primary.name, window_start, window_end
    )

    # Quantize positions on one output clock. Rounding each scene duration
    # independently can accumulate a frame of drift with every few cuts.
    for switch in resolved_switches:
        frame = round((switch["at"] - window_start) * out_fps)
        switch["at"] = window_start + frame / out_fps

    audio_camera_name: str | None = None
    audio_block: dict[str, Any] | None = None
    if audio is not None:
        audio_camera_name = _parse_label(audio, "audio")
        if audio_camera_name not in camera_map:
            known = ", ".join(repr(name) for name in camera_map)
            raise ValueError(
                f"audio camera {audio_camera_name!r} is unknown (available: {known})"
            )
        audio_take = camera_map[audio_camera_name]
        if not audio_take.has_audio:
            raise ValueError(f"audio camera {audio_camera_name!r} has no audio stream")
        audio_info = _probe_audio(str(audio_take.media_path))
        audio_offset = offsets[audio_camera_name] - audio_take.audio_delay
        audio_trim_start = _round_start(audio_offset + window_start)
        if audio_trim_start >= audio_info.duration - _EPS:
            raise ValueError(
                f"audio camera {audio_camera_name!r} audio stream ({audio_info.duration:g}s) "
                f"ends before synced window start ({audio_trim_start:g}s)"
            )
        audio_trim_end = _clamp_trim_end(
            audio_offset + window_end, audio_info.duration, audio_trim_start
        )
        if audio_trim_end <= audio_trim_start:
            raise ValueError(
                f"audio camera {audio_camera_name!r} has no audio in the synced window"
            )
        audio_block = {
            "narration": {
                "source": audio_take.rebased_media,
                "start": max(0.0, -(audio_offset + window_start)),
                "trimStart": audio_trim_start,
                "trimEnd": audio_trim_end,
            }
        }

    scenes: list[dict[str, Any]] = []
    scene_reports: list[dict[str, Any]] = []
    seen_scene_names: set[str] = set()
    for idx, sw in enumerate(resolved_switches):
        seg_start = sw["at"]
        seg_end = (
            resolved_switches[idx + 1]["at"]
            if idx + 1 < len(resolved_switches)
            else window_end
        )
        seg_dur = seg_end - seg_start
        if seg_dur < min_frame_dur - 1e-9:
            raise ValueError(
                f"angle segment {idx + 1} ({sw['camera']!r}) duration ({seg_dur:g}s) is "
                f"shorter than one frame at {out_fps} fps ({min_frame_dur:g}s)"
            )

        take = camera_map[sw["camera"]]
        cam_offset = offsets[take.name]
        trim_start = cam_offset + seg_start
        trim_end = min(cam_offset + seg_end, take.duration)
        if trim_end <= trim_start:
            raise ValueError(
                f"angle segment {idx + 1} ({take.name!r}) collapsed after clamping to source duration"
            )

        scene_name = sw["name"] if sw["name"] is not None else f"{idx + 1}. {take.name}"
        if scene_name in seen_scene_names:
            raise ValueError(f"duplicate scene name {scene_name!r}")
        seen_scene_names.add(scene_name)

        scene_doc: dict[str, Any] = {
            "name": scene_name,
            take.source_type: take.rebased_source,
            "trimStart": trim_start,
            "trimEnd": trim_end,
        }
        if take.fit is not None:
            scene_doc["fit"] = take.fit
        if audio_camera_name is not None:
            scene_doc["gain"] = 0
        scenes.append(scene_doc)

        timeline_start = round(seg_start - window_start, 6)
        timeline_end = round(seg_end - window_start, 6)
        scene_reports.append(
            {
                "name": scene_name,
                "camera": take.name,
                "source": take.rebased_source,
                "start": round(seg_start, 6),
                "end": round(seg_end, 6),
                "timelineStart": 0.0 if timeline_start == 0.0 else timeline_start,
                "timelineEnd": timeline_end,
                "duration": round(trim_end - trim_start, 6),
                "trimStart": trim_start,
                "trimEnd": trim_end,
            }
        )

    sequence_doc: dict[str, Any] = {
        "version": SCHEMA_VERSION,
        "canvas": {
            "width": out_w,
            "height": out_h,
            "fps": out_fps,
            "fit": canvas_fit,
            "background": canvas_bg,
        },
        "scenes": scenes,
    }
    if audio_block is not None:
        sequence_doc["audio"] = audio_block

    durations_by_path = {str(take.source_path): take.duration for take in takes}

    def _validate(staged_path: Path) -> None:
        loaded = load_sequence(staged_path)
        for scene in loaded["scenes"]:
            src = scene["file"] if scene["file"] is not None else scene["project"]
            assert src is not None
            _validate_scene_timing(scene, durations_by_path[src], out_fps)

    serialized = json.dumps(sequence_doc, ensure_ascii=False, indent=2) + "\n"
    _write_text_atomic(output_path, serialized, suffix=".tmp.json", validate=_validate)

    camera_reports = []
    for take in takes:
        cam_offset = offsets[take.name]
        cam_overlap_end = _clamp_trim_end(
            cam_offset + overlap_duration, take.duration, cam_offset
        )
        camera_reports.append(
            {
                "name": take.name,
                "source": take.rebased_source,
                "sourceType": take.source_type,
                "cue": round(take.cue, 6),
                "duration": round(take.duration, 6),
                "offset": _round_start(cam_offset),
                "overlapStart": _round_start(cam_offset),
                "overlapEnd": cam_overlap_end,
                "has_audio": take.has_audio,
            }
        )

    return {
        "sequence": str(output_path.resolve()),
        "canvas": sequence_doc["canvas"],
        "overlap": {
            "duration": round(overlap_duration, 6),
            "before_cue": round(before_cue, 6),
            "after_cue": round(after_cue, 6),
            "cue_at": round(before_cue, 6),
        },
        "window": {
            "start": _round_start(window_start),
            "end": round(window_end, 6),
            "duration": round(window_end - window_start, 6),
        },
        "audio": audio_camera_name,
        "cameras": camera_reports,
        "switches": [
            {"camera": sw["camera"], "at": round(sw["at"], 6)}
            for sw in resolved_switches
        ],
        "scenes": scene_reports,
    }
