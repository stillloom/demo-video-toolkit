"""Audio cleanup and silence-cut sequence generation for Stillloom launch demos."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import re
import subprocess
import tempfile
from typing import Any

from .media import (
    _OFFSET_EPS,
    _MediaInfo,
    _inspect,
    _parse_fraction,
    _run_ffprobe,
    _validate_output_path,
)
from .sequence import (
    DEFAULT_BACKGROUND,
    DEFAULT_FIT,
    DEFAULT_FPS,
    MAX_DIMENSION,
    MAX_FPS,
    MIN_DIMENSION,
    MIN_FPS,
    SCHEMA_VERSION,
    _find_streams,
    _probe_audio,
    _probe_raw,
    load_sequence,
)

VIDEO_OUTPUT_FORMATS = (".mp4", ".mov", ".mkv", ".webm")
AUDIO_OUTPUT_FORMATS = (".wav", ".m4a", ".mp3", ".flac", ".ogg")

DEFAULT_THRESHOLD = -38.0
DEFAULT_GAP = 0.8
DEFAULT_PADDING = 0.16

TARGET_LUFS = -16.0
TARGET_TRUE_PEAK = -1.5
TARGET_LRA = 11.0

_DENOISE_FILTERS = ("highpass=f=80", "afftdn=nf=-25")
_MIN_LOUDNORM_LUFS = -70.0
_MIN_SPEECH_SECONDS = 0.05
_STDERR_LIMIT = 65536
_PROTOCOL_WHITELIST = "file"

_NUM_RE = r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?"
_LOUDNORM_JSON_RE = re.compile(r'\{[^{}]*"input_i"[^{}]*\}', re.DOTALL)
_SILENCE_START_RE = re.compile(rf"silence_start:\s*({_NUM_RE})")
_SILENCE_END_RE = re.compile(
    rf"silence_end:\s*({_NUM_RE})"
    rf"(?:\s*\|\s*silence_duration:\s*({_NUM_RE}))?"
)


def _require_number(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number, got {value!r}")
    num = float(value)
    if not math.isfinite(num):
        raise ValueError(f"{name} must be a finite number, got {value!r}")
    return 0.0 if num == 0.0 else num


def _run_ffmpeg(cmd: list[str], context: str) -> str:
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
        detail = completed.stderr[:_STDERR_LIMIT].strip() or f"exit code {completed.returncode}"
        raise RuntimeError(f"{context}: {detail}")
    return completed.stderr


def _parse_int_field(stream: dict[str, Any], key: str) -> int | None:
    raw = stream.get(key)
    if raw is None or isinstance(raw, bool):
        return None
    try:
        val = int(raw)
    except (TypeError, ValueError):
        return None
    return val if val > 0 else None


def _align_audio_parts(
    duration: float,
    video_start: float,
    audio_start: float | None,
) -> list[str]:
    """Build FFmpeg audio filters that align audio onto the [0, duration] video clock."""
    a_start = audio_start if audio_start is not None else video_start
    offset = a_start - video_start
    parts = ["asetpts=PTS-STARTPTS"]
    if offset < -_OFFSET_EPS:
        parts.append(f"atrim=start={-offset:.6f}")
        parts.append("asetpts=PTS-STARTPTS")
    elif offset > _OFFSET_EPS:
        max_delay_ms = math.ceil(duration * 1000.0) + 100
        delay_ms = min(round(offset * 1000.0), max_delay_ms)
        if delay_ms > 0:
            parts.append(f"adelay={delay_ms}:all=1")
            parts.append("asetpts=PTS-STARTPTS")
    return parts


def _measure_loudnorm(
    source_path: str,
    audio_index: int,
    pre_chain: str,
    *,
    dual_mono: bool,
) -> dict[str, float] | None:
    dm = "true" if dual_mono else "false"
    af = (
        f"{pre_chain},"
        f"loudnorm=I={TARGET_LUFS:g}:TP={TARGET_TRUE_PEAK:g}:LRA={TARGET_LRA:g}:"
        f"dual_mono={dm}:print_format=json"
    )
    stderr = _run_ffmpeg(
        [
            "ffmpeg",
            "-nostdin",
            "-hide_banner",
            "-v",
            "info",
            "-xerror",
            "-protocol_whitelist",
            _PROTOCOL_WHITELIST,
            "-i",
            source_path,
            "-vn",
            "-map",
            f"0:{audio_index}",
            "-af",
            af,
            "-f",
            "null",
            "-",
        ],
        "ffmpeg loudness measurement failed",
    )
    matches = _LOUDNORM_JSON_RE.findall(stderr)
    if not matches:
        return None
    try:
        raw = json.loads(matches[-1])
    except json.JSONDecodeError:
        return None

    parsed: dict[str, float] = {}
    for key in ("input_i", "input_tp", "input_lra", "input_thresh", "target_offset"):
        try:
            val = float(raw[key])
        except (KeyError, TypeError, ValueError):
            return None
        if not math.isfinite(val):
            return None
        parsed[key] = val

    if parsed["input_i"] <= _MIN_LOUDNORM_LUFS:
        return None
    if not (-99.0 <= parsed["input_i"] <= 0.0):
        return None
    if not (-99.0 <= parsed["input_tp"] <= 99.0):
        return None
    if not (0.0 <= parsed["input_lra"] <= 99.0):
        return None
    if not (-99.0 <= parsed["input_thresh"] <= 0.0):
        return None
    if not (-99.0 <= parsed["target_offset"] <= 99.0):
        return None
    return parsed


def _audio_encode_args(fmt: str) -> list[str]:
    if fmt == "wav":
        return ["-c:a", "pcm_s16le", "-f", "wav"]
    if fmt == "flac":
        return ["-c:a", "flac", "-f", "flac"]
    if fmt == "mp3":
        return ["-c:a", "libmp3lame", "-b:a", "192k", "-f", "mp3"]
    if fmt == "ogg":
        return ["-c:a", "libopus", "-b:a", "128k", "-f", "ogg"]
    if fmt == "webm":
        return ["-c:a", "libopus", "-b:a", "128k", "-f", "webm"]
    if fmt == "m4a":
        return ["-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", "-f", "ipod"]
    if fmt == "mov":
        return ["-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", "-f", "mov"]
    if fmt == "mkv":
        return ["-c:a", "aac", "-b:a", "192k", "-f", "matroska"]
    return ["-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", "-f", "mp4"]


def clean_audio(source: Path, output: Path) -> dict[str, Any]:
    """Denoise and loudness-level audio via FFmpeg while preserving video and timing."""
    if isinstance(source, str) and not source.strip():
        raise ValueError("source path must be non-empty")
    if isinstance(output, str) and not output.strip():
        raise ValueError("output path must be non-empty")

    resolved, data = _probe_raw(str(source))
    video_stream, audio_stream = _find_streams(data, resolved)
    if audio_stream is None:
        raise ValueError(f"no audio stream found in {resolved}")

    has_video = video_stream is not None
    output_path = Path(output)
    if "\x00" in str(output_path):
        raise ValueError("output path must not contain null bytes")
    suffix = output_path.suffix.lower()
    allowed = VIDEO_OUTPUT_FORMATS if has_video else AUDIO_OUTPUT_FORMATS
    if suffix not in allowed:
        supported = ", ".join(allowed)
        kind = "video" if has_video else "audio"
        raise ValueError(
            f"unsupported {kind} output extension {suffix!r} (expected one of: {supported})"
        )

    if has_video:
        media = _inspect(resolved)
        assert media.audio_index is not None
        target_duration = media.duration
        audio_index = media.audio_index
        video_index: int | None = media.video_index
        video_start = media.video_start
        audio_start = media.audio_start
    else:
        audio_info = _probe_audio(resolved)
        target_duration = audio_info.duration
        audio_index = audio_info.audio_index
        video_index = None
        video_start = 0.0
        audio_start = 0.0

    output_path = _validate_output_path(output_path, Path(resolved))

    fmt = suffix[1:]
    src_sr = _parse_int_field(audio_stream, "sample_rate")
    src_ch = _parse_int_field(audio_stream, "channels")
    target_sr = (
        48000
        if fmt in ("webm", "ogg")
        else (src_sr if src_sr is not None and 8000 <= src_sr <= 48000 else 48000)
    )
    dual_mono = src_ch == 1

    align_parts = _align_audio_parts(target_duration, video_start, audio_start)
    pre_chain = ",".join(
        [
            *align_parts,
            "apad",
            f"atrim=end={target_duration:.6f}",
            "asetpts=PTS-STARTPTS",
            *_DENOISE_FILTERS,
        ]
    )
    stats = _measure_loudnorm(resolved, audio_index, pre_chain, dual_mono=dual_mono)

    filter_parts = [pre_chain]
    if stats is not None:
        dm = "true" if dual_mono else "false"
        filter_parts.append(
            f"loudnorm=I={TARGET_LUFS:g}:TP={TARGET_TRUE_PEAK:g}:LRA={TARGET_LRA:g}:"
            f"linear=true:dual_mono={dm}:"
            f"measured_I={stats['input_i']:.2f}:measured_TP={stats['input_tp']:.2f}:"
            f"measured_LRA={stats['input_lra']:.2f}:measured_thresh={stats['input_thresh']:.2f}:"
            f"offset={stats['target_offset']:.2f}"
        )
    filter_parts.extend(
        [
            f"aresample={target_sr}",
            "apad",
            f"atrim=end={target_duration:.6f}",
        ]
    )
    if has_video and video_start > _OFFSET_EPS:
        filter_parts.append(f"asetpts=PTS-STARTPTS+{video_start:.6f}/TB")
    else:
        filter_parts.append("asetpts=PTS-STARTPTS")
    audio_filter = ",".join(filter_parts)

    tmp_path: Path | None = None
    replaced = False
    try:
        with tempfile.NamedTemporaryFile(
            dir=output_path.parent,
            prefix=f".{output_path.name}.",
            suffix=f".tmp.{fmt}",
            delete=False,
        ) as tmp_file:
            tmp_path = Path(tmp_file.name)

        cmd = [
            "ffmpeg",
            "-nostdin",
            "-hide_banner",
            "-v",
            "error",
            "-xerror",
            "-y",
            "-protocol_whitelist",
            _PROTOCOL_WHITELIST,
            "-i",
            resolved,
        ]
        if has_video and video_index is not None:
            cmd.extend(["-map", f"0:{video_index}", "-map", f"0:{audio_index}", "-c:v", "copy"])
        else:
            cmd.extend(["-vn", "-map", f"0:{audio_index}"])
        cmd.extend(["-af", audio_filter, *_audio_encode_args(fmt), str(tmp_path)])

        _run_ffmpeg(cmd, "ffmpeg audio cleanup failed")
        if not tmp_path.exists() or tmp_path.stat().st_size == 0:
            raise RuntimeError(f"ffmpeg produced an empty file for {output_path}")

        if has_video:
            out_video = _inspect(tmp_path)
            if not out_video.has_audio:
                raise RuntimeError("cleaned output is missing its audio stream")
            out_duration = out_video.duration
        else:
            out_audio = _probe_audio(str(tmp_path))
            out_duration = out_audio.duration

        out_audio_meta = _probe_audio(str(tmp_path))
        os.replace(tmp_path, output_path)
        replaced = True
    finally:
        if tmp_path is not None and not replaced:
            tmp_path.unlink(missing_ok=True)

    resolved_out = output_path.resolve()
    return {
        "output": str(resolved_out),
        "source": resolved,
        "format": fmt,
        "has_video": has_video,
        "has_audio": True,
        "duration": out_duration,
        "sample_rate": out_audio_meta.sample_rate or target_sr,
        "channels": out_audio_meta.channels or src_ch,
        "normalized": stats is not None,
        "input_lufs": round(stats["input_i"], 2) if stats is not None else None,
        "target_lufs": TARGET_LUFS,
        "bytes": resolved_out.stat().st_size,
    }


def _probe_fps(media: _MediaInfo) -> int:
    payload = _run_ffprobe(
        [
            "-v",
            "error",
            "-select_streams",
            str(media.video_index),
            "-show_entries",
            "stream=avg_frame_rate,r_frame_rate",
            "-of",
            "json",
            "--",
            media.path,
        ],
        media.path,
    )
    streams = payload.get("streams")
    if isinstance(streams, list) and streams and isinstance(streams[0], dict):
        for key in ("avg_frame_rate", "r_frame_rate"):
            frac = _parse_fraction(streams[0].get(key), "/")
            if frac is not None:
                rate = frac[0] / frac[1]
                if 0.5 <= rate <= 240.0:
                    return max(MIN_FPS, min(MAX_FPS, int(round(rate))))
    return DEFAULT_FPS


def _canvas_dim(value: int) -> int:
    even = value + (value % 2)
    return max(MIN_DIMENSION, min(MAX_DIMENSION, even))


def _merge_intervals(
    intervals: list[tuple[float, float]],
    *,
    merge_tol: float = 1e-3,
) -> list[tuple[float, float]]:
    ordered = sorted((s, e) for s, e in intervals if e > s)
    if not ordered:
        return []
    merged = [ordered[0]]
    for start, end in ordered[1:]:
        prev_start, prev_end = merged[-1]
        if start <= prev_end + merge_tol:
            merged[-1] = (prev_start, max(prev_end, end))
        else:
            merged.append((start, end))
    return merged


def _parse_silences(stderr: str, duration: float) -> list[tuple[float, float]]:
    raw: list[tuple[float, float]] = []
    open_start: float | None = None
    for line in stderr.splitlines():
        start_match = _SILENCE_START_RE.search(line)
        if start_match:
            open_start = float(start_match.group(1))
            continue
        end_match = _SILENCE_END_RE.search(line)
        if end_match:
            end_val = float(end_match.group(1))
            if open_start is not None:
                start_val = open_start
            elif end_match.group(2) is not None:
                start_val = end_val - float(end_match.group(2))
            else:
                start_val = 0.0
            raw.append((start_val, end_val))
            open_start = None

    if open_start is not None:
        raw.append((open_start, duration))

    clamped = [
        (max(0.0, min(s, duration)), max(0.0, min(e, duration)))
        for s, e in raw
    ]
    return _merge_intervals(clamped, merge_tol=1e-3)


def _detect_silences(
    media: _MediaInfo,
    threshold: float,
    gap: float,
) -> list[tuple[float, float]]:
    if not media.has_audio or media.audio_index is None:
        return []

    align_parts = _align_audio_parts(media.duration, media.video_start, media.audio_start)
    af = ",".join(
        [
            *align_parts,
            "apad",
            f"atrim=end={media.duration:.6f}",
            "asetpts=PTS-STARTPTS",
            f"silencedetect=noise={threshold:g}dB:d={gap:.6f}",
        ]
    )
    stderr = _run_ffmpeg(
        [
            "ffmpeg",
            "-nostdin",
            "-hide_banner",
            "-v",
            "info",
            "-xerror",
            "-protocol_whitelist",
            _PROTOCOL_WHITELIST,
            "-i",
            media.path,
            "-vn",
            "-map",
            f"0:{media.audio_index}",
            "-af",
            af,
            "-f",
            "null",
            "-",
        ],
        "ffmpeg silence detection failed",
    )
    return _parse_silences(stderr, media.duration)


def _round_trim_end(value: float, duration: float, start: float) -> float:
    rounded = round(min(value, duration), 3)
    if rounded <= duration:
        return rounded if rounded > start else min(duration, value)
    floored = math.floor(duration * 1000.0) / 1000.0
    return floored if floored > start else duration


def _compute_retained_segments(
    silences: list[tuple[float, float]],
    duration: float,
    padding: float,
    fps: int,
) -> tuple[list[tuple[float, float]], bool]:
    min_frame_dur = 1.0 / fps
    full_end = _round_trim_end(duration, duration, 0.0)
    full_clip = [(0.0, full_end)]

    if not silences:
        return full_clip, True

    speech: list[tuple[float, float]] = []
    cursor = 0.0
    for s_start, s_end in silences:
        if s_start > cursor:
            speech.append((cursor, s_start))
        cursor = max(cursor, s_end)
    if cursor < duration:
        speech.append((cursor, duration))

    min_speech = min(_MIN_SPEECH_SECONDS, duration * 0.5)
    meaningful = [(s, e) for s, e in speech if (e - s) >= min_speech]
    if not meaningful:
        # Preserve silent recordings without meaningful speech instead of dropping them.
        return full_clip, True

    padded = [
        (max(0.0, s - padding), min(duration, e + padding))
        for s, e in meaningful
    ]
    merged = _merge_intervals(padded, merge_tol=2e-3)

    quantized: list[tuple[float, float]] = []
    for s, e in merged:
        q_start = round(max(0.0, s), 3)
        q_end = _round_trim_end(e, duration, q_start)
        if q_end - q_start >= min_frame_dur - 1e-9:
            quantized.append((q_start, q_end))

    if not quantized:
        return full_clip, True

    if len(quantized) == 1 and quantized[0][0] <= 1e-3 and quantized[0][1] >= duration - 1e-3:
        return full_clip, True

    return quantized, False


def cut_silence(
    source: Path,
    output: Path,
    threshold: float = DEFAULT_THRESHOLD,
    gap: float = DEFAULT_GAP,
    padding: float = DEFAULT_PADDING,
) -> dict[str, Any]:
    """Detect quiet stretches and write a validated Stillloom sequence JSON with retained clips."""
    if isinstance(source, str) and not source.strip():
        raise ValueError("source path must be non-empty")
    if isinstance(output, str) and not output.strip():
        raise ValueError("output path must be non-empty")

    threshold_db = _require_number(threshold, "threshold")
    if threshold_db < -120.0 or threshold_db > 0.0:
        raise ValueError(f"threshold must be between -120 and 0 dB, got {threshold_db:g}")
    gap_sec = _require_number(gap, "gap")
    if gap_sec <= 0.0:
        raise ValueError(f"gap must be > 0, got {gap_sec:g}")
    padding_sec = _require_number(padding, "padding")
    if padding_sec < 0.0:
        raise ValueError(f"padding must be >= 0, got {padding_sec:g}")

    output_path = Path(output)
    if "\x00" in str(output_path):
        raise ValueError("output path must not contain null bytes")
    if output_path.suffix.lower() != ".json":
        raise ValueError("cut-silence output must end in .json")

    media = _inspect(source)
    source_resolved = Path(media.path)
    output_path = _validate_output_path(output_path, source_resolved)

    fps = _probe_fps(media)
    silences = _detect_silences(media, threshold_db, gap_sec)
    retained, kept_full_clip = _compute_retained_segments(
        silences, media.duration, padding_sec, fps
    )

    output_parent = output_path.parent.resolve()
    try:
        rebased_source = os.path.relpath(source_resolved, output_parent)
    except ValueError:
        rebased_source = str(source_resolved)

    scenes = [
        {
            "name": f"segment-{idx}",
            "file": rebased_source,
            "trimStart": start,
            "trimEnd": end,
        }
        for idx, (start, end) in enumerate(retained, start=1)
    ]
    sequence_doc = {
        "version": SCHEMA_VERSION,
        "canvas": {
            "width": _canvas_dim(media.width),
            "height": _canvas_dim(media.height),
            "fps": fps,
            "fit": DEFAULT_FIT,
            "background": DEFAULT_BACKGROUND,
        },
        "scenes": scenes,
    }
    serialized = json.dumps(sequence_doc, ensure_ascii=False, indent=2) + "\n"

    tmp_path: Path | None = None
    replaced = False
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="\n",
            dir=output_path.parent,
            prefix=f".{output_path.name}.",
            suffix=".tmp.json",
            delete=False,
        ) as tmp_file:
            tmp_path = Path(tmp_file.name)
            tmp_file.write(serialized)
            tmp_file.flush()
            os.fsync(tmp_file.fileno())

        load_sequence(tmp_path)
        os.replace(tmp_path, output_path)
        replaced = True
    finally:
        if tmp_path is not None and not replaced:
            tmp_path.unlink(missing_ok=True)

    resolved_out = output_path.resolve()
    retained_duration = round(sum(end - start for start, end in retained), 6)
    removed_duration = max(0.0, round(media.duration - retained_duration, 6))
    return {
        "sequence": str(resolved_out),
        "output": str(resolved_out),
        "source": rebased_source,
        "source_duration": round(media.duration, 6),
        "retained_duration": retained_duration,
        "removed_duration": removed_duration,
        "threshold": threshold_db,
        "gap": gap_sec,
        "padding": padding_sec,
        "kept_full_clip": kept_full_clip,
        "silences": [
            {
                "start": round(s, 3),
                "end": round(e, 3),
                "duration": round(e - s, 3),
            }
            for s, e in silences
        ],
        "segments": [
            {
                "name": scene["name"],
                "start": scene["trimStart"],
                "end": scene["trimEnd"],
                "duration": round(scene["trimEnd"] - scene["trimStart"], 3),
            }
            for scene in scenes
        ],
        "scenes": len(scenes),
    }
