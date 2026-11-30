"""Flexible open multitrack audio mixer and synthesizer for Stillloom videos.

Renders a strict JSON sound-design project containing an ordered list of
unlimited tracks—each referencing local audio/media files or deterministic
synthetic sources (tone, noise, silence)—into a lossless PCM WAV file using
bounded-memory block processing.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import tempfile
from typing import Any, BinaryIO
import wave

import numpy as np

from .media import (
    _duration_from_tags,
    _duration_from_ts,
    _parse_float,
    _parse_fraction,
    _parse_positive_float,
    _read_exact,
    _read_stderr_file,
    _terminate_process,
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

MIN_SAMPLE_RATE = 8000
MAX_SAMPLE_RATE = 192000
DEFAULT_CHANNELS = 2
ALLOWED_CHANNELS = (1, 2)
DEFAULT_BIT_DEPTH = 16
ALLOWED_BIT_DEPTHS = (16, 24)
MAX_VOLUME = 8.0
DEFAULT_VOLUME = 1.0
DEFAULT_PAN = 0.0

SOURCE_TYPES = ("file", "tone", "noise", "silence")
WAVEFORMS = ("sine", "square", "triangle", "sawtooth")
NOISE_COLORS = ("white", "pink", "brown")
FADE_CURVES = ("linear", "equalPower", "smooth")

# Block size in frames (~0.34 s at 48 kHz; ~256 KB per float64 stereo buffer).
BLOCK_FRAMES = 16384
# Maximum frames cached in RAM for short looped file clips (~10.9 s at 48 kHz).
_LOOP_CACHE_MAX_FRAMES = 524_288
# Total float32 cache budget across all looped file clips (32 MB).
_LOOP_CACHE_TOTAL_BYTES = 32 * 1024 * 1024
# Standard 32-bit RIFF WAV payload ceiling (with safe header headroom).
_MAX_WAV_DATA_BYTES = 0xFFFF_F000

_PROTOCOL_WHITELIST = "file"
_EPS = 1e-6
_OFFSET_EPS = 1e-3

_ROOT_KEYS = frozenset(
    {"version", "duration", "sampleRate", "channels", "bitDepth", "masterVolume", "tracks"}
)
_TRACK_COMMON_KEYS = frozenset({"name", "mute", "volume", "pan", "automation", "ducking"})
_CLIP_PLACEMENT_KEYS = frozenset(
    {"start", "duration", "end", "trimStart", "trimEnd", "loop", "fadeIn", "fadeOut", "fadeCurve"}
)
_CLIP_MIX_KEYS = frozenset({"volume", "pan", "automation"})
_SOURCE_KEYS: dict[str, frozenset[str]] = {
    "file": frozenset({"file"}),
    "tone": frozenset({"frequency", "endFrequency", "waveform", "phase"}),
    "noise": frozenset({"color", "seed"}),
    "silence": frozenset(),
}
_AUTOMATION_KEY_FIELDS = frozenset({"at", "volume"})
_DUCKING_KEYS = frozenset({"source", "amount", "threshold", "attack", "release"})


@dataclass(frozen=True)
class _AudioMediaInfo:
    path: str
    duration: float
    audio_index: int
    sample_rate: int | None
    channels: int
    audio_start: float


def _require_bool(value: Any, name: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"{name} must be a boolean, got {_type_name(value)}")
    return value


def _parse_name(raw: Any, label: str) -> str:
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError(f"{label} must be a non-empty string")
    if any(ord(ch) < 32 for ch in raw):
        raise ValueError(f"{label} must not contain control characters")
    return raw.strip()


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


def _parse_choice(raw: Any, allowed: tuple[str, ...], name: str) -> str:
    if not isinstance(raw, str) or raw not in allowed:
        opts = ", ".join(repr(item) for item in allowed)
        raise ValueError(f"{name} must be one of {opts}, got {raw!r}")
    return raw


def _parse_automation(
    raw: Any, name: str, *, max_time: float | None = None
) -> list[dict[str, float]]:
    if not isinstance(raw, list):
        raise ValueError(f"{name} must be a JSON array, got {_type_name(raw)}")
    points: list[dict[str, float]] = []
    prev_at: float | None = None
    for idx, entry in enumerate(raw):
        label = f"{name}[{idx}]"
        obj = _require_dict(entry, label, _AUTOMATION_KEY_FIELDS)
        if "at" not in obj:
            raise ValueError(f"{label}.at is required")
        if "volume" not in obj:
            raise ValueError(f"{label}.volume is required")
        at = _require_range(obj["at"], f"{label}.at", lo=0.0, hi=max_time)
        if prev_at is not None and at <= prev_at:
            raise ValueError(f"{label}.at ({at:g}) must be greater than previous ({prev_at:g})")
        vol = _require_range(obj["volume"], f"{label}.volume", lo=0.0, hi=MAX_VOLUME)
        points.append({"at": at, "volume": vol})
        prev_at = at
    return points


def _parse_ducking(raw: Any, name: str) -> dict[str, Any] | None:
    if raw is None:
        return None
    obj = _require_dict(raw, name, _DUCKING_KEYS)
    if "source" not in obj:
        raise ValueError(f"{name}.source is required")
    source = _parse_name(obj["source"], f"{name}.source")
    amount = (
        _require_range(obj["amount"], f"{name}.amount", lo=0.0, hi=1.0)
        if "amount" in obj
        else 0.6
    )
    threshold = (
        _require_range(obj["threshold"], f"{name}.threshold", lo=0.0, lo_inclusive=False, hi=1.0)
        if "threshold" in obj
        else 0.02
    )
    attack = (
        _require_range(obj["attack"], f"{name}.attack", lo=0.0, lo_inclusive=False, hi=5.0)
        if "attack" in obj
        else 0.03
    )
    release = (
        _require_range(obj["release"], f"{name}.release", lo=0.0, lo_inclusive=False, hi=10.0)
        if "release" in obj
        else 0.25
    )
    return {
        "source": source,
        "amount": amount,
        "threshold": threshold,
        "attack": attack,
        "release": release,
    }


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


def _parse_clip_body(
    obj: dict[str, Any],
    base_dir: Path,
    name: str,
    *,
    project_duration: float,
    sample_rate: int,
    include_mix_fields: bool,
) -> dict[str, Any]:
    if "type" not in obj:
        raise ValueError(f"{name}.type is required")
    source_type = _parse_choice(obj["type"], SOURCE_TYPES, f"{name}.type")

    allowed = {"type"} | _CLIP_PLACEMENT_KEYS | _SOURCE_KEYS[source_type]
    if include_mix_fields:
        allowed |= _CLIP_MIX_KEYS
    else:
        allowed |= _TRACK_COMMON_KEYS
    _require_dict(obj, name, allowed)

    start = (
        _require_range(obj["start"], f"{name}.start", lo=0.0)
        if "start" in obj
        else 0.0
    )
    if start >= project_duration - _EPS:
        raise ValueError(
            f"{name}.start ({start:g}s) must be less than project duration ({project_duration:g}s)"
        )

    has_dur = "duration" in obj and obj["duration"] is not None
    has_end = "end" in obj and obj["end"] is not None
    if has_dur and has_end:
        raise ValueError(f"{name} cannot specify both 'duration' and 'end'")

    clip_duration: float | None = None
    if has_dur:
        clip_duration = _require_range(
            obj["duration"], f"{name}.duration", lo=0.0, lo_inclusive=False
        )
    elif has_end:
        clip_end = _require_number(obj["end"], f"{name}.end")
        if clip_end <= start:
            raise ValueError(
                f"{name}.end ({clip_end:g}) must be greater than {name}.start ({start:g})"
            )
        clip_duration = clip_end - start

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
    fade_curve = (
        _parse_choice(obj["fadeCurve"], FADE_CURVES, f"{name}.fadeCurve")
        if "fadeCurve" in obj
        else "linear"
    )

    clip: dict[str, Any] = {
        "type": source_type,
        "start": start,
        "duration": clip_duration,
        "trimStart": trim_start,
        "trimEnd": trim_end,
        "loop": loop,
        "fadeIn": fade_in,
        "fadeOut": fade_out,
        "fadeCurve": fade_curve,
    }

    if include_mix_fields:
        clip["volume"] = (
            _require_range(obj["volume"], f"{name}.volume", lo=0.0, hi=MAX_VOLUME)
            if "volume" in obj
            else DEFAULT_VOLUME
        )
        clip["pan"] = (
            _require_range(obj["pan"], f"{name}.pan", lo=-1.0, hi=1.0)
            if "pan" in obj
            else DEFAULT_PAN
        )
        clip["automation"] = (
            _parse_automation(obj["automation"], f"{name}.automation")
            if "automation" in obj
            else []
        )
    else:
        # Direct single-source track applies volume/pan/automation at the track level.
        clip["volume"] = DEFAULT_VOLUME
        clip["pan"] = DEFAULT_PAN
        clip["automation"] = []

    nyquist = sample_rate / 2.0
    if source_type == "file":
        if "file" not in obj:
            raise ValueError(f"{name}.file is required when type is 'file'")
        clip["file"] = _parse_local_file(obj["file"], base_dir, f"{name}.file")
    elif source_type == "tone":
        if "frequency" not in obj:
            raise ValueError(f"{name}.frequency is required when type is 'tone'")
        clip["frequency"] = _require_range(
            obj["frequency"],
            f"{name}.frequency",
            lo=0.0,
            hi=nyquist,
            lo_inclusive=False,
            hi_inclusive=False,
        )
        if "endFrequency" in obj and obj["endFrequency"] is not None:
            clip["endFrequency"] = _require_range(
                obj["endFrequency"],
                f"{name}.endFrequency",
                lo=0.0,
                hi=nyquist,
                lo_inclusive=False,
                hi_inclusive=False,
            )
        else:
            clip["endFrequency"] = None
        clip["waveform"] = (
            _parse_choice(obj["waveform"], WAVEFORMS, f"{name}.waveform")
            if "waveform" in obj
            else "sine"
        )
        clip["phase"] = (
            _require_number(obj["phase"], f"{name}.phase")
            if "phase" in obj
            else 0.0
        )
    elif source_type == "noise":
        clip["color"] = (
            _parse_choice(obj["color"], NOISE_COLORS, f"{name}.color")
            if "color" in obj
            else "white"
        )
        if "seed" in obj:
            seed = _require_int(obj["seed"], f"{name}.seed")
            if seed < 0:
                raise ValueError(f"{name}.seed must be >= 0, got {seed}")
            clip["seed"] = seed
        else:
            clip["seed"] = 0

    return clip


def _validate_ducking_graph(tracks: list[dict[str, Any]]) -> list[int]:
    """Validate ducking references and return a topological evaluation order."""
    name_to_idx = {track["name"]: idx for idx, track in enumerate(tracks)}
    deps: dict[int, int | None] = {}
    for idx, track in enumerate(tracks):
        duck = track["ducking"]
        if duck is None:
            deps[idx] = None
            continue
        src_name = duck["source"]
        if src_name not in name_to_idx:
            raise ValueError(
                f"track {track['name']!r} ducking.source references unknown track {src_name!r}"
            )
        src_idx = name_to_idx[src_name]
        if src_idx == idx:
            raise ValueError(f"track {track['name']!r} cannot duck under itself")
        deps[idx] = src_idx

    # DFS topological sort preserving declared track order as tie-breaker.
    state: list[int] = [0] * len(tracks)  # 0=unvisited, 1=visiting, 2=done
    order: list[int] = []

    def visit(node: int, chain: list[str]) -> None:
        if state[node] == 2:
            return
        if state[node] == 1:
            cycle = " -> ".join([*chain, tracks[node]["name"]])
            raise ValueError(f"circular ducking dependency detected: {cycle}")
        state[node] = 1
        dep = deps[node]
        if dep is not None:
            visit(dep, [*chain, tracks[node]["name"]])
        state[node] = 2
        order.append(node)

    for idx in range(len(tracks)):
        if state[idx] == 0:
            visit(idx, [])
    return order


def load_mix(path: Path) -> dict[str, Any]:
    """Load, validate, and normalize a Stillloom multitrack audio JSON project."""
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

    root = _require_dict(raw, "mix", _ROOT_KEYS)
    if "version" not in root:
        raise ValueError("mix.version is required")
    version = _require_int(root["version"], "mix.version")
    if version != SCHEMA_VERSION:
        raise ValueError(f"unsupported mix.version {version} (expected {SCHEMA_VERSION})")

    if "duration" not in root:
        raise ValueError("mix.duration is required")
    duration = _require_range(root["duration"], "mix.duration", lo=0.0, lo_inclusive=False)

    if "sampleRate" not in root:
        raise ValueError("mix.sampleRate is required")
    sample_rate = _require_int(root["sampleRate"], "mix.sampleRate")
    if sample_rate < MIN_SAMPLE_RATE or sample_rate > MAX_SAMPLE_RATE:
        raise ValueError(
            f"mix.sampleRate must be between {MIN_SAMPLE_RATE} and "
            f"{MAX_SAMPLE_RATE}, got {sample_rate}"
        )

    if "channels" in root:
        channels = _require_int(root["channels"], "mix.channels")
        if channels not in ALLOWED_CHANNELS:
            raise ValueError(f"mix.channels must be 1 or 2, got {channels}")
    else:
        channels = DEFAULT_CHANNELS

    if "bitDepth" in root:
        bit_depth = _require_int(root["bitDepth"], "mix.bitDepth")
        if bit_depth not in ALLOWED_BIT_DEPTHS:
            raise ValueError(f"mix.bitDepth must be 16 or 24, got {bit_depth}")
    else:
        bit_depth = DEFAULT_BIT_DEPTH

    master_volume = (
        _require_range(root["masterVolume"], "mix.masterVolume", lo=0.0, hi=MAX_VOLUME)
        if "masterVolume" in root
        else DEFAULT_VOLUME
    )

    total_frames = round(duration * sample_rate)
    if total_frames < 1:
        raise ValueError(
            f"mix.duration ({duration:g}s) produces fewer than 1 sample at {sample_rate} Hz"
        )
    total_bytes = total_frames * channels * (bit_depth // 8)
    if total_bytes > _MAX_WAV_DATA_BYTES:
        raise ValueError(
            f"mix WAV payload ({total_bytes} bytes) exceeds 32-bit RIFF WAV limit"
        )

    if "tracks" not in root:
        raise ValueError("mix.tracks is required")
    raw_tracks = root["tracks"]
    if not isinstance(raw_tracks, list):
        raise ValueError(f"mix.tracks must be a JSON array, got {_type_name(raw_tracks)}")
    if not raw_tracks:
        raise ValueError("mix.tracks must contain at least one track")

    base_dir = project_path.resolve().parent
    seen_names: set[str] = set()
    tracks: list[dict[str, Any]] = []

    for idx, entry in enumerate(raw_tracks):
        label = f"tracks[{idx}]"
        if not isinstance(entry, dict):
            raise ValueError(f"{label} must be a JSON object, got {_type_name(entry)}")
        if "name" not in entry:
            raise ValueError(f"{label}.name is required")
        track_name = _parse_name(entry["name"], f"{label}.name")
        if track_name in seen_names:
            raise ValueError(f"duplicate track name {track_name!r}")
        seen_names.add(track_name)

        mute = _require_bool(entry["mute"], f"{label}.mute") if "mute" in entry else False
        volume = (
            _require_range(entry["volume"], f"{label}.volume", lo=0.0, hi=MAX_VOLUME)
            if "volume" in entry
            else DEFAULT_VOLUME
        )
        pan = (
            _require_range(entry["pan"], f"{label}.pan", lo=-1.0, hi=1.0)
            if "pan" in entry
            else DEFAULT_PAN
        )
        automation = (
            _parse_automation(entry["automation"], f"{label}.automation", max_time=duration)
            if "automation" in entry
            else []
        )
        ducking = (
            _parse_ducking(entry["ducking"], f"{label}.ducking")
            if "ducking" in entry
            else None
        )

        has_type = "type" in entry
        has_clips = "clips" in entry
        if has_type == has_clips:
            raise ValueError(
                f"{label} ({track_name!r}) must specify either 'type' or 'clips' (not both)"
            )

        clips: list[dict[str, Any]] = []
        if has_type:
            clip = _parse_clip_body(
                entry,
                base_dir,
                f"{label} ({track_name!r})",
                project_duration=duration,
                sample_rate=sample_rate,
                include_mix_fields=False,
            )
            clips.append(clip)
        else:
            _require_dict(entry, label, _TRACK_COMMON_KEYS | {"clips"})
            raw_clips = entry["clips"]
            if not isinstance(raw_clips, list):
                raise ValueError(
                    f"{label}.clips must be a JSON array, got {_type_name(raw_clips)}"
                )
            if not raw_clips:
                raise ValueError(f"{label}.clips must contain at least one clip")
            for c_idx, raw_clip in enumerate(raw_clips):
                c_label = f"{label}.clips[{c_idx}]"
                if not isinstance(raw_clip, dict):
                    raise ValueError(
                        f"{c_label} must be a JSON object, got {_type_name(raw_clip)}"
                    )
                clips.append(
                    _parse_clip_body(
                        raw_clip,
                        base_dir,
                        c_label,
                        project_duration=duration,
                        sample_rate=sample_rate,
                        include_mix_fields=True,
                    )
                )

        tracks.append(
            {
                "name": track_name,
                "mute": mute,
                "volume": volume,
                "pan": pan,
                "automation": automation,
                "ducking": ducking,
                "clips": clips,
            }
        )

    _validate_ducking_graph(tracks)

    return {
        "version": version,
        "duration": duration,
        "sampleRate": sample_rate,
        "channels": channels,
        "bitDepth": bit_depth,
        "masterVolume": master_volume,
        "tracks": tracks,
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
            rate = _parse_fraction(stream.get("time_base"), "/")
            if rate is not None:
                frame_dur = rate[0] / rate[1]
        if frame_dur is not None and frame_dur > 0.0:
            est_end = max_t + frame_dur
            if max_end is None or est_end > max_end:
                max_end = est_end

    if max_end is None:
        return None
    total = max_end - min_t
    return total if math.isfinite(total) and total > 0.0 else None


def _probe_audio(path: str) -> _AudioMediaInfo:
    source_path = Path(path)
    if not source_path.exists():
        raise FileNotFoundError(f"audio file not found: {path}")
    if not source_path.is_file():
        raise ValueError(f"audio path is not a file: {path}")
    resolved = str(source_path.resolve(strict=True))

    data = _run_ffprobe(
        ["-show_format", "-show_streams", "-of", "json", "--", resolved],
        resolved,
    )
    streams = data.get("streams")
    if not isinstance(streams, list):
        raise RuntimeError(f"ffprobe returned no streams list for {resolved}")

    audio_stream: dict[str, Any] | None = None
    for stream in streams:
        if isinstance(stream, dict) and stream.get("codec_type") == "audio":
            audio_stream = stream
            break
    if audio_stream is None:
        raise ValueError(f"no audio stream found in {resolved}")
    if "index" not in audio_stream:
        raise RuntimeError(f"audio stream missing index in {resolved}")

    audio_index = int(audio_stream["index"])
    fmt = data.get("format") if isinstance(data.get("format"), dict) else {}

    duration: float | None = None
    for candidate in (
        _duration_from_ts(audio_stream),
        _parse_positive_float(audio_stream.get("duration")),
        _duration_from_tags(audio_stream),
    ):
        if candidate is not None:
            duration = candidate
            break
    if duration is None:
        duration = _duration_from_packets(resolved, audio_index, audio_stream)
    if duration is None:
        duration = _parse_positive_float(fmt.get("duration"))
    if duration is None:
        raise ValueError(f"could not determine audio duration for {resolved}")

    sample_rate: int | None = None
    sr_raw = audio_stream.get("sample_rate")
    if sr_raw is not None:
        try:
            sr_val = int(sr_raw)
            if sr_val > 0:
                sample_rate = sr_val
        except (TypeError, ValueError):
            sample_rate = None

    channels = 1
    ch_raw = audio_stream.get("channels")
    if ch_raw is not None and not isinstance(ch_raw, bool):
        try:
            ch_val = int(ch_raw)
            if ch_val > 0:
                channels = ch_val
        except (TypeError, ValueError):
            channels = 1

    audio_start = _parse_float(audio_stream.get("start_time"))
    if audio_start is None:
        audio_start = 0.0

    return _AudioMediaInfo(
        path=resolved,
        duration=duration,
        audio_index=audio_index,
        sample_rate=sample_rate,
        channels=channels,
        audio_start=audio_start,
    )


def _validate_output_path(output: Path, protected_inputs: set[Path]) -> Path:
    output_path = Path(output)
    if not str(output_path).strip():
        raise ValueError("output path must be non-empty")
    if "\x00" in str(output_path):
        raise ValueError("output path must not contain null bytes")
    if output_path.suffix.lower() != ".wav":
        raise ValueError("mixer output must end in .wav")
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


def _pan_gains(pan: float) -> tuple[float, float]:
    """0 dB-center cosine stereo pan law: (-1 -> (1, 0), 0 -> (1, 1), +1 -> (0, 1))."""
    if pan == 0.0:
        return 1.0, 1.0
    if pan < 0.0:
        return 1.0, math.cos(-pan * (math.pi * 0.5))
    return math.cos(pan * (math.pi * 0.5)), 1.0


def _apply_pan(buf: np.ndarray, pan: float) -> None:
    if buf.shape[1] != 2 or pan == 0.0:
        return
    gl, gr = _pan_gains(pan)
    if gl != 1.0:
        buf[:, 0] *= gl
    if gr != 1.0:
        buf[:, 1] *= gr


def _shape_fade(u: np.ndarray, curve: str) -> np.ndarray:
    if curve == "linear":
        return u
    if curve == "equalPower":
        return np.sin(u * (math.pi * 0.5))
    # curve == "smooth"
    return 0.5 - 0.5 * np.cos(u * math.pi)


def _apply_fades(
    buf: np.ndarray,
    k0: int,
    effective_frames: int,
    fade_in_samples: int,
    fade_out_samples: int,
    curve: str,
) -> None:
    n = buf.shape[0]
    if n == 0:
        return
    if fade_in_samples > 0 and k0 < fade_in_samples:
        end = min(n, fade_in_samples - k0)
        idx = np.arange(k0, k0 + end, dtype=np.float64)
        u = np.clip(idx / float(fade_in_samples), 0.0, 1.0)
        buf[:end] *= _shape_fade(u, curve)[:, None]

    if fade_out_samples > 0:
        fade_out_start = effective_frames - fade_out_samples
        k1 = k0 + n
        if k1 > fade_out_start:
            lo = max(0, fade_out_start - k0)
            idx = np.arange(k0 + lo, k1, dtype=np.float64)
            rem = (effective_frames - 1) - idx
            u = np.clip(rem / float(fade_out_samples), 0.0, 1.0)
            buf[lo:] *= _shape_fade(u, curve)[:, None]


def _eval_automation(
    points: list[dict[str, float]],
    sample_start: int,
    count: int,
    sample_rate: int,
) -> np.ndarray | None:
    if not points or count == 0:
        return None
    if len(points) == 1:
        return np.full(count, points[0]["volume"], dtype=np.float64)
    times = np.arange(sample_start, sample_start + count, dtype=np.float64) / float(sample_rate)
    xp = np.fromiter((p["at"] for p in points), dtype=np.float64, count=len(points))
    fp = np.fromiter((p["volume"] for p in points), dtype=np.float64, count=len(points))
    return np.interp(times, xp, fp)


def _synth_tone(
    clip: dict[str, Any],
    src_indices: np.ndarray,
    sample_rate: int,
    sweep_dur: float,
) -> np.ndarray:
    sr = float(sample_rate)
    t_local = src_indices.astype(np.float64) / sr
    freq = clip["frequency"]
    end_freq = clip["endFrequency"]
    phase = clip["phase"]

    if end_freq is None or abs(end_freq - freq) <= 1e-12 or sweep_dur <= 0.0:
        phi = phase + (2.0 * math.pi * freq) * t_local
    else:
        t_clamped = np.minimum(t_local, sweep_dur)
        rate = (end_freq - freq) / sweep_dur
        phi = phase + 2.0 * math.pi * (freq * t_clamped + 0.5 * rate * t_clamped * t_clamped)
        if np.any(t_local > sweep_dur):
            extra = np.maximum(0.0, t_local - sweep_dur)
            phi = phi + 2.0 * math.pi * end_freq * extra

    waveform = clip["waveform"]
    if waveform == "sine":
        return np.sin(phi)
    frac = (phi / (2.0 * math.pi)) % 1.0
    if waveform == "square":
        return np.where(frac < 0.5, 1.0, -1.0)
    if waveform == "triangle":
        shifted = (frac + 0.25) % 1.0
        return 1.0 - 4.0 * np.abs(shifted - 0.5)
    # sawtooth
    return 2.0 * frac - 1.0


def _iir1_chunked(x: np.ndarray, pole: float, state: float, chunk: int = 64) -> tuple[np.ndarray, float]:
    """Exact vectorized 1st-order recurrence y[n] = pole * y[n-1] + x[n]."""
    n = len(x)
    y = np.empty(n, dtype=np.float64)
    s = float(state)
    powers = pole ** np.arange(chunk, dtype=np.float64)
    inv_powers = 1.0 / powers
    for i in range(0, n, chunk):
        j = min(i + chunk, n)
        m = j - i
        p = powers[:m]
        cs = np.cumsum(x[i:j] * inv_powers[:m])
        seg = (pole * s + cs) * p
        y[i:j] = seg
        s = float(seg[-1])
    return y, s


class _NoiseStream:
    """Deterministic, bounded-memory noise generator (white, pink, brown)."""

    _PINK_POLES = (0.99886, 0.99332, 0.96900, 0.86650, 0.55000, -0.76160)
    _PINK_GAINS = (0.0555179, 0.0750759, 0.1538520, 0.3104856, 0.5329522, -0.0168980)

    def __init__(
        self,
        color: str,
        seed: int,
        trim_start_samples: int,
        seg_frames: int | None,
        loop: bool,
    ) -> None:
        self.color = color
        self.seed = seed
        self.trim_start_samples = trim_start_samples
        self.seg_frames = seg_frames
        self.loop = loop
        self._pos = 0
        self._rng: np.random.Generator | None = None
        self._pink_state: list[float] = [0.0] * 7
        self._brown_state: float = 0.0

    def _reset(self) -> None:
        self._rng = np.random.default_rng(np.random.PCG64(self.seed))
        self._pink_state = [0.0] * 7
        self._brown_state = 0.0
        self._pos = 0
        if self.trim_start_samples > 0:
            rem = self.trim_start_samples
            while rem > 0:
                step = min(rem, BLOCK_FRAMES)
                self._generate_raw(step)
                rem -= step

    def _generate_raw(self, count: int) -> np.ndarray:
        assert self._rng is not None
        white = self._rng.uniform(-1.0, 1.0, size=count)
        if self.color == "white":
            return white
        if self.color == "brown":
            out, self._brown_state = _iir1_chunked(white * 0.05, 0.995, self._brown_state)
            return np.clip(out, -1.0, 1.0)
        # Paul Kellet 7-pole pinking filter
        acc = white * 0.5362
        for idx, (pole, gain) in enumerate(zip(self._PINK_POLES, self._PINK_GAINS)):
            b, self._pink_state[idx] = _iir1_chunked(white * gain, pole, self._pink_state[idx])
            acc += b
        b6_prev = self._pink_state[6]
        b6 = np.empty(count, dtype=np.float64)
        b6[0] = b6_prev
        if count > 1:
            b6[1:] = white[:-1] * 0.115926
        self._pink_state[6] = float(white[-1] * 0.115926)
        acc += b6
        return np.clip(acc * 0.11, -1.0, 1.0)

    def read(self, count: int) -> np.ndarray:
        if self._rng is None:
            self._reset()
        if not self.loop or self.seg_frames is None:
            return self._generate_raw(count)
        out = np.empty(count, dtype=np.float64)
        written = 0
        while written < count:
            rem_in_seg = self.seg_frames - self._pos
            if rem_in_seg <= 0:
                self._reset()
                rem_in_seg = self.seg_frames
            take = min(count - written, rem_in_seg)
            out[written : written + take] = self._generate_raw(take)
            self._pos += take
            written += take
        return out


class _FileClipReader:
    """Streaming FFmpeg audio decoder with bounded memory and loop support."""

    def __init__(
        self,
        media: _AudioMediaInfo,
        *,
        trim_start: float,
        seg_dur: float,
        seg_frames: int,
        sample_rate: int,
        decode_channels: int,
        loop: bool,
        allow_loop_cache: bool,
    ) -> None:
        self.media = media
        self.trim_start = trim_start
        self.seg_dur = seg_dur
        self.seg_frames = seg_frames
        self.sample_rate = sample_rate
        self.decode_channels = decode_channels
        self.loop = loop
        self.allow_loop_cache = allow_loop_cache

        self._proc: subprocess.Popen[bytes] | None = None
        self._err_file: BinaryIO | None = None
        self._pass_frames_read = 0
        self._cache: np.ndarray | None = None
        self._cache_pos = 0
        self._eof = False

    def _build_cmd(self) -> list[str]:
        cmd = [
            "ffmpeg",
            "-nostdin",
            "-hide_banner",
            "-v",
            "error",
            "-xerror",
            "-protocol_whitelist",
            _PROTOCOL_WHITELIST,
        ]
        use_fast_seek = abs(self.media.audio_start) <= _OFFSET_EPS
        if use_fast_seek and self.trim_start > 0.0:
            cmd.extend(["-ss", f"{self.trim_start:.9f}"])
        cmd.extend(["-i", self.media.path, "-map", f"0:{self.media.audio_index}"])

        af_parts: list[str] = []
        if not use_fast_seek and self.trim_start > 0.0:
            af_parts.append("asetpts=PTS-STARTPTS")
            af_parts.append(f"atrim=start={self.trim_start:.9f}")
            af_parts.append("asetpts=PTS-STARTPTS")
        if af_parts:
            cmd.extend(["-af", ",".join(af_parts)])

        # Decode with a small safety margin so Python can read exact sample counts.
        cmd.extend(
            [
                "-t",
                f"{self.seg_dur + 0.1:.6f}",
                "-ar",
                str(self.sample_rate),
                "-ac",
                str(self.decode_channels),
                "-f",
                "f32le",
                "pipe:1",
            ]
        )
        return cmd

    def _open(self) -> None:
        self.close()
        self._err_file = tempfile.TemporaryFile()
        try:
            self._proc = subprocess.Popen(
                self._build_cmd(),
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=self._err_file,
            )
        except FileNotFoundError as exc:
            self._close_err()
            raise RuntimeError("ffmpeg is not installed or not found on PATH") from exc
        self._pass_frames_read = 0

    def _close_err(self) -> str:
        if self._err_file is None:
            return ""
        text = _read_stderr_file(self._err_file)
        try:
            self._err_file.close()
        except OSError:
            pass
        self._err_file = None
        return text

    def close(self, *, check_eof_error: bool = False) -> None:
        proc = self._proc
        self._proc = None
        if proc is None:
            self._close_err()
            return
        if proc.stdout is not None and not proc.stdout.closed:
            try:
                proc.stdout.close()
            except OSError:
                pass
        if check_eof_error:
            rc = proc.wait()
            err_text = self._close_err()
            if rc != 0:
                detail = err_text or f"exit code {rc}"
                raise RuntimeError(f"ffmpeg failed decoding {self.media.path}: {detail}")
        else:
            _terminate_process(proc)
            self._close_err()

    def _load_loop_cache(self) -> np.ndarray:
        self._open()
        assert self._proc is not None and self._proc.stdout is not None
        frame_bytes = self.decode_channels * 4
        want_bytes = self.seg_frames * frame_bytes
        chunks: list[bytes] = []
        total = 0
        while total < want_bytes:
            piece = _read_exact(
                self._proc.stdout, min(BLOCK_FRAMES * frame_bytes, want_bytes - total)
            )
            if not piece:
                break
            chunks.append(piece)
            total += len(piece)
        hit_eof = total < want_bytes
        self.close(check_eof_error=hit_eof)

        usable = (total // frame_bytes) * frame_bytes
        if usable == 0:
            raise RuntimeError(f"decoded zero audio samples from {self.media.path}")
        raw = b"".join(chunks)[:usable]
        arr = np.frombuffer(raw, dtype="<f4").reshape((-1, self.decode_channels)).copy()
        return arr

    def read(self, count: int) -> np.ndarray:
        if count <= 0:
            return np.zeros((0, self.decode_channels), dtype=np.float64)

        if self.loop and self.allow_loop_cache:
            if self._cache is None:
                self._cache = self._load_loop_cache()
                self._cache_pos = 0
            seg_len = self._cache.shape[0]
            idx = (self._cache_pos + np.arange(count, dtype=np.int64)) % seg_len
            self._cache_pos = int((self._cache_pos + count) % seg_len)
            return self._cache[idx].astype(np.float64)

        out = np.zeros((count, self.decode_channels), dtype=np.float64)
        frame_bytes = self.decode_channels * 4
        written = 0

        while written < count:
            if self._eof and not self.loop:
                break
            if self._proc is None:
                self._open()
            assert self._proc is not None and self._proc.stdout is not None

            rem_in_seg = self.seg_frames - self._pass_frames_read
            if rem_in_seg <= 0:
                if self.loop:
                    self.close(check_eof_error=False)
                    self._open()
                    rem_in_seg = self.seg_frames
                else:
                    self.close(check_eof_error=False)
                    self._eof = True
                    break

            want_frames = min(count - written, rem_in_seg)
            raw = _read_exact(self._proc.stdout, want_frames * frame_bytes)
            got_frames = len(raw) // frame_bytes
            if got_frames > 0:
                arr = np.frombuffer(
                    raw[: got_frames * frame_bytes], dtype="<f4"
                ).reshape((got_frames, self.decode_channels))
                out[written : written + got_frames] = arr
                written += got_frames
                self._pass_frames_read += got_frames

            if got_frames < want_frames:
                frames_this_pass = self._pass_frames_read
                self.close(check_eof_error=True)
                if frames_this_pass == 0:
                    raise RuntimeError(f"decoded zero audio samples from {self.media.path}")
                if self.loop:
                    # Short tail at container EOF: seamlessly restart loop pass.
                    continue
                self._eof = True
                break

        return out


class _DuckingFollower:
    """Block-size-invariant smooth attack/release sidechain ducking follower."""

    def __init__(self, ducking: dict[str, Any], sample_rate: int) -> None:
        self.amount: float = ducking["amount"]
        self.threshold: float = ducking["threshold"]
        self.attack: float = ducking["attack"]
        self.release: float = ducking["release"]
        self.sample_rate: int = sample_rate
        self.hop: int = max(1, round(0.001 * sample_rate))
        # 10 ms 1-pole RMS envelope follower (exact across arbitrary block splits).
        self._env_pole: float = math.exp(-1.0 / max(1.0, 0.010 * sample_rate))
        self._env_sq: float = 0.0
        dt = self.hop / float(sample_rate)
        self._attack_coeff: float = 1.0 - math.exp(-dt / self.attack)
        self._release_coeff: float = 1.0 - math.exp(-dt / self.release)
        self._seg_start_gain: float = 1.0
        self._seg_end_gain: float = 1.0
        self._hop_offset: int = 0

    def compute_gain(self, sidechain: np.ndarray) -> np.ndarray:
        n = sidechain.shape[0]
        if n == 0 or self.amount <= 0.0:
            return np.ones(n, dtype=np.float64)

        power = np.mean(sidechain * sidechain, axis=1)
        env_sq, self._env_sq = _iir1_chunked(
            power * (1.0 - self._env_pole), self._env_pole, self._env_sq
        )
        rms = np.sqrt(np.maximum(env_sq, 0.0))
        thr = self.threshold
        amt = self.amount
        target_arr = 1.0 - amt * np.clip((rms - thr) / thr, 0.0, 1.0)

        curve = np.empty(n, dtype=np.float64)
        hop = self.hop
        inv_hop = 1.0 / float(hop)
        pos = 0

        while pos < n:
            if self._hop_offset == 0:
                target = float(target_arr[pos])
                prev = self._seg_end_gain
                coeff = self._attack_coeff if target < prev else self._release_coeff
                self._seg_start_gain = prev
                self._seg_end_gain = prev + coeff * (target - prev)

            take = min(hop - self._hop_offset, n - pos)
            start_g = self._seg_start_gain
            delta_g = self._seg_end_gain - start_g
            steps = np.arange(
                self._hop_offset + 1, self._hop_offset + take + 1, dtype=np.float64
            )
            curve[pos : pos + take] = start_g + delta_g * (steps * inv_hop)
            self._hop_offset = (self._hop_offset + take) % hop
            pos += take

        return curve


@dataclass
class _PreparedClip:
    clip: dict[str, Any]
    start_sample: int
    end_sample: int
    effective_frames: int
    trim_start_samples: int
    seg_frames: int | None
    sweep_dur: float
    fade_in_samples: int
    fade_out_samples: int
    file_reader: _FileClipReader | None = None
    noise_stream: _NoiseStream | None = None

    def close(self) -> None:
        if self.file_reader is not None:
            self.file_reader.close(check_eof_error=False)


def _render_clip_slice(
    prepared: _PreparedClip,
    ov_start: int,
    ov_end: int,
    sample_rate: int,
    out_channels: int,
) -> np.ndarray:
    count = ov_end - ov_start
    k0 = ov_start - prepared.start_sample
    clip = prepared.clip
    ctype = clip["type"]

    if ctype == "silence":
        return np.zeros((count, out_channels), dtype=np.float64)

    if ctype == "tone":
        k = np.arange(k0, k0 + count, dtype=np.int64)
        if prepared.seg_frames is not None:
            src_idx = (k % prepared.seg_frames) if clip["loop"] else k
        else:
            src_idx = k
        if prepared.trim_start_samples > 0:
            src_idx = src_idx + prepared.trim_start_samples
        mono = _synth_tone(clip, src_idx, sample_rate, prepared.sweep_dur)
        buf = np.repeat(mono[:, None], out_channels, axis=1)
    elif ctype == "noise":
        assert prepared.noise_stream is not None
        mono = prepared.noise_stream.read(count)
        buf = np.repeat(mono[:, None], out_channels, axis=1)
    else:
        assert prepared.file_reader is not None
        raw = prepared.file_reader.read(count)
        if raw.shape[1] == out_channels:
            buf = raw
        elif raw.shape[1] == 1 and out_channels == 2:
            buf = np.repeat(raw, 2, axis=1)
        else:
            buf = np.mean(raw, axis=1, keepdims=True)

    _apply_fades(
        buf,
        k0,
        prepared.effective_frames,
        prepared.fade_in_samples,
        prepared.fade_out_samples,
        clip["fadeCurve"],
    )

    vol = clip["volume"]
    if vol != 1.0:
        buf *= vol

    auto = _eval_automation(clip["automation"], k0, count, sample_rate)
    if auto is not None:
        buf *= auto[:, None]

    _apply_pan(buf, clip["pan"])
    return buf


def _encode_pcm_block(samples: np.ndarray, bit_depth: int) -> bytes:
    if bit_depth == 16:
        pcm = np.clip(np.rint(samples * 32767.0), -32768.0, 32767.0).astype("<i2")
        return pcm.tobytes()
    # 24-bit signed little-endian PCM
    q = np.clip(np.rint(samples * 8388607.0), -8388608.0, 8388607.0).astype("<i4")
    return q.view(np.uint8).reshape(-1, 4)[:, :3].tobytes()


def _verify_wav(
    path: Path,
    *,
    expected_sample_rate: int,
    expected_channels: int,
    expected_bit_depth: int,
    expected_frames: int,
) -> None:
    if not path.exists() or not path.is_file():
        raise RuntimeError(f"mixed WAV output was not created: {path}")
    if path.stat().st_size <= 0:
        raise RuntimeError(f"mixed WAV output is empty: {path}")
    try:
        with wave.open(str(path), "rb") as wav:
            sr = wav.getframerate()
            ch = wav.getnchannels()
            sw = wav.getsampwidth()
            frames = wav.getnframes()
    except (wave.Error, EOFError) as exc:
        raise RuntimeError(f"mixed output is not a valid PCM WAV file: {exc}") from exc

    if sr != expected_sample_rate:
        raise RuntimeError(f"WAV sample rate {sr} does not match expected {expected_sample_rate}")
    if ch != expected_channels:
        raise RuntimeError(f"WAV channels {ch} does not match expected {expected_channels}")
    if sw * 8 != expected_bit_depth:
        raise RuntimeError(
            f"WAV bit depth {sw * 8} does not match expected {expected_bit_depth}"
        )
    if frames != expected_frames:
        raise RuntimeError(f"WAV frame count {frames} does not match expected {expected_frames}")


def mix_audio(project: Path, output: Path) -> dict[str, Any]:
    """Render a Stillloom multitrack JSON sound-design project to a lossless PCM WAV."""
    project_path = Path(project)
    spec = load_mix(project_path)

    duration: float = spec["duration"]
    sample_rate: int = spec["sampleRate"]
    channels: int = spec["channels"]
    bit_depth: int = spec["bitDepth"]
    master_volume: float = spec["masterVolume"]
    tracks: list[dict[str, Any]] = spec["tracks"]

    total_frames = round(duration * sample_rate)

    # Protect project file and every referenced audio input from being overwritten.
    protected_inputs: set[Path] = {project_path.resolve()}
    for track in tracks:
        for clip in track["clips"]:
            if clip["type"] == "file":
                protected_inputs.add(Path(clip["file"]).resolve())

    output_path = _validate_output_path(Path(output), protected_inputs)

    # Probe all referenced local audio files once and validate trims/fades up front.
    media_cache: dict[str, _AudioMediaInfo] = {}
    for track in tracks:
        for clip in track["clips"]:
            if clip["type"] == "file":
                fpath = clip["file"]
                if fpath not in media_cache:
                    media_cache[fpath] = _probe_audio(fpath)

    eval_order = _validate_ducking_graph(tracks)
    sidechain_sources = {
        track["ducking"]["source"] for track in tracks if track["ducking"] is not None
    }

    prepared_tracks: list[list[_PreparedClip]] = []
    loop_cache_budget = _LOOP_CACHE_TOTAL_BYTES

    for t_idx, track in enumerate(tracks):
        t_name = track["name"]
        p_clips: list[_PreparedClip] = []
        for c_idx, clip in enumerate(track["clips"]):
            c_label = f"track {t_name!r} clip[{c_idx}]"
            start = clip["start"]
            trim_start = clip["trimStart"]
            trim_end = clip["trimEnd"]
            loop = clip["loop"]
            req_dur = clip["duration"]
            available_window = duration - start
            window_dur = min(req_dur, available_window) if req_dur is not None else available_window

            ctype = clip["type"]
            file_reader: _FileClipReader | None = None
            noise_stream: _NoiseStream | None = None
            seg_frames: int | None = None
            sweep_dur = window_dur

            if ctype == "file":
                media = media_cache[clip["file"]]
                if trim_start >= media.duration - _EPS:
                    raise ValueError(
                        f"{c_label} trimStart ({trim_start:g}s) is at or past "
                        f"audio duration ({media.duration:g}s)"
                    )
                if trim_end is not None and trim_end > media.duration + _EPS:
                    raise ValueError(
                        f"{c_label} trimEnd ({trim_end:g}s) exceeds "
                        f"audio duration ({media.duration:g}s)"
                    )
                resolved_end = min(trim_end, media.duration) if trim_end is not None else media.duration
                seg_dur = resolved_end - trim_start
                seg_frames = max(1, round(seg_dur * sample_rate))
                effective_dur = window_dur if loop else min(seg_dur, window_dur)
                decode_ch = 1 if (channels == 1 or media.channels == 1) else 2
                est_cache_bytes = seg_frames * decode_ch * 4
                allow_cache = (
                    loop
                    and seg_frames <= _LOOP_CACHE_MAX_FRAMES
                    and est_cache_bytes <= loop_cache_budget
                )
                if allow_cache:
                    loop_cache_budget -= est_cache_bytes
                if not track["mute"]:
                    file_reader = _FileClipReader(
                        media,
                        trim_start=trim_start,
                        seg_dur=seg_dur,
                        seg_frames=seg_frames,
                        sample_rate=sample_rate,
                        decode_channels=decode_ch,
                        loop=loop,
                        allow_loop_cache=allow_cache,
                    )
            else:
                seg_dur_opt = (trim_end - trim_start) if trim_end is not None else None
                if seg_dur_opt is not None:
                    seg_frames = max(1, round(seg_dur_opt * sample_rate))
                    effective_dur = window_dur if loop else min(seg_dur_opt, window_dur)
                    sweep_dur = trim_end if trim_end is not None else seg_dur_opt
                else:
                    effective_dur = window_dur
                    sweep_dur = trim_start + (req_dur if req_dur is not None else effective_dur)
                if ctype == "noise" and not track["mute"]:
                    noise_stream = _NoiseStream(
                        color=clip["color"],
                        seed=clip["seed"],
                        trim_start_samples=round(trim_start * sample_rate),
                        seg_frames=seg_frames,
                        loop=loop,
                    )

            start_sample = round(start * sample_rate)
            effective_frames = round(effective_dur * sample_rate)
            end_sample = min(total_frames, start_sample + effective_frames)
            effective_frames = end_sample - start_sample
            if effective_frames < 1:
                raise ValueError(f"{c_label} produces fewer than 1 sample at {sample_rate} Hz")

            actual_dur = effective_frames / sample_rate
            if clip["fadeIn"] + clip["fadeOut"] > actual_dur + _EPS:
                raise ValueError(
                    f"{c_label} fadeIn ({clip['fadeIn']:g}s) + fadeOut "
                    f"({clip['fadeOut']:g}s) exceeds active duration ({actual_dur:g}s)"
                )

            fade_in_samples = min(effective_frames, round(clip["fadeIn"] * sample_rate))
            fade_out_samples = min(effective_frames, round(clip["fadeOut"] * sample_rate))

            p_clips.append(
                _PreparedClip(
                    clip=clip,
                    start_sample=start_sample,
                    end_sample=end_sample,
                    effective_frames=effective_frames,
                    trim_start_samples=round(trim_start * sample_rate),
                    seg_frames=seg_frames,
                    sweep_dur=sweep_dur,
                    fade_in_samples=fade_in_samples,
                    fade_out_samples=fade_out_samples,
                    file_reader=file_reader,
                    noise_stream=noise_stream,
                )
            )
        prepared_tracks.append(p_clips)

    duck_followers: dict[int, _DuckingFollower] = {
        idx: _DuckingFollower(track["ducking"], sample_rate)
        for idx, track in enumerate(tracks)
        if track["ducking"] is not None
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    replaced = False
    peak_amp = 0.0
    clipped_samples = 0

    try:
        with tempfile.NamedTemporaryFile(
            dir=output_path.parent,
            prefix=f".{output_path.name}.",
            suffix=".tmp.wav",
            delete=False,
        ) as tmp_file:
            tmp_path = Path(tmp_file.name)

        with open(tmp_path, "wb") as raw_out:
            with wave.open(raw_out, "wb") as wav:
                wav.setnchannels(channels)
                wav.setsampwidth(bit_depth // 8)
                wav.setframerate(sample_rate)

                block_start = 0
                while block_start < total_frames:
                    block_end = min(block_start + BLOCK_FRAMES, total_frames)
                    block_len = block_end - block_start

                    mix_buf = np.zeros((block_len, channels), dtype=np.float64)
                    sidechain_bufs: dict[str, np.ndarray] = {}

                    for t_idx in eval_order:
                        track = tracks[t_idx]
                        t_name = track["name"]
                        track_buf = np.zeros((block_len, channels), dtype=np.float64)

                        if not track["mute"]:
                            for p_clip in prepared_tracks[t_idx]:
                                ov_start = max(block_start, p_clip.start_sample)
                                ov_end = min(block_end, p_clip.end_sample)
                                if ov_end > ov_start:
                                    rendered = _render_clip_slice(
                                        p_clip, ov_start, ov_end, sample_rate, channels
                                    )
                                    track_buf[
                                        ov_start - block_start : ov_end - block_start
                                    ] += rendered
                                # Close file decoder immediately once its clip finishes.
                                if (
                                    p_clip.file_reader is not None
                                    and block_end >= p_clip.end_sample
                                ):
                                    p_clip.close()

                            t_vol = track["volume"]
                            if t_vol != 1.0:
                                track_buf *= t_vol

                            t_auto = _eval_automation(
                                track["automation"], block_start, block_len, sample_rate
                            )
                            if t_auto is not None:
                                track_buf *= t_auto[:, None]

                            _apply_pan(track_buf, track["pan"])

                            if t_idx in duck_followers:
                                src_name = track["ducking"]["source"]
                                gain_curve = duck_followers[t_idx].compute_gain(
                                    sidechain_bufs[src_name]
                                )
                                track_buf *= gain_curve[:, None]

                        if t_name in sidechain_sources:
                            sidechain_bufs[t_name] = track_buf

                        mix_buf += track_buf

                    if master_volume != 1.0:
                        mix_buf *= master_volume

                    if block_len > 0:
                        block_peak = float(np.max(np.abs(mix_buf)))
                        if block_peak > peak_amp:
                            peak_amp = block_peak
                        if block_peak > 1.0:
                            clipped_samples += int(np.count_nonzero(np.abs(mix_buf) > 1.0))
                        np.clip(mix_buf, -1.0, 1.0, out=mix_buf)

                    wav.writeframesraw(_encode_pcm_block(mix_buf, bit_depth))
                    block_start = block_end

            raw_out.flush()
            os.fsync(raw_out.fileno())

        _verify_wav(
            tmp_path,
            expected_sample_rate=sample_rate,
            expected_channels=channels,
            expected_bit_depth=bit_depth,
            expected_frames=total_frames,
        )
        os.replace(tmp_path, output_path)
        replaced = True
    finally:
        for p_clips in prepared_tracks:
            for p_clip in p_clips:
                p_clip.close()
        if tmp_path is not None and not replaced:
            tmp_path.unlink(missing_ok=True)

    track_summaries = [
        {
            "name": track["name"],
            "mute": track["mute"],
            "volume": track["volume"],
            "pan": track["pan"],
            "ducking": track["ducking"]["source"] if track["ducking"] else None,
            "clips": [
                {
                    "type": p_clip.clip["type"],
                    "source": p_clip.clip["file"] if p_clip.clip["type"] == "file" else None,
                    "start": p_clip.start_sample / sample_rate,
                    "end": p_clip.end_sample / sample_rate,
                    "duration": p_clip.effective_frames / sample_rate,
                    "loop": p_clip.clip["loop"],
                }
                for p_clip in prepared_tracks[idx]
            ],
        }
        for idx, track in enumerate(tracks)
    ]

    return {
        "output": str(output_path.resolve()),
        "format": "wav",
        "codec": "pcm_s16le" if bit_depth == 16 else "pcm_s24le",
        "sampleRate": sample_rate,
        "channels": channels,
        "bitDepth": bit_depth,
        "frames": total_frames,
        "duration": total_frames / sample_rate,
        "masterVolume": master_volume,
        "peak": peak_amp,
        "clippedSamples": clipped_samples,
        "tracks": track_summaries,
    }
