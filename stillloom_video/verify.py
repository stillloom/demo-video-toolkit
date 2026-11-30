"""Rendered pixel and structural verification for Stillloom demo videos.

Compares a rendered movie (typically H.264/AAC MP4) against its validated
Stillloom project and fresh reference frames produced by the current
``Compositor``.

Scope boundary: this module checks container/stream structure (decodable
video, dimensions, frame rate, duration/frame-count timing, and audio
presence/alignment) and decoded pixel fidelity against the current renderer
within explicit lossy H.264/YUV420p compression tolerances. It does NOT
claim or verify semantic readability, text legibility, or visual intent.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import subprocess
from typing import Any

import cv2
import numpy as np

from .compositor import Compositor
from .media import (
    _MediaInfo,
    _display_dimensions,
    _duration_from_tags,
    _duration_from_ts,
    _format_fps,
    _inspect,
    _parse_float,
    _parse_fraction,
    _parse_positive_float,
    _run_ffprobe,
    _validate_rendered_frame,
    _video_duration,
)
from .project import load_project, validate_duration

# Pixel comparison tolerances calibrated for H.264 (libx264 CRF 18, yuv420p).
# Luma PSNR and luma SSIM avoid false failures from 4:2:0 chroma subsampling
# on 1px saturated UI edges, while RGB MAE catches color/chroma shifts.
MAX_MAE = 8.0
MIN_LUMA_PSNR = 30.0
MIN_SSIM = 0.96
PERFECT_PSNR_DB = 100.0

# Structural tolerances.
MIN_FPS_TOLERANCE = 0.02
FPS_REL_TOLERANCE = 0.0005
FRAME_COUNT_TOLERANCE = 1
MIN_DURATION_TOLERANCE = 0.05
MIN_START_TIME_TOLERANCE = 0.05
MIN_AUDIO_DURATION_TOLERANCE = 0.15
MAX_AUDIO_START_OFFSET = 0.1

SCOPE_LABEL = "structural-and-pixel-fidelity"
SCOPE_NOTE = (
    "Verifies stream structure and decoded pixel fidelity against fresh "
    "reference frames from the current renderer within H.264/YUV420p "
    "compression tolerances; does not verify semantic readability, text "
    "legibility, or target intent."
)


@dataclass(frozen=True)
class _MovieProbe:
    path: str
    video_index: int
    width: int
    height: int
    sar: tuple[int, int]
    codec: str | None
    pix_fmt: str | None
    fps: float | None
    nominal_fps: float | None
    duration: float
    frame_count: int | None
    start_time: float
    has_audio: bool
    audio_codec: str | None
    audio_channels: int | None
    audio_sample_rate: int | None
    audio_duration: float | None
    audio_start: float | None


def _round_metric(value: float, digits: int = 4) -> float:
    if not math.isfinite(value):
        return 0.0
    rounded = round(float(value), digits)
    return 0.0 if rounded == 0.0 else rounded


def _parse_positive_int(value: Any) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return None
    return parsed if parsed > 0 else None


def _parse_nonneg_int(value: Any) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return None
    return parsed if parsed >= 0 else None


def _count_video_packets(path: str, video_index: int) -> int | None:
    try:
        payload = _run_ffprobe(
            [
                "-v",
                "error",
                "-select_streams",
                str(video_index),
                "-count_packets",
                "-show_entries",
                "stream=nb_read_packets",
                "-of",
                "json",
                "--",
                path,
            ],
            path,
        )
    except RuntimeError:
        return None
    streams = payload.get("streams")
    if isinstance(streams, list) and streams and isinstance(streams[0], dict):
        return _parse_positive_int(streams[0].get("nb_read_packets"))
    return None


def _audio_duration(stream: dict[str, Any], fmt: dict[str, Any]) -> float | None:
    for candidate in (
        _duration_from_ts(stream),
        _parse_positive_float(stream.get("duration")),
        _duration_from_tags(stream),
        _parse_positive_float(fmt.get("duration")),
    ):
        if candidate is not None:
            return candidate
    return None


def _probe_movie(movie_path: Path) -> tuple[_MovieProbe | None, str | None]:
    """Probe the movie under test without raising on missing/invalid media."""
    if not str(movie_path).strip():
        return None, "movie path must be non-empty"
    if not movie_path.exists():
        return None, f"movie file does not exist: {movie_path}"
    if not movie_path.is_file():
        return None, f"movie path is not a file: {movie_path}"
    try:
        if movie_path.stat().st_size == 0:
            return None, f"movie file is empty (0 bytes): {movie_path}"
        resolved = str(movie_path.resolve(strict=True))
    except OSError as exc:
        return None, f"could not access movie file: {exc}"

    try:
        data = _run_ffprobe(
            [
                "-v",
                "error",
                "-show_format",
                "-show_streams",
                "-of",
                "json",
                "--",
                resolved,
            ],
            resolved,
        )
    except RuntimeError as exc:
        return None, str(exc)

    streams = data.get("streams")
    if not isinstance(streams, list):
        return None, f"ffprobe returned no streams list for {resolved}"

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

    if video_stream is None:
        return None, f"no video stream found in {resolved}"

    video_index = _parse_nonneg_int(video_stream.get("index"))
    if video_index is None:
        return None, f"video stream missing valid index in {resolved}"

    try:
        width, height = _display_dimensions(video_stream, resolved)
    except ValueError as exc:
        return None, str(exc)

    fmt = data.get("format") if isinstance(data.get("format"), dict) else {}
    has_audio = audio_stream is not None
    try:
        duration = _video_duration(resolved, video_stream, fmt, has_audio)
    except (ValueError, RuntimeError) as exc:
        return None, str(exc)

    avg_frac = _parse_fraction(video_stream.get("avg_frame_rate"), "/")
    nom_frac = _parse_fraction(video_stream.get("r_frame_rate"), "/")
    avg_fps = (avg_frac[0] / avg_frac[1]) if avg_frac is not None else None
    nom_fps = (nom_frac[0] / nom_frac[1]) if nom_frac is not None else None
    fps = avg_fps if avg_fps is not None else nom_fps

    frame_count = _parse_positive_int(video_stream.get("nb_frames"))
    if frame_count is None:
        frame_count = _count_video_packets(resolved, video_index)

    start_time = _parse_float(video_stream.get("start_time"))
    if start_time is None:
        start_time = 0.0

    sar = _parse_fraction(video_stream.get("sample_aspect_ratio"), ":") or (1, 1)
    codec = video_stream.get("codec_name")
    pix_fmt = video_stream.get("pix_fmt")

    audio_codec: str | None = None
    audio_channels: int | None = None
    audio_sample_rate: int | None = None
    audio_dur: float | None = None
    audio_start: float | None = None
    if audio_stream is not None:
        raw_acodec = audio_stream.get("codec_name")
        audio_codec = str(raw_acodec) if isinstance(raw_acodec, str) else None
        audio_channels = _parse_positive_int(audio_stream.get("channels"))
        audio_sample_rate = _parse_positive_int(audio_stream.get("sample_rate"))
        audio_dur = _audio_duration(audio_stream, fmt)
        audio_start = _parse_float(audio_stream.get("start_time"))
        if audio_start is None:
            audio_start = 0.0

    return (
        _MovieProbe(
            path=resolved,
            video_index=video_index,
            width=width,
            height=height,
            sar=sar,
            codec=str(codec) if isinstance(codec, str) else None,
            pix_fmt=str(pix_fmt) if isinstance(pix_fmt, str) else None,
            fps=fps,
            nominal_fps=nom_fps,
            duration=duration,
            frame_count=frame_count,
            start_time=start_time,
            has_audio=has_audio,
            audio_codec=audio_codec,
            audio_channels=audio_channels,
            audio_sample_rate=audio_sample_rate,
            audio_duration=audio_dur,
            audio_start=audio_start,
        ),
        None,
    )


def _clamp_frame(seconds: float, fps: float, last_frame: int) -> int:
    idx = int(round(seconds * fps))
    return max(0, min(last_frame, idx))


def _collect_effect_candidates(
    project: dict[str, Any],
    fps: float,
    last_frame: int,
) -> tuple[dict[int, list[str]], dict[int, int]]:
    """Collect candidate frame indices from project effects with labels and priority.

    Priority 1: active effect midpoints and fly-in landing boundary.
    Priority 2: effect start/end boundaries and keyframe timestamps.
    """
    labels: dict[int, list[str]] = {}
    priorities: dict[int, int] = {}

    def add(frame_idx: int, priority: int, label: str) -> None:
        bucket = labels.setdefault(frame_idx, [])
        if label not in bucket:
            bucket.append(label)
        prev = priorities.get(frame_idx)
        if prev is None or priority < prev:
            priorities[frame_idx] = priority

    fly_in = project.get("flyIn")
    if isinstance(fly_in, dict):
        start = float(fly_in.get("start", 0.0))
        duration = float(fly_in.get("duration", 0.0))
        if duration > 0.0:
            add(_clamp_frame(start, fps, last_frame), 2, "flyIn.start")
            add(_clamp_frame(start + 0.5 * duration, fps, last_frame), 1, "flyIn.mid")
            add(_clamp_frame(start + duration, fps, last_frame), 1, "flyIn.end")

    for group in ("zooms", "spotlights", "overlays", "loupes"):
        entries = project.get(group)
        if not isinstance(entries, list):
            continue
        for idx, item in enumerate(entries):
            if not isinstance(item, dict):
                continue
            start = _parse_float(item.get("start"))
            end = _parse_float(item.get("end"))
            if start is None or end is None or end <= start:
                continue
            mid = 0.5 * (start + end)
            add(_clamp_frame(mid, fps, last_frame), 1, f"{group}[{idx}].mid")
            add(_clamp_frame(start, fps, last_frame), 2, f"{group}[{idx}].start")
            add(_clamp_frame(end, fps, last_frame), 2, f"{group}[{idx}].end")

    cursor = project.get("cursor")
    if isinstance(cursor, dict):
        start = _parse_float(cursor.get("start"))
        end = _parse_float(cursor.get("end"))
        if start is not None and end is not None and end > start:
            add(_clamp_frame(0.5 * (start + end), fps, last_frame), 1, "cursor.mid")
            add(_clamp_frame(start, fps, last_frame), 2, "cursor.start")
            add(_clamp_frame(end, fps, last_frame), 2, "cursor.end")
        keyframes = cursor.get("keyframes")
        if isinstance(keyframes, list):
            for idx, kf in enumerate(keyframes):
                if isinstance(kf, dict):
                    at = _parse_float(kf.get("at"))
                    if at is not None:
                        prio = 1 if kf.get("click") else 2
                        tag = f"cursor.click[{idx}]" if kf.get("click") else f"cursor.key[{idx}]"
                        add(_clamp_frame(at, fps, last_frame), prio, tag)

    poses = project.get("poses")
    if isinstance(poses, list):
        for idx, pose in enumerate(poses):
            if isinstance(pose, dict):
                at = _parse_float(pose.get("at"))
                if at is not None:
                    add(_clamp_frame(at, fps, last_frame), 2, f"poses[{idx}]")

    return labels, priorities


def _select_sample_frames(
    project: dict[str, Any],
    fps: float,
    total_frames: int,
    samples: int,
) -> list[tuple[int, list[str]]]:
    """Select up to ``samples`` distinct frame indices spanning timeline and effect boundaries."""
    last_frame = max(0, total_frames - 1)
    count = min(samples, last_frame + 1)
    effect_labels, effect_priorities = _collect_effect_candidates(project, fps, last_frame)

    if count == 1:
        frame_idx = last_frame // 2
        reasons = list(effect_labels.get(frame_idx, []))
        if not reasons:
            reasons.append("midpoint" if last_frame > 0 else "start")
        return [(frame_idx, reasons)]

    selected: set[int] = {0, last_frame}

    # Greedily add effect candidates by priority tier, preferring maximum temporal spread.
    for tier in (1, 2):
        while len(selected) < count:
            candidates = [
                idx
                for idx, prio in effect_priorities.items()
                if prio == tier and idx not in selected
            ]
            if not candidates:
                break
            best = max(
                candidates,
                key=lambda idx: (min(abs(idx - s) for s in selected), -idx),
            )
            selected.add(best)

    # Fill any remaining sample slots evenly across the timeline.
    if len(selected) < count:
        if len(selected) == 2:
            uniform = [round(i * last_frame / (count - 1)) for i in range(count)]
            selected.update(uniform)
        while len(selected) < count:
            ordered = sorted(selected)
            best_gap = -1
            best_mid: int | None = None
            for left, right in zip(ordered, ordered[1:]):
                gap = right - left
                if gap > 1 and gap > best_gap:
                    mid = (left + right) // 2
                    if mid not in selected:
                        best_gap = gap
                        best_mid = mid
            if best_mid is None:
                break
            selected.add(best_mid)

    result: list[tuple[int, list[str]]] = []
    for idx in sorted(selected):
        reasons: list[str] = []
        if idx == 0:
            reasons.append("start")
        if idx == last_frame and last_frame > 0:
            reasons.append("end")
        for tag in effect_labels.get(idx, []):
            if tag not in reasons:
                reasons.append(tag)
        if not reasons:
            reasons.append("uniform")
        result.append((idx, reasons))
    return result


def _decode_selected_frames(
    path: str,
    video_index: int,
    vf: str,
    width: int,
    height: int,
    max_frames: int,
) -> tuple[list[np.ndarray], str | None]:
    """Decode selected BGR24 frames in a single FFmpeg pass."""
    cmd = [
        "ffmpeg",
        "-nostdin",
        "-hide_banner",
        "-v",
        "error",
        "-xerror",
        "-i",
        path,
        "-map",
        f"0:{video_index}",
        "-vf",
        vf,
        "-fps_mode",
        "passthrough",
        "-frames:v",
        str(max_frames),
        "-pix_fmt",
        "bgr24",
        "-f",
        "rawvideo",
        "pipe:1",
    ]
    try:
        completed = subprocess.run(
            cmd,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            check=False,
        )
    except FileNotFoundError as exc:
        raise RuntimeError("ffmpeg is not installed or not found on PATH") from exc

    stderr_text = completed.stderr.decode("utf-8", errors="replace").strip()
    if completed.returncode != 0:
        detail = stderr_text or f"exit code {completed.returncode}"
        return [], f"ffmpeg decode failed: {detail}"

    frame_bytes = width * height * 3
    raw = completed.stdout
    if len(raw) % frame_bytes != 0:
        return (
            [],
            f"truncated frame decoded ({len(raw)} bytes is not a multiple of {frame_bytes})",
        )

    decoded_count = len(raw) // frame_bytes
    if decoded_count == 0:
        return [], None

    arr = np.frombuffer(raw, dtype=np.uint8).reshape((decoded_count, height, width, 3))
    return [arr[i].copy() for i in range(decoded_count)], None


def _decode_source_samples(
    media: _MediaInfo,
    fps_str: str,
    frame_indices: list[int],
) -> tuple[dict[int, np.ndarray], str | None]:
    select_expr = "+".join(f"eq(n\\,{idx})" for idx in frame_indices)
    vf = (
        f"setpts=PTS-STARTPTS,"
        f"fps={fps_str}:start_time=0:eof_action=pass,"
        f"select={select_expr},"
        f"scale={media.width}:{media.height}:flags=lanczos,"
        f"setsar=1"
    )
    decoded, err = _decode_selected_frames(
        media.path,
        media.video_index,
        vf,
        media.width,
        media.height,
        len(frame_indices),
    )
    if err is not None:
        return {}, err
    return {frame_indices[i]: decoded[i] for i in range(min(len(decoded), len(frame_indices)))}, None


def _decode_movie_samples(
    movie: _MovieProbe,
    frame_indices: list[int],
) -> tuple[dict[int, np.ndarray], str | None]:
    select_expr = "+".join(f"eq(n\\,{idx})" for idx in frame_indices)
    parts = [f"select={select_expr}"]
    if movie.sar[0] != movie.sar[1]:
        parts.append(f"scale={movie.width}:{movie.height}:flags=lanczos")
        parts.append("setsar=1")
    vf = ",".join(parts)
    decoded, err = _decode_selected_frames(
        movie.path,
        movie.video_index,
        vf,
        movie.width,
        movie.height,
        len(frame_indices),
    )
    if err is not None:
        return {}, err
    return {frame_indices[i]: decoded[i] for i in range(min(len(decoded), len(frame_indices)))}, None


def _compute_luma_ssim(ref_bgr: np.ndarray, got_bgr: np.ndarray) -> float:
    """Compute standard Wang-Bovik SSIM on 8-bit luminance."""
    a = cv2.cvtColor(ref_bgr, cv2.COLOR_BGR2GRAY).astype(np.float64)
    b = cv2.cvtColor(got_bgr, cv2.COLOR_BGR2GRAY).astype(np.float64)

    h, w = a.shape
    ksize = min(11, h if h % 2 == 1 else h - 1, w if w % 2 == 1 else w - 1)
    ksize = max(3, ksize)
    sigma = 1.5 * (ksize / 11.0)

    c1 = (0.01 * 255.0) ** 2
    c2 = (0.03 * 255.0) ** 2

    mu1 = cv2.GaussianBlur(a, (ksize, ksize), sigma)
    mu2 = cv2.GaussianBlur(b, (ksize, ksize), sigma)
    mu1_sq = mu1 * mu1
    mu2_sq = mu2 * mu2
    mu1_mu2 = mu1 * mu2

    sigma1_sq = np.maximum(0.0, cv2.GaussianBlur(a * a, (ksize, ksize), sigma) - mu1_sq)
    sigma2_sq = np.maximum(0.0, cv2.GaussianBlur(b * b, (ksize, ksize), sigma) - mu2_sq)
    sigma12 = cv2.GaussianBlur(a * b, (ksize, ksize), sigma) - mu1_mu2

    num = (2.0 * mu1_mu2 + c1) * (2.0 * sigma12 + c2)
    den = (mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2)
    return float(np.clip((num / den).mean(), -1.0, 1.0))


def _compare_frame_pixels(ref_bgr: np.ndarray, got_bgr: np.ndarray) -> dict[str, Any]:
    """Compare a rendered BGR frame against a fresh reference frame."""
    diff = np.abs(got_bgr.astype(np.float32) - ref_bgr.astype(np.float32))
    mae = float(diff.mean())
    rmse = float(math.sqrt(float(np.mean(diff * diff))))
    psnr = PERFECT_PSNR_DB if rmse == 0.0 else min(PERFECT_PSNR_DB, 20.0 * math.log10(255.0 / rmse))
    p99 = float(np.percentile(diff, 99))
    max_diff = float(diff.max())

    ref_y = cv2.cvtColor(ref_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    got_y = cv2.cvtColor(got_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    y_rmse = float(math.sqrt(float(np.mean((got_y - ref_y) ** 2))))
    luma_psnr = (
        PERFECT_PSNR_DB
        if y_rmse == 0.0
        else min(PERFECT_PSNR_DB, 20.0 * math.log10(255.0 / y_rmse))
    )
    ssim = _compute_luma_ssim(ref_bgr, got_bgr)

    failure_reasons: list[str] = []
    if mae > MAX_MAE:
        failure_reasons.append(f"mae {mae:.2f} exceeds max_mae {MAX_MAE:g}")
    if luma_psnr < MIN_LUMA_PSNR:
        failure_reasons.append(
            f"luma_psnr {luma_psnr:.2f} dB is below min_luma_psnr {MIN_LUMA_PSNR:g} dB"
        )
    if ssim < MIN_SSIM:
        failure_reasons.append(f"ssim {ssim:.4f} is below min_ssim {MIN_SSIM:g}")

    return {
        "passed": len(failure_reasons) == 0,
        "mae": _round_metric(mae, 3),
        "rmse": _round_metric(rmse, 3),
        "psnr": _round_metric(psnr, 2),
        "luma_psnr": _round_metric(luma_psnr, 2),
        "ssim": _round_metric(ssim, 4),
        "p99_abs_diff": _round_metric(p99, 2),
        "max_abs_diff": _round_metric(max_diff, 1),
        "failure_reasons": failure_reasons,
    }


def _build_thresholds(expected_fps: float) -> dict[str, Any]:
    fps_tol = max(MIN_FPS_TOLERANCE, FPS_REL_TOLERANCE * expected_fps)
    dur_tol = max(MIN_DURATION_TOLERANCE, 1.5 / expected_fps)
    start_tol = max(MIN_START_TIME_TOLERANCE, 1.0 / expected_fps)
    audio_dur_tol = max(MIN_AUDIO_DURATION_TOLERANCE, 2.0 / expected_fps)
    return {
        "max_mae": MAX_MAE,
        "min_luma_psnr": MIN_LUMA_PSNR,
        "min_ssim": MIN_SSIM,
        "fps_tolerance": _round_metric(fps_tol, 4),
        "duration_tolerance_seconds": _round_metric(dur_tol, 4),
        "frame_count_tolerance": FRAME_COUNT_TOLERANCE,
        "start_time_tolerance_seconds": _round_metric(start_tol, 4),
        "audio_duration_tolerance_seconds": _round_metric(audio_dur_tol, 4),
    }


def _invalid_media_report(
    project_path: Path,
    movie_path: Path,
    source_info: _MediaInfo,
    expected_width: int,
    expected_height: int,
    expected_fps: float,
    expected_frames: int,
    samples: int,
    reason: str,
) -> dict[str, Any]:
    thresholds = _build_thresholds(expected_fps)
    expected_duration = expected_frames / expected_fps
    skipped = f"skipped: {reason}"
    return {
        "passed": False,
        "project": str(project_path.resolve()),
        "movie": str(movie_path.resolve()) if movie_path.exists() else str(movie_path),
        "source": source_info.path,
        "scope": SCOPE_LABEL,
        "note": SCOPE_NOTE,
        "thresholds": thresholds,
        "checks": {
            "media": {
                "passed": False,
                "codec": None,
                "pix_fmt": None,
                "reason": reason,
            },
            "dimensions": {
                "passed": False,
                "expected": [expected_width, expected_height],
                "actual": None,
                "reason": skipped,
            },
            "fps": {
                "passed": False,
                "expected": _round_metric(expected_fps, 4),
                "actual": None,
                "nominal": None,
                "tolerance": thresholds["fps_tolerance"],
                "reason": skipped,
            },
            "timing": {
                "passed": False,
                "expected_duration": _round_metric(expected_duration, 6),
                "actual_duration": None,
                "duration_diff": None,
                "duration_tolerance": thresholds["duration_tolerance_seconds"],
                "expected_frames": expected_frames,
                "actual_frames": None,
                "frame_diff": None,
                "frame_tolerance": FRAME_COUNT_TOLERANCE,
                "start_time": None,
                "reason": skipped,
            },
            "audio": {
                "passed": False,
                "expected_present": source_info.has_audio,
                "actual_present": None,
                "codec": None,
                "channels": None,
                "sample_rate": None,
                "duration": None,
                "duration_diff": None,
                "start_time": None,
                "reason": skipped,
            },
            "pixels": {
                "passed": False,
                "samples_requested": samples,
                "samples_evaluated": 0,
                "samples_passed": 0,
                "samples_failed": 0,
                "worst_mae": None,
                "worst_luma_psnr": None,
                "worst_ssim": None,
                "reason": skipped,
            },
        },
        "frames": [],
        "failures": [{"check": "media", "message": reason}],
    }


def verify(project: Path, movie: Path, samples: int = 5) -> dict[str, Any]:
    """Verify a rendered movie against its Stillloom project and current renderer.

    Parameters
    ----------
    project:
        Path to the Stillloom JSON project file.
    movie:
        Path to the rendered movie file (e.g. H.264/AAC MP4).
    samples:
        Number of distinct frames to compare against freshly rendered reference
        frames, including effect boundaries/midpoints where practical.

    Returns
    -------
    dict
        JSON-serializable verification report containing ``passed``, structural
        ``checks``, per-frame ``frames`` scores, and actionable ``failures``.
    """
    if isinstance(samples, bool) or not isinstance(samples, int) or samples < 1:
        raise ValueError("samples must be a positive integer")

    project_path = Path(project)
    movie_path = Path(movie)

    proj = load_project(project_path)
    source_info = _inspect(proj["source"])
    validate_duration(proj, source_info.duration)

    canvas = proj["canvas"]
    expected_width = int(canvas["width"])
    expected_height = int(canvas["height"])
    expected_fps = float(canvas["fps"])
    fps_str = _format_fps(expected_fps)
    expected_frames = max(1, math.ceil(source_info.duration * expected_fps - 1e-4))
    expected_duration = expected_frames / expected_fps

    movie_info, probe_error = _probe_movie(movie_path)
    if movie_info is None:
        return _invalid_media_report(
            project_path=project_path,
            movie_path=movie_path,
            source_info=source_info,
            expected_width=expected_width,
            expected_height=expected_height,
            expected_fps=expected_fps,
            expected_frames=expected_frames,
            samples=samples,
            reason=probe_error or "invalid movie media",
        )

    thresholds = _build_thresholds(expected_fps)
    fps_tol = max(MIN_FPS_TOLERANCE, FPS_REL_TOLERANCE * expected_fps)
    dur_tol = max(MIN_DURATION_TOLERANCE, 1.5 / expected_fps)
    start_tol = max(MIN_START_TIME_TOLERANCE, 1.0 / expected_fps)
    audio_dur_tol = max(MIN_AUDIO_DURATION_TOLERANCE, 2.0 / expected_fps)

    failures: list[dict[str, Any]] = []

    # 1. Media check (updated below if video decoding hits stream corruption).
    media_check: dict[str, Any] = {
        "passed": True,
        "codec": movie_info.codec,
        "pix_fmt": movie_info.pix_fmt,
        "reason": None,
    }

    # 2. Dimensions check.
    dims_ok = movie_info.width == expected_width and movie_info.height == expected_height
    dims_reason = (
        None
        if dims_ok
        else (
            f"movie dimensions {movie_info.width}x{movie_info.height} "
            f"do not match project canvas {expected_width}x{expected_height}"
        )
    )
    dimensions_check: dict[str, Any] = {
        "passed": dims_ok,
        "expected": [expected_width, expected_height],
        "actual": [movie_info.width, movie_info.height],
        "reason": dims_reason,
    }
    if dims_reason is not None:
        failures.append({"check": "dimensions", "message": dims_reason})

    # 3. Frame rate check.
    if movie_info.fps is None:
        fps_ok = False
        fps_reason: str | None = "could not determine movie frame rate"
    else:
        fps_diff = abs(movie_info.fps - expected_fps)
        fps_ok = fps_diff <= fps_tol
        fps_reason = (
            None
            if fps_ok
            else (
                f"movie fps {movie_info.fps:.3f} differs from expected "
                f"{expected_fps:g} by {fps_diff:.3f} (tolerance {fps_tol:.3f})"
            )
        )
    fps_check: dict[str, Any] = {
        "passed": fps_ok,
        "expected": _round_metric(expected_fps, 4),
        "actual": _round_metric(movie_info.fps, 4) if movie_info.fps is not None else None,
        "nominal": (
            _round_metric(movie_info.nominal_fps, 4)
            if movie_info.nominal_fps is not None
            else None
        ),
        "tolerance": _round_metric(fps_tol, 4),
        "reason": fps_reason,
    }
    if fps_reason is not None:
        failures.append({"check": "fps", "message": fps_reason})

    # 4. Timing check (duration, frame count, and start offset).
    timing_issues: list[str] = []
    duration_diff = movie_info.duration - expected_duration
    if abs(duration_diff) > dur_tol:
        timing_issues.append(
            f"movie duration {movie_info.duration:.3f}s differs from expected "
            f"{expected_duration:.3f}s by {duration_diff:+.3f}s "
            f"(tolerance +/-{dur_tol:.3f}s)"
        )

    frame_diff: int | None = None
    if movie_info.frame_count is not None:
        frame_diff = movie_info.frame_count - expected_frames
        if abs(frame_diff) > FRAME_COUNT_TOLERANCE:
            timing_issues.append(
                f"movie has {movie_info.frame_count} frames, expected "
                f"{expected_frames} (tolerance +/-{FRAME_COUNT_TOLERANCE})"
            )

    if abs(movie_info.start_time) > start_tol:
        timing_issues.append(
            f"movie video start_time is {movie_info.start_time:.3f}s, "
            f"expected near 0s (tolerance +/-{start_tol:.3f}s)"
        )

    timing_reason = "; ".join(timing_issues) if timing_issues else None
    timing_check: dict[str, Any] = {
        "passed": len(timing_issues) == 0,
        "expected_duration": _round_metric(expected_duration, 6),
        "actual_duration": _round_metric(movie_info.duration, 6),
        "duration_diff": _round_metric(duration_diff, 6),
        "duration_tolerance": _round_metric(dur_tol, 4),
        "expected_frames": expected_frames,
        "actual_frames": movie_info.frame_count,
        "frame_diff": frame_diff,
        "frame_tolerance": FRAME_COUNT_TOLERANCE,
        "start_time": _round_metric(movie_info.start_time, 6),
        "reason": timing_reason,
    }
    if timing_reason is not None:
        failures.append({"check": "timing", "message": timing_reason})

    # 5. Audio check (presence, stream validity, and duration alignment).
    audio_issues: list[str] = []
    audio_dur_diff: float | None = None
    if source_info.has_audio != movie_info.has_audio:
        if source_info.has_audio:
            audio_issues.append(
                "expected audio stream (source contains audio) but movie has no audio stream"
            )
        else:
            audio_issues.append(
                "unexpected audio stream in movie (source has no audio stream)"
            )
    elif movie_info.has_audio:
        if movie_info.audio_channels is None:
            audio_issues.append("audio stream has invalid or missing channel count")
        if movie_info.audio_sample_rate is None:
            audio_issues.append("audio stream has invalid or missing sample rate")
        if movie_info.audio_start is not None and abs(movie_info.audio_start) > MAX_AUDIO_START_OFFSET:
            audio_issues.append(
                f"audio start_time {movie_info.audio_start:.3f}s exceeds "
                f"tolerance +/-{MAX_AUDIO_START_OFFSET:g}s"
            )
        if movie_info.audio_duration is None:
            audio_issues.append("could not determine audio stream duration")
        else:
            audio_dur_diff = movie_info.audio_duration - movie_info.duration
            if abs(audio_dur_diff) > audio_dur_tol:
                audio_issues.append(
                    f"audio duration {movie_info.audio_duration:.3f}s differs from "
                    f"movie video duration {movie_info.duration:.3f}s by "
                    f"{audio_dur_diff:+.3f}s (tolerance +/-{audio_dur_tol:.3f}s)"
                )

    audio_reason = "; ".join(audio_issues) if audio_issues else None
    audio_check: dict[str, Any] = {
        "passed": len(audio_issues) == 0,
        "expected_present": source_info.has_audio,
        "actual_present": movie_info.has_audio,
        "codec": movie_info.audio_codec,
        "channels": movie_info.audio_channels,
        "sample_rate": movie_info.audio_sample_rate,
        "duration": (
            _round_metric(movie_info.audio_duration, 6)
            if movie_info.audio_duration is not None
            else None
        ),
        "duration_diff": (
            _round_metric(audio_dur_diff, 6) if audio_dur_diff is not None else None
        ),
        "start_time": (
            _round_metric(movie_info.audio_start, 6)
            if movie_info.audio_start is not None
            else None
        ),
        "reason": audio_reason,
    }
    if audio_reason is not None:
        failures.append({"check": "audio", "message": audio_reason})

    # 6. Select sample frames (spanning start/end + effect boundaries/midpoints)
    #    and decode reference source frames + movie frames.
    selected = _select_sample_frames(proj, expected_fps, expected_frames, samples)
    frame_indices = [idx for idx, _ in selected]

    src_frames, src_err = _decode_source_samples(source_info, fps_str, frame_indices)
    if src_err is not None:
        raise RuntimeError(f"failed decoding reference source frames: {src_err}")

    # Handle rare 1-frame ceil rounding on the final anchor if the source stream
    # ended one frame earlier than duration * fps.
    if (
        frame_indices
        and frame_indices[-1] not in src_frames
        and frame_indices[-1] == expected_frames - 1
        and frame_indices[-1] > 0
    ):
        fallback_idx = frame_indices[-1] - 1
        if fallback_idx not in src_frames:
            extra, extra_err = _decode_source_samples(source_info, fps_str, [fallback_idx])
            if extra_err is not None:
                raise RuntimeError(f"failed decoding reference source frame: {extra_err}")
            src_frames.update(extra)
        if fallback_idx in src_frames:
            last_reasons = selected[-1][1]
            if fallback_idx in frame_indices:
                selected = selected[:-1]
            else:
                selected[-1] = (fallback_idx, last_reasons)
            frame_indices = [idx for idx, _ in selected]

    movie_frames, movie_decode_err = _decode_movie_samples(movie_info, frame_indices)
    if movie_decode_err is not None:
        media_check["passed"] = False
        media_check["reason"] = movie_decode_err
        failures.append({"check": "media", "message": movie_decode_err})

    compositor = Compositor(proj, source_info.width, source_info.height)
    frame_reports: list[dict[str, Any]] = []
    worst_mae: float | None = None
    worst_luma_psnr: float | None = None
    worst_ssim: float | None = None
    passed_count = 0
    failed_count = 0

    for frame_idx, reasons in selected:
        frame_time = frame_idx / expected_fps
        base_entry: dict[str, Any] = {
            "frame": frame_idx,
            "time": _round_metric(frame_time, 6),
            "reasons": reasons,
        }

        if movie_decode_err is not None:
            failed_count += 1
            msg = f"movie decode failed: {movie_decode_err}"
            frame_reports.append(
                {
                    **base_entry,
                    "passed": False,
                    "decoded": False,
                    "mae": None,
                    "rmse": None,
                    "psnr": None,
                    "luma_psnr": None,
                    "ssim": None,
                    "p99_abs_diff": None,
                    "max_abs_diff": None,
                    "failure_reasons": [msg],
                }
            )
            continue

        got_frame = movie_frames.get(frame_idx)
        if got_frame is None:
            failed_count += 1
            actual_n = (
                f"movie has {movie_info.frame_count} frames"
                if movie_info.frame_count is not None
                else "movie ended early"
            )
            msg = f"frame {frame_idx} ({frame_time:.3f}s) missing from movie ({actual_n})"
            frame_reports.append(
                {
                    **base_entry,
                    "passed": False,
                    "decoded": False,
                    "mae": None,
                    "rmse": None,
                    "psnr": None,
                    "luma_psnr": None,
                    "ssim": None,
                    "p99_abs_diff": None,
                    "max_abs_diff": None,
                    "failure_reasons": [msg],
                }
            )
            failures.append(
                {
                    "check": "pixels",
                    "frame": frame_idx,
                    "time": _round_metric(frame_time, 6),
                    "message": msg,
                }
            )
            continue

        if not dims_ok:
            failed_count += 1
            msg = (
                f"frame dimensions {got_frame.shape[1]}x{got_frame.shape[0]} "
                f"do not match expected {expected_width}x{expected_height}"
            )
            frame_reports.append(
                {
                    **base_entry,
                    "passed": False,
                    "decoded": True,
                    "mae": None,
                    "rmse": None,
                    "psnr": None,
                    "luma_psnr": None,
                    "ssim": None,
                    "p99_abs_diff": None,
                    "max_abs_diff": None,
                    "failure_reasons": [msg],
                }
            )
            continue

        src_frame = src_frames.get(frame_idx)
        if src_frame is None:
            raise RuntimeError(
                f"reference source frame {frame_idx} ({frame_time:.3f}s) could not be decoded"
            )

        ref_frame = _validate_rendered_frame(
            compositor.frame(src_frame, frame_time),
            expected_width,
            expected_height,
        )
        scores = _compare_frame_pixels(ref_frame, got_frame)
        if worst_mae is None or scores["mae"] > worst_mae:
            worst_mae = scores["mae"]
        if worst_luma_psnr is None or scores["luma_psnr"] < worst_luma_psnr:
            worst_luma_psnr = scores["luma_psnr"]
        if worst_ssim is None or scores["ssim"] < worst_ssim:
            worst_ssim = scores["ssim"]

        if scores["passed"]:
            passed_count += 1
        else:
            failed_count += 1
            failures.append(
                {
                    "check": "pixels",
                    "frame": frame_idx,
                    "time": _round_metric(frame_time, 6),
                    "reasons": reasons,
                    "message": (
                        f"frame {frame_idx} ({frame_time:.3f}s) failed pixel check: "
                        + "; ".join(scores["failure_reasons"])
                    ),
                }
            )

        frame_reports.append({**base_entry, "decoded": True, **scores})

    pixels_ok = (
        movie_decode_err is None
        and dims_ok
        and len(frame_reports) > 0
        and failed_count == 0
    )
    if movie_decode_err is not None:
        pixels_reason: str | None = f"movie decode failed: {movie_decode_err}"
    elif not dims_ok:
        pixels_reason = (
            f"cannot compare pixels: movie dimensions {movie_info.width}x{movie_info.height} "
            f"do not match expected {expected_width}x{expected_height}"
        )
    elif failed_count > 0:
        pixels_reason = f"{failed_count} of {len(frame_reports)} sampled frame(s) failed pixel verification"
    elif len(frame_reports) == 0:
        pixels_reason = "no frames were evaluated"
    else:
        pixels_reason = None

    pixels_check: dict[str, Any] = {
        "passed": pixels_ok,
        "samples_requested": samples,
        "samples_evaluated": len(frame_reports),
        "samples_passed": passed_count,
        "samples_failed": failed_count,
        "worst_mae": worst_mae,
        "worst_luma_psnr": worst_luma_psnr,
        "worst_ssim": worst_ssim,
        "reason": pixels_reason,
    }

    checks = {
        "media": media_check,
        "dimensions": dimensions_check,
        "fps": fps_check,
        "timing": timing_check,
        "audio": audio_check,
        "pixels": pixels_check,
    }
    overall_passed = all(check["passed"] for check in checks.values())

    return {
        "passed": overall_passed,
        "project": str(project_path.resolve()),
        "movie": movie_info.path,
        "source": source_info.path,
        "scope": SCOPE_LABEL,
        "note": SCOPE_NOTE,
        "thresholds": thresholds,
        "checks": checks,
        "frames": frame_reports,
        "failures": failures,
    }
