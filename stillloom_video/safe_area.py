"""Visual safe-area planning guide for inspecting potential social UI overlaps.

Renders an inspection PNG from a finished local video (e.g. MP4) or PNG still
with differently tinted excluded margin bands and an outlined interior
title-safe rectangle, leaving pixels inside the safe rectangle untouched except
for the border itself.

Planning guide only: margins are adjustable heuristics for spotting likely UI
chrome overlap and are never a guarantee of any platform's live overlay layout,
which varies across apps, devices, and updates.
"""

from __future__ import annotations

from bisect import bisect_right
from collections.abc import Sequence
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import tempfile
from typing import Any

import numpy as np
from PIL import Image, ImageOps

from .media import (
    _display_dimensions,
    _duration_from_tags,
    _duration_from_ts,
    _parse_float,
    _parse_fraction,
    _parse_positive_float,
)

DEFAULT_MARGINS: tuple[float, float, float, float] = (0.07, 0.12, 0.15, 0.22)

PLANNING_NOTE = (
    "Visual planning guide for checking potential UI chrome overlap using "
    "customizable margins; not a platform guarantee, as overlays vary across "
    "apps, devices, and updates."
)

_PROTOCOL_WHITELIST = "file"
_MOVIE_EXTENSIONS = frozenset({".mp4", ".mov", ".m4v", ".webm", ".mkv"})
_ALPHA_PIX_FMTS = ("rgba", "bgra", "argb", "abgr", "yuva", "gbra", "ya8", "ya16", "pal8")
_PTS_EPS = 1e-6

# Distinct translucent edge tints (R, G, B, alpha) so each excluded margin zone
# reads differently over both light and dark footage while keeping underlying
# content visible for visual inspection.
_EDGE_TINTS: dict[str, tuple[int, int, int, float]] = {
    "left": (56, 148, 235, 0.36),
    "top": (235, 178, 36, 0.36),
    "right": (168, 72, 235, 0.38),
    "bottom": (232, 68, 68, 0.40),
}

_BORDER_OUTER_RGB: tuple[int, int, int] = (16, 20, 24)
_BORDER_INNER_RGB: tuple[int, int, int] = (72, 236, 168)


@dataclass(frozen=True)
class _MovieMetadata:
    path: str
    width: int
    height: int
    duration: float
    video_index: int
    has_alpha: bool
    fps: float | None


def _validate_local_source(source: Path | str | os.PathLike[str]) -> tuple[Path, Path]:
    if isinstance(source, str):
        if not source.strip():
            raise ValueError("source path must be non-empty")
        if "\x00" in source:
            raise ValueError("source path must not contain null bytes")
    source_path = Path(source)
    if "\x00" in str(source_path):
        raise ValueError("source path must not contain null bytes")
    if not source_path.exists():
        raise FileNotFoundError(f"source file not found: {source}")
    if not source_path.is_file():
        raise ValueError(f"source path is not a file: {source}")
    return source_path, source_path.resolve(strict=True)


def _validate_output_png(output: Path | str | os.PathLike[str], source_path: Path, source_resolved: Path) -> Path:
    if isinstance(output, str):
        if not output.strip():
            raise ValueError("output path must be non-empty")
        if "\x00" in output:
            raise ValueError("output path must not contain null bytes")
    output_path = Path(output)
    raw = str(output_path)
    if not raw.strip():
        raise ValueError("output path must be non-empty")
    if "\x00" in raw:
        raise ValueError("output path must not contain null bytes")
    if output_path.suffix.lower() != ".png":
        raise ValueError(f"safe-area output must end in .png, got {output_path.suffix!r}")
    if output_path.exists() and output_path.is_dir():
        raise ValueError(f"output path is a directory: {output_path}")

    output_resolved = output_path.resolve()
    if output_resolved == source_resolved or output_path.absolute() == source_path.absolute():
        raise ValueError(f"output path must not overwrite source file: {output_path}")
    for candidate in (output_path, output_resolved):
        if candidate.exists():
            try:
                if os.path.samefile(candidate, source_resolved):
                    raise ValueError(f"output path must not overwrite source file: {output_path}")
            except OSError:
                pass
    return output_path


def _validate_at(at: float) -> float:
    if isinstance(at, bool) or not isinstance(at, (int, float)):
        raise ValueError(f"at must be a finite non-negative number in seconds, got {at!r}")
    at_value = float(at)
    if not math.isfinite(at_value) or at_value < 0.0:
        raise ValueError(f"at must be a finite non-negative number in seconds, got {at!r}")
    return 0.0 if at_value == 0.0 else at_value


def _validate_margins(
    margins: Sequence[float],
) -> tuple[float, float, float, float]:
    if isinstance(margins, (str, bytes, bytearray, dict)) or not isinstance(margins, Sequence):
        raise ValueError("margins must be a 4-tuple of (left, top, right, bottom) fractions")
    if len(margins) != 4:
        raise ValueError(
            f"margins must contain exactly 4 values (left, top, right, bottom), got {len(margins)}"
        )

    names = ("left", "top", "right", "bottom")
    parsed: list[float] = []
    for name, raw in zip(names, margins):
        if isinstance(raw, bool) or not isinstance(raw, (int, float)):
            raise ValueError(f"margins.{name} must be a finite number in [0, 1), got {raw!r}")
        val = float(raw)
        if not math.isfinite(val) or val < 0.0 or val >= 1.0:
            raise ValueError(f"margins.{name} must be in [0, 1), got {raw!r}")
        parsed.append(0.0 if val == 0.0 else val)

    left, top, right, bottom = parsed
    if left + right >= 1.0:
        raise ValueError(
            f"horizontal margins left + right must be less than 1.0, got {left + right:g}"
        )
    if top + bottom >= 1.0:
        raise ValueError(
            f"vertical margins top + bottom must be less than 1.0, got {top + bottom:g}"
        )
    return left, top, right, bottom


def _file_url(resolved: str) -> str:
    return f"file:{resolved}"


def _run_ffprobe_local(args: list[str], resolved: str) -> dict[str, Any]:
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-protocol_whitelist",
        _PROTOCOL_WHITELIST,
        *args,
        "--",
        _file_url(resolved),
    ]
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
        raise RuntimeError(f"ffprobe failed for {resolved}: {detail}")

    try:
        payload = json.loads(completed.stdout)
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"ffprobe returned invalid JSON for {resolved}") from exc
    if not isinstance(payload, dict):
        raise RuntimeError(f"ffprobe returned unexpected output for {resolved}")
    return payload


def _read_video_packets(resolved: str, video_index: int) -> list[dict[str, Any]]:
    payload = _run_ffprobe_local(
        [
            "-select_streams",
            str(video_index),
            "-show_entries",
            "packet=pts_time,dts_time,duration_time,flags",
            "-of",
            "json",
        ],
        resolved,
    )
    packets = payload.get("packets")
    if not isinstance(packets, list):
        return []
    return [pkt for pkt in packets if isinstance(pkt, dict)]


def _duration_from_packets(
    packets: list[dict[str, Any]], video_stream: dict[str, Any]
) -> float | None:
    times: list[float] = []
    max_end: float | None = None
    for pkt in packets:
        if "D" in str(pkt.get("flags") or ""):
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
                rate = _parse_fraction(video_stream.get(rate_key), "/")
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


def _inspect_movie(resolved: str) -> tuple[_MovieMetadata, list[dict[str, Any]] | None]:
    data = _run_ffprobe_local(["-show_format", "-show_streams", "-of", "json"], resolved)
    streams = data.get("streams")
    if not isinstance(streams, list):
        raise RuntimeError(f"ffprobe returned no streams list for {resolved}")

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
        raise ValueError(f"no video stream found in {resolved}")
    if "index" not in video_stream:
        raise RuntimeError(f"video stream missing index in {resolved}")
    video_index = int(video_stream["index"])

    width, height = _display_dimensions(video_stream, resolved)
    fmt = data.get("format") if isinstance(data.get("format"), dict) else {}

    duration: float | None = None
    for candidate in (
        _duration_from_ts(video_stream),
        _parse_positive_float(video_stream.get("duration")),
        _duration_from_tags(video_stream),
    ):
        if candidate is not None:
            duration = candidate
            break

    cached_packets: list[dict[str, Any]] | None = None
    if duration is None:
        cached_packets = _read_video_packets(resolved, video_index)
        duration = _duration_from_packets(cached_packets, video_stream)
    if duration is None:
        duration = _parse_positive_float(fmt.get("duration"))
    if duration is None or duration <= 0.0:
        raise ValueError(f"could not determine video duration for {resolved}")

    fps: float | None = None
    for rate_key in ("avg_frame_rate", "r_frame_rate"):
        rate = _parse_fraction(video_stream.get(rate_key), "/")
        if rate is not None:
            cand = rate[0] / rate[1]
            if math.isfinite(cand) and cand > 0.0:
                fps = cand
                break

    pix_fmt = str(video_stream.get("pix_fmt") or "").lower()
    has_alpha = any(tok in pix_fmt for tok in _ALPHA_PIX_FMTS)

    return (
        _MovieMetadata(
            path=resolved,
            width=width,
            height=height,
            duration=duration,
            video_index=video_index,
            has_alpha=has_alpha,
            fps=fps,
        ),
        cached_packets,
    )


def _select_frame_index_for_time(
    meta: _MovieMetadata, at_value: float, cached_packets: list[dict[str, Any]] | None
) -> int:
    if at_value == 0.0:
        return 0

    packets = (
        cached_packets
        if cached_packets is not None
        else _read_video_packets(meta.path, meta.video_index)
    )
    pts_values: list[float] = []
    for pkt in packets:
        if "D" in str(pkt.get("flags") or ""):
            continue
        t = _parse_float(pkt.get("pts_time"))
        if t is None:
            t = _parse_float(pkt.get("dts_time"))
        if t is not None:
            pts_values.append(t)

    if pts_values:
        pts_values.sort()
        start_pts = pts_values[0]
        rel_times = [t - start_pts for t in pts_values]
        return max(0, bisect_right(rel_times, at_value + _PTS_EPS) - 1)

    if meta.fps is not None:
        return max(0, math.floor(at_value * meta.fps + _PTS_EPS))
    return 0


def _decode_movie_frame(meta: _MovieMetadata, frame_index: int, at_value: float) -> np.ndarray:
    channels = 4 if meta.has_alpha else 3
    pix_fmt = "rgba" if meta.has_alpha else "rgb24"
    expected_bytes = meta.width * meta.height * channels
    vf = (
        f"select=eq(n\\,{frame_index}),"
        f"scale={meta.width}:{meta.height}:flags=lanczos,"
        "setsar=1"
    )
    cmd = [
        "ffmpeg",
        "-nostdin",
        "-hide_banner",
        "-v",
        "error",
        "-xerror",
        "-autorotate",
        "-protocol_whitelist",
        _PROTOCOL_WHITELIST,
        "-i",
        _file_url(meta.path),
        "-map",
        f"0:{meta.video_index}",
        "-vf",
        vf,
        "-fps_mode",
        "passthrough",
        "-frames:v",
        "1",
        "-pix_fmt",
        pix_fmt,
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

    err_text = completed.stderr.decode("utf-8", errors="replace").strip()
    if completed.returncode != 0:
        detail = err_text or f"exit code {completed.returncode}"
        raise RuntimeError(
            f"ffmpeg failed decoding frame {frame_index} at {at_value:g}s: {detail}"
        )

    raw = completed.stdout
    if len(raw) == 0:
        detail = f": {err_text}" if err_text else ""
        raise ValueError(
            f"frame {frame_index} at {at_value:g}s is unavailable in decoded stream{detail}"
        )
    if len(raw) != expected_bytes:
        detail = f": {err_text}" if err_text else ""
        raise RuntimeError(
            f"truncated frame decoded for frame {frame_index} "
            f"({len(raw)} of {expected_bytes} bytes){detail}"
        )

    return np.frombuffer(raw, dtype=np.uint8).reshape((meta.height, meta.width, channels)).copy()


def _load_png(path: Path) -> np.ndarray:
    try:
        with Image.open(path) as img:
            if img.format != "PNG":
                raise ValueError(f"expected a PNG image, got {img.format or 'unknown format'}")
            img.load()
            has_alpha = img.mode in ("RGBA", "LA", "PA") or (
                "transparency" in img.info and img.mode in ("P", "RGB", "L")
            )
            oriented = ImageOps.exif_transpose(img)
            converted = oriented.convert("RGBA" if has_alpha else "RGB")
            arr = np.asarray(converted, dtype=np.uint8).copy()
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError(f"could not read PNG image ({path}): {exc}") from exc

    if arr.ndim != 3 or arr.shape[2] not in (3, 4) or arr.shape[0] <= 0 or arr.shape[1] <= 0:
        raise ValueError(f"PNG decoded to invalid shape {arr.shape}: {path}")
    return arr


def _compute_safe_rect(
    width: int, height: int, margins: tuple[float, float, float, float]
) -> tuple[int, int, int, int]:
    left, top, right, bottom = margins
    x0 = round(width * left)
    y0 = round(height * top)
    x1 = width - round(width * right)
    y1 = height - round(height * bottom)
    safe_w = x1 - x0
    safe_h = y1 - y0
    if safe_w < 1 or safe_h < 1:
        raise ValueError(
            f"margins {margins} leave no interior safe area pixels for {width}x{height} image"
        )
    return x0, y0, safe_w, safe_h


def _tint_region(
    canvas: np.ndarray,
    y0: int,
    y1: int,
    x0: int,
    x1: int,
    tint: tuple[int, int, int, float],
) -> None:
    if y1 <= y0 or x1 <= x0:
        return
    r, g, b, ta = tint
    src = canvas[y0:y1, x0:x1]
    tint_rgb = np.array((r, g, b), dtype=np.float32)

    if canvas.shape[2] == 3:
        blended = src.astype(np.float32) * (1.0 - ta) + tint_rgb * ta
        canvas[y0:y1, x0:x1] = np.clip(np.rint(blended), 0, 255).astype(np.uint8)
        return

    dst_a = src[:, :, 3:4].astype(np.float32) / 255.0
    out_a = ta + dst_a * (1.0 - ta)
    num = tint_rgb * ta + src[:, :, :3].astype(np.float32) * dst_a * (1.0 - ta)
    safe_a = np.where(out_a > 1e-6, out_a, 1.0)
    out_rgb = np.where(out_a > 1e-6, num / safe_a, 0.0)
    canvas[y0:y1, x0:x1, :3] = np.clip(np.rint(out_rgb), 0, 255).astype(np.uint8)
    canvas[y0:y1, x0:x1, 3:4] = np.clip(np.rint(out_a * 255.0), 0, 255).astype(np.uint8)


def _border_thickness(width: int, height: int, safe_w: int, safe_h: int) -> int:
    min_dim = min(width, height)
    desired = 2 if min_dim < 900 else (3 if min_dim < 1800 else 4)
    min_safe = min(safe_w, safe_h)
    if min_safe <= 2:
        return 1
    max_allowed = max(1, (min_safe - 2) // 2)
    return min(desired, max_allowed)


def _paint_rect_ring(
    canvas: np.ndarray,
    x0: int,
    y0: int,
    x1: int,
    y1: int,
    thickness: int,
    rgb: tuple[int, int, int],
) -> None:
    if thickness <= 0 or x1 <= x0 or y1 <= y0:
        return
    t = min(thickness, (x1 - x0 + 1) // 2, (y1 - y0 + 1) // 2)
    color = (*rgb, 255) if canvas.shape[2] == 4 else rgb
    canvas[y0 : y0 + t, x0:x1] = color
    canvas[y1 - t : y1, x0:x1] = color
    canvas[y0:y1, x0 : x0 + t] = color
    canvas[y0:y1, x1 - t : x1] = color


def _render_safe_area_overlay(
    frame: np.ndarray, safe_rect: tuple[int, int, int, int]
) -> np.ndarray:
    height, width = frame.shape[:2]
    x0, y0, safe_w, safe_h = safe_rect
    x1 = x0 + safe_w
    y1 = y0 + safe_h

    canvas = frame.copy()

    # Partition the excluded frame area into 4 non-overlapping edge bands, each
    # tinted differently so reviewers can tell which margin zone is overlapped.
    _tint_region(canvas, 0, y0, 0, width, _EDGE_TINTS["top"])
    _tint_region(canvas, y1, height, 0, width, _EDGE_TINTS["bottom"])
    _tint_region(canvas, y0, y1, 0, x0, _EDGE_TINTS["left"])
    _tint_region(canvas, y0, y1, x1, width, _EDGE_TINTS["right"])

    # Outline strictly inside safe_rect; interior pixels inside the border stay untouched.
    border_px = _border_thickness(width, height, safe_w, safe_h)
    if border_px == 1:
        _paint_rect_ring(canvas, x0, y0, x1, y1, 1, _BORDER_INNER_RGB)
    else:
        _paint_rect_ring(canvas, x0, y0, x1, y1, 1, _BORDER_OUTER_RGB)
        _paint_rect_ring(
            canvas,
            x0 + 1,
            y0 + 1,
            x1 - 1,
            y1 - 1,
            border_px - 1,
            _BORDER_INNER_RGB,
        )

    return canvas


def _write_png_atomic(image: np.ndarray, output_path: Path) -> None:
    mode = "RGBA" if image.shape[2] == 4 else "RGB"
    pil_img = Image.fromarray(image, mode=mode)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    replaced = False
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=output_path.parent,
            prefix=f".{output_path.name}.",
            suffix=".tmp.png",
            delete=False,
        ) as tmp_file:
            tmp_path = Path(tmp_file.name)
            pil_img.save(tmp_file, format="PNG")
            tmp_file.flush()
            os.fsync(tmp_file.fileno())
        os.replace(tmp_path, output_path)
        replaced = True
    finally:
        if tmp_path is not None and not replaced:
            tmp_path.unlink(missing_ok=True)


def safe_area(
    source: Path,
    output: Path,
    at: float = 0.0,
    margins: tuple[float, float, float, float] = DEFAULT_MARGINS,
) -> dict[str, Any]:
    """Render a safe-area planning overlay PNG from a finished movie or PNG still.

    This is an adjustable visual planning guide for checking whether titles,
    captions, or key UI fall inside excluded social chrome margins. It is not a
    platform guarantee.

    Parameters
    ----------
    source:
        Path to a finished local movie (e.g. ``.mp4``) or ``.png`` image.
    output:
        Destination ``.png`` path (must be distinct from ``source``; written atomically).
    at:
        Playback timestamp in seconds (default ``0.0``). Must lie in ``[0, duration)``
        for movies and equal ``0.0`` for PNG stills.
    margins:
        Fractional ``(left, top, right, bottom)`` margins in ``[0, 1)`` with
        ``left + right < 1`` and ``top + bottom < 1``.

    Returns
    -------
    dict
        JSON-serializable metadata containing ``source``, ``output``, ``width``,
        ``height``, ``at``, ``margins``, ``safe_rect`` (``[x, y, w, h]`` in pixels),
        and a planning-guide ``note``.
    """
    source_path, source_resolved = _validate_local_source(source)
    output_path = _validate_output_png(output, source_path, source_resolved)
    at_value = _validate_at(at)
    left, top, right, bottom = _validate_margins(margins)

    suffix = source_resolved.suffix.lower() or source_path.suffix.lower()
    if suffix == ".png":
        if at_value != 0.0:
            raise ValueError(
                f"PNG input is a single still image; at must be 0, got {at_value:g}"
            )
        frame = _load_png(source_resolved)
    elif suffix in _MOVIE_EXTENSIONS:
        meta, cached_packets = _inspect_movie(str(source_resolved))
        if at_value >= meta.duration:
            raise ValueError(
                f"playback time {at_value:g}s is outside movie duration [0, {meta.duration:g})"
            )
        frame_index = _select_frame_index_for_time(meta, at_value, cached_packets)
        frame = _decode_movie_frame(meta, frame_index, at_value)
    else:
        supported = ", ".join(sorted({".png", *_MOVIE_EXTENSIONS}))
        raise ValueError(
            f"unsupported source extension {suffix!r} (expected one of: {supported})"
        )

    height, width = frame.shape[:2]
    safe_rect = _compute_safe_rect(width, height, (left, top, right, bottom))
    rendered = _render_safe_area_overlay(frame, safe_rect)
    _write_png_atomic(rendered, output_path)

    return {
        "source": str(source_resolved),
        "output": str(output_path.resolve()),
        "width": width,
        "height": height,
        "at": at_value,
        "margins": {
            "left": left,
            "top": top,
            "right": right,
            "bottom": bottom,
        },
        "safe_rect": [safe_rect[0], safe_rect[1], safe_rect[2], safe_rect[3]],
        "note": PLANNING_NOTE,
    }
