"""Composable, frame-addressable Python visual SDK for Stillloom.

This module is a purely visual pipeline: every :class:`Clip` maps a playback
timestamp ``time`` (seconds, ``>= 0``) to a fresh, C-contiguous ``(height, width, 4)``
``uint8`` **straight-alpha RGBA** ``numpy.ndarray``.

Alpha normalization contract:
- Straight RGBA ``(H, W, 4)`` ``uint8`` NumPy arrays are accepted as-is and copied.
- Opaque RGB ``(H, W, 3)`` ``uint8`` NumPy arrays are promoted to RGBA with alpha ``255``.
- ``PIL.Image.Image`` instances of matching ``(width, height)`` are converted via
  ``.convert("RGBA")`` (which also unpremultiplies Pillow ``"RGBa"`` images) into
  straight-alpha ``uint8`` RGBA arrays.
- Non-``uint8`` arrays and mismatched sizes raise ``ValueError``.
- ``overlay()`` converts overlapping regions to premultiplied ``float32`` internally
  for Porter-Duff source-over compositing (preserving both base and overlay alpha
  without dark edge halos) and unpremultiplies back to straight ``uint8`` RGBA
  (with RGB set to ``0`` where output alpha is ``0``).

Audio separation:
- Clips do **not** carry, trim, retime, or mix audio. ``open_clip()`` decodes
  only the video stream.
- To attach a soundtrack at encode time, pass ``audio=Path("track.wav")`` to
  :func:`stillloom_video.frames.render_frames`.
- To mix multiple audio files, trims, fades, ducking, or synthetic tracks first,
  render a WAV via :func:`stillloom_video.mixer.mix_audio` (or clean speech with
  :func:`stillloom_video.audio.clean_audio`) and pass the resulting WAV to
  ``render_frames(..., audio=...)``.

Resource lifetime:
- :func:`open_clip` owns an FFmpeg decoder process and must be closed explicitly
  via ``with open_clip(path) as clip:`` (or ``clip.close()``).
- Derived clips (``trim``, ``speed``, ``transform``, ``overlay``, ``concatenate``)
  borrow their inputs and do not close upstream sources. Keep source context
  managers open until rendering completes.
"""

from __future__ import annotations

from bisect import bisect_right
from collections.abc import Callable, Iterable, Sequence
from fractions import Fraction
import math
import os
from pathlib import Path
import subprocess
import tempfile
from typing import Any, Union

import numpy as np
from PIL import Image

from .blend import MODES, blend_over
from .composition import (
    _PROTOCOL_WHITELIST,
    _VideoClipDecoder,
    _VideoInfo,
    _composite_layer_onto,
    _inspect_video_file,
    _parse_rgba,
    _run_ffprobe_local,
    _straight_u8_to_premul_f32,
)
from .media import _parse_float, _parse_fraction

__all__ = [
    "Clip",
    "VideoClip",
    "solid",
    "open_clip",
    "trim",
    "speed",
    "transform",
    "overlay",
    "concatenate",
]

Color = Union[str, Sequence[int]]
Position = Union[int, float, Callable[[float], Union[int, float]]]
Opacity = Union[int, float, Callable[[float], Union[int, float]]]

_PTS_EPS = 1e-6
_BOUNDARY_EPS = 1e-12
_VFR_DELTA_TOL = 1e-3
_FALLBACK_FPS = 30.0


def _require_positive_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    return value


def _require_nonneg_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer, got {value!r}")
    return value


def _require_finite(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number, got {value!r}")
    num = float(value)
    if not math.isfinite(num):
        raise ValueError(f"{name} must be a finite number, got {value!r}")
    return 0.0 if num == 0.0 else num


def _require_positive_float(value: Any, name: str) -> float:
    num = _require_finite(value, name)
    if num <= 0.0:
        raise ValueError(f"{name} must be > 0, got {num:g}")
    return num


def _require_nonneg_float(value: Any, name: str) -> float:
    num = _require_finite(value, name)
    if num < 0.0:
        raise ValueError(f"{name} must be >= 0, got {num:g}")
    return num


def _require_clip(value: Any, name: str) -> Clip:
    if not isinstance(value, Clip):
        raise TypeError(f"{name} must be a Clip, got {type(value).__name__}")
    return value


def _normalize_frame(raw: Any, width: int, height: int) -> np.ndarray:
    """Normalize a PIL Image or RGB/straight-RGBA uint8 array to a fresh C-contiguous RGBA copy."""
    if isinstance(raw, Image.Image):
        if raw.size != (width, height):
            raise ValueError(
                f"frame image size {raw.size[0]}x{raw.size[1]} does not match clip size {width}x{height}"
            )
        rgba = raw if raw.mode == "RGBA" else raw.convert("RGBA")
        return np.array(rgba, dtype=np.uint8, copy=True, order="C")

    if not isinstance(raw, np.ndarray):
        raise ValueError(
            f"frame must be a PIL.Image.Image or uint8 numpy.ndarray, got {type(raw).__name__}"
        )
    if raw.dtype != np.uint8:
        raise ValueError(f"frame array dtype must be uint8, got {raw.dtype}")
    if raw.shape == (height, width, 4):
        return np.array(raw, dtype=np.uint8, copy=True, order="C")
    if raw.shape == (height, width, 3):
        out = np.empty((height, width, 4), dtype=np.uint8)
        out[:, :, :3] = raw
        out[:, :, 3] = 255
        return out
    raise ValueError(
        f"frame shape {raw.shape} does not match expected {(height, width, 4)} or {(height, width, 3)}"
    )


def _premul_f32_to_straight_u8(premul: np.ndarray) -> np.ndarray:
    """Unpremultiply a float32 (H, W, 4) buffer into straight-alpha uint8 RGBA."""
    alpha = np.clip(premul[:, :, 3], 0.0, 1.0)
    out = np.empty(premul.shape, dtype=np.uint8)
    safe_a = np.where(alpha > 1e-6, alpha, 1.0)
    rgb = np.where(alpha[:, :, None] > 1e-6, premul[:, :, :3] / safe_a[:, :, None], 0.0)
    out[:, :, :3] = np.clip(np.rint(rgb), 0.0, 255.0).astype(np.uint8)
    out[:, :, 3] = np.clip(np.rint(alpha * 255.0), 0.0, 255.0).astype(np.uint8)
    return out


def _parse_color(color: Color) -> tuple[int, int, int, int]:
    if isinstance(color, tuple):
        raw: Any = list(color)
    else:
        raw = color
    r, g, b, a = _parse_rgba(raw, "color")
    return (r, g, b, a)


def _clamp_upper(t: float, end: float, start: float = 0.0) -> float:
    """Keep time strictly below ``end`` (outside the next frame's PTS tolerance)."""
    limit = max(start, end - 2.0 * _PTS_EPS)
    if limit <= start:
        limit = math.nextafter(end, start) if end > start else start
    return min(t, limit)


class Clip:
    """Frame-addressable visual clip returning straight-alpha ``uint8`` RGBA frames.

    Callable as ``clip(frame_index, time)`` for direct use with
    :func:`stillloom_video.frames.render_frames`.
    """

    def __init__(
        self,
        width: int,
        height: int,
        duration: float,
        frame_at: Callable[[float], Any],
        *,
        on_close: Callable[[], None] | None = None,
        _trusted_rgba: bool = False,
    ) -> None:
        self._width = _require_positive_int(width, "width")
        self._height = _require_positive_int(height, "height")
        self._duration = _require_positive_float(duration, "duration")
        if not callable(frame_at):
            raise TypeError(f"frame_at must be callable, got {type(frame_at).__name__}")
        if on_close is not None and not callable(on_close):
            raise TypeError(f"on_close must be callable or None, got {type(on_close).__name__}")
        self._frame_at = frame_at
        self._on_close = on_close
        self._trusted_rgba = _trusted_rgba
        self._closed = False

    @property
    def width(self) -> int:
        return self._width

    @property
    def height(self) -> int:
        return self._height

    @property
    def duration(self) -> float:
        return self._duration

    @property
    def closed(self) -> bool:
        return self._closed

    def frame_at(self, time: float) -> np.ndarray:
        """Return an independent C-contiguous ``(height, width, 4)`` ``uint8`` straight-RGBA frame."""
        if self._closed:
            raise RuntimeError("clip has been closed")
        t = _require_nonneg_float(time, "time")
        raw = self._frame_at(t)
        if self._trusted_rgba:
            return raw
        return _normalize_frame(raw, self._width, self._height)

    def __call__(self, frame_index: int, time: float) -> np.ndarray:
        """Evaluate the clip as a ``frames.render_frames`` frame callback."""
        _require_nonneg_int(frame_index, "frame_index")
        return self.frame_at(time)

    def trim(self, start: float = 0.0, end: float | None = None) -> Clip:
        """Return a subclip covering ``[start, end)`` of this clip."""
        return trim(self, start, end)

    def speed(self, factor: float) -> Clip:
        """Return a retimed clip running at ``factor`` times this clip's speed."""
        return speed(self, factor)

    def transform(self, callback: Callable[[np.ndarray, float], Any]) -> Clip:
        """Apply ``callback(image, time) -> image`` to each frame of this clip."""
        return transform(self, callback)

    def overlay(
        self,
        child: Clip,
        x: Position = 0,
        y: Position = 0,
        start: float = 0.0,
        opacity: Opacity = 1.0,
        *, blend: str = "normal",
    ) -> Clip:
        """Composite ``child`` over this clip at ``(x, y)`` starting at ``start`` seconds."""
        return overlay(self, child, x=x, y=y, start=start, opacity=opacity, blend=blend)

    def close(self) -> None:
        """Idempotently release any resources owned directly by this clip."""
        if self._closed:
            return
        self._closed = True
        if self._on_close is not None:
            closer = self._on_close
            self._on_close = None
            closer()

    def __enter__(self) -> Clip:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def __repr__(self) -> str:
        return (
            f"{type(self).__name__}(width={self._width}, height={self._height}, "
            f"duration={self._duration:g})"
        )


class _NativeVideoDecoder(_VideoClipDecoder):
    """Native-PTS FFmpeg video decoder extending ``composition._VideoClipDecoder``.

    Decodes display-order frames without ``fps=`` resampling so variable-frame-rate
    sources match their native presentation timestamps, while preserving bit-exact
    out-of-order seeking, display SAR/rotation scaling, alpha channels, and bounded
    LRU caching.
    """

    def __init__(self, info: _VideoInfo, frame_times: list[float]) -> None:
        super().__init__(info)
        self.frame_times = frame_times
        self.total_frames = len(frame_times)

    def index_for_time(self, time: float) -> int:
        idx = bisect_right(self.frame_times, time + _PTS_EPS) - 1
        return max(0, min(idx, self.total_frames - 1))

    def _open_stream(self, start_index: int) -> None:
        self._close_stream()
        parts = ["setpts=PTS-STARTPTS"]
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


def _probe_frame_times(info: _VideoInfo) -> tuple[list[float], bool] | None:
    """Probe display-order normalized presentation timestamps (seconds from 0) via ffprobe."""
    payload = _run_ffprobe_local(
        [
            "-select_streams",
            str(info.video_index),
            "-show_entries",
            "stream=time_base:packet=pts,dts,pts_time,dts_time,flags",
            "-of",
            "json",
        ],
        info.path,
        "video",
    )
    streams = payload.get("streams")
    tb: tuple[int, int] | None = None
    if isinstance(streams, list) and streams and isinstance(streams[0], dict):
        tb = _parse_fraction(streams[0].get("time_base"), "/")

    packets = payload.get("packets")
    if not isinstance(packets, list) or not packets:
        return None

    raw_times: list[float] = []
    for pkt in packets:
        if not isinstance(pkt, dict):
            continue
        flags = str(pkt.get("flags") or "")
        if "D" in flags:
            continue
        ts: float | None = None
        if tb is not None and pkt.get("pts") is not None:
            try:
                ts = int(pkt["pts"]) * tb[0] / tb[1]
            except (TypeError, ValueError):
                ts = None
        if ts is None:
            ts = _parse_float(pkt.get("pts_time"))
        if ts is None and tb is not None and pkt.get("dts") is not None:
            try:
                ts = int(pkt["dts"]) * tb[0] / tb[1]
            except (TypeError, ValueError):
                ts = None
        if ts is None:
            ts = _parse_float(pkt.get("dts_time"))
        if ts is None or not math.isfinite(ts):
            return None
        raw_times.append(ts)

    if not raw_times:
        return None

    raw_times.sort()
    origin = raw_times[0]
    frame_times = [max(0.0, t - origin) for t in raw_times]

    vfr = False
    if len(frame_times) >= 3:
        deltas = [b - a for a, b in zip(frame_times, frame_times[1:]) if b > a]
        if deltas and (max(deltas) - min(deltas) > _VFR_DELTA_TOL):
            vfr = True
    return frame_times, vfr


class VideoClip(Clip):
    """Seekable, closeable video-backed :class:`Clip` returned by :func:`open_clip`."""

    def __init__(
        self,
        info: _VideoInfo,
        decoder: _VideoClipDecoder,
        *,
        vfr: bool,
    ) -> None:
        self._info = info
        self._decoder = decoder
        self._vfr = vfr
        self._path = Path(info.path)

        def _decode_at(time: float) -> np.ndarray:
            if isinstance(decoder, _NativeVideoDecoder):
                idx = decoder.index_for_time(time)
            else:
                max_idx = max(0, decoder.total_frames - 1)
                idx = max(0, min(max_idx, math.floor(time * info.stream_fps + 1e-9)))
            # Always copy so mutating a returned frame never corrupts the decoder's LRU cache.
            return np.array(decoder.get_frame(idx), dtype=np.uint8, copy=True, order="C")

        super().__init__(
            info.width,
            info.height,
            info.duration,
            _decode_at,
            on_close=decoder.close,
            _trusted_rgba=True,
        )

    @property
    def path(self) -> Path:
        return self._path

    @property
    def has_alpha(self) -> bool:
        return self._info.has_alpha

    @property
    def stream_fps(self) -> float:
        return self._info.stream_fps

    @property
    def vfr(self) -> bool:
        return self._vfr

    def __enter__(self) -> VideoClip:
        return self


def solid(
    width: int,
    height: int,
    duration: float,
    color: Color = (0, 0, 0, 255),
) -> Clip:
    """Create a constant-color straight-RGBA clip.

    ``color`` accepts ``(r, g, b)``, ``(r, g, b, a)``, ``"#RRGGBB"``, or ``"#RRGGBBAA"``.
    """
    w = _require_positive_int(width, "width")
    h = _require_positive_int(height, "height")
    d = _require_positive_float(duration, "duration")
    rgba = _parse_color(color)
    template = np.empty((h, w, 4), dtype=np.uint8)
    template[:, :] = rgba
    template.setflags(write=False)

    def _frame_at(_time: float) -> np.ndarray:
        return template.copy()

    return Clip(w, h, d, _frame_at, _trusted_rgba=True)


def open_clip(path: str | os.PathLike[str]) -> VideoClip:
    """Open a local video file as a seekable, closeable :class:`VideoClip`.

    Always close the returned clip (prefer ``with open_clip(path) as clip:``) so
    the underlying FFmpeg decoder process is terminated promptly.

    Clock normalization:
    - When packet presentation timestamps are present (the normal case for MP4,
      MOV, MKV, and WebM), frames are decoded in native display order without
      ``fps=`` resampling, shifted so the first frame sits at ``t = 0.0``.
      Variable-frame-rate recordings match their native playback timestamps.
    - If packet timestamps are unavailable, decoding falls back to constant-rate
      normalization at the probed ``stream_fps``.
    """
    if isinstance(path, str) and not path.strip():
        raise ValueError("video path must be non-empty")
    raw_str = os.fspath(path)
    if isinstance(raw_str, bytes):
        raise ValueError("video path must be a str or PathLike[str]")
    if "\x00" in raw_str:
        raise ValueError("video path must not contain null bytes")

    source_path = Path(raw_str)
    if not source_path.exists():
        raise FileNotFoundError(f"video file not found: {source_path}")
    if not source_path.is_file():
        raise ValueError(f"video path is not a file: {source_path}")

    info = _inspect_video_file(source_path, "video", _FALLBACK_FPS)
    probed = _probe_frame_times(info)
    if probed is not None:
        frame_times, vfr = probed
        decoder: _VideoClipDecoder = _NativeVideoDecoder(info, frame_times)
    else:
        vfr = False
        decoder = _VideoClipDecoder(info)
    return VideoClip(info, decoder, vfr=vfr)


def trim(clip: Clip, start: float = 0.0, end: float | None = None) -> Clip:
    """Return a subclip covering ``[start, end)`` of ``clip``."""
    src = _require_clip(clip, "clip")
    t_start = _require_nonneg_float(start, "start")
    if t_start >= src.duration:
        raise ValueError(f"start ({t_start:g}s) must be < clip duration ({src.duration:g}s)")
    if end is None:
        t_end = src.duration
    else:
        t_end = _require_finite(end, "end")
        if t_end <= t_start:
            raise ValueError(f"end ({t_end:g}s) must be > start ({t_start:g}s)")
        if t_end > src.duration + _BOUNDARY_EPS:
            raise ValueError(f"end ({t_end:g}s) exceeds clip duration ({src.duration:g}s)")
        t_end = min(t_end, src.duration)

    span = float(Fraction(str(t_end)) - Fraction(str(t_start)))

    def _frame_at(time: float) -> np.ndarray:
        src_t = _clamp_upper(t_start + time, t_end, t_start)
        return src.frame_at(src_t)

    return Clip(src.width, src.height, span, _frame_at, _trusted_rgba=True)


def speed(clip: Clip, factor: float) -> Clip:
    """Return a retimed clip playing ``clip`` at ``factor`` times normal speed."""
    src = _require_clip(clip, "clip")
    rate = _require_positive_float(factor, "factor")
    new_duration = float(Fraction(str(src.duration)) / Fraction(str(rate)))

    def _frame_at(time: float) -> np.ndarray:
        src_t = _clamp_upper(time * rate, src.duration, 0.0)
        return src.frame_at(src_t)

    return Clip(src.width, src.height, new_duration, _frame_at, _trusted_rgba=True)


def transform(clip: Clip, callback: Callable[[np.ndarray, float], Any]) -> Clip:
    """Return a clip whose frames are produced by ``callback(image, time) -> image``.

    ``image`` is an independent ``(height, width, 4)`` ``uint8`` straight-RGBA copy
    (safe to mutate in place). The return value is normalized according to the
    standard :class:`Clip` alpha contract (straight RGBA/RGB ``uint8`` array or
    matching-size ``PIL.Image.Image``).
    """
    src = _require_clip(clip, "clip")
    if not callable(callback):
        raise TypeError(f"callback must be callable, got {type(callback).__name__}")

    def _frame_at(time: float) -> Any:
        return callback(src.frame_at(time), time)

    return Clip(src.width, src.height, src.duration, _frame_at, _trusted_rgba=False)


def overlay(
    base: Clip,
    child: Clip,
    x: Position = 0,
    y: Position = 0,
    start: float = 0.0,
    opacity: Opacity = 1.0,
    *, blend: str = "normal",
) -> Clip:
    """Alpha-composite ``child`` over ``base`` at pixel offset ``(x, y)`` starting at ``start``.

    ``x``, ``y``, and ``opacity`` may be constants or callables taking the child's
    local time ``local_t = time - start`` in ``[0, child.duration)``. Compositing
    runs in premultiplied ``float32`` Porter-Duff source-over space on the
    overlapping ROI, preserving both base and overlay alpha channels.
    """
    if blend not in MODES:
        raise ValueError(f"unknown blend mode {blend!r}")
    dst_clip = _require_clip(base, "base")
    src_clip = _require_clip(child, "child")
    t_start = _require_nonneg_float(start, "start")

    x_is_fn = callable(x)
    y_is_fn = callable(y)
    op_is_fn = callable(opacity)
    x_const = 0.0 if x_is_fn else _require_finite(x, "x")
    y_const = 0.0 if y_is_fn else _require_finite(y, "y")
    if op_is_fn:
        op_const = 1.0
    else:
        op_const = _require_finite(opacity, "opacity")
        if not (0.0 <= op_const <= 1.0):
            raise ValueError(f"opacity must be between 0 and 1, got {op_const:g}")

    t_end = t_start + src_clip.duration
    edge_eps = min(_BOUNDARY_EPS, src_clip.duration * 0.25)
    bw, bh = dst_clip.width, dst_clip.height
    cw, ch = src_clip.width, src_clip.height

    def _frame_at(time: float) -> np.ndarray:
        canvas = dst_clip.frame_at(time)
        if time < t_start - edge_eps or time >= t_end - edge_eps:
            return canvas
        local_t = max(0.0, time - t_start)

        op = _require_finite(opacity(local_t), "opacity") if op_is_fn else op_const  # type: ignore[operator]
        if not (0.0 <= op <= 1.0):
            raise ValueError(f"opacity must be between 0 and 1, got {op:g}")
        if op <= 0.0:
            return canvas

        x_val = _require_finite(x(local_t), "x") if x_is_fn else x_const  # type: ignore[operator]
        y_val = _require_finite(y(local_t), "y") if y_is_fn else y_const  # type: ignore[operator]
        if x_val >= bw + 1.0 or x_val + cw <= -1.0 or y_val >= bh + 1.0 or y_val + ch <= -1.0:
            return canvas

        child_rgba = src_clip.frame_at(local_t)

        is_int = abs(x_val - round(x_val)) <= 1e-6 and abs(y_val - round(y_val)) <= 1e-6
        if is_int:
            ix = int(round(x_val))
            iy = int(round(y_val))
            dx0 = max(0, ix)
            dy0 = max(0, iy)
            dx1 = min(bw, ix + cw)
            dy1 = min(bh, iy + ch)
            if dx1 <= dx0 or dy1 <= dy0:
                return canvas
            dst_roi = _straight_u8_to_premul_f32(canvas[dy0:dy1, dx0:dx1])
            src_roi = _straight_u8_to_premul_f32(child_rgba[dy0 - iy : dy1 - iy, dx0 - ix : dx1 - ix])
            if op < 1.0:
                src_roi *= float(op)
            out_roi = blend_over(dst_roi, src_roi, blend)
            canvas[dy0:dy1, dx0:dx1] = _premul_f32_to_straight_u8(out_roi)
            return canvas

        rx0 = max(0, int(math.floor(x_val)) - 1)
        ry0 = max(0, int(math.floor(y_val)) - 1)
        rx1 = min(bw, int(math.ceil(x_val + cw)) + 1)
        ry1 = min(bh, int(math.ceil(y_val + ch)) + 1)
        if rx1 <= rx0 or ry1 <= ry0:
            return canvas

        roi_premul = _straight_u8_to_premul_f32(canvas[ry0:ry1, rx0:rx1])
        src_premul = _straight_u8_to_premul_f32(child_rgba)
        _composite_layer_onto(
            roi_premul,
            src_premul,
            float(cw),
            float(ch),
            0.0,
            0.0,
            x_val - rx0,
            y_val - ry0,
            1.0,
            1.0,
            0.0,
            op,
            None,
            blend,
        )
        canvas[ry0:ry1, rx0:rx1] = _premul_f32_to_straight_u8(roi_premul)
        return canvas

    return Clip(bw, bh, dst_clip.duration, _frame_at, _trusted_rgba=True)


def concatenate(clips: Iterable[Clip]) -> Clip:
    """Join same-sized clips end-to-end into one sequential timeline."""
    items = tuple(clips)
    if not items:
        raise ValueError("concatenate requires at least one clip")

    first = _require_clip(items[0], "clips[0]")
    width, height = first.width, first.height
    starts: list[float] = []
    ends: list[float] = []
    durations: list[float] = []

    cursor = Fraction(0)
    for idx, item in enumerate(items):
        clip = _require_clip(item, f"clips[{idx}]")
        if (clip.width, clip.height) != (width, height):
            raise ValueError(
                f"clips[{idx}] size {clip.width}x{clip.height} does not match "
                f"expected {width}x{height}"
            )
        starts.append(float(cursor))
        durations.append(clip.duration)
        cursor += Fraction(str(clip.duration))
        ends.append(float(cursor))

    total_duration = ends[-1]
    last_idx = len(items) - 1
    edge_eps = min(_BOUNDARY_EPS, min(durations) * 0.25)

    def _frame_at(time: float) -> np.ndarray:
        idx = bisect_right(ends, time + edge_eps)
        if idx > last_idx:
            last_clip = items[last_idx]
            return last_clip.frame_at(_clamp_upper(last_clip.duration, last_clip.duration, 0.0))
        seg = items[idx]
        local_t = max(0.0, time - starts[idx])
        return seg.frame_at(_clamp_upper(local_t, seg.duration, 0.0))

    return Clip(width, height, total_duration, _frame_at, _trusted_rgba=True)
