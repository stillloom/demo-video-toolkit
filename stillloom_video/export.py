"""Launch video delivery exports (MP4, WebM, GIF, animated WebP, poster PNG) and captions."""

from __future__ import annotations

from collections.abc import Sequence
import functools
import json
import math
import os
from pathlib import Path
import re
import shutil
import struct
import subprocess
import tempfile
from typing import Any

import cv2
import numpy as np

from .media import (
    _MediaInfo,
    _audio_filter,
    _inspect,
    _parse_fraction,
    _run_ffprobe,
    _validate_output_path,
)
from .profiles import resolve_size
from .project import _reject_duplicate_keys, _reject_nonfinite
from .subtitles import _check_separate_output, _seconds_to_ms, format_srt, parse_subtitles

SUPPORTED_FORMATS = (".mp4", ".webm", ".gif", ".webp", ".png")
CAPTION_FORMATS = (".vtt", ".srt")
FIT_MODES = ("contain", "cover")
DEFAULT_FIT = "contain"
DEFAULT_FOCUS = (0.5, 0.5)
DEFAULT_BACKGROUND = "#101218"
_HEX_COLOR_RE = re.compile(r"^#[0-9a-fA-F]{6}$")

MIN_WIDTH = 2
MAX_DIMENSION = 7680
MIN_FPS = 1
MAX_FPS = 120
DEFAULT_ANIMATED_FPS = 15
_POSTER_SAMPLE_FPS = 30
_POSTER_CANDIDATES = 9
_POSTER_THUMB_MAX = 160
_WEBP_QUALITY = 80
_STDERR_LIMIT = 65536


def _validate_width(width: int | None, fmt: str) -> int | None:
    if width is None:
        return None
    if isinstance(width, bool) or not isinstance(width, int):
        raise ValueError(f"width must be an integer, got {type(width).__name__}")
    if width < MIN_WIDTH or width > MAX_DIMENSION:
        raise ValueError(
            f"width must be between {MIN_WIDTH} and {MAX_DIMENSION}, got {width}"
        )
    if fmt in ("mp4", "webm") and width % 2 != 0:
        raise ValueError(
            f"{fmt.upper()} yuv420p output requires an even width, got {width}"
        )
    return width


def _validate_fps(fps: int | None) -> int | None:
    if fps is None:
        return None
    if isinstance(fps, bool) or not isinstance(fps, int):
        raise ValueError(f"fps must be an integer, got {type(fps).__name__}")
    if fps < MIN_FPS or fps > MAX_FPS:
        raise ValueError(f"fps must be between {MIN_FPS} and {MAX_FPS}, got {fps}")
    return fps


def _validate_fit(fit: str) -> str:
    if not isinstance(fit, str) or fit not in FIT_MODES:
        allowed = ", ".join(repr(mode) for mode in FIT_MODES)
        raise ValueError(f"fit must be one of {allowed}, got {fit!r}")
    return fit


def _validate_focus(focus: Sequence[float]) -> tuple[float, float]:
    if isinstance(focus, (str, bytes)) or not isinstance(focus, Sequence) or len(focus) != 2:
        raise ValueError(f"focus must be a 2-element (x, y) sequence, got {focus!r}")
    parsed: list[float] = []
    for axis, raw in zip(("x", "y"), focus):
        if isinstance(raw, bool) or not isinstance(raw, (int, float)):
            raise ValueError(
                f"focus.{axis} must be a finite number between 0 and 1, got {raw!r}"
            )
        value = float(raw)
        if not math.isfinite(value) or value < 0.0 or value > 1.0:
            raise ValueError(f"focus.{axis} must be between 0 and 1, got {raw!r}")
        parsed.append(0.0 if value == 0.0 else value)
    return (parsed[0], parsed[1])


def _validate_background(background: str) -> str:
    if not isinstance(background, str) or not _HEX_COLOR_RE.match(background):
        raise ValueError(
            f"background must be a 6-digit hex color like '{DEFAULT_BACKGROUND}', got {background!r}"
        )
    return background.lower()


def _target_dimensions(media: _MediaInfo, width: int | None, fmt: str) -> tuple[int, int]:
    require_even = fmt in ("mp4", "webm")
    if width is None:
        out_w, out_h = media.width, media.height
        if require_even:
            if out_w % 2 != 0:
                out_w = min(MAX_DIMENSION, out_w + 1)
            if out_h % 2 != 0:
                out_h = min(MAX_DIMENSION, out_h + 1)
    else:
        out_w = width
        raw_h = out_w * media.height / media.width
        if require_even:
            out_h = max(2, int(round(raw_h / 2.0)) * 2)
        else:
            out_h = max(1, int(round(raw_h)))

    if out_w > MAX_DIMENSION or out_h > MAX_DIMENSION:
        raise ValueError(
            f"scaled dimensions {out_w}x{out_h} exceed maximum {MAX_DIMENSION}px"
        )
    return out_w, out_h


def _probe_source_fps(media: _MediaInfo) -> float | None:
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
    if not isinstance(streams, list) or not streams or not isinstance(streams[0], dict):
        return None
    stream = streams[0]
    for key in ("avg_frame_rate", "r_frame_rate"):
        frac = _parse_fraction(stream.get(key), "/")
        if frac is not None:
            rate = frac[0] / frac[1]
            if 0.1 <= rate <= 240.0:
                return rate
    return None


def _format_fps_value(rate: float | None) -> int | float | None:
    if rate is None:
        return None
    rounded = round(rate)
    if abs(rate - rounded) < 1e-3:
        return int(rounded)
    return round(rate, 3)


def _default_animated_fps(source_fps: float | None) -> int:
    if source_fps is None:
        return DEFAULT_ANIMATED_FPS
    return max(MIN_FPS, min(DEFAULT_ANIMATED_FPS, int(round(source_fps))))


def _video_filter(out_width: int, out_height: int, fps: int | None = None) -> str:
    parts = ["setpts=PTS-STARTPTS"]
    if fps is not None:
        parts.append(f"fps={fps}:start_time=0:eof_action=pass")
    parts.append(f"scale={out_width}:{out_height}:flags=lanczos")
    parts.append("setsar=1")
    return ",".join(parts)


def _fixed_canvas_video_filter(
    disp_w: int,
    disp_h: int,
    out_width: int,
    out_height: int,
    fps: int | None,
    fit: str,
    focus: tuple[float, float],
    background: str,
) -> str:
    parts = ["setpts=PTS-STARTPTS"]
    if fps is not None:
        parts.append(f"fps={fps}:start_time=0:eof_action=pass")

    if fit == "contain":
        scale_factor = min(out_width / disp_w, out_height / disp_h)
        scaled_w = max(1, min(out_width, int(round(disp_w * scale_factor))))
        scaled_h = max(1, min(out_height, int(round(disp_h * scale_factor))))
        parts.append(f"scale={scaled_w}:{scaled_h}:flags=lanczos")
        parts.append("setsar=1")
        if scaled_w != out_width or scaled_h != out_height:
            pad_x = (out_width - scaled_w) // 2
            pad_y = (out_height - scaled_h) // 2
            hex_color = background.lstrip("#")
            parts.append(f"pad={out_width}:{out_height}:{pad_x}:{pad_y}:color=0x{hex_color}")
    else:
        # Crop in the decoder's pixel grid before enlarging. This bounds intermediate
        # frames even when a narrow slice of an ultrawide recording fills a tall output.
        ratio = (out_width / out_height) / (disp_w / disp_h)
        visible_w, visible_h = min(1.0, ratio), min(1.0, 1 / ratio)
        if visible_w < 1 or visible_h < 1:
            fx, fy = focus
            parts.append(
                f"crop=w='max(1,round(iw*{visible_w:.14g}))':h='max(1,round(ih*{visible_h:.14g}))':"
                f"x='clip(round(iw*{fx:.14g}-ow/2),0,iw-ow)':"
                f"y='clip(round(ih*{fy:.14g}-oh/2),0,ih-oh)':exact=1"
            )
        parts.extend([f"scale={out_width}:{out_height}:flags=lanczos", "setsar=1"])

    return ",".join(parts)


def _run_ffmpeg(
    cmd: list[str],
    context: str,
    *,
    cwd: Path | None = None,
) -> bytes:
    try:
        completed = subprocess.run(
            cmd,
            cwd=cwd,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            check=False,
        )
    except FileNotFoundError as exc:
        raise RuntimeError("ffmpeg is not installed or not found on PATH") from exc

    if completed.returncode != 0:
        detail = completed.stderr[:_STDERR_LIMIT].decode("utf-8", errors="replace").strip()
        detail = detail or f"exit code {completed.returncode}"
        raise RuntimeError(f"{context}: {detail}")
    return completed.stdout


@functools.lru_cache(maxsize=1)
def _ffmpeg_webp_encoder() -> str | None:
    try:
        completed = subprocess.run(
            ["ffmpeg", "-nostdin", "-hide_banner", "-encoders"],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            check=False,
        )
    except FileNotFoundError:
        return None
    if completed.returncode != 0:
        return None

    found: set[str] = set()
    for line in completed.stdout.splitlines():
        tokens = line.split()
        if len(tokens) >= 2 and tokens[1] in ("libwebp_anim", "libwebp"):
            found.add(tokens[1])
    if "libwebp_anim" in found:
        return "libwebp_anim"
    if "libwebp" in found:
        return "libwebp"
    return None


def _target_audio_duration(media: _MediaInfo, fps: int | None) -> float:
    if fps is None:
        return media.duration
    expected_frames = max(1, math.ceil(media.duration * fps - 1e-9))
    return expected_frames / fps


def _export_video_container(
    media: _MediaInfo,
    output_path: Path,
    out_w: int,
    out_h: int,
    fps: int | None,
    source_fps: float | None,
    fmt: str,
    *,
    fixed_canvas: bool = False,
    profile: str | None = None,
    fit: str = DEFAULT_FIT,
    focus: tuple[float, float] = DEFAULT_FOCUS,
    background: str = DEFAULT_BACKGROUND,
) -> dict[str, Any]:
    parent_dir = output_path.parent.resolve()
    tmp_path: Path | None = None
    replaced = False
    vf = (
        _fixed_canvas_video_filter(
            media.width, media.height, out_w, out_h, fps, fit, focus, background
        )
        if fixed_canvas
        else _video_filter(out_w, out_h, fps)
    )
    try:
        with tempfile.NamedTemporaryFile(
            dir=parent_dir,
            prefix=".stillloom-export-",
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
            "-autorotate",
            "-i",
            media.path,
            "-map",
            f"0:{media.video_index}",
            "-vf",
            vf,
        ]

        include_audio = media.has_audio and media.audio_index is not None
        target_duration = _target_audio_duration(media, fps)
        if include_audio:
            cmd.extend(
                [
                    "-map",
                    f"0:{media.audio_index}",
                    "-af",
                    _audio_filter(media, target_duration),
                ]
            )
        else:
            cmd.append("-an")

        if fmt == "mp4":
            cmd.extend(
                [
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
            if include_audio:
                cmd.extend(["-c:a", "aac", "-b:a", "192k"])
            cmd.extend(["-f", "mp4", str(tmp_path)])
            video_codec = "h264"
            audio_codec = "aac" if include_audio else None
        else:
            cmd.extend(
                [
                    "-c:v",
                    "libvpx-vp9",
                    "-b:v",
                    "0",
                    "-crf",
                    "30",
                    "-deadline",
                    "good",
                    "-cpu-used",
                    "2",
                    "-row-mt",
                    "1",
                    "-pix_fmt",
                    "yuv420p",
                ]
            )
            if include_audio:
                cmd.extend(["-c:a", "libopus", "-b:a", "128k"])
            cmd.extend(["-f", "webm", str(tmp_path)])
            video_codec = "vp9"
            audio_codec = "opus" if include_audio else None

        _run_ffmpeg(cmd, f"ffmpeg failed exporting {fmt.upper()}")
        if not tmp_path.exists() or tmp_path.stat().st_size == 0:
            raise RuntimeError(f"ffmpeg produced an empty {fmt.upper()} file for {output_path}")

        os.replace(tmp_path, output_path)
        replaced = True
    finally:
        if tmp_path is not None and not replaced:
            tmp_path.unlink(missing_ok=True)

    resolved_out = output_path.resolve()
    effective_fps = fps if fps is not None else _format_fps_value(source_fps)
    result: dict[str, Any] = {
        "output": str(resolved_out),
        "source": media.path,
        "format": fmt,
        "video_codec": video_codec,
        "audio_codec": audio_codec,
        "has_audio": include_audio,
        "width": out_w,
        "height": out_h,
        "fps": effective_fps,
        "duration": target_duration,
        "bytes": resolved_out.stat().st_size,
    }
    if fixed_canvas:
        result.update(
            {
                "profile": profile,
                "fit": fit,
                "focus": [focus[0], focus[1]],
                "background": background,
            }
        )
    return result


def _export_gif(
    media: _MediaInfo,
    output_path: Path,
    out_w: int,
    out_h: int,
    fps: int | None,
    source_fps: float | None,
) -> dict[str, Any]:
    gif_fps = fps if fps is not None else _default_animated_fps(source_fps)
    parent_dir = output_path.parent.resolve()
    tmp_path: Path | None = None
    replaced = False

    filter_complex = (
        f"[0:{media.video_index}]setpts=PTS-STARTPTS,"
        f"fps={gif_fps}:start_time=0:eof_action=pass,"
        f"scale={out_w}:{out_h}:flags=lanczos,setsar=1,split[s0][s1];"
        "[s0]palettegen=max_colors=256:stats_mode=diff[p];"
        "[s1][p]paletteuse=dither=bayer:bayer_scale=5:diff_mode=rectangle"
    )

    try:
        with tempfile.NamedTemporaryFile(
            dir=parent_dir,
            prefix=".stillloom-export-",
            suffix=".tmp.gif",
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
            "-autorotate",
            "-i",
            media.path,
            "-filter_complex",
            filter_complex,
            "-an",
            "-loop",
            "0",
            "-f",
            "gif",
            str(tmp_path),
        ]
        _run_ffmpeg(cmd, "ffmpeg failed exporting GIF")
        if not tmp_path.exists() or tmp_path.stat().st_size == 0:
            raise RuntimeError(f"ffmpeg produced an empty GIF file for {output_path}")

        os.replace(tmp_path, output_path)
        replaced = True
    finally:
        if tmp_path is not None and not replaced:
            tmp_path.unlink(missing_ok=True)

    resolved_out = output_path.resolve()
    return {
        "output": str(resolved_out),
        "source": media.path,
        "format": "gif",
        "video_codec": "gif",
        "audio_codec": None,
        "has_audio": False,
        "width": out_w,
        "height": out_h,
        "fps": gif_fps,
        "duration": _target_audio_duration(media, gif_fps),
        "loop": 0,
        "bytes": resolved_out.stat().st_size,
    }


def _extract_webp_bitstream_chunk(webp_bytes: bytes) -> bytes:
    if len(webp_bytes) < 12 or webp_bytes[:4] != b"RIFF" or webp_bytes[8:12] != b"WEBP":
        raise RuntimeError("invalid WebP frame header from encoder")
    pos = 12
    end = len(webp_bytes)
    while pos + 8 <= end:
        fourcc = webp_bytes[pos : pos + 4]
        size = struct.unpack("<I", webp_bytes[pos + 4 : pos + 8])[0]
        payload_end = pos + 8 + size
        if payload_end > end:
            raise RuntimeError("truncated WebP chunk from encoder")
        if fourcc in (b"VP8 ", b"VP8L"):
            chunk = webp_bytes[pos:payload_end]
            if size & 1:
                chunk += b"\x00"
            return chunk
        pos = payload_end + (size & 1)
    raise RuntimeError("WebP frame missing VP8/VP8L bitstream chunk")


def _mux_animated_webp(frames: list[np.ndarray], delay_ms: int, quality: int = _WEBP_QUALITY) -> bytes:
    if not frames:
        raise RuntimeError("cannot mux animated WebP without frames")
    height, width = frames[0].shape[:2]
    chunks: list[bytes] = []

    vp8x_payload = (
        struct.pack("<I", 0x02)
        + (width - 1).to_bytes(3, "little")
        + (height - 1).to_bytes(3, "little")
    )
    chunks.append(b"VP8X" + struct.pack("<I", len(vp8x_payload)) + vp8x_payload)

    anim_payload = struct.pack("<IH", 0, 0)
    chunks.append(b"ANIM" + struct.pack("<I", len(anim_payload)) + anim_payload)

    duration_bytes = max(1, min(delay_ms, 0xFFFFFF)).to_bytes(3, "little")
    frame_header = (
        (0).to_bytes(3, "little")
        + (0).to_bytes(3, "little")
        + (width - 1).to_bytes(3, "little")
        + (height - 1).to_bytes(3, "little")
        + duration_bytes
        + bytes([0x02])
    )

    for frame in frames:
        ok, encoded = cv2.imencode(
            ".webp", frame, [int(cv2.IMWRITE_WEBP_QUALITY), quality]
        )
        if not ok:
            raise RuntimeError("OpenCV failed to encode WebP frame")
        bitstream = _extract_webp_bitstream_chunk(encoded.tobytes())
        anmf_payload = frame_header + bitstream
        pad = b"\x00" if (len(anmf_payload) & 1) else b""
        chunks.append(b"ANMF" + struct.pack("<I", len(anmf_payload)) + anmf_payload + pad)

    body = b"WEBP" + b"".join(chunks)
    return b"RIFF" + struct.pack("<I", len(body)) + body


def _export_webp_with_ffmpeg(
    media: _MediaInfo,
    output_path: Path,
    out_w: int,
    out_h: int,
    webp_fps: int,
    encoder: str,
) -> float:
    parent_dir = output_path.parent.resolve()
    tmp_path: Path | None = None
    replaced = False
    try:
        with tempfile.NamedTemporaryFile(
            dir=parent_dir,
            prefix=".stillloom-export-",
            suffix=".tmp.webp",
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
            "-autorotate",
            "-i",
            media.path,
            "-map",
            f"0:{media.video_index}",
            "-vf",
            _video_filter(out_w, out_h, webp_fps),
            "-an",
            "-c:v",
            encoder,
            "-loop",
            "0",
            "-lossless",
            "0",
            "-quality",
            str(_WEBP_QUALITY),
            "-preset",
            "default",
            "-compression_level",
            "4",
            "-f",
            "webp",
            str(tmp_path),
        ]
        _run_ffmpeg(cmd, "ffmpeg failed exporting animated WebP")
        if not tmp_path.exists() or tmp_path.stat().st_size == 0:
            raise RuntimeError(f"ffmpeg produced an empty WebP file for {output_path}")
        os.replace(tmp_path, output_path)
        replaced = True
    finally:
        if tmp_path is not None and not replaced:
            tmp_path.unlink(missing_ok=True)
    return _target_audio_duration(media, webp_fps)


def _export_webp_with_img2webp(
    media: _MediaInfo,
    output_path: Path,
    out_w: int,
    out_h: int,
    webp_fps: int,
    img2webp_bin: str,
) -> float:
    parent_dir = output_path.parent.resolve()
    delay_ms = max(1, round(1000.0 / webp_fps))
    with tempfile.TemporaryDirectory(
        dir=parent_dir, prefix=".stillloom-export-"
    ) as tmp_dir_str:
        tmp_dir = Path(tmp_dir_str)
        cmd = [
            "ffmpeg",
            "-nostdin",
            "-hide_banner",
            "-v",
            "error",
            "-xerror",
            "-y",
            "-autorotate",
            "-i",
            media.path,
            "-map",
            f"0:{media.video_index}",
            "-vf",
            _video_filter(out_w, out_h, webp_fps),
            "-an",
            "-f",
            "image2",
            "f%06d.png",
        ]
        _run_ffmpeg(cmd, "ffmpeg failed decoding frames for animated WebP", cwd=tmp_dir)

        frame_names = sorted(p.name for p in tmp_dir.glob("f*.png"))
        if not frame_names:
            raise RuntimeError(f"source produced no decodable video frames for {output_path}")

        args_file = tmp_dir / "args.txt"
        args_lines = [
            "-loop",
            "0",
            "-lossy",
            "-q",
            str(_WEBP_QUALITY),
            "-d",
            str(delay_ms),
            *frame_names,
            "-o",
            "out.webp",
        ]
        args_file.write_text("\n".join(args_lines) + "\n", encoding="utf-8")

        completed = subprocess.run(
            [img2webp_bin, "args.txt"],
            cwd=tmp_dir,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            check=False,
        )
        if completed.returncode != 0:
            detail = completed.stderr[:_STDERR_LIMIT].decode("utf-8", errors="replace").strip()
            detail = detail or f"exit code {completed.returncode}"
            raise RuntimeError(f"img2webp failed exporting animated WebP: {detail}")

        out_tmp = tmp_dir / "out.webp"
        if not out_tmp.exists() or out_tmp.stat().st_size == 0:
            raise RuntimeError(f"img2webp produced an empty WebP file for {output_path}")

        os.replace(out_tmp, output_path)
        return len(frame_names) / webp_fps


def _export_webp_with_muxer(
    media: _MediaInfo,
    output_path: Path,
    out_w: int,
    out_h: int,
    webp_fps: int,
) -> float:
    frame_bytes = out_w * out_h * 3
    delay_ms = max(1, round(1000.0 / webp_fps))
    cmd = [
        "ffmpeg",
        "-nostdin",
        "-hide_banner",
        "-v",
        "error",
        "-xerror",
        "-autorotate",
        "-i",
        media.path,
        "-map",
        f"0:{media.video_index}",
        "-vf",
        _video_filter(out_w, out_h, webp_fps),
        "-an",
        "-pix_fmt",
        "bgr24",
        "-f",
        "rawvideo",
        "pipe:1",
    ]
    raw = _run_ffmpeg(cmd, "ffmpeg failed decoding frames for animated WebP")
    frame_count = len(raw) // frame_bytes
    if frame_count == 0 or len(raw) % frame_bytes != 0:
        raise RuntimeError(
            f"unexpected raw frame byte count ({len(raw)}) decoding animated WebP for {output_path}"
        )

    frames = [
        np.frombuffer(
            raw, dtype=np.uint8, count=frame_bytes, offset=i * frame_bytes
        ).reshape((out_h, out_w, 3))
        for i in range(frame_count)
    ]
    webp_bytes = _mux_animated_webp(frames, delay_ms=delay_ms, quality=_WEBP_QUALITY)

    parent_dir = output_path.parent.resolve()
    tmp_path: Path | None = None
    replaced = False
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=parent_dir,
            prefix=".stillloom-export-",
            suffix=".tmp.webp",
            delete=False,
        ) as tmp_file:
            tmp_path = Path(tmp_file.name)
            tmp_file.write(webp_bytes)
            tmp_file.flush()
            os.fsync(tmp_file.fileno())
        os.replace(tmp_path, output_path)
        replaced = True
    finally:
        if tmp_path is not None and not replaced:
            tmp_path.unlink(missing_ok=True)
    return frame_count / webp_fps


def _export_webp(
    media: _MediaInfo,
    output_path: Path,
    out_w: int,
    out_h: int,
    fps: int | None,
    source_fps: float | None,
) -> dict[str, Any]:
    webp_fps = fps if fps is not None else _default_animated_fps(source_fps)
    encoder = _ffmpeg_webp_encoder()
    if encoder is not None:
        duration = _export_webp_with_ffmpeg(media, output_path, out_w, out_h, webp_fps, encoder)
    else:
        img2webp_bin = shutil.which("img2webp")
        if img2webp_bin is not None:
            duration = _export_webp_with_img2webp(
                media, output_path, out_w, out_h, webp_fps, img2webp_bin
            )
        else:
            duration = _export_webp_with_muxer(media, output_path, out_w, out_h, webp_fps)

    resolved_out = output_path.resolve()
    return {
        "output": str(resolved_out),
        "source": media.path,
        "format": "webp",
        "video_codec": "webp",
        "audio_codec": None,
        "has_audio": False,
        "width": out_w,
        "height": out_h,
        "fps": webp_fps,
        "duration": duration,
        "loop": 0,
        "bytes": resolved_out.stat().st_size,
    }


def _score_poster_frame(frame: np.ndarray, progress: float) -> float:
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float32)
    mean_luma = float(np.mean(gray))
    luma_std = float(np.std(gray))
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    edge_energy = float(np.mean(np.hypot(gx, gy)))
    chroma_std = float(np.mean(np.std(frame.astype(np.float32), axis=(0, 1))))

    score = luma_std + 0.35 * edge_energy + 0.25 * chroma_std
    if mean_luma < 12.0 or mean_luma > 248.0:
        score *= 0.15
    # Mild tie-breaker preferring ~40% into the clip when frames look identical.
    score += 1e-3 * (1.0 - abs(progress - 0.4))
    return score


def _select_poster_frame(media: _MediaInfo) -> tuple[int, float, int]:
    sample_fps = _POSTER_SAMPLE_FPS
    last = max(0, math.ceil(media.duration * sample_fps - 1e-9) - 1)
    if last == 0:
        return 0, 0.0, sample_fps

    if last >= 6:
        lo = round(0.15 * last)
        hi = round(0.85 * last)
    else:
        lo = 0
        hi = last

    count = min(_POSTER_CANDIDATES, hi - lo + 1)
    candidates = sorted(
        {lo + round(i * (hi - lo) / max(count - 1, 1)) for i in range(count)}
    )
    select_expr = "+".join(f"eq(n\\,{idx})" for idx in candidates)

    scale = min(_POSTER_THUMB_MAX / media.width, _POSTER_THUMB_MAX / media.height, 1.0)
    thumb_w = max(4, round(media.width * scale))
    thumb_h = max(4, round(media.height * scale))
    thumb_bytes = thumb_w * thumb_h * 3

    filters = (
        f"setpts=PTS-STARTPTS,"
        f"fps={sample_fps}:start_time=0:eof_action=pass,"
        f"select={select_expr},"
        f"scale={thumb_w}:{thumb_h}:flags=bilinear,setsar=1"
    )
    cmd = [
        "ffmpeg",
        "-nostdin",
        "-hide_banner",
        "-v",
        "error",
        "-xerror",
        "-autorotate",
        "-i",
        media.path,
        "-map",
        f"0:{media.video_index}",
        "-vf",
        filters,
        "-fps_mode",
        "passthrough",
        "-frames:v",
        str(len(candidates)),
        "-pix_fmt",
        "bgr24",
        "-f",
        "rawvideo",
        "pipe:1",
    ]
    raw = _run_ffmpeg(cmd, "ffmpeg failed sampling candidate frames for poster PNG")
    decoded_count = len(raw) // thumb_bytes
    if decoded_count == 0:
        return 0, 0.0, sample_fps

    best_idx = candidates[0]
    best_score = -math.inf
    for i in range(min(decoded_count, len(candidates))):
        frame_idx = candidates[i]
        frame = np.frombuffer(
            raw, dtype=np.uint8, count=thumb_bytes, offset=i * thumb_bytes
        ).reshape((thumb_h, thumb_w, 3))
        progress = frame_idx / max(last, 1)
        score = _score_poster_frame(frame, progress)
        if score > best_score:
            best_score = score
            best_idx = frame_idx

    return best_idx, best_idx / sample_fps, sample_fps


def _export_poster_png(
    media: _MediaInfo,
    output_path: Path,
    out_w: int,
    out_h: int,
) -> dict[str, Any]:
    frame_index, frame_time, sample_fps = _select_poster_frame(media)
    parent_dir = output_path.parent.resolve()
    tmp_path: Path | None = None
    replaced = False

    filters = (
        f"setpts=PTS-STARTPTS,"
        f"fps={sample_fps}:start_time=0:eof_action=pass,"
        f"select=eq(n\\,{frame_index}),"
        f"scale={out_w}:{out_h}:flags=lanczos,setsar=1"
    )
    try:
        with tempfile.NamedTemporaryFile(
            dir=parent_dir,
            prefix=".stillloom-export-",
            suffix=".tmp.png",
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
            "-autorotate",
            "-i",
            media.path,
            "-map",
            f"0:{media.video_index}",
            "-vf",
            filters,
            "-fps_mode",
            "passthrough",
            "-frames:v",
            "1",
            "-an",
            "-c:v",
            "png",
            "-update",
            "1",
            "-f",
            "image2",
            tmp_path.name,
        ]
        _run_ffmpeg(cmd, "ffmpeg failed exporting poster PNG", cwd=parent_dir)
        if not tmp_path.exists() or tmp_path.stat().st_size == 0:
            raise RuntimeError(f"ffmpeg produced an empty PNG poster for {output_path}")
        os.replace(tmp_path, output_path)
        replaced = True
    finally:
        if tmp_path is not None and not replaced:
            tmp_path.unlink(missing_ok=True)

    resolved_out = output_path.resolve()
    return {
        "output": str(resolved_out),
        "source": media.path,
        "format": "png",
        "video_codec": "png",
        "audio_codec": None,
        "has_audio": False,
        "width": out_w,
        "height": out_h,
        "time": frame_time,
        "bytes": resolved_out.stat().st_size,
    }


def export_video(
    source: Path,
    output: Path,
    width: int | None = None,
    fps: int | None = None,
    *,
    profile: str | None = None,
    height: int | None = None,
    fit: str = DEFAULT_FIT,
    focus: tuple[float, float] = DEFAULT_FOCUS,
    background: str = DEFAULT_BACKGROUND,
) -> dict[str, Any]:
    """Export a video to MP4, WebM, GIF, animated WebP, or a representative poster PNG.

    When ``profile`` or ``height`` is provided, produces a fixed-canvas MP4 or WebM
    normalized to square upright pixels without stretching, using ``fit``
    (``'contain'`` letterbox with ``background`` or ``'cover'`` crop around normalized
    ``focus``).
    """
    output_path = Path(output)
    suffix = output_path.suffix.lower()
    if suffix not in SUPPORTED_FORMATS:
        supported = ", ".join(SUPPORTED_FORMATS)
        raise ValueError(
            f"unsupported export extension {suffix!r} (expected one of: {supported})"
        )
    fmt = suffix[1:]

    validated_fps = _validate_fps(fps)
    validated_fit = _validate_fit(fit)
    validated_focus = _validate_focus(focus)
    validated_background = _validate_background(background)

    fixed_canvas = profile is not None or height is not None
    if fixed_canvas:
        if fmt not in ("mp4", "webm"):
            raise ValueError(
                f"fixed-canvas export with profile/height is only supported for .mp4 and .webm "
                f"outputs, got {suffix!r}; export to .mp4 or .webm instead, or omit profile and "
                f"height for unprofiled {suffix} export"
            )
        if profile is not None and not isinstance(profile, str):
            raise ValueError(f"profile must be a string or None, got {type(profile).__name__}")
        out_w, out_h = resolve_size(profile, width, height)
        media = _inspect(source)
        output_path = _validate_output_path(output_path, Path(media.path))
        source_fps = _probe_source_fps(media) if validated_fps is None else None
        return _export_video_container(
            media,
            output_path,
            out_w,
            out_h,
            validated_fps,
            source_fps,
            fmt,
            fixed_canvas=True,
            profile=profile,
            fit=validated_fit,
            focus=validated_focus,
            background=validated_background,
        )

    validated_width = _validate_width(width, fmt)

    media = _inspect(source)
    output_path = _validate_output_path(output_path, Path(media.path))
    out_w, out_h = _target_dimensions(media, validated_width, fmt)

    if fmt == "png":
        return _export_poster_png(media, output_path, out_w, out_h)

    source_fps = _probe_source_fps(media) if validated_fps is None else None
    if fmt in ("mp4", "webm"):
        return _export_video_container(
            media, output_path, out_w, out_h, validated_fps, source_fps, fmt
        )
    if fmt == "gif":
        return _export_gif(media, output_path, out_w, out_h, validated_fps, source_fps)
    return _export_webp(media, output_path, out_w, out_h, validated_fps, source_fps)


def _format_caption_timestamp(seconds: float, sep: str) -> str:
    total_ms = int(round(seconds * 1000.0))
    hours, rem = divmod(total_ms, 3_600_000)
    minutes, rem = divmod(rem, 60_000)
    secs, millis = divmod(rem, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}{sep}{millis:03d}"


def _parse_cue_time(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number, got {type(value).__name__}")
    num = float(value)
    if not math.isfinite(num) or num < 0.0:
        raise ValueError(f"{name} must be a finite non-negative number, got {value!r}")
    return 0.0 if num == 0.0 else num


def write_captions(cues: Sequence[dict[str, Any]], output: Path) -> dict[str, Any]:
    """Write a WebVTT (.vtt) or SubRip (.srt) caption sidecar atomically."""
    output_path = Path(output)
    if not str(output_path).strip():
        raise ValueError("output path must be non-empty")
    if output_path.exists() and output_path.is_dir():
        raise ValueError(f"output path is a directory: {output_path}")

    suffix = output_path.suffix.lower()
    if suffix not in CAPTION_FORMATS:
        supported = ", ".join(CAPTION_FORMATS)
        raise ValueError(
            f"unsupported caption extension {suffix!r} (expected one of: {supported})"
        )
    fmt = suffix[1:]

    if isinstance(cues, (str, bytes)) or not isinstance(cues, Sequence):
        raise ValueError("cues must be a sequence of cue objects")

    normalized: list[tuple[float, float, int, str]] = []
    for idx, cue in enumerate(cues):
        if not isinstance(cue, dict):
            raise ValueError(f"cues[{idx}] must be a dict, got {type(cue).__name__}")
        if "start" not in cue or "end" not in cue or "text" not in cue:
            raise ValueError(f"cues[{idx}] must include 'start', 'end', and 'text'")
        start = _parse_cue_time(cue["start"], f"cues[{idx}].start")
        end = _parse_cue_time(cue["end"], f"cues[{idx}].end")
        if end <= start:
            raise ValueError(
                f"cues[{idx}].end ({end:g}) must be greater than start ({start:g})"
            )
        raw_text = cue["text"]
        if not isinstance(raw_text, str):
            raise ValueError(f"cues[{idx}].text must be a string")
        lines = [
            line.strip()
            for line in raw_text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
            if line.strip()
        ]
        if not lines:
            raise ValueError(f"cues[{idx}].text must be non-empty")
        text = "\n".join(lines)
        if "-->" in text:
            raise ValueError(f"cues[{idx}].text must not contain '-->'")
        normalized.append((start, end, idx, text))

    normalized.sort(key=lambda item: (item[0], item[1], item[2]))

    sep = "." if fmt == "vtt" else ","
    blocks: list[str] = ["WEBVTT"] if fmt == "vtt" else []
    for number, (start, end, _, text) in enumerate(normalized, start=1):
        timing = (
            f"{_format_caption_timestamp(start, sep)} --> "
            f"{_format_caption_timestamp(end, sep)}"
        )
        if fmt == "srt":
            blocks.append(f"{number}\n{timing}\n{text}")
        else:
            blocks.append(f"{timing}\n{text}")
    content = ("\n\n".join(blocks) + "\n") if blocks else ""

    output_path.parent.mkdir(parents=True, exist_ok=True)
    parent_dir = output_path.parent.resolve()
    tmp_path: Path | None = None
    replaced = False
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="\n",
            dir=parent_dir,
            prefix=".stillloom-export-",
            suffix=f".tmp.{fmt}",
            delete=False,
        ) as tmp_file:
            tmp_path = Path(tmp_file.name)
            tmp_file.write(content)
            tmp_file.flush()
            os.fsync(tmp_file.fileno())
        os.replace(tmp_path, output_path)
        replaced = True
    finally:
        if tmp_path is not None and not replaced:
            tmp_path.unlink(missing_ok=True)

    resolved_out = output_path.resolve()
    return {
        "output": str(resolved_out),
        "format": fmt,
        "cues": len(normalized),
        "duration": max((item[1] for item in normalized), default=0.0),
        "bytes": resolved_out.stat().st_size,
    }


def embed_captions(
    source: Path,
    captions: Path,
    output: Path,
    language: str = "eng",
) -> dict[str, Any]:
    """Package a video with a switchable mov_text caption track in an MP4.

    Stream-copies video and all audio tracks from ``source``, explicitly
    replaces any prior subtitle streams, and writes ``output`` atomically.
    """
    output_path = Path(output)
    if output_path.suffix.lower() != ".mp4":
        raise ValueError("embed-captions output must end in .mp4")
    if not isinstance(language, str) or not re.fullmatch(r"[A-Za-z]{3}", language):
        raise ValueError("language must be a three-letter code like 'eng' or 'fra'")
    language = language.lower()

    media = _inspect(source)
    captions_path = Path(captions).resolve()
    _check_separate_output(output_path, [(Path(media.path), "source"), (captions_path, "captions")])
    cues = parse_subtitles(captions_path)
    if not cues:
        raise ValueError("captions file contains no cues")
    previous_end = 0.0
    for index, cue in enumerate(cues, start=1):
        if cue["start"] < previous_end:
            raise ValueError(f"caption cue {index} starts before the previous cue ends")
        if cue["end"] > media.duration + 1e-12:
            raise ValueError(f"caption cue {index} ends past the source duration ({media.duration:g}s)")
        previous_end = cue["end"]

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output_path.parent, prefix=".stillloom-export-") as temp:
        tmp_srt = Path(temp) / "captions.srt"
        tmp_mp4 = Path(temp) / "output.mp4"
        tmp_srt.write_text(format_srt(cues), encoding="utf-8")
        cmd = [
            "ffmpeg", "-nostdin", "-v", "error", "-xerror", "-i", media.path,
            "-f", "srt", "-i", str(tmp_srt),
            "-map", "0:v", "-map", "0:a?", "-map", "1:s:0",
            "-c", "copy", "-c:s", "mov_text", "-metadata:s:s:0", f"language={language}",
            "-movflags", "+faststart", str(tmp_mp4),
        ]
        _run_ffmpeg(cmd, "ffmpeg failed embedding captions into MP4")
        os.replace(tmp_mp4, output_path)

    resolved_out = output_path.resolve()
    return {
        "output": str(resolved_out),
        "source": media.path,
        "captions": str(captions_path),
        "format": "mp4",
        "subtitle_codec": "mov_text",
        "language": language,
        "cues": len(cues),
        "duration": media.duration,
        "bytes": resolved_out.stat().st_size,
    }


def _load_chapters(chapters_path: Path, duration: float) -> list[tuple[int, int, str]]:
    """Parse and validate an editable chapters JSON array against media duration."""
    try:
        raw_text = chapters_path.read_text(encoding="utf-8-sig")
    except UnicodeDecodeError as exc:
        raise ValueError(f"chapters file must be valid UTF-8: {chapters_path}") from exc
    try:
        entries = json.loads(
            raw_text,
            object_pairs_hook=_reject_duplicate_keys,
            parse_constant=_reject_nonfinite,
        )
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid chapters JSON: {exc.msg}") from exc

    if not isinstance(entries, list) or not entries:
        raise ValueError("chapters must be a non-empty JSON array")

    duration_ms = math.floor(duration * 1000.0 + 1e-9)
    if not math.isfinite(duration) or duration_ms <= 0:
        raise ValueError(f"source duration is too short for MP4 chapters ({duration:g}s)")

    parsed: list[tuple[int, str]] = []
    previous_at = -1.0
    previous_start_ms = -1
    for index, item in enumerate(entries):
        if not isinstance(item, dict) or set(item) != {"at", "title"}:
            raise ValueError(f"chapters[{index}] requires 'at' and 'title'")
        raw_at, raw_title = item["at"], item["title"]
        if isinstance(raw_at, bool) or not isinstance(raw_at, (int, float)):
            raise ValueError(f"chapters[{index}].at must be a finite number of seconds")
        try:
            at_val = float(raw_at)
        except OverflowError as exc:
            raise ValueError(f"chapters[{index}].at exceeds finite numeric range") from exc
        if not math.isfinite(at_val) or at_val < 0.0:
            raise ValueError(f"chapters[{index}].at must be a finite number >= 0")
        if index == 0 and at_val != 0.0:
            raise ValueError("chapters[0].at must be 0 for MP4 chapters")
        if at_val >= duration:
            raise ValueError(
                f"chapters[{index}].at ({at_val:g}s) must be less than source duration ({duration:g}s)"
            )
        if index > 0 and at_val <= previous_at:
            raise ValueError(
                f"chapters[{index}].at must be strictly greater than chapters[{index - 1}].at"
            )
        start_ms = _seconds_to_ms(at_val)
        if index > 0 and start_ms <= previous_start_ms:
            raise ValueError(
                f"chapters[{index}].at must be at least 1ms after chapters[{index - 1}].at"
            )
        if start_ms >= duration_ms:
            raise ValueError(
                f"chapters[{index}].at ({at_val:g}s) is too close to source duration ({duration:g}s)"
            )
        if not isinstance(raw_title, str) or "\x00" in raw_title or not raw_title.strip():
            raise ValueError(f"chapters[{index}].title must be a non-empty string")
        parsed.append((start_ms, raw_title.strip()))
        previous_at = at_val
        previous_start_ms = start_ms

    intervals: list[tuple[int, int, str]] = []
    for index, (start_ms, title) in enumerate(parsed):
        end_ms = parsed[index + 1][0] if index + 1 < len(parsed) else duration_ms
        intervals.append((start_ms, end_ms, title))
    return intervals


def embed_chapters(
    source: Path,
    chapters: Path,
    output: Path,
) -> dict[str, Any]:
    """Embed seekable MP4 chapter markers from an editable JSON chapter list.

    Stream-copies all video, audio, and subtitle tracks from ``source``,
    replaces any prior chapter metadata or chapter track, and writes
    ``output`` atomically.
    """
    output_path = Path(output)
    if output_path.suffix.lower() != ".mp4":
        raise ValueError("embed-chapters output must end in .mp4")

    media = _inspect(source)
    chapters_input = Path(chapters)
    if not chapters_input.exists():
        raise FileNotFoundError(f"chapters file not found: {chapters}")
    if not chapters_input.is_file():
        raise ValueError(f"chapters path is not a file: {chapters}")
    chapters_path = chapters_input.resolve(strict=True)
    _check_separate_output(output_path, [(Path(media.path), "source"), (chapters_path, "chapters")])

    intervals = _load_chapters(chapters_path, media.duration)

    ffmeta_lines = [";FFMETADATA1"]
    for start_ms, end_ms, _title in intervals:
        ffmeta_lines.extend([
            "[CHAPTER]",
            "TIMEBASE=1/1000",
            f"START={start_ms}",
            f"END={end_ms}",
        ])
    ffmeta_text = "\n".join(ffmeta_lines) + "\n"

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        dir=output_path.parent.resolve(),
        prefix=".stillloom-export-",
    ) as temp:
        tmp_meta = Path(temp) / "chapters.ffmeta"
        tmp_mp4 = Path(temp) / "output.mp4"
        tmp_meta.write_text(ffmeta_text, encoding="utf-8")
        cmd = [
            "ffmpeg", "-nostdin", "-v", "error", "-xerror",
            "-i", media.path,
            "-f", "ffmetadata", "-i", str(tmp_meta),
            "-map", "0:v", "-map", "0:a?", "-map", "0:s?",
            "-map_metadata", "0", "-map_chapters", "1",
            "-c", "copy",
        ]
        for index, (_start_ms, _end_ms, title) in enumerate(intervals):
            cmd.extend([f"-metadata:c:{index}", f"title={title}"])
        cmd.extend(["-movflags", "+faststart", str(tmp_mp4)])
        _run_ffmpeg(cmd, "ffmpeg failed embedding chapters into MP4")
        os.replace(tmp_mp4, output_path)

    resolved_out = output_path.resolve()
    return {
        "output": str(resolved_out),
        "source": media.path,
        "chapters_file": str(chapters_path),
        "format": "mp4",
        "chapters": [
            {"start": start_ms / 1000.0, "end": end_ms / 1000.0, "title": title}
            for start_ms, end_ms, title in intervals
        ],
        "duration": media.duration,
        "bytes": resolved_out.stat().st_size,
    }
