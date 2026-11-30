"""FFmpeg and ffprobe media pipeline for Stillloom video rendering."""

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
from typing import Any, BinaryIO

import cv2
import numpy as np

from .compositor import Compositor
from .project import validate_duration

_HMS_RE = re.compile(r"^(?P<h>\d+):(?P<m>\d{2}):(?P<s>\d+(?:\.\d+)?)$")
_STDERR_LIMIT = 65536
_OFFSET_EPS = 1e-3


@dataclass(frozen=True)
class _MediaInfo:
    path: str
    width: int
    height: int
    duration: float
    has_audio: bool
    video_index: int
    audio_index: int | None
    video_start: float
    audio_start: float | None


def _run_ffprobe(args: list[str], source: str) -> dict[str, Any]:
    cmd = ["ffprobe", *args]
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
    path: str, video_index: int, video_stream: dict[str, Any]
) -> float | None:
    payload = _run_ffprobe(
        [
            "-v",
            "error",
            "-select_streams",
            str(video_index),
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


def _video_duration(
    path: str, video_stream: dict[str, Any], fmt: dict[str, Any], has_audio: bool
) -> float:
    for candidate in (
        _duration_from_ts(video_stream),
        _parse_positive_float(video_stream.get("duration")),
        _duration_from_tags(video_stream),
    ):
        if candidate is not None:
            return candidate

    pkt_dur = _duration_from_packets(path, int(video_stream["index"]), video_stream)
    if pkt_dur is not None:
        return pkt_dur

    fmt_dur = _parse_positive_float(fmt.get("duration"))
    if fmt_dur is not None and not has_audio:
        return fmt_dur
    if fmt_dur is not None:
        return fmt_dur

    raise ValueError(f"could not determine video duration for {path}")


def _inspect(path: str | os.PathLike[str]) -> _MediaInfo:
    if isinstance(path, str) and not path.strip():
        raise ValueError("source video path must be non-empty")
    source_path = Path(path)
    if not source_path.exists():
        raise FileNotFoundError(f"source video not found: {path}")
    if not source_path.is_file():
        raise ValueError(f"source video path is not a file: {path}")

    resolved = str(source_path.resolve(strict=True))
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

    if video_stream is None:
        raise ValueError(f"no video stream found in {resolved}")

    if "index" not in video_stream:
        raise RuntimeError(f"video stream missing index in {resolved}")
    video_index = int(video_stream["index"])
    audio_index = int(audio_stream["index"]) if audio_stream is not None and "index" in audio_stream else None
    has_audio = audio_index is not None

    width, height = _display_dimensions(video_stream, resolved)
    fmt = data.get("format") if isinstance(data.get("format"), dict) else {}
    duration = _video_duration(resolved, video_stream, fmt, has_audio)

    video_start = _parse_float(video_stream.get("start_time"))
    if video_start is None:
        video_start = 0.0
    audio_start = _parse_float(audio_stream.get("start_time")) if audio_stream is not None else None

    return _MediaInfo(
        path=resolved,
        width=width,
        height=height,
        duration=duration,
        has_audio=has_audio,
        video_index=video_index,
        audio_index=audio_index,
        video_start=video_start,
        audio_start=audio_start,
    )


def probe(path: str) -> dict[str, Any]:
    """Return square-pixel display dimensions, video timeline duration, and audio flag."""
    info = _inspect(path)
    return {
        "width": info.width,
        "height": info.height,
        "duration": info.duration,
        "has_audio": info.has_audio,
    }


def _format_fps(fps: float) -> str:
    if float(fps).is_integer():
        return str(int(fps))
    return f"{fps:.6f}".rstrip("0").rstrip(".")


def _decode_filter(media: _MediaInfo, fps_str: str, select_frame: int | None = None) -> str:
    parts = [
        "setpts=PTS-STARTPTS",
        f"fps={fps_str}:start_time=0:eof_action=pass",
    ]
    if select_frame is not None:
        parts.append(f"select=eq(n\\,{select_frame})")
    parts.append(f"scale={media.width}:{media.height}:flags=lanczos")
    parts.append("setsar=1")
    return ",".join(parts)


def _audio_filter(media: _MediaInfo, target_duration: float) -> str:
    a_start = media.audio_start if media.audio_start is not None else media.video_start
    offset = a_start - media.video_start
    parts = ["asetpts=PTS-STARTPTS"]
    if offset < -_OFFSET_EPS:
        parts.append(f"atrim=start={-offset:.6f}")
        parts.append("asetpts=PTS-STARTPTS")
    elif offset > _OFFSET_EPS:
        max_delay_ms = math.ceil(target_duration * 1000.0) + 100
        delay_ms = min(round(offset * 1000.0), max_delay_ms)
        if delay_ms > 0:
            parts.append(f"adelay={delay_ms}:all=1")
    parts.append("apad")
    parts.append(f"atrim=end={target_duration:.6f}")
    parts.append("asetpts=PTS-STARTPTS")
    return ",".join(parts)


def _read_exact(stream: BinaryIO, size: int) -> bytes:
    buf = bytearray()
    while len(buf) < size:
        chunk = stream.read(size - len(buf))
        if not chunk:
            break
        buf.extend(chunk)
    return bytes(buf)


def _read_stderr_file(err_file: BinaryIO) -> str:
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


def _validate_output_path(output: Path, source_resolved: Path) -> Path:
    output_path = Path(output)
    if not str(output_path).strip():
        raise ValueError("output path must be non-empty")
    if output_path.exists() and output_path.is_dir():
        raise ValueError(f"output path is a directory: {output_path}")

    output_resolved = output_path.resolve()
    if output_resolved == source_resolved:
        raise ValueError(f"output path must not overwrite source media: {output_path}")
    for candidate in (output_path, output_resolved):
        if candidate.exists():
            try:
                if os.path.samefile(candidate, source_resolved):
                    raise ValueError(
                        f"output path must not overwrite source media: {output_path}"
                    )
            except OSError:
                pass

    output_path.parent.mkdir(parents=True, exist_ok=True)
    return output_path


def _validate_rendered_frame(frame: Any, width: int, height: int, channels: int = 3) -> np.ndarray:
    if not isinstance(frame, np.ndarray):
        raise RuntimeError(f"compositor returned {type(frame).__name__}, expected numpy.ndarray")
    if frame.dtype != np.uint8:
        raise RuntimeError(f"compositor returned dtype {frame.dtype}, expected uint8")
    if frame.shape != (height, width, channels):
        raise RuntimeError(
            f"compositor returned shape {frame.shape}, expected {(height, width, channels)}"
        )
    return np.ascontiguousarray(frame)


def _render_frame_png(
    media: _MediaInfo,
    compositor: Compositor,
    output_path: Path,
    out_width: int,
    out_height: int,
    fps: float,
    fps_str: str,
    fps_out: int | float,
    at_value: float,
    alpha: bool = False,
) -> dict[str, Any]:
    frame_index = math.floor(at_value * fps)
    frame_time = frame_index / fps
    frame_bytes = media.width * media.height * 3

    dec_cmd = [
        "ffmpeg",
        "-nostdin",
        "-hide_banner",
        "-v",
        "error",
        "-xerror",
        "-i",
        media.path,
        "-map",
        f"0:{media.video_index}",
        "-vf",
        _decode_filter(media, fps_str, select_frame=frame_index),
        "-fps_mode",
        "passthrough",
        "-frames:v",
        "1",
        "-pix_fmt",
        "bgr24",
        "-f",
        "rawvideo",
        "pipe:1",
    ]

    dec: subprocess.Popen[bytes] | None = None
    dec_err_file = tempfile.TemporaryFile()
    try:
        try:
            dec = subprocess.Popen(
                dec_cmd,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=dec_err_file,
            )
        except FileNotFoundError as exc:
            raise RuntimeError("ffmpeg is not installed or not found on PATH") from exc

        assert dec.stdout is not None
        raw = _read_exact(dec.stdout, frame_bytes)
        dec.stdout.close()
        rc = dec.wait()
        err_text = _read_stderr_file(dec_err_file)

        if rc != 0:
            detail = err_text or f"exit code {rc}"
            raise RuntimeError(f"ffmpeg failed decoding frame {frame_index} at {at_value}s: {detail}")
        if len(raw) == 0:
            detail = f": {err_text}" if err_text else ""
            raise ValueError(
                f"frame {frame_index} at {at_value}s is unavailable in decoded stream{detail}"
            )
        if len(raw) != frame_bytes:
            detail = f": {err_text}" if err_text else ""
            raise RuntimeError(
                f"truncated frame decoded for frame {frame_index} "
                f"({len(raw)} of {frame_bytes} bytes){detail}"
            )
    finally:
        if dec is not None and dec.stdout is not None and not dec.stdout.closed:
            dec.stdout.close()
        _terminate_process(dec)
        dec_err_file.close()

    source_frame = np.frombuffer(raw, dtype=np.uint8).reshape((media.height, media.width, 3)).copy()
    rendered = _validate_rendered_frame(compositor.frame(source_frame, frame_time), out_width, out_height, 4 if alpha else 3)

    ok, encoded = cv2.imencode(".png", rendered)
    if not ok:
        raise RuntimeError(f"failed to encode PNG frame for {output_path}")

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
            tmp_file.write(encoded.tobytes())
            tmp_file.flush()
            os.fsync(tmp_file.fileno())
        os.replace(tmp_path, output_path)
        replaced = True
    finally:
        if tmp_path is not None and not replaced:
            tmp_path.unlink(missing_ok=True)

    return {
        "output": str(output_path.resolve()),
        "format": "png",
        "width": out_width,
        "height": out_height,
        "fps": fps_out,
        "at": at_value,
        "time": frame_time,
        "frame": frame_index,
    }


def _render_movie(
    media: _MediaInfo,
    compositor: Compositor,
    output_path: Path,
    out_width: int,
    out_height: int,
    fps: float,
    fps_str: str,
    fps_out: int | float,
    alpha: bool = False,
) -> dict[str, Any]:
    if out_width % 2 != 0 or out_height % 2 != 0:
        raise ValueError(
            f"H.264 yuv420p output requires even dimensions, got {out_width}x{out_height}"
        )

    expected_frames = max(1, math.ceil(media.duration * fps - 1e-9))
    audio_target_duration = expected_frames / fps
    frame_bytes = media.width * media.height * 3

    dec_cmd = [
        "ffmpeg",
        "-nostdin",
        "-hide_banner",
        "-v",
        "error",
        "-xerror",
        "-i",
        media.path,
        "-map",
        f"0:{media.video_index}",
        "-vf",
        _decode_filter(media, fps_str),
        "-pix_fmt",
        "bgr24",
        "-f",
        "rawvideo",
        "pipe:1",
    ]

    tmp_path: Path | None = None
    replaced = False
    dec: subprocess.Popen[bytes] | None = None
    enc: subprocess.Popen[bytes] | None = None
    dec_err_file = tempfile.TemporaryFile()
    enc_err_file = tempfile.TemporaryFile()

    try:
        with tempfile.NamedTemporaryFile(
            dir=output_path.parent,
            prefix=f".{output_path.name}.",
            suffix=".tmp.mov" if alpha else ".tmp.mp4",
            delete=False,
        ) as tmp_file:
            tmp_path = Path(tmp_file.name)

        enc_cmd = [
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
            "bgra" if alpha else "bgr24",
            "-s",
            f"{out_width}x{out_height}",
            "-r",
            fps_str,
            "-i",
            "pipe:0",
        ]
        if media.has_audio and media.audio_index is not None:
            enc_cmd.extend(
                [
                    "-i",
                    media.path,
                    "-map",
                    "0:v:0",
                    "-map",
                    f"1:{media.audio_index}",
                    "-af",
                    _audio_filter(media, audio_target_duration),
                ]
            )
        else:
            enc_cmd.extend(["-map", "0:v:0", "-an"])

        enc_cmd.extend(["-c:v", "prores_ks", "-profile:v", "4", "-pix_fmt", "yuva444p10le",
                        "-alpha_bits", "16"] if alpha else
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
        if media.has_audio and media.audio_index is not None:
            enc_cmd.extend(["-c:a", "aac", "-b:a", "192k"])
        enc_cmd.extend(["-f", "mov" if alpha else "mp4", str(tmp_path)])

        try:
            dec = subprocess.Popen(
                dec_cmd,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=dec_err_file,
            )
            enc = subprocess.Popen(
                enc_cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL,
                stderr=enc_err_file,
            )
        except FileNotFoundError as exc:
            raise RuntimeError("ffmpeg is not installed or not found on PATH") from exc

        assert dec.stdout is not None
        assert enc.stdin is not None

        frame_count = 0
        pipe_error: OSError | None = None

        while True:
            raw = _read_exact(dec.stdout, frame_bytes)
            if not raw:
                break
            if len(raw) != frame_bytes:
                dec.stdout.close()
                enc.stdin.close()
                _terminate_process(enc)
                dec.wait()
                detail = _read_stderr_file(dec_err_file)
                suffix = f": {detail}" if detail else ""
                raise RuntimeError(
                    f"truncated frame {frame_count} from decoder "
                    f"({len(raw)} of {frame_bytes} bytes){suffix}"
                )

            source_frame = (
                np.frombuffer(raw, dtype=np.uint8)
                .reshape((media.height, media.width, 3))
                .copy()
            )
            rendered = _validate_rendered_frame(
                compositor.frame(source_frame, frame_count / fps),
                out_width,
                out_height, 4 if alpha else 3,
            )
            try:
                enc.stdin.write(rendered.tobytes())
            except BrokenPipeError as exc:
                pipe_error = exc
                break
            except OSError as exc:
                pipe_error = exc
                break
            frame_count += 1

        dec.stdout.close()
        try:
            enc.stdin.close()
        except (BrokenPipeError, OSError) as exc:
            if pipe_error is None:
                pipe_error = exc

        if pipe_error is not None:
            _terminate_process(dec)
            enc_rc = enc.wait()
            enc_err = _read_stderr_file(enc_err_file)
            detail = enc_err or f"exit code {enc_rc} ({pipe_error})"
            raise RuntimeError(f"ffmpeg encoder closed pipe unexpectedly: {detail}") from pipe_error

        dec_rc = dec.wait()
        enc_rc = enc.wait()
        dec_err = _read_stderr_file(dec_err_file)
        enc_err = _read_stderr_file(enc_err_file)

        if dec_rc != 0:
            detail = dec_err or f"exit code {dec_rc}"
            raise RuntimeError(f"ffmpeg decoder failed: {detail}")
        if frame_count == 0:
            detail = dec_err or "source produced no decodable video frames"
            raise RuntimeError(f"failed to decode any frames from {media.path}: {detail}")
        if enc_rc != 0:
            detail = enc_err or f"exit code {enc_rc}"
            raise RuntimeError(f"ffmpeg encoder failed: {detail}")

        os.replace(tmp_path, output_path)
        replaced = True
    finally:
        if dec is not None and dec.stdout is not None and not dec.stdout.closed:
            dec.stdout.close()
        if enc is not None and enc.stdin is not None and not enc.stdin.closed:
            try:
                enc.stdin.close()
            except OSError:
                pass
        _terminate_process(dec)
        _terminate_process(enc)
        dec_err_file.close()
        enc_err_file.close()
        if tmp_path is not None and not replaced:
            tmp_path.unlink(missing_ok=True)

    return {
        "output": str(output_path.resolve()),
        "format": "mov" if alpha else "mp4",
        "width": out_width,
        "height": out_height,
        "fps": fps_out,
        "frames": frame_count,
        "duration": frame_count / fps,
        "has_audio": media.has_audio,
    }


def render(project: dict[str, Any], output: Path, at: float | None = None, *,
           alpha: bool = False) -> dict[str, Any]:
    """Render a Stillloom project to an H.264/AAC MP4 (at=None) or a PNG preview (at=seconds)."""
    if not isinstance(project, dict):
        raise ValueError("project must be a dict")
    raw_source = project.get("source")
    if not isinstance(raw_source, str) or not raw_source.strip():
        raise ValueError("project['source'] must be a non-empty path string")

    media = _inspect(raw_source)
    validate_duration(project, media.duration)

    canvas = project.get("canvas")
    if not isinstance(canvas, dict):
        raise ValueError("project['canvas'] must be a dict")
    raw_w = canvas.get("width")
    raw_h = canvas.get("height")
    raw_fps = canvas.get("fps")
    if isinstance(raw_w, bool) or not isinstance(raw_w, int) or raw_w <= 0:
        raise ValueError(f"canvas.width must be a positive integer, got {raw_w!r}")
    if isinstance(raw_h, bool) or not isinstance(raw_h, int) or raw_h <= 0:
        raise ValueError(f"canvas.height must be a positive integer, got {raw_h!r}")
    if isinstance(raw_fps, bool) or not isinstance(raw_fps, (int, float)):
        raise ValueError(f"canvas.fps must be a positive finite number, got {raw_fps!r}")
    fps = float(raw_fps)
    if not math.isfinite(fps) or fps <= 0.0:
        raise ValueError(f"canvas.fps must be a positive finite number, got {raw_fps!r}")

    output_path = _validate_output_path(Path(output), Path(media.path))
    fps_str = _format_fps(fps)
    fps_out: int | float = int(fps) if fps.is_integer() else fps
    if alpha:
        from .alpha import AlphaCompositor
        compositor = AlphaCompositor(project, media.width, media.height)
    else:
        compositor = Compositor(project, media.width, media.height)

    if at is not None:
        if isinstance(at, bool) or not isinstance(at, (int, float)):
            raise ValueError(f"at must be a finite number in seconds, got {at!r}")
        at_value = float(at)
        if not math.isfinite(at_value):
            raise ValueError(f"at must be a finite number in seconds, got {at!r}")
        if at_value == 0.0:
            at_value = 0.0
        if at_value < 0.0 or at_value >= media.duration:
            raise ValueError(
                f"frame time {at_value:g}s is outside source range [0, {media.duration:g})"
            )
        return _render_frame_png(
            media=media,
            compositor=compositor,
            output_path=output_path,
            out_width=raw_w,
            out_height=raw_h,
            fps=fps,
            fps_str=fps_str,
            fps_out=fps_out,
            at_value=at_value,
            alpha=alpha,
        )

    return _render_movie(
        media=media,
        compositor=compositor,
        output_path=output_path,
        out_width=raw_w,
        out_height=raw_h,
        fps=fps,
        fps_str=fps_str,
        fps_out=fps_out,
        alpha=alpha,
    )
