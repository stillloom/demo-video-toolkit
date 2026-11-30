"""Cross-platform local desktop capture via FFmpeg."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
import math
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import tempfile
from typing import Any, BinaryIO

from .media import probe

__all__ = [
    "DEFAULT_FPS",
    "MAX_DURATION",
    "MAX_FPS",
    "MIN_DURATION",
    "MIN_FPS",
    "CapturePlan",
    "build_capture_plan",
    "list_devices",
    "record_desktop",
]

MIN_DURATION = 0.1
MAX_DURATION = 3600.0
MIN_FPS = 1
MAX_FPS = 120
DEFAULT_FPS = 30

MACOS_DEFAULT_DISPLAY = "Capture screen 0"
WINDOWS_DEFAULT_DISPLAY = "desktop"

_STDERR_LIMIT = 65536
_GRACEFUL_STOP_TIMEOUT = 5.0
_TERM_STOP_TIMEOUT = 2.0
_KILL_STOP_TIMEOUT = 3.0
_LIST_DEVICES_TIMEOUT = 15.0

_AUDIO_PREFIXES = (
    "avfoundation",
    "pulse",
    "alsa",
    "dshow",
    "pipewire",
    "wasapi",
    "coreaudio",
)
_AVF_DEVICE_RE = re.compile(r"\[(\d+)\]\s+(.+?)\s*$")
_DSHOW_INLINE_RE = re.compile(r'"([^"]+)"\s+\((video|audio)\)\s*$')
_DSHOW_QUOTED_RE = re.compile(r'"([^"]+)"\s*$')
_ARECORD_CARD_RE = re.compile(
    r"^card\s+(\d+):\s*[^,]+,\s*device\s+(\d+):\s*(.+?)\s*$"
)
_X11_SOCKET_RE = re.compile(r"^X(\d+)$")


@dataclass(frozen=True)
class CapturePlan:
    """Validated, platform-specific FFmpeg desktop capture plan."""

    platform: str
    video_backend: str
    display: str
    audio: str | None
    audio_backend: str | None
    audio_device: str | None
    fps: int
    duration: float
    command: tuple[str, ...]


def _normalize_platform(platform_name: str | None = None) -> str:
    raw = (sys.platform if platform_name is None else platform_name).strip().lower()
    if raw == "darwin":
        return "darwin"
    if raw.startswith("linux"):
        return "linux"
    if raw == "win32":
        return "win32"
    raise RuntimeError(
        f"unsupported platform for desktop capture: {raw!r} "
        "(supported: darwin, linux, win32)"
    )


def _validate_duration(duration: Any) -> float:
    if isinstance(duration, bool) or not isinstance(duration, (int, float)):
        raise ValueError(
            f"duration must be a finite number in seconds, got {type(duration).__name__}"
        )
    try:
        value = float(duration)
    except OverflowError as exc:
        raise ValueError("duration exceeds the finite numeric range") from exc
    if not math.isfinite(value):
        raise ValueError(f"duration must be a finite number in seconds, got {duration!r}")
    if value < MIN_DURATION or value > MAX_DURATION:
        raise ValueError(
            f"duration must be between {MIN_DURATION:g} and {MAX_DURATION:g} seconds, "
            f"got {value:g}"
        )
    return value


def _validate_fps(fps: Any) -> int:
    if isinstance(fps, bool) or not isinstance(fps, int):
        raise ValueError(f"fps must be an integer, got {type(fps).__name__}")
    if fps < MIN_FPS or fps > MAX_FPS:
        raise ValueError(f"fps must be between {MIN_FPS} and {MAX_FPS}, got {fps}")
    return fps


def _format_duration(duration: float) -> str:
    if duration.is_integer():
        return str(int(duration))
    return f"{duration:.6f}".rstrip("0").rstrip(".")


def _validate_text_token(value: Any, name: str) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{name} must be a string or None, got {type(value).__name__}")
    if "\x00" in value or "\r" in value or "\n" in value:
        raise ValueError(f"{name} must not contain null bytes or newlines")
    cleaned = value.strip()
    if not cleaned:
        raise ValueError(f"{name} must be non-empty when provided")
    return cleaned


def _resolve_display(
    display: str | None,
    platform_name: str,
    env: Mapping[str, str],
) -> str:
    if display is None:
        if platform_name == "darwin":
            return MACOS_DEFAULT_DISPLAY
        if platform_name == "win32":
            return WINDOWS_DEFAULT_DISPLAY
        env_display = (env.get("DISPLAY") or "").strip()
        if env_display:
            return _resolve_display(env_display, platform_name, env)
        if (env.get("WAYLAND_DISPLAY") or "").strip():
            raise RuntimeError(
                "DISPLAY is not set (Wayland session detected); Linux X11 desktop "
                "capture requires an X11/XWayland DISPLAY such as ':0' or an explicit display"
            )
        raise RuntimeError(
            "DISPLAY environment variable is not set; pass display explicitly "
            "(for example ':0' or ':99.0')"
        )

    cleaned = _validate_text_token(display, "display")
    if cleaned.startswith("-"):
        raise ValueError(f"display must not start with '-': {cleaned!r}")

    if platform_name == "darwin":
        if ":" in cleaned:
            raise ValueError(
                "macOS display must not contain ':'; pass audio separately via audio=..."
            )
        return cleaned

    if platform_name == "linux":
        if ":" not in cleaned:
            raise ValueError(
                f"Linux X11 display must include ':' (for example ':0' or ':0.0+10,20'), "
                f"got {cleaned!r}"
            )
        return cleaned

    # win32 (gdigrab)
    if cleaned == "desktop":
        return cleaned
    if cleaned.startswith("title="):
        if not cleaned[len("title=") :].strip():
            raise ValueError("Windows gdigrab 'title=' display requires a window title")
        return cleaned
    if cleaned.startswith("hwnd="):
        if not cleaned[len("hwnd=") :].strip():
            raise ValueError("Windows gdigrab 'hwnd=' display requires a window handle")
        return cleaned
    raise ValueError(
        "Windows gdigrab display must be 'desktop', 'title=<window>', or 'hwnd=<handle>', "
        f"got {cleaned!r}"
    )


def _split_audio_prefix(raw: str) -> tuple[str | None, str]:
    lower = raw.lower()
    for prefix in _AUDIO_PREFIXES:
        token = f"{prefix}:"
        if lower.startswith(token):
            return prefix, raw[len(token) :]
    return None, raw


def _resolve_audio(
    audio: str | None,
    platform_name: str,
) -> tuple[str | None, str | None, str | None]:
    """Return (canonical_label, audio_backend, ffmpeg_input_device)."""
    if audio is None:
        return None, None, None

    cleaned = _validate_text_token(audio, "audio")
    prefix, remainder = _split_audio_prefix(cleaned)

    if platform_name == "darwin":
        if prefix is not None and prefix != "avfoundation":
            raise ValueError(
                f"audio backend {prefix!r} is not supported on macOS; "
                "use an AVFoundation audio device index or name (or 'avfoundation:<device>')"
            )
        device = remainder.strip()
        if not device:
            raise ValueError("macOS audio device must not be empty")
        if device.lower() == "none":
            raise ValueError("pass audio=None to disable audio capture")
        if ":" in device:
            raise ValueError(f"macOS AVFoundation audio device must not contain ':': {device!r}")
        if device.startswith("-"):
            raise ValueError(f"audio device must not start with '-': {device!r}")
        return f"avfoundation:{device}", "avfoundation", device

    if platform_name == "linux":
        if prefix is not None and prefix not in ("pulse", "alsa"):
            raise ValueError(
                f"audio backend {prefix!r} is not supported on Linux; "
                "use 'pulse:<device>' (including PipeWire-Pulse) or 'alsa:<device>'"
            )
        if prefix is None and (
            remainder.lower().startswith("hw:") or remainder.lower().startswith("plughw:")
        ):
            raise ValueError(
                f"ALSA device {remainder!r} must be explicitly prefixed as 'alsa:{remainder}'"
            )
        backend = prefix or "pulse"
        device = remainder.strip()
        if not device:
            raise ValueError(f"Linux {backend} audio device must not be empty")
        if device.lower() == "none" and prefix is None:
            raise ValueError("pass audio=None to disable audio capture")
        if device.startswith("-"):
            raise ValueError(f"audio device must not start with '-': {device!r}")
        return f"{backend}:{device}", backend, device

    # win32 (dshow)
    if prefix is not None and prefix != "dshow":
        raise ValueError(
            f"audio backend {prefix!r} is not supported on Windows; "
            "use a DirectShow audio device name (or 'dshow:<device>')"
        )
    device = remainder.strip()
    if device.lower().startswith("audio="):
        device = device[len("audio=") :].strip()
    if not device:
        raise ValueError("Windows DirectShow audio device must not be empty")
    if device.lower() == "none" and prefix is None:
        raise ValueError("pass audio=None to disable audio capture")
    if device.startswith("-"):
        raise ValueError(f"audio device must not start with '-': {device!r}")
    return f"dshow:{device}", "dshow", f"audio={device}"


def _output_encode_args(
    *,
    fps: int,
    duration: float,
    has_audio: bool,
    dual_input: bool,
    target_path: Path,
) -> list[str]:
    args: list[str] = [
        "-t",
        _format_duration(duration),
        "-map",
        "0:v:0",
    ]
    if has_audio:
        args.extend(["-map", "1:a:0" if dual_input else "0:a:0"])
    else:
        args.append("-an")

    args.extend(
        [
            "-vf",
            "scale=trunc(iw/2)*2:trunc(ih/2)*2,setsar=1",
            "-r",
            str(fps),
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "18",
            "-pix_fmt",
            "yuv420p",
        ]
    )
    if has_audio:
        args.extend(["-c:a", "aac", "-b:a", "192k"])
    args.extend(["-movflags", "+faststart", "-f", "mp4", str(target_path)])
    return args


def build_capture_plan(
    output: Path,
    duration: float,
    *,
    display: str | None = None,
    fps: int = DEFAULT_FPS,
    audio: str | None = None,
    platform_name: str | None = None,
    env: Mapping[str, str] | None = None,
    ffmpeg_bin: str = "ffmpeg",
) -> CapturePlan:
    """Validate arguments and build the platform-specific FFmpeg capture command."""
    resolved_platform = _normalize_platform(platform_name)
    validated_duration = _validate_duration(duration)
    validated_fps = _validate_fps(fps)
    env_map = os.environ if env is None else env
    resolved_display = _resolve_display(display, resolved_platform, env_map)
    audio_label, audio_backend, audio_device = _resolve_audio(audio, resolved_platform)

    cmd: list[str] = [
        ffmpeg_bin,
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
    ]

    if resolved_platform == "darwin":
        video_backend = "avfoundation"
        avf_audio = audio_device if audio_device is not None else "none"
        cmd.extend(
            [
                "-thread_queue_size",
                "512",
                "-f",
                "avfoundation",
                "-framerate",
                str(validated_fps),
                "-capture_cursor",
                "1",
                "-i",
                f"{resolved_display}:{avf_audio}",
            ]
        )
        dual_input = False
    elif resolved_platform == "linux":
        video_backend = "x11grab"
        cmd.extend(
            [
                "-thread_queue_size",
                "512",
                "-f",
                "x11grab",
                "-framerate",
                str(validated_fps),
                "-draw_mouse",
                "1",
                "-i",
                resolved_display,
            ]
        )
        if audio_backend is not None and audio_device is not None:
            cmd.extend(
                [
                    "-thread_queue_size",
                    "512",
                    "-f",
                    audio_backend,
                    "-i",
                    audio_device,
                ]
            )
            dual_input = True
        else:
            dual_input = False
    else:
        video_backend = "gdigrab"
        cmd.extend(
            [
                "-thread_queue_size",
                "512",
                "-f",
                "gdigrab",
                "-framerate",
                str(validated_fps),
                "-draw_mouse",
                "1",
                "-i",
                resolved_display,
            ]
        )
        if audio_backend is not None and audio_device is not None:
            cmd.extend(
                [
                    "-thread_queue_size",
                    "512",
                    "-f",
                    audio_backend,
                    "-i",
                    audio_device,
                ]
            )
            dual_input = True
        else:
            dual_input = False

    cmd.extend(
        _output_encode_args(
            fps=validated_fps,
            duration=validated_duration,
            has_audio=audio_label is not None,
            dual_input=dual_input,
            target_path=Path(output),
        )
    )

    return CapturePlan(
        platform=resolved_platform,
        video_backend=video_backend,
        display=resolved_display,
        audio=audio_label,
        audio_backend=audio_backend,
        audio_device=audio_device,
        fps=validated_fps,
        duration=validated_duration,
        command=tuple(cmd),
    )


def _validate_output_path(
    output: Path | str,
    *,
    protected_inputs: Iterable[Path | str] = (),
) -> Path:
    if isinstance(output, str):
        if "\x00" in output or not output.strip():
            raise ValueError("output path must be a non-empty file path")
        output_path = Path(output)
    elif isinstance(output, os.PathLike):
        raw = os.fspath(output)
        if not isinstance(raw, str) or "\x00" in raw or not raw.strip():
            raise ValueError("output path must be a non-empty file path")
        output_path = Path(raw)
    else:
        raise ValueError(f"output must be a Path, got {type(output).__name__}")

    if output_path.suffix.lower() != ".mp4":
        raise ValueError(f"desktop capture output must end in .mp4, got {output_path.name!r}")
    if output_path.exists() and output_path.is_dir():
        raise ValueError(f"output path is a directory: {output_path}")

    output_resolved = output_path.resolve()
    for raw_input in protected_inputs:
        try:
            input_path = Path(raw_input)
        except TypeError:
            continue
        if not str(input_path).strip():
            continue
        try:
            input_resolved = input_path.resolve()
        except OSError:
            continue
        if output_resolved == input_resolved:
            raise ValueError(f"output path must not overwrite input: {output_path}")
        if output_path.exists() and input_path.exists():
            try:
                if os.path.samefile(output_path, input_path):
                    raise ValueError(f"output path must not overwrite input: {output_path}")
            except OSError:
                pass

    return output_path


def _collect_existing_file_inputs(
    display: str | None,
    audio: str | None,
    extra_inputs: Iterable[Path | str] = (),
) -> list[Path]:
    protected: list[Path] = []
    for item in extra_inputs:
        protected.append(Path(item))
    candidates: list[str] = []
    if isinstance(display, str):
        candidates.append(display)
    if isinstance(audio, str):
        candidates.append(audio)
        _, remainder = _split_audio_prefix(audio.strip())
        if remainder != audio:
            candidates.append(remainder.strip())
    for candidate in candidates:
        if candidate.strip() and "\x00" not in candidate:
            try:
                path = Path(candidate)
                if path.exists() and path.is_file():
                    protected.append(path)
            except OSError:
                pass
    return protected


def _read_stderr_file(err_file: BinaryIO) -> str:
    try:
        err_file.flush()
        err_file.seek(0)
        raw = err_file.read(_STDERR_LIMIT)
    except OSError:
        return ""
    return raw.decode("utf-8", errors="replace").strip()


def _stop_ffmpeg(
    proc: subprocess.Popen[bytes] | None,
    *,
    grace_timeout: float = _GRACEFUL_STOP_TIMEOUT,
) -> None:
    """Stop FFmpeg cleanly, escalating from 'q' -> SIGINT -> SIGTERM -> SIGKILL."""
    if proc is None:
        return
    if proc.poll() is not None:
        if proc.stdin is not None and not proc.stdin.closed:
            try:
                proc.stdin.close()
            except OSError:
                pass
        return

    # 1. Cross-platform graceful stop via FFmpeg's 'q' stdin command.
    if proc.stdin is not None and not proc.stdin.closed:
        try:
            proc.stdin.write(b"q\n")
            proc.stdin.flush()
        except (BrokenPipeError, OSError):
            pass
        try:
            proc.stdin.close()
        except OSError:
            pass
        try:
            proc.wait(timeout=grace_timeout)
            return
        except subprocess.TimeoutExpired:
            pass

    # 2. POSIX SIGINT gives FFmpeg a second chance to flush the MP4 trailer.
    if os.name == "posix" and proc.poll() is None:
        try:
            proc.send_signal(signal.SIGINT)
            proc.wait(timeout=_TERM_STOP_TIMEOUT)
            return
        except subprocess.TimeoutExpired:
            pass
        except OSError:
            pass

    # 3. Terminate (SIGTERM on POSIX, TerminateProcess on Windows).
    if proc.poll() is None:
        try:
            proc.terminate()
            proc.wait(timeout=_TERM_STOP_TIMEOUT)
            return
        except subprocess.TimeoutExpired:
            pass
        except OSError:
            pass

    # 4. Final hard kill to guarantee no orphan recording process remains.
    if proc.poll() is None:
        try:
            proc.kill()
            proc.wait(timeout=_KILL_STOP_TIMEOUT)
        except (subprocess.TimeoutExpired, OSError):
            pass


def _error_hint(platform_name: str, stderr_text: str, has_audio: bool) -> str:
    low = stderr_text.lower()
    if platform_name == "darwin":
        if any(
            token in low
            for token in ("not authorized", "permission", "denied", "access", "screen recording")
        ):
            target = (
                "Screen Recording and Microphone" if has_audio else "Screen Recording"
            )
            return (
                f" (hint: grant {target} permission in System Settings -> "
                "Privacy & Security and retry)"
            )
        if any(token in low for token in ("device not found", "no such device", "invalid device")):
            return " (hint: run list_devices() to inspect available AVFoundation display and audio indices)"
    elif platform_name == "linux":
        if any(token in low for token in ("cannot open display", "unable to open display", "x11")):
            return " (hint: verify DISPLAY points to a running X11 server or Xvfb session)"
        if any(token in low for token in ("pulse", "alsa", "no such device", "connection refused")):
            return " (hint: run list_devices() and pass an explicit pulse:<source> or alsa:<device>)"
    elif platform_name == "win32":
        if any(token in low for token in ("can't find window", "could not find window")):
            return " (hint: use display='desktop' or check the exact window title for 'title=<name>')"
        if any(token in low for token in ("could not find audio", "dshow", "i/o error")):
            return " (hint: run list_devices() to inspect DirectShow audio device names)"
    return ""


def _fsync_file(path: Path) -> None:
    if os.name != "posix":
        return
    try:
        fd = os.open(path, os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:
        pass
    finally:
        os.close(fd)


def _execute_capture(
    plan: CapturePlan,
    output_path: Path,
    tmp_path: Path,
    *,
    timeout: float | None = None,
) -> dict[str, Any]:
    effective_timeout = (
        max(plan.duration * 2.0 + 15.0, plan.duration + 30.0)
        if timeout is None
        else timeout
    )
    if effective_timeout <= 0.0:
        raise ValueError("capture timeout must be positive")

    proc: subprocess.Popen[bytes] | None = None
    err_file = tempfile.TemporaryFile()
    replaced = False

    try:
        try:
            proc = subprocess.Popen(
                list(plan.command),
                stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL,
                stderr=err_file,
            )
        except FileNotFoundError as exc:
            raise RuntimeError("ffmpeg is not installed or not found on PATH") from exc

        try:
            rc = proc.wait(timeout=effective_timeout)
        except subprocess.TimeoutExpired as exc:
            _stop_ffmpeg(proc)
            err_text = _read_stderr_file(err_file)
            hint = _error_hint(plan.platform, err_text, plan.audio is not None)
            detail = f": {err_text}" if err_text else ""
            raise RuntimeError(
                f"desktop capture timed out after {effective_timeout:g}s "
                f"(requested {plan.duration:g}s){detail}{hint}"
            ) from exc

        err_text = _read_stderr_file(err_file)
        if rc != 0:
            detail = err_text or f"exit code {rc}"
            hint = _error_hint(plan.platform, err_text, plan.audio is not None)
            raise RuntimeError(f"desktop capture failed: {detail}{hint}")

        if not tmp_path.exists() or tmp_path.stat().st_size == 0:
            detail = f": {err_text}" if err_text else ""
            raise RuntimeError(f"ffmpeg exited without producing a valid MP4 recording{detail}")

        info = probe(str(tmp_path))
        if plan.audio is not None and not info.get("has_audio", False):
            raise RuntimeError(
                f"audio capture was requested ({plan.audio}), but recorded MP4 contains no audio stream"
            )

        _fsync_file(tmp_path)
        os.replace(tmp_path, output_path)
        replaced = True

        return {
            "output": str(output_path.resolve()),
            "format": "mp4",
            "platform": plan.platform,
            "backend": plan.video_backend,
            "display": plan.display,
            "audio": plan.audio,
            "audio_backend": plan.audio_backend,
            "width": info["width"],
            "height": info["height"],
            "fps": plan.fps,
            "requested_duration": plan.duration,
            "duration": info["duration"],
            "has_audio": info["has_audio"],
        }
    except BaseException:
        _stop_ffmpeg(proc)
        raise
    finally:
        if proc is not None and proc.stdin is not None and not proc.stdin.closed:
            try:
                proc.stdin.close()
            except OSError:
                pass
        if proc is not None and proc.poll() is None:
            _stop_ffmpeg(proc)
        err_file.close()
        if not replaced:
            tmp_path.unlink(missing_ok=True)


def _run_capture_with_atomic_output(
    output: Path,
    plan_builder: Any,
    *,
    protected_inputs: Iterable[Path | str] = (),
    timeout: float | None = None,
) -> dict[str, Any]:
    output_path = _validate_output_path(output, protected_inputs=protected_inputs)
    # Validate inputs before creating output directories or temporary files.
    _ = plan_builder(output_path)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        dir=output_path.parent,
        prefix=f".{output_path.name}.",
        suffix=".tmp.mp4",
        delete=False,
    ) as tmp_file:
        tmp_path = Path(tmp_file.name)

    try:
        plan = plan_builder(tmp_path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise

    return _execute_capture(plan, output_path, tmp_path, timeout=timeout)


def record_desktop(
    output: Path,
    duration: float,
    display: str | None = None,
    fps: int = DEFAULT_FPS,
    audio: str | None = None,
) -> dict[str, Any]:
    """Record the local desktop for a bounded duration via installed FFmpeg.

    Args:
        output: Destination `.mp4` path (written atomically via a temporary file).
        duration: Recording length in seconds (between `MIN_DURATION` and `MAX_DURATION`).
        display: Optional platform display identifier:
            - macOS (`avfoundation`): device index or name (default `'Capture screen 0'`).
            - Linux (`x11grab`): X11 display string (default `$DISPLAY`, e.g. `':0'`).
            - Windows (`gdigrab`): `'desktop'`, `'title=<window>'`, or `'hwnd=<handle>'`.
        fps: Target integer frame rate between 1 and 120 (default 30).
        audio: Optional explicit audio device (None disables audio capture):
            - macOS: `'<device>'` or `'avfoundation:<device>'`.
            - Linux: `'pulse:<source>'`, `'alsa:<device>'`, or unprefixed PulseAudio source.
            - Windows: `'<device>'`, `'audio=<device>'`, or `'dshow:<device>'`.

    Returns:
        JSON-serializable dict with resolved output path, dimensions, duration,
        audio status, and capture backend metadata.
    """
    protected = _collect_existing_file_inputs(display, audio)

    def _plan_for(target_path: Path) -> CapturePlan:
        return build_capture_plan(
            target_path,
            duration,
            display=display,
            fps=fps,
            audio=audio,
        )

    return _run_capture_with_atomic_output(
        output,
        _plan_for,
        protected_inputs=protected,
    )


def _parse_avfoundation_devices(stderr_text: str) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    section: str | None = None
    displays: list[dict[str, Any]] = []
    video_devices: list[dict[str, Any]] = []
    audio_devices: list[dict[str, Any]] = []

    for line in stderr_text.splitlines():
        if "AVFoundation video devices:" in line:
            section = "video"
            continue
        if "AVFoundation audio devices:" in line:
            section = "audio"
            continue
        if section is None:
            continue
        match = _AVF_DEVICE_RE.search(line)
        if not match:
            continue
        dev_id, name = match.group(1), match.group(2).strip()
        if section == "video":
            is_screen = name.lower().startswith("capture screen")
            kind = "screen" if is_screen else "camera"
            video_devices.append({"id": dev_id, "name": name, "kind": kind})
            if is_screen:
                displays.append(
                    {
                        "id": dev_id,
                        "name": name,
                        "default": len(displays) == 0,
                    }
                )
        elif section == "audio":
            audio_devices.append(
                {
                    "id": dev_id,
                    "name": name,
                    "backend": "avfoundation",
                    "spec": f"avfoundation:{dev_id}",
                }
            )

    return displays, video_devices, audio_devices


def _parse_dshow_devices(stderr_text: str) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    section: str | None = None
    video_devices: list[dict[str, Any]] = []
    audio_devices: list[dict[str, Any]] = []
    seen_video: set[str] = set()
    seen_audio: set[str] = set()

    for line in stderr_text.splitlines():
        if "Alternative name" in line:
            continue
        if "DirectShow video devices" in line:
            section = "video"
            continue
        if "DirectShow audio devices" in line:
            section = "audio"
            continue

        inline = _DSHOW_INLINE_RE.search(line)
        if inline:
            name, kind = inline.group(1).strip(), inline.group(2)
            if kind == "video" and name not in seen_video:
                seen_video.add(name)
                video_devices.append({"id": name, "name": name, "kind": "camera"})
            elif kind == "audio" and name not in seen_audio:
                seen_audio.add(name)
                audio_devices.append(
                    {
                        "id": name,
                        "name": name,
                        "backend": "dshow",
                        "spec": f"dshow:{name}",
                    }
                )
            continue

        if section is not None:
            quoted = _DSHOW_QUOTED_RE.search(line)
            if quoted:
                name = quoted.group(1).strip()
                if section == "video" and name not in seen_video:
                    seen_video.add(name)
                    video_devices.append({"id": name, "name": name, "kind": "camera"})
                elif section == "audio" and name not in seen_audio:
                    seen_audio.add(name)
                    audio_devices.append(
                        {
                            "id": name,
                            "name": name,
                            "backend": "dshow",
                            "spec": f"dshow:{name}",
                        }
                    )

    return video_devices, audio_devices


def _parse_pactl_sources(stdout_text: str) -> list[dict[str, Any]]:
    devices: list[dict[str, Any]] = []
    for line in stdout_text.splitlines():
        parts = line.strip().split("\t")
        if len(parts) < 2:
            parts = line.strip().split()
        if len(parts) < 2:
            continue
        name = parts[1].strip()
        if not name:
            continue
        devices.append(
            {
                "id": name,
                "name": name,
                "backend": "pulse",
                "spec": f"pulse:{name}",
            }
        )
    return devices


def _parse_arecord_devices(stdout_text: str) -> list[dict[str, Any]]:
    devices: list[dict[str, Any]] = []
    for line in stdout_text.splitlines():
        match = _ARECORD_CARD_RE.match(line.strip())
        if not match:
            continue
        card, dev, desc = match.group(1), match.group(2), match.group(3).strip()
        dev_id = f"hw:{card},{dev}"
        devices.append(
            {
                "id": dev_id,
                "name": desc,
                "backend": "alsa",
                "spec": f"alsa:{dev_id}",
            }
        )
    return devices


def _discover_linux_displays(
    env: Mapping[str, str],
    x11_socket_dir: Path = Path("/tmp/.X11-unix"),
) -> tuple[list[dict[str, Any]], list[str]]:
    displays: list[dict[str, Any]] = []
    seen: set[str] = set()
    notes: list[str] = []

    current_display = (env.get("DISPLAY") or "").strip()
    if current_display:
        displays.append(
            {
                "id": current_display,
                "name": f"X11 display {current_display} (from DISPLAY)",
                "default": True,
            }
        )
        seen.add(current_display.split(".", 1)[0])
    elif (env.get("WAYLAND_DISPLAY") or "").strip():
        notes.append(
            "WAYLAND_DISPLAY is set without DISPLAY; X11 capture requires XWayland or an X11 DISPLAY."
        )
    else:
        notes.append("DISPLAY is not set; start X11/Xvfb or pass display explicitly.")

    if x11_socket_dir.is_dir():
        numbers: list[int] = []
        try:
            for entry in x11_socket_dir.iterdir():
                match = _X11_SOCKET_RE.match(entry.name)
                if match:
                    numbers.append(int(match.group(1)))
        except OSError:
            numbers = []
        for num in sorted(set(numbers)):
            disp_id = f":{num}"
            if disp_id in seen:
                continue
            seen.add(disp_id)
            displays.append(
                {
                    "id": disp_id,
                    "name": f"X11 display {disp_id}",
                    "default": False,
                }
            )

    return displays, notes


def _run_discovery_command(cmd: list[str], *, missing_ok: bool) -> subprocess.CompletedProcess[str] | None:
    try:
        return subprocess.run(
            cmd,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            check=False,
            timeout=_LIST_DEVICES_TIMEOUT,
        )
    except FileNotFoundError as exc:
        if missing_ok:
            return None
        raise RuntimeError(f"{cmd[0]} is not installed or not found on PATH") from exc
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(
            f"device discovery command timed out after {_LIST_DEVICES_TIMEOUT:g}s: {cmd[0]}"
        ) from exc


def _list_devices_for_platform(
    platform_name: str,
    *,
    env: Mapping[str, str] | None = None,
    x11_socket_dir: Path = Path("/tmp/.X11-unix"),
) -> dict[str, Any]:
    resolved_platform = _normalize_platform(platform_name)
    env_map = os.environ if env is None else env

    if resolved_platform == "darwin":
        completed = _run_discovery_command(
            [
                "ffmpeg",
                "-nostdin",
                "-hide_banner",
                "-f",
                "avfoundation",
                "-list_devices",
                "true",
                "-i",
                "",
            ],
            missing_ok=False,
        )
        assert completed is not None
        output = f"{completed.stdout}\n{completed.stderr}"
        displays, video_devices, audio_devices = _parse_avfoundation_devices(output)
        notes: list[str] = []
        if not displays and not video_devices and not audio_devices:
            detail = completed.stderr.strip() or f"exit code {completed.returncode}"
            hint = _error_hint("darwin", detail, has_audio=True)
            raise RuntimeError(f"failed to list AVFoundation devices: {detail}{hint}")
        if not displays:
            notes.append(
                "No 'Capture screen' AVFoundation devices reported; check Screen Recording permission."
            )
        return {
            "platform": "darwin",
            "backend": "avfoundation",
            "audio_backends": ["avfoundation"],
            "displays": displays,
            "video_devices": video_devices,
            "audio_devices": audio_devices,
            "notes": notes,
        }

    if resolved_platform == "linux":
        displays, notes = _discover_linux_displays(env_map, x11_socket_dir=x11_socket_dir)
        audio_devices: list[dict[str, Any]] = []

        pactl = _run_discovery_command(["pactl", "list", "short", "sources"], missing_ok=True)
        if pactl is not None and pactl.returncode == 0:
            audio_devices.extend(_parse_pactl_sources(pactl.stdout))

        arecord = _run_discovery_command(["arecord", "-l"], missing_ok=True)
        if arecord is not None and arecord.returncode == 0:
            audio_devices.extend(_parse_arecord_devices(arecord.stdout))

        if pactl is None and arecord is None:
            notes.append(
                "Neither pactl nor arecord is installed; pass explicit 'pulse:<source>' "
                "or 'alsa:<device>' names when recording audio."
            )

        return {
            "platform": "linux",
            "backend": "x11grab",
            "audio_backends": ["pulse", "alsa"],
            "displays": displays,
            "video_devices": [
                {"id": d["id"], "name": d["name"], "kind": "screen"} for d in displays
            ],
            "audio_devices": audio_devices,
            "notes": notes,
        }

    # win32
    completed = _run_discovery_command(
        [
            "ffmpeg",
            "-nostdin",
            "-hide_banner",
            "-list_devices",
            "true",
            "-f",
            "dshow",
            "-i",
            "dummy",
        ],
        missing_ok=False,
    )
    assert completed is not None
    output = f"{completed.stdout}\n{completed.stderr}"
    if "unknown input format" in output.lower():
        detail = completed.stderr.strip() or f"exit code {completed.returncode}"
        raise RuntimeError(f"failed to list DirectShow devices: {detail}")
    video_devices, audio_devices = _parse_dshow_devices(output)
    notes = [
        "Use display='desktop' for the virtual desktop or 'title=<window>' / 'hwnd=<handle>' for a window."
    ]
    return {
        "platform": "win32",
        "backend": "gdigrab",
        "audio_backends": ["dshow"],
        "displays": [
            {
                "id": WINDOWS_DEFAULT_DISPLAY,
                "name": "Desktop (all monitors)",
                "default": True,
            }
        ],
        "video_devices": video_devices,
        "audio_devices": audio_devices,
        "notes": notes,
    }


def list_devices() -> dict[str, Any]:
    """List available desktop displays and optional audio capture devices for this platform."""
    return _list_devices_for_platform(sys.platform)
