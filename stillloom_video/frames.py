"""Stream a user-defined frame function to a movie, or inspect one lossless frame."""

from collections.abc import Callable, Mapping
from contextlib import ExitStack
from fractions import Fraction
import json
import math
import os
from pathlib import Path
import runpy
import subprocess
import sys
import tempfile
from typing import Any

import numpy as np
from PIL import Image


Frame = Callable[[int, float], Any]
# Container defaults. Python callers can select any compatible installed encoder.
_PROFILES = {
    ".mp4": ("libx264", "yuv420p", "aac"),
    ".mov": ("prores_ks", "yuva444p10le", "pcm_s16le"),
    ".webm": ("libvpx-vp9", "yuva420p", "libopus"),
    ".mkv": ("ffv1", "bgra", "flac"),
}


def _rational(value, name):
    try:
        number = Fraction(str(value))
    except (TypeError, ValueError, ZeroDivisionError) as exc:
        raise ValueError(f"{name} must be a positive number or fraction") from exc
    if number <= 0:
        raise ValueError(f"{name} must be positive")
    return number


def _rgba(frame: Frame, index: int, rate: Fraction, width: int, height: int):
    result = frame(index, float(index / rate))
    if isinstance(result, Image.Image):
        result = result.convert("RGBA")
    pixels = np.asarray(result)
    if (pixels.dtype != np.uint8 or pixels.shape not in ((height, width, 3), (height, width, 4))):
        raise ValueError(f"frame {index} must return a {width}x{height} RGB or straight RGBA uint8 image")
    if pixels.shape[2] == 3:
        return np.dstack((pixels, np.full((height, width), 255, dtype=np.uint8)))
    return np.ascontiguousarray(pixels)


def _check_movie(path, width, height, total, has_audio):
    args = ["ffprobe", "-v", "error", "-count_packets", "-show_entries",
            "stream=codec_type,width,height,nb_frames,nb_read_packets", "-of", "json", str(path)]
    proc = subprocess.run(args, capture_output=True, text=True)
    if proc.returncode:
        raise RuntimeError(proc.stderr.strip() or "could not inspect encoded movie")
    streams = json.loads(proc.stdout)["streams"]
    videos = [s for s in streams if s["codec_type"] == "video"]
    if len(videos) != 1 or (videos[0]["width"], videos[0]["height"]) != (width, height):
        raise ValueError("encoder produced unexpected video geometry")
    frames = videos[0].get("nb_frames") or videos[0].get("nb_read_packets")
    if frames is None or int(frames) != total:
        raise ValueError(f"encoder produced {frames} frames, expected {total}")
    if any(s["codec_type"] == "audio" for s in streams) != has_audio:
        raise ValueError("encoder produced unexpected audio streams")


def render_frames(frame: Frame, output: Path, *, width: int, height: int, fps, duration,
                  audio: Path | None = None, at: float | None = None, codec: str | None = None,
                  pixel_format: str | None = None, codec_options: Mapping[str, str] | None = None,
                  matte=(0, 0, 0)) -> dict:
    """Call frame(index, seconds) for each displayed frame; output is written atomically."""
    output = Path(output).absolute()
    for value, name in ((width, "width"), (height, "height")):
        if type(value) is not int or value < 1:
            raise ValueError(f"{name} must be a positive integer")
    rate, length = _rational(fps, "fps"), _rational(duration, "duration")
    total = math.ceil(rate * length)
    if at is not None:
        if output.suffix.lower() != ".png" or not math.isfinite(at) or not 0 <= at < length:
            raise ValueError("preview needs a .png output and 0 <= at < duration")
    elif output.suffix.lower() not in _PROFILES:
        raise ValueError("movie output supports .mp4, .mov, .webm and .mkv")
    if len(matte) != 3 or any(type(c) is not int or not 0 <= c <= 255 for c in matte):
        raise ValueError("matte must contain three RGB integers in 0..255")
    if audio is not None:
        audio = Path(audio).resolve(strict=True)
        if not audio.is_file() or (output.exists() and audio.samefile(output)):
            raise ValueError("audio must be a file distinct from output")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".stillloom-frames-", dir=output.parent) as temp:
        dest = Path(temp) / ("out" + output.suffix.lower())
        if at is not None:
            index = math.floor(Fraction(str(at)) * rate)
            Image.fromarray(_rgba(frame, index, rate, width, height)).save(dest)
            os.replace(dest, output)
            return {"output": str(output), "frame": index, "time": float(index / rate),
                    "width": width, "height": height, "format": "png"}
        default_codec, default_format, audio_codec = _PROFILES[output.suffix.lower()]
        codec = codec or default_codec
        if not pixel_format and default_format == "yuv420p" and (width % 2 or height % 2):
            default_format = "yuv444p"
        pixel_format = pixel_format or default_format
        alpha = (pixel_format.startswith(("yuva", "gbrap", "rgba", "bgra", "argb", "abgr")) or
                 pixel_format in ("ya8", "ya16le", "ya16be"))
        options = {"prores_ks": {"profile:v": "4"}, "libx264": {"crf": "18"},
                   "libvpx-vp9": {"crf": "30", "b:v": "0", "auto-alt-ref": "0"}}.get(codec, {})
        options = {**options, **(codec_options or {})}
        cmd = ["ffmpeg", "-nostdin", "-hide_banner", "-v", "error", "-xerror",
               "-f", "rawvideo", "-pix_fmt", "rgba", "-s", f"{width}x{height}",
               "-r", str(rate), "-i", "pipe:0"]
        if audio:
            cmd.extend(["-i", str(audio), "-map", "0:v:0", "-map", "1:a:0", "-af",
                        f"apad,atrim=end={float(total / rate):.12f}", "-c:a", audio_codec])
        else:
            cmd.extend(["-map", "0:v:0", "-an"])
        cmd.extend(["-c:v", codec, "-pix_fmt", pixel_format])
        for name, value in options.items():
            if not isinstance(name, str) or not name or name.startswith("-"):
                raise ValueError("codec option names must omit the leading dash")
            cmd.extend(["-" + name, str(value)])
        if output.suffix.lower() == ".mp4":
            cmd.extend(["-movflags", "+faststart"])
        cmd.append(str(dest))
        background = np.asarray(matte, dtype=np.uint16)
        with tempfile.TemporaryFile() as errors:
            encoder = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=errors)
            try:
                assert encoder.stdin is not None
                try:
                    for i in range(total):
                        pixels = _rgba(frame, i, rate, width, height)
                        if not alpha and pixels[:, :, 3].min() < 255:
                            a = pixels[:, :, 3:4].astype(np.uint16)
                            rgb = (pixels[:, :, :3] * a + background * (255 - a) + 127) // 255
                            pixels = np.dstack((rgb.astype(np.uint8), np.full((height, width), 255, np.uint8)))
                        encoder.stdin.write(pixels)
                    encoder.stdin.close()
                except BrokenPipeError:
                    pass
                if encoder.wait():
                    errors.seek(0)
                    raise RuntimeError(errors.read(8192).decode(errors="replace").strip() or "video encoder failed")
            finally:
                if encoder.poll() is None:
                    encoder.kill()
                    encoder.wait()
                try:
                    encoder.stdin.close()
                except BrokenPipeError:
                    pass
        _check_movie(dest, width, height, total, audio is not None)
        os.replace(dest, output)
    return {"output": str(output), "format": output.suffix.lower()[1:], "codec": codec,
            "pixel_format": pixel_format, "width": width, "height": height, "fps": str(rate),
            "frames": total, "duration": float(total / rate), "has_audio": audio is not None}


def render_program(program: Path, output: Path, at: float | None = None, *, audio: Path | None = None,
                   params: dict | None = None) -> dict:
    """Render a trusted Python scene in a fresh interpreter with its own module namespace."""
    payload = {"program": str(Path(program).absolute()), "output": str(Path(output).absolute()),
               "at": at, "audio": None if audio is None else str(Path(audio).absolute()), "params": params}
    encoded = json.dumps(payload, allow_nan=False)
    with tempfile.TemporaryDirectory(prefix="stillloom-program-") as folder:
        report = Path(folder) / "report.json"
        env = os.environ.copy()
        package_root = str(Path(__file__).resolve().parent.parent)
        env["PYTHONPATH"] = os.pathsep.join(filter(None, [package_root, env.get("PYTHONPATH")]))
        with tempfile.TemporaryFile(mode="w+") as log:
            proc = subprocess.run([sys.executable, "-m", "stillloom_video.program_worker", str(report)],
                                  input=encoded, text=True, stdout=log, stderr=log, env=env)
            if not report.is_file():
                log.seek(0)
                raise RuntimeError(f"Python scene exited with status {proc.returncode}: {log.read(4096)}")
        result = json.loads(report.read_text("utf-8"))
        if "error" in result:
            error = ValueError if result["type"] == "ValueError" else RuntimeError
            raise error(result["error"])
        return result["result"]


def _render_program(program: Path, output: Path, at: float | None = None, *, audio: Path | None = None,
                   params: dict | None = None) -> dict:
    """Render a trusted Python program. A build(params) factory may own resources with a context manager."""
    program = Path(program).resolve(strict=True)
    if output.exists() and output.samefile(program):
        raise ValueError("output cannot overwrite the program")
    if params is not None and not isinstance(params, dict):
        raise ValueError("program params must be a JSON object")
    sys.path.insert(0, str(program.parent))
    try:
        with ExitStack() as resources:
            namespace = runpy.run_path(str(program))
            build = namespace.get("build")
            if callable(build):
                result = build({} if params is None else params)
                managed = hasattr(result, "__enter__") and hasattr(result, "__exit__")
                if managed:
                    result = resources.enter_context(result)
                if not isinstance(result, (list, tuple)) or len(result) != 2:
                    raise ValueError("build(params) must return or yield (VIDEO, frame)")
                config, frame = result
                if not managed and callable(getattr(frame, "close", None)):
                    resources.callback(frame.close)
            else:
                if params:
                    raise ValueError("parameterized programs must define build(params)")
                config, frame = namespace.get("VIDEO"), namespace.get("frame")
            if not isinstance(config, dict) or not callable(frame):
                raise ValueError("a video program must supply VIDEO and frame(index, seconds)")
            config = config.copy()
            if audio is not None:
                config["audio"] = audio.resolve(strict=True)
            elif config.get("audio"):
                config["audio"] = program.parent / config["audio"]
            return render_frames(frame, output, at=at, **config)
    finally:
        sys.path.remove(str(program.parent))


def compose(path: Path, output: Path, at: float | None = None, audio: Path | None = None) -> dict:
    from .composition import compile_composition
    if output.exists() and output.samefile(path):
        raise ValueError("output cannot overwrite the composition")
    spec, frame = compile_composition(path)
    try:
        if output.exists():
            assets = [layer.get(k) for layer in spec["layers"] for k in ("src", "font")]
            if any(asset and output.samefile(asset) for asset in assets):
                raise ValueError("output cannot overwrite a composition asset")
        settings = {k: spec[k] for k in ("width", "height", "fps", "duration", "audio") if k in spec}
        if audio is not None:
            settings["audio"] = audio
        return render_frames(frame, output, at=at, **settings)
    finally:
        if hasattr(frame, "close"):
            frame.close()


def render_html(path: Path, output: Path, width: int, height: int, fps, duration,
                at: float | None = None, audio: Path | None = None) -> dict:
    from .html_scene import open_html
    if output.exists() and output.samefile(path):
        raise ValueError("output cannot overwrite the HTML scene")
    rate = _rational(fps, "fps")
    frame = open_html(path, width, height, float(rate))
    try:
        return render_frames(frame, output, width=width, height=height, fps=rate,
                             duration=duration, at=at, audio=audio)
    finally:
        frame.close()
