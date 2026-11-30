"""Picture-in-picture presenter layout with optional automatic voice ducking."""

from __future__ import annotations

import math
import os
from pathlib import Path
import re
import subprocess
import tempfile
from typing import Any

import cv2
import numpy as np

from .media import _OFFSET_EPS, _MediaInfo, _inspect

CORNERS = ("top-left", "top-right", "bottom-left", "bottom-right")
SHAPES = ("circle", "rect", "rounded")
AUDIO_MODES = ("source", "camera", "mix")
CAMERA_END_MODES = ("hide", "hold")

DEFAULT_CORNER = "bottom-right"
DEFAULT_SIZE = 0.25
DEFAULT_SHAPE = "circle"
DEFAULT_AUDIO = "source"
DEFAULT_MARGIN = 0.04
DEFAULT_ON_CAMERA_END = "hide"
DEFAULT_RECT_RADIUS_FRACTION = 0.12

DEFAULT_DUCK_THRESHOLD = 0.015
DEFAULT_DUCK_RATIO = 10.0
DEFAULT_DUCK_ATTACK_MS = 20.0
DEFAULT_DUCK_RELEASE_MS = 250.0
DEFAULT_DUCK_KNEE = 2.82843

_HEX_COLOR_RE = re.compile(r"^#?(?:[0-9a-fA-F]{3}|[0-9a-fA-F]{6})$")
_STDERR_LIMIT = 65536


def _require_number(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number, got {value!r}")
    num = float(value)
    if not math.isfinite(num):
        raise ValueError(f"{name} must be a finite number, got {value!r}")
    return 0.0 if num == 0.0 else num


def _require_range(
    value: Any,
    name: str,
    *,
    lo: float,
    hi: float,
    lo_inclusive: bool = True,
    hi_inclusive: bool = True,
) -> float:
    num = _require_number(value, name)
    if (lo_inclusive and num < lo) or (not lo_inclusive and num <= lo):
        op = ">=" if lo_inclusive else ">"
        raise ValueError(f"{name} must be {op} {lo:g}, got {num:g}")
    if (hi_inclusive and num > hi) or (not hi_inclusive and num >= hi):
        op = "<=" if hi_inclusive else "<"
        raise ValueError(f"{name} must be {op} {hi:g}, got {num:g}")
    return num


def _require_choice(value: Any, name: str, choices: tuple[str, ...]) -> str:
    if not isinstance(value, str) or value not in choices:
        allowed = ", ".join(choices)
        raise ValueError(f"{name} must be one of {allowed}, got {value!r}")
    return value


def _parse_hex_bgr(color: Any) -> tuple[int, int, int]:
    if not isinstance(color, str) or not _HEX_COLOR_RE.match(color.strip()):
        raise ValueError(f"border_color must be a hex color like '#ffffff', got {color!r}")
    raw = color.strip().lstrip("#")
    if len(raw) == 3:
        raw = "".join(ch * 2 for ch in raw)
    r = int(raw[0:2], 16)
    g = int(raw[2:4], 16)
    b = int(raw[4:6], 16)
    return (b, g, r)


def _round_even(value: float, *, minimum: int = 2, maximum: int | None = None) -> int:
    rounded = int(round(value / 2.0)) * 2
    if rounded < minimum:
        rounded = minimum
    if maximum is not None:
        cap = maximum - (maximum % 2)
        if cap >= minimum and rounded > cap:
            rounded = cap
    return rounded


def _validate_presenter_output(
    output: str | os.PathLike[str],
    protected: tuple[Path, ...],
) -> Path:
    if isinstance(output, str) and not output.strip():
        raise ValueError("output path must be non-empty")
    output_path = Path(output)
    if not str(output_path).strip():
        raise ValueError("output path must be non-empty")
    if output_path.suffix.lower() != ".mp4":
        raise ValueError("presenter output must end in .mp4")
    if output_path.exists() and output_path.is_dir():
        raise ValueError(f"output path is a directory: {output_path}")

    output_resolved = output_path.resolve()
    for src_resolved in protected:
        if output_resolved == src_resolved:
            raise ValueError(f"output path must not overwrite input media: {output_path}")
        for candidate in (output_path, output_resolved):
            if candidate.exists():
                try:
                    if os.path.samefile(candidate, src_resolved):
                        raise ValueError(
                            f"output path must not overwrite input media: {output_path}"
                        )
                except OSError:
                    pass
    return output_path


def _shape_signed_distance(width: int, height: int, radius: float) -> np.ndarray:
    """Analytical signed distance (negative inside, positive outside) for a rounded box/circle."""
    r = min(max(0.0, float(radius)), 0.5 * width, 0.5 * height)
    hw = 0.5 * width
    hh = 0.5 * height
    xs = np.abs((np.arange(width, dtype=np.float32) + 0.5) - hw)
    ys = np.abs((np.arange(height, dtype=np.float32) + 0.5) - hh)
    qx = xs[None, :] - (hw - r)
    qy = ys[:, None] - (hh - r)
    outside = np.hypot(np.maximum(qx, 0.0), np.maximum(qy, 0.0))
    inside = np.minimum(np.maximum(qx, qy), 0.0)
    return outside + inside - r


def _write_shape_assets(
    directory: Path,
    width: int,
    height: int,
    radius: float,
    border: int,
    border_bgr: tuple[int, int, int],
) -> tuple[Path, Path | None]:
    """Write an anti-aliased grayscale alpha mask PNG and optional RGBA border ring PNG."""
    sd = _shape_signed_distance(width, height, radius)
    if radius <= 0.0:
        outer = np.ones((height, width), dtype=np.float32)
    else:
        outer = np.clip(0.5 - sd, 0.0, 1.0)

    mask_path = directory / "mask.png"
    mask_u8 = np.rint(outer * 255.0).astype(np.uint8)
    if not cv2.imwrite(str(mask_path), mask_u8):
        raise RuntimeError("failed to encode presenter alpha mask")

    ring_path: Path | None = None
    if border > 0:
        inner = np.clip(0.5 - (sd + float(border)), 0.0, 1.0)
        ring_alpha = np.clip(outer - inner, 0.0, 1.0)
        ring_bgra = np.empty((height, width, 4), dtype=np.uint8)
        ring_bgra[:, :, 0] = border_bgr[0]
        ring_bgra[:, :, 1] = border_bgr[1]
        ring_bgra[:, :, 2] = border_bgr[2]
        ring_bgra[:, :, 3] = np.rint(ring_alpha * 255.0).astype(np.uint8)
        ring_path = directory / "ring.png"
        if not cv2.imwrite(str(ring_path), ring_bgra):
            raise RuntimeError("failed to encode presenter border ring")

    return mask_path, ring_path


def _compute_layout(
    src: _MediaInfo,
    cam: _MediaInfo,
    *,
    corner: str,
    size: float,
    shape: str,
    margin: float,
    corner_radius: float | None,
) -> dict[str, Any]:
    out_w = src.width + (src.width % 2)
    out_h = src.height + (src.height % 2)
    short_side = min(out_w, out_h)
    margin_px = int(round(short_side * margin))

    max_w = out_w - 2 * margin_px
    max_h = out_h - 2 * margin_px
    if max_w < 2 or max_h < 2:
        raise ValueError(
            f"margin {margin:g} leaves no room for a presenter overlay on {out_w}x{out_h}"
        )

    if shape == "circle":
        diameter = _round_even(short_side * size, minimum=2, maximum=min(max_w, max_h))
        pip_w = diameter
        pip_h = diameter
        eff_radius = diameter / 2.0
    else:
        target_h = _round_even(short_side * size, minimum=2, maximum=max_h)
        cam_aspect = cam.width / cam.height
        pip_h = target_h
        pip_w = _round_even(pip_h * cam_aspect, minimum=2)
        scale_down = min(1.0, max_w / pip_w, max_h / pip_h)
        if scale_down < 1.0:
            pip_w = _round_even(pip_w * scale_down, minimum=2, maximum=max_w)
            pip_h = _round_even(pip_h * scale_down, minimum=2, maximum=max_h)
        max_radius = min(pip_w, pip_h) / 2.0
        if corner_radius is None:
            eff_radius = min(round(min(pip_w, pip_h) * DEFAULT_RECT_RADIUS_FRACTION), max_radius)
        else:
            eff_radius = min(float(corner_radius), max_radius)

    if corner == "top-left":
        x, y = margin_px, margin_px
    elif corner == "top-right":
        x, y = out_w - margin_px - pip_w, margin_px
    elif corner == "bottom-left":
        x, y = margin_px, out_h - margin_px - pip_h
    else:
        x, y = out_w - margin_px - pip_w, out_h - margin_px - pip_h

    return {
        "out_w": out_w,
        "out_h": out_h,
        "pip_w": pip_w,
        "pip_h": pip_h,
        "margin_px": margin_px,
        "x": x,
        "y": y,
        "radius": float(eff_radius),
    }


def _aligned_audio_chain(media: _MediaInfo, target_duration: float) -> str:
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
    parts.append("aresample=48000")
    parts.append("aformat=sample_fmts=fltp:channel_layouts=stereo")
    parts.append("apad")
    parts.append(f"atrim=end={target_duration:.6f}")
    parts.append("asetpts=PTS-STARTPTS")
    return ",".join(parts)


def _build_audio_graph(
    src: _MediaInfo,
    cam: _MediaInfo,
    *,
    audio: str,
    duck: bool,
    duck_threshold: float,
    duck_ratio: float,
    duck_attack: float,
    duck_release: float,
) -> tuple[list[str], str | None, bool, bool]:
    target = src.duration
    if audio == "source":
        if not src.has_audio or src.audio_index is None:
            return [], None, False, False
        chain = _aligned_audio_chain(src, target)
        return [f"[0:{src.audio_index}]{chain}[aout]"], "[aout]", True, False

    if audio == "camera":
        if not cam.has_audio or cam.audio_index is None:
            return [], None, False, False
        chain = _aligned_audio_chain(cam, target)
        return [f"[1:{cam.audio_index}]{chain}[aout]"], "[aout]", True, False

    # audio == "mix"
    src_ok = src.has_audio and src.audio_index is not None
    cam_ok = cam.has_audio and cam.audio_index is not None
    if not src_ok and not cam_ok:
        return [], None, False, False
    if src_ok and not cam_ok:
        chain = _aligned_audio_chain(src, target)
        return [f"[0:{src.audio_index}]{chain}[aout]"], "[aout]", True, False
    if cam_ok and not src_ok:
        chain = _aligned_audio_chain(cam, target)
        return [f"[1:{cam.audio_index}]{chain}[aout]"], "[aout]", True, False

    assert src.audio_index is not None and cam.audio_index is not None
    src_chain = _aligned_audio_chain(src, target)
    cam_chain = _aligned_audio_chain(cam, target)

    if duck:
        parts = [
            f"[0:{src.audio_index}]{src_chain}[src_a]",
            f"[1:{cam.audio_index}]{cam_chain},asplit=2[cam_sc][cam_mix]",
            (
                f"[src_a][cam_sc]sidechaincompress="
                f"threshold={duck_threshold:.6f}:"
                f"ratio={duck_ratio:.6f}:"
                f"attack={duck_attack:.6f}:"
                f"release={duck_release:.6f}:"
                f"knee={DEFAULT_DUCK_KNEE}:"
                f"detection=rms:makeup=1[src_ducked]"
            ),
            (
                "[src_ducked][cam_mix]amix=inputs=2:duration=first:"
                "dropout_transition=0:normalize=0,"
                "alimiter=limit=0.95:level=0[aout]"
            ),
        ]
        return parts, "[aout]", True, True

    parts = [
        f"[0:{src.audio_index}]{src_chain}[src_a]",
        f"[1:{cam.audio_index}]{cam_chain}[cam_mix]",
        (
            "[src_a][cam_mix]amix=inputs=2:duration=first:"
            "dropout_transition=0:normalize=0,"
            "alimiter=limit=0.95:level=0[aout]"
        ),
    ]
    return parts, "[aout]", True, False


def _build_video_graph(
    src: _MediaInfo,
    cam: _MediaInfo,
    layout: dict[str, Any],
    *,
    shape: str,
    on_camera_end: str,
    has_ring: bool,
) -> list[str]:
    out_w = layout["out_w"]
    out_h = layout["out_h"]
    pip_w = layout["pip_w"]
    pip_h = layout["pip_h"]
    x = layout["x"]
    y = layout["y"]

    base_steps = [
        "setpts=PTS-STARTPTS",
        f"scale={src.width}:{src.height}:flags=lanczos",
        "setsar=1",
    ]
    if out_w != src.width or out_h != src.height:
        base_steps.append(f"pad={out_w}:{out_h}:0:0:color=black")
    base_chain = f"[0:{src.video_index}]{','.join(base_steps)}[base]"

    cam_steps = ["setpts=PTS-STARTPTS"]
    if cam.duration > src.duration + 0.05:
        cam_steps.append(f"trim=end={src.duration + 0.05:.6f}")
    cam_steps.extend(
        [
            f"scale={cam.width}:{cam.height}:flags=lanczos",
            "setsar=1",
        ]
    )
    if shape == "circle":
        side = min(cam.width, cam.height)
        crop_x = (cam.width - side) // 2
        crop_y = (cam.height - side) // 2
        cam_steps.append(f"crop={side}:{side}:{crop_x}:{crop_y}")
    cam_steps.extend(
        [
            f"scale={pip_w}:{pip_h}:flags=lanczos",
            "format=rgba",
        ]
    )
    cam_chain = f"[1:{cam.video_index}]{','.join(cam_steps)}[cam]"

    parts = [
        base_chain,
        cam_chain,
        "[2:v]format=gray[mask]",
    ]
    if has_ring:
        parts.extend(
            [
                "[cam][mask]alphamerge=eof_action=repeat:shortest=0[pip_raw]",
                "[3:v]format=rgba[ring]",
                "[pip_raw][ring]overlay=0:0:eof_action=repeat:shortest=0:format=rgb[pip]",
            ]
        )
    else:
        parts.append("[cam][mask]alphamerge=eof_action=repeat:shortest=0[pip]")

    eof_action = "pass" if on_camera_end == "hide" else "repeat"
    parts.append(
        f"[base][pip]overlay=x={x}:y={y}:eof_action={eof_action}:"
        f"shortest=0:format=rgb,format=yuv420p[vout]"
    )
    return parts


def presenter(
    source: Path,
    camera: Path,
    output: Path,
    corner: str = DEFAULT_CORNER,
    size: float = DEFAULT_SIZE,
    shape: str = DEFAULT_SHAPE,
    audio: str = DEFAULT_AUDIO,
    *,
    margin: float = DEFAULT_MARGIN,
    on_camera_end: str = DEFAULT_ON_CAMERA_END,
    duck: bool = True,
    duck_threshold: float = DEFAULT_DUCK_THRESHOLD,
    duck_ratio: float = DEFAULT_DUCK_RATIO,
    duck_attack: float = DEFAULT_DUCK_ATTACK_MS,
    duck_release: float = DEFAULT_DUCK_RELEASE_MS,
    border: int = 0,
    border_color: str = "#ffffff",
    corner_radius: float | None = None,
) -> dict[str, Any]:
    """Composite a picture-in-picture presenter camera over a finished movie.

    Preserves the main ``source`` movie's duration: longer camera recordings are
    clipped at the end of ``source``, while shorter camera recordings either
    disappear (``on_camera_end='hide'``) or freeze on their last frame
    (``on_camera_end='hold'``). When ``audio='mix'`` and both streams contain
    audio, ``duck=True`` applies FFmpeg ``sidechaincompress`` to automatically
    duck the main audio underneath the presenter's voice.
    """
    corner = _require_choice(corner, "corner", CORNERS)
    size = _require_range(size, "size", lo=0.05, hi=0.9)
    shape = _require_choice(shape, "shape", SHAPES)
    audio = _require_choice(audio, "audio", AUDIO_MODES)
    margin = _require_range(margin, "margin", lo=0.0, hi=0.4)
    on_camera_end = _require_choice(on_camera_end, "on_camera_end", CAMERA_END_MODES)

    if not isinstance(duck, bool):
        raise ValueError(f"duck must be a bool, got {duck!r}")
    duck_threshold = _require_range(duck_threshold, "duck_threshold", lo=0.001, hi=1.0)
    duck_ratio = _require_range(duck_ratio, "duck_ratio", lo=1.0, hi=20.0)
    duck_attack = _require_range(duck_attack, "duck_attack", lo=0.01, hi=2000.0)
    duck_release = _require_range(duck_release, "duck_release", lo=0.01, hi=9000.0)

    if isinstance(border, bool) or not isinstance(border, int) or border < 0 or border > 32:
        raise ValueError(f"border must be an integer between 0 and 32, got {border!r}")
    border_bgr = _parse_hex_bgr(border_color)
    if corner_radius is not None:
        corner_radius = _require_range(corner_radius, "corner_radius", lo=0.0, hi=4096.0)

    src_info = _inspect(source)
    cam_info = _inspect(camera)
    output_path = _validate_presenter_output(output, (Path(src_info.path), Path(cam_info.path)))

    layout = _compute_layout(
        src_info,
        cam_info,
        corner=corner,
        size=size,
        shape=shape,
        margin=margin,
        corner_radius=corner_radius,
    )

    audio_parts, audio_label, has_audio, audio_ducked = _build_audio_graph(
        src_info,
        cam_info,
        audio=audio,
        duck=duck,
        duck_threshold=duck_threshold,
        duck_ratio=duck_ratio,
        duck_attack=duck_attack,
        duck_release=duck_release,
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    replaced = False

    with tempfile.TemporaryDirectory(prefix="stillloom-presenter-") as asset_dir:
        mask_path, ring_path = _write_shape_assets(
            Path(asset_dir),
            layout["pip_w"],
            layout["pip_h"],
            layout["radius"],
            border,
            border_bgr,
        )
        video_parts = _build_video_graph(
            src_info,
            cam_info,
            layout,
            shape=shape,
            on_camera_end=on_camera_end,
            has_ring=ring_path is not None,
        )
        filter_complex = ";".join([*video_parts, *audio_parts])

        try:
            with tempfile.NamedTemporaryFile(
                dir=output_path.parent,
                prefix=f".{output_path.name}.",
                suffix=".tmp.mp4",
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
                "-i",
                src_info.path,
                "-i",
                cam_info.path,
                "-i",
                str(mask_path),
            ]
            if ring_path is not None:
                cmd.extend(["-i", str(ring_path)])
            cmd.extend(["-filter_complex", filter_complex, "-map", "[vout]"])
            if audio_label is not None:
                cmd.extend(["-map", audio_label])
            else:
                cmd.append("-an")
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
            if audio_label is not None:
                cmd.extend(["-c:a", "aac", "-b:a", "192k"])
            cmd.extend(["-f", "mp4", str(tmp_path)])

            try:
                completed = subprocess.run(
                    cmd,
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.PIPE,
                    check=False,
                )
            except FileNotFoundError as exc:
                raise RuntimeError("ffmpeg is not installed or not found on PATH") from exc

            if completed.returncode != 0:
                detail = (
                    completed.stderr[:_STDERR_LIMIT].decode("utf-8", errors="replace").strip()
                    or f"exit code {completed.returncode}"
                )
                raise RuntimeError(f"ffmpeg presenter render failed: {detail}")

            out_info = _inspect(tmp_path)
            os.replace(tmp_path, output_path)
            replaced = True
        finally:
            if tmp_path is not None and not replaced:
                tmp_path.unlink(missing_ok=True)

    return {
        "output": str(output_path.resolve()),
        "format": "mp4",
        "width": out_info.width,
        "height": out_info.height,
        "duration": out_info.duration,
        "source_duration": src_info.duration,
        "camera_duration": cam_info.duration,
        "corner": corner,
        "size": size,
        "shape": shape,
        "margin": layout["margin_px"],
        "rect": [layout["x"], layout["y"], layout["pip_w"], layout["pip_h"]],
        "on_camera_end": on_camera_end,
        "audio": audio,
        "has_audio": has_audio and out_info.has_audio,
        "audio_ducked": audio_ducked,
    }
