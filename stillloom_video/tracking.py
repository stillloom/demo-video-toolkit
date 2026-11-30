"""Track a textured constant-size source patch and emit an editable Stillloom spotlight project."""

from __future__ import annotations

from collections.abc import Sequence
import json
import math
import os
from pathlib import Path
import subprocess
import tempfile
from typing import Any

import cv2
import numpy as np

from .edit import _canvas
from .media import (
    _MediaInfo,
    _format_fps,
    _inspect,
    _read_exact,
    _read_stderr_file,
    _terminate_process,
    _validate_output_path,
)
from .project import (
    SCHEMA_VERSION,
    _EPS,
    _require_number,
    _require_range,
    load_project,
    validate_duration,
)

MIN_PATCH_PX = 4
MIN_TEMPLATE_STD = 3.0
MIN_MATCH_SCORE = 0.65
MIN_CONTRAST_RATIO = 0.25

_MIN_SEARCH_MARGIN_PX = 16
_SEARCH_PATCH_SCALE = 0.5
_SEARCH_FRAME_FRACTION = 0.08
_MAX_BASE_MARGIN_FRACTION = 0.25
_MAX_DYNAMIC_MARGIN_FRACTION = 0.35
_PROTOCOL_WHITELIST = "file"
_FRAME_EPS = 1e-9


def _validate_rect(rect: Any) -> tuple[float, float, float, float]:
    if isinstance(rect, (str, bytes, bytearray, dict)) or not isinstance(rect, Sequence):
        raise ValueError("rect must be a 4-element [x, y, w, h] sequence")
    if len(rect) != 4:
        raise ValueError(f"rect must contain 4 coordinates [x, y, w, h], got {len(rect)}")

    x = _require_range(rect[0], "rect[0] (x)", lo=0.0, hi=1.0)
    y = _require_range(rect[1], "rect[1] (y)", lo=0.0, hi=1.0)
    w = _require_range(rect[2], "rect[2] (w)", lo=0.0, hi=1.0, lo_inclusive=False)
    h = _require_range(rect[3], "rect[3] (h)", lo=0.0, hi=1.0, lo_inclusive=False)

    if x + w > 1.0 + _EPS:
        raise ValueError(f"rect exceeds horizontal bounds: x + w = {x + w:g} > 1")
    if y + h > 1.0 + _EPS:
        raise ValueError(f"rect exceeds vertical bounds: y + h = {y + h:g} > 1")

    w = min(w, 1.0 - x)
    h = min(h, 1.0 - y)
    return x, y, w, h


def _validate_interval(
    start: Any, end: Any, duration: float
) -> tuple[float, float]:
    total = _require_range(duration, "source duration", lo=0.0, lo_inclusive=False)
    start_time = _require_range(start, "start", lo=0.0)
    if start_time >= total:
        raise ValueError(
            f"start ({start_time:g}s) must be less than source duration ({total:g}s)"
        )

    if end is None:
        end_time = total
    else:
        end_time = _require_number(end, "end")
        if end_time <= start_time:
            raise ValueError(f"end ({end_time:g}s) must be greater than start ({start_time:g}s)")
        if end_time > total + _EPS:
            raise ValueError(
                f"end ({end_time:g}s) exceeds source duration ({total:g}s)"
            )
        end_time = min(end_time, total)

    return start_time, end_time


def _patch_std(patch: np.ndarray) -> float:
    return float(patch.astype(np.float32).std(axis=(0, 1)).max())


def _subpixel_offset(response: np.ndarray, peak_x: int, peak_y: int) -> tuple[float, float]:
    rh, rw = response.shape
    dx = 0.0
    if 0 < peak_x < rw - 1:
        left = float(response[peak_y, peak_x - 1])
        mid = float(response[peak_y, peak_x])
        right = float(response[peak_y, peak_x + 1])
        denom = left - 2.0 * mid + right
        if denom < -1e-9:
            cand = 0.5 * (left - right) / denom
            if math.isfinite(cand):
                dx = max(-0.5, min(0.5, cand))

    dy = 0.0
    if 0 < peak_y < rh - 1:
        up = float(response[peak_y - 1, peak_x])
        mid = float(response[peak_y, peak_x])
        down = float(response[peak_y + 1, peak_x])
        denom = up - 2.0 * mid + down
        if denom < -1e-9:
            cand = 0.5 * (up - down) / denom
            if math.isfinite(cand):
                dy = max(-0.5, min(0.5, cand))

    return dx, dy


def _round_coord(value: float, upper: float) -> float:
    clamped = min(max(0.0, value), upper)
    rounded = round(clamped, 6)
    if rounded > upper:
        rounded = math.floor(upper * 1_000_000.0) / 1_000_000.0
    return 0.0 if rounded == 0.0 else rounded


def _round_time(value: float, prev_time: float, max_time: float) -> float:
    rounded = round(value, 6)
    if prev_time < rounded <= max_time:
        return 0.0 if rounded == 0.0 else rounded
    return value


def _decode_filter_range(
    media: _MediaInfo, fps_str: str, first_frame: int, last_frame: int
) -> str:
    return ",".join(
        (
            "setpts=PTS-STARTPTS",
            f"fps={fps_str}:start_time=0:eof_action=pass",
            f"select=between(n\\,{first_frame}\\,{last_frame})",
            f"scale={media.width}:{media.height}:flags=lanczos",
            "setsar=1",
        )
    )


def _track_frames(
    media: _MediaInfo,
    fps: int,
    rect: tuple[float, float, float, float],
    start_time: float,
    end_time: float,
) -> dict[str, Any]:
    x_init, y_init, w_init, h_init = rect
    width, height = media.width, media.height

    pw = int(round(w_init * width))
    ph = int(round(h_init * height))
    if pw < MIN_PATCH_PX or ph < MIN_PATCH_PX:
        raise ValueError(
            f"rect is too small to track ({pw}x{ph} px; need at least {MIN_PATCH_PX}x{MIN_PATCH_PX} px)"
        )
    pw = min(pw, width)
    ph = min(ph, height)
    px_x0 = max(0, min(width - pw, int(round(x_init * width))))
    px_y0 = max(0, min(height - ph, int(round(y_init * height))))

    total_frames = max(1, math.ceil(media.duration * fps - _FRAME_EPS))
    first_frame = min(total_frames - 1, math.floor(start_time * fps + _FRAME_EPS))
    last_frame = min(
        total_frames - 1,
        max(first_frame, math.ceil(end_time * fps - _FRAME_EPS) - 1),
    )
    frame_count = last_frame - first_frame + 1
    frame_bytes = width * height * 3

    base_mx = max(
        _MIN_SEARCH_MARGIN_PX,
        min(
            int(round(max(pw * _SEARCH_PATCH_SCALE, width * _SEARCH_FRAME_FRACTION))),
            int(round(width * _MAX_BASE_MARGIN_FRACTION)),
        ),
    )
    base_my = max(
        _MIN_SEARCH_MARGIN_PX,
        min(
            int(round(max(ph * _SEARCH_PATCH_SCALE, height * _SEARCH_FRAME_FRACTION))),
            int(round(height * _MAX_BASE_MARGIN_FRACTION)),
        ),
    )
    max_mx = max(base_mx, int(round(width * _MAX_DYNAMIC_MARGIN_FRACTION)))
    max_my = max(base_my, int(round(height * _MAX_DYNAMIC_MARGIN_FRACTION)))

    dec_cmd = [
        "ffmpeg",
        "-nostdin",
        "-hide_banner",
        "-v",
        "error",
        "-xerror",
        "-protocol_whitelist",
        _PROTOCOL_WHITELIST,
        "-i",
        media.path,
        "-map",
        f"0:{media.video_index}",
        "-vf",
        _decode_filter_range(media, _format_fps(float(fps)), first_frame, last_frame),
        "-fps_mode",
        "passthrough",
        "-frames:v",
        str(frame_count),
        "-pix_fmt",
        "bgr24",
        "-f",
        "rawvideo",
        "pipe:1",
    ]

    dec: subprocess.Popen[bytes] | None = None
    dec_err_file = tempfile.TemporaryFile()

    template: np.ndarray | None = None
    template_std = 0.0
    cur_x = px_x0
    cur_y = px_y0
    vel_x = 0
    vel_y = 0

    keyframes: list[dict[str, Any]] = []
    frames_tracked = 0
    min_score = 1.0
    stopped_early = False
    lost_at: float | None = None
    loss_score: float | None = None
    tracked_end = end_time
    prev_key_time = start_time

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

        for offset in range(frame_count):
            frame_idx = first_frame + offset
            frame_time = frame_idx / float(fps)

            raw = _read_exact(dec.stdout, frame_bytes)
            if not raw:
                if offset == 0:
                    dec.stdout.close()
                    rc = dec.wait()
                    err_text = _read_stderr_file(dec_err_file)
                    detail = f": {err_text}" if err_text else ""
                    if rc != 0:
                        raise RuntimeError(
                            f"ffmpeg failed decoding frame {frame_idx} at {start_time:g}s{detail}"
                        )
                    raise ValueError(
                        f"frame {frame_idx} at {start_time:g}s is unavailable in decoded stream{detail}"
                    )
                break

            if len(raw) != frame_bytes:
                dec.stdout.close()
                _terminate_process(dec)
                err_text = _read_stderr_file(dec_err_file)
                detail = f": {err_text}" if err_text else ""
                raise RuntimeError(
                    f"truncated frame {frame_idx} from decoder ({len(raw)} of {frame_bytes} bytes){detail}"
                )

            frame = np.frombuffer(raw, dtype=np.uint8).reshape((height, width, 3))

            if offset == 0:
                template = frame[px_y0 : px_y0 + ph, px_x0 : px_x0 + pw].copy()
                template_std = _patch_std(template)
                if not math.isfinite(template_std) or template_std < MIN_TEMPLATE_STD:
                    stopped_early = True
                    raise ValueError(
                        "initial target patch lacks enough visual texture to track "
                        f"(channel std {template_std:.2f} < {MIN_TEMPLATE_STD:g})"
                    )
                frames_tracked = 1
                continue

            assert template is not None
            mx = min(max_mx, base_mx + abs(vel_x))
            my = min(max_my, base_my + abs(vel_y))
            sx0 = max(0, cur_x - mx)
            sy0 = max(0, cur_y - my)
            sx1 = min(width, cur_x + pw + mx)
            sy1 = min(height, cur_y + ph + my)

            search_roi = frame[sy0:sy1, sx0:sx1]
            response = cv2.matchTemplate(search_roi, template, cv2.TM_CCOEFF_NORMED)
            _, raw_score, _, max_loc = cv2.minMaxLoc(response)
            score = float(raw_score)

            peak_x, peak_y = int(max_loc[0]), int(max_loc[1])
            nx = sx0 + peak_x
            ny = sy0 + peak_y

            cand_patch = frame[ny : ny + ph, nx : nx + pw]
            cand_std = _patch_std(cand_patch)
            min_cand_std = max(MIN_TEMPLATE_STD * 0.5, template_std * MIN_CONTRAST_RATIO)

            if (
                not math.isfinite(score)
                or score < MIN_MATCH_SCORE
                or not math.isfinite(cand_std)
                or cand_std < min_cand_std
            ):
                stopped_early = True
                lost_at = _round_time(frame_time, prev_key_time, end_time)
                loss_score = round(score, 4) if math.isfinite(score) else 0.0
                tracked_end = lost_at
                break

            sub_dx, sub_dy = _subpixel_offset(response, peak_x, peak_y)
            vel_x = nx - cur_x
            vel_y = ny - cur_y
            cur_x = nx
            cur_y = ny

            min_score = min(min_score, score)
            frames_tracked += 1

            if frame_time > prev_key_time and frame_time <= end_time:
                key_at = _round_time(frame_time, prev_key_time, end_time)
                norm_x = _round_coord(x_init + (nx + sub_dx - px_x0) / float(width), 1.0 - w_init)
                norm_y = _round_coord(y_init + (ny + sub_dy - px_y0) / float(height), 1.0 - h_init)
                keyframes.append({"at": key_at, "rect": [norm_x, norm_y, w_init, h_init]})
                prev_key_time = key_at

        dec.stdout.close()
        if stopped_early:
            _terminate_process(dec)
        else:
            rc = dec.wait()
            if rc != 0:
                err_text = _read_stderr_file(dec_err_file)
                detail = err_text or f"exit code {rc}"
                raise RuntimeError(f"ffmpeg decoder failed: {detail}")
    finally:
        if dec is not None and dec.stdout is not None and not dec.stdout.closed:
            dec.stdout.close()
        _terminate_process(dec)
        dec_err_file.close()

    return {
        "keyframes": keyframes,
        "frames_tracked": frames_tracked,
        "tracked_end": tracked_end,
        "min_score": round(min_score, 4),
        "stopped_early": stopped_early,
        "lost_at": lost_at,
        "loss_score": loss_score,
    }


def _write_validated_project(
    output_path: Path, project: dict[str, Any], duration: float
) -> None:
    serialized = json.dumps(project, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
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

        loaded = load_project(tmp_path)
        validate_duration(loaded, duration)
        os.replace(tmp_path, output_path)
        replaced = True
    finally:
        if tmp_path is not None and not replaced:
            tmp_path.unlink(missing_ok=True)


def track_target(
    source: Path,
    output: Path,
    rect: tuple[float, float, float, float],
    start: float = 0.0,
    end: float | None = None,
) -> dict[str, Any]:
    """Track a textured constant-size source patch and write an editable spotlight project.

    Follows normalized ``rect = [x, y, w, h]`` across successive frames in
    ``[start, end)`` using local OpenCV ``TM_CCOEFF_NORMED`` template matching.
    Stops early at the loss frame timestamp if match confidence or patch
    contrast drops out, leaving ``output`` untouched if inputs are invalid or
    the initial patch lacks visual texture.
    """
    source_path = Path(source)
    output_path = Path(output)
    if output_path.suffix.lower() != ".json":
        raise ValueError("track-target output must end in .json")

    media = _inspect(source_path)
    source_resolved = Path(media.path)
    output_path = _validate_output_path(output_path, source_resolved)

    validated_rect = _validate_rect(rect)
    start_time, end_time = _validate_interval(start, end, media.duration)

    canvas = _canvas(source_resolved, None)
    fps = int(canvas["fps"])

    tracked = _track_frames(media, fps, validated_rect, start_time, end_time)

    output_parent = output_path.parent.resolve()
    try:
        relative_source = os.path.relpath(source_resolved, output_parent)
    except ValueError:
        relative_source = str(source_resolved)

    initial_rect = list(validated_rect)
    keyframes = tracked["keyframes"]
    final_rect = list(keyframes[-1]["rect"]) if keyframes else list(initial_rect)

    project: dict[str, Any] = {
        "version": SCHEMA_VERSION,
        "source": relative_source,
        "canvas": canvas,
        "spotlights": [
            {
                "start": start_time,
                "end": tracked["tracked_end"],
                "rect": initial_rect,
                "keyframes": keyframes,
            }
        ],
    }

    _write_validated_project(output_path, project, media.duration)

    result: dict[str, Any] = {
        "project": str(output_path.resolve()),
        "source": relative_source,
        "width": media.width,
        "height": media.height,
        "fps": fps,
        "duration": media.duration,
        "start": start_time,
        "end": tracked["tracked_end"],
        "requested_end": end_time,
        "rect": initial_rect,
        "final_rect": final_rect,
        "frames_tracked": tracked["frames_tracked"],
        "keyframes": len(keyframes),
        "min_score": tracked["min_score"],
        "stopped_early": tracked["stopped_early"],
        "lost_at": tracked["lost_at"],
    }
    if tracked["loss_score"] is not None:
        result["loss_score"] = tracked["loss_score"]
    return result
