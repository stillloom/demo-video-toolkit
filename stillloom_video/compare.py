"""Compare a known reference PNG with one exact displayed movie frame."""

from pathlib import Path
import subprocess

import cv2
import numpy as np
from PIL import Image

from .media import _inspect
from .verify import _compare_frame_pixels


def compare(reference: Path, movie: Path, frame: int = 0, matte: str = "#000000") -> dict:
    if type(frame) is not int or frame < 0:
        raise ValueError("frame must be a nonnegative integer")
    if len(matte) != 7 or not matte.startswith("#"):
        raise ValueError("matte must be a six-digit hex color")
    try:
        color = np.array(list(bytes.fromhex(matte[1:])), np.float32)
    except ValueError as exc:
        raise ValueError("matte must be a six-digit hex color") from exc
    if color.size != 3:
        raise ValueError("matte must be a six-digit hex color")
    media = _inspect(movie)
    with Image.open(reference) as image:
        if image.size != (media.width, media.height):
            return {"passed": False, "frame": frame, "failure_reasons": ["dimensions differ"],
                    "reference_size": list(image.size), "movie_size": [media.width, media.height]}
        ref = np.asarray(image.convert("RGBA"))
    cmd = ["ffmpeg", "-nostdin", "-v", "error", "-xerror", "-i", media.path, "-map",
           f"0:{media.video_index}", "-vf", f"select=eq(n\\,{frame}),scale={media.width}:{media.height},setsar=1",
           "-fps_mode", "passthrough", "-frames:v", "1", "-pix_fmt", "rgba", "-f", "rawvideo", "-"]
    decoded = subprocess.run(cmd, capture_output=True)
    if decoded.returncode:
        raise ValueError(decoded.stderr.decode(errors="replace").strip())
    if len(decoded.stdout) != ref.size:
        raise ValueError(f"frame {frame} is outside the decoded movie")
    got = np.frombuffer(decoded.stdout, np.uint8).reshape(ref.shape)

    def flatten(rgba):
        alpha = rgba[:, :, 3:4].astype(np.float32) / 255
        rgb = np.rint(rgba[:, :, :3] * alpha + color * (1 - alpha)).astype(np.uint8)
        return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

    return {**_compare_frame_pixels(flatten(ref), flatten(got)), "frame": frame,
            "matte": matte, "scope": "visible-pixels-over-matte"}
