"""Build a timestamped overview of a recording or a finished render."""

import math
import os
from pathlib import Path
import subprocess
import tempfile

import cv2
import numpy as np

from .media import _inspect, _validate_output_path


def storyboard(source: Path, output: Path, samples: int) -> dict:
    if not 1 <= samples <= 36:
        raise ValueError("--samples must be between 1 and 36")
    if output.suffix.lower() != ".png":
        raise ValueError("storyboard output must end in .png")
    media = _inspect(source)
    output = _validate_output_path(output, Path(media.path))

    # Use the default project clock so the agent can revisit these samples with frame.
    fps = 30
    last = max(0, math.ceil(media.duration * fps - 1e-9) - 1)
    count = min(samples, last + 1)
    frames = [round(i * last / max(count - 1, 1)) for i in range(count)]
    select = "+".join(f"eq(n\\,{n})" for n in frames)
    scale = min(384 / media.width, 240 / media.height, 1)
    width, height = max(1, round(scale * media.width)), max(1, round(scale * media.height))
    filters = f"setpts=PTS-STARTPTS,fps={fps}:start_time=0:eof_action=pass,select={select},scale={width}:{height},setsar=1"
    decoded = subprocess.run([
        "ffmpeg", "-nostdin", "-v", "error", "-xerror", "-i", media.path,
        "-map", f"0:{media.video_index}", "-vf", filters, "-fps_mode", "passthrough",
        "-frames:v", str(count), "-pix_fmt", "bgr24", "-f", "rawvideo", "pipe:1",
    ], capture_output=True)
    if decoded.returncode:
        raise RuntimeError(decoded.stderr.decode(errors="replace").strip() or "frame extraction failed")
    pixels = np.frombuffer(decoded.stdout, np.uint8)
    if pixels.size != count * height * width * 3:
        raise ValueError("video ended before the expected samples could be decoded")

    columns = min(3, count)
    rows = math.ceil(count / columns)
    tile_w, tile_h = max(width, 132) + 12, height + 36
    sheet = np.full((rows * tile_h, columns * tile_w, 3), 26, np.uint8)
    entries = []
    for i, img in enumerate(pixels.reshape(count, height, width, 3)):
        row, column = divmod(i, columns)
        x, y = column * tile_w + 6, row * tile_h + 6
        sheet[y:y + height, x:x + width] = img
        seconds = frames[i] / fps
        cv2.putText(sheet, f"{i + 1}   {seconds:.3f}s", (x, y + height + 20),
                    cv2.FONT_HERSHEY_SIMPLEX, .46, (235, 235, 235), 1, cv2.LINE_AA)
        entries.append({"time": seconds, "rect": [x, y, width, height]})
    with tempfile.NamedTemporaryFile(dir=output.parent, suffix=".png", delete=False) as tmp:
        tmp_path = Path(tmp.name)
    try:
        if not cv2.imwrite(str(tmp_path), sheet):
            raise RuntimeError("could not encode storyboard")
        os.replace(tmp_path, output)
    finally:
        tmp_path.unlink(missing_ok=True)
    return {"output": str(output.resolve()), "source_width": media.width,
            "source_height": media.height, "duration": media.duration, "samples": entries}
