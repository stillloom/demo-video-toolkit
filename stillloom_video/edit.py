"""Common cut and join operations on top of the named scene timeline."""

import json
import math
from pathlib import Path
import tempfile

from .media import _inspect, _run_ffprobe
from .project import load_project
from .sequence import assemble


def _canvas(source: Path, fps: int | None) -> dict:
    if source.suffix.lower() == ".json":
        project = load_project(source)
        canvas = project["canvas"]
        return {"width": canvas["width"], "height": canvas["height"], "fps": fps or canvas["fps"]}
    media = _inspect(source)
    if fps is None:
        metadata = _run_ffprobe(["-v", "error", "-show_entries", "stream=index,avg_frame_rate",
                                 "-of", "json", media.path], media.path)
        rate = next((s.get("avg_frame_rate") for s in metadata.get("streams", [])
                     if s.get("index") == media.video_index), None)
        from fractions import Fraction
        try:
            fps = max(1, min(120, round(Fraction(rate))))
        except (ValueError, TypeError, ZeroDivisionError):
            fps = 30
    return {"width": max(64, media.width + media.width % 2),
            "height": max(64, media.height + media.height % 2), "fps": fps}


def _scene(path, index):
    path = Path(path).resolve(strict=True)
    return {"name": f"{index + 1}. {path.stem}",
            "project" if path.suffix.lower() == ".json" else "file": str(path)}


def _build(scenes, output, canvas):
    with tempfile.TemporaryDirectory(prefix="stillloom-edit-") as folder:
        sequence = Path(folder) / "sequence.json"
        sequence.write_text(json.dumps({"version": 1, "canvas": canvas, "scenes": scenes}), "utf-8")
        return assemble(sequence, output)


def cut(source: Path, output: Path, start: float = 0, end: float | None = None,
        speed: float = 1, hold: float = 0, fps: int | None = None) -> dict:
    """Trim an existing clip or directed project on its source clock."""
    item = {**_scene(source, 0), "trimStart": start, "speed": speed, "holdLast": hold}
    if end is not None:
        item["trimEnd"] = end
    return _build([item], output, _canvas(source, fps))


def join(sources: list[Path], output: Path, transition: str = "cut", duration: float = .4,
         fps: int | None = None) -> dict:
    """Join recordings or directed shots in the order supplied."""
    if len(sources) < 2:
        raise ValueError("join requires at least two sources")
    if transition != "cut" and (not math.isfinite(duration) or duration <= 0):
        raise ValueError("transition duration must be positive")
    scenes = [_scene(source, i) for i, source in enumerate(sources)]
    if transition != "cut":
        for scene in scenes[1:]:
            scene["transition"] = {"type": transition, "duration": duration}
    return _build(scenes, output, _canvas(sources[0], fps))
