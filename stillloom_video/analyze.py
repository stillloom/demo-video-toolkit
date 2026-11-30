"""Find visual scene boundaries and emit an editable sequence from existing footage."""

import math
import os
from pathlib import Path
import re
import subprocess

from .edit import _canvas
from .media import _inspect


def analyze(source: Path, threshold: float = .30, min_length: float = .4) -> dict:
    """Detect shot changes using FFmpeg scene scores. Times use the source video clock."""
    if not math.isfinite(threshold) or not 0 < threshold <= 1:
        raise ValueError("threshold must be greater than 0 and at most 1")
    if not math.isfinite(min_length) or min_length <= 0:
        raise ValueError("min_length must be positive")
    media = _inspect(source)
    # Normalize large frames once during analysis; timestamps still come from the VFR source.
    filters = (f"setpts=PTS-STARTPTS,scale=w='min(512,iw)':h=-2,"
               f"select='gt(scene,{threshold:.12g})',metadata=print:key=lavfi.scene_score:file=-")
    proc = subprocess.run(["ffmpeg", "-v", "error", "-xerror", "-nostdin", "-i", media.path,
                           "-map", f"0:{media.video_index}", "-vf", filters, "-an", "-f", "null", "-"],
                          capture_output=True, text=True)
    if proc.returncode:
        raise ValueError(proc.stderr.strip() or "scene analysis failed")
    boundaries = [(0., None)]
    matches = re.findall(r"pts_time:\s*(\S+)[^\n]*\nlavfi\.scene_score=(\S+)", proc.stdout)
    for timestamp, value in matches:
        time, score = float(timestamp), float(value)
        if time < min_length or media.duration - time < min_length:
            continue
        prev_time, prev_score = boundaries[-1]
        if time - prev_time >= min_length:
            boundaries.append((time, score))
        elif prev_score is not None and score > prev_score:
            boundaries[-1] = (time, score)
    segments = []
    for i, (start, score) in enumerate(boundaries):
        end = boundaries[i + 1][0] if i + 1 < len(boundaries) else media.duration
        segments.append({"start": start, "end": end, "preview": (start + end) / 2,
                         "boundary_score": score})
    return {"source": media.path, "duration": media.duration, "threshold": threshold, "scenes": segments}


def analysis_sequence(report, output):
    import json
    if output.suffix.lower() != ".json":
        raise ValueError("analysis sequence must end in .json")
    source = Path(report["source"])
    scenes = [{"name": f"Shot {i+1}", "file": os.path.relpath(source, output.parent.resolve()),
               "trimStart": shot["start"], "trimEnd": shot["end"]}
              for i, shot in enumerate(report["scenes"])]
    timeline = {"version": 1, "canvas": _canvas(source, None), "scenes": scenes}
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as stream:
        stream.write(json.dumps(timeline, indent=2) + "\n")
    return {**report, "sequence": str(output.resolve())}
