"""Choose a window aspect ratio that leaves room for highlighted results."""


import json
import os
from pathlib import Path

from .profiles import resolve_size
from .media import probe
from .project import load_project, validate_duration


def focus_aspect(project, media, width, height):
    """Reserve room for spotlight extents around any simultaneous camera target."""
    source_aspect = media["width"] / media["height"]
    output_aspect = width / height
    need_w = need_h = 0.0
    for light in project["spotlights"]:
        rects = [light["rect"], *(key["rect"] for key in light.get("keyframes", []))]
        zooms = [cue for cue in project["zooms"]
                 if cue["start"] < light["end"] and light["start"] < cue["end"]]
        for zoom in zooms or [{"center": [.5, .5], "scale": 1}]:
            centers = [zoom["center"], *(key["center"] for key in zoom.get("keyframes", []))]
            for x, y, w, h in rects:
                for cx, cy in centers:
                    need_w = max(need_w, 2 * max(abs(x - cx), abs(x + w - cx)) * zoom["scale"])
                    need_h = max(need_h, 2 * max(abs(y - cy), abs(y + h - cy)) * zoom["scale"])
    # A little breathing room keeps a border and its antialiased text inside the frame.
    if output_aspect < source_aspect:
        aspect = max(output_aspect, min(1.0, need_w * 1.12) * source_aspect)
    elif need_h > 0:
        aspect = min(output_aspect, source_aspect / min(1.0, need_h * 1.12))
    else:
        aspect = output_aspect
    return round(max(.05, min(20.0, aspect)), 5)


def reframe(path: Path, output: Path, layout: str | None = None, fit: str = "focus", *,
            width: int | None = None, height: int | None = None) -> dict:
    if fit not in ("focus", "contain", "cover"):
        raise ValueError("fit must be focus, contain or cover")
    width, height = resolve_size(layout, width, height)
    if min(width, height) < 64:
        raise ValueError("shot canvas dimensions must be at least 64 pixels")
    project = load_project(path)
    media = probe(project["source"])
    validate_duration(project, media["duration"])
    if output.suffix.lower() != ".json":
        raise ValueError("reframe output must end in .json")
    with path.open(encoding="utf-8") as stream:
        variant = json.load(stream)
    variant["canvas"] = {**variant.get("canvas", {}), "width": width, "height": height,
                         "fit": "cover" if fit == "focus" else fit}
    variant["canvas"].pop("windowAspect", None)
    if layout in ("instagram-reels", "tiktok", "youtube-shorts", "instagram-story") and height > width:
        for overlay in variant.get("overlays", []):
            if overlay["type"] == "caption" and overlay.get("space", "canvas") == "canvas":
                overlay.setdefault("safeRect", [.07, .12, .78, .66])
    if fit == "focus":
        variant["canvas"]["windowAspect"] = focus_aspect(project, media, width, height)
    # A small variant may have a smaller maximum valid corner radius.
    if "radius" in variant["canvas"]:
        variant["canvas"]["radius"] = min(variant["canvas"]["radius"], min(width, height) / 2)
    variant["source"] = os.path.relpath(project["source"], output.parent.resolve())
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as out:
        out.write(json.dumps(variant, ensure_ascii=False, indent=2) + "\n")
    return {"project": str(output.resolve()), "width": width, "height": height, "fit": fit}
