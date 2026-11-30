"""Export a finished edit to multiple local social deliverables in one operation."""

import json
from pathlib import Path
import shutil
import tempfile

from .export import export_video
from .profiles import DEFAULT_TARGETS, resolve_size


def deliver(source: Path, output: Path, targets: list[str] | None = None, *,
            fit: str = "contain", focus: tuple[float, float] = (0.5, 0.5),
            background: str = "#101218", fps: int | None = None,
            sources: dict[str, str] | None = None) -> dict:
    """Write named MP4 variants and a portable manifest into a new directory."""
    names = list(DEFAULT_TARGETS) if targets is None else targets
    if not isinstance(names, list) or not names or not all(isinstance(n, str) for n in names):
        raise ValueError("targets must be a nonempty list of delivery profile names")
    if len(set(names)) != len(names):
        raise ValueError("targets must have distinct names")
    sizes = [resolve_size(n) for n in names]
    sources = {} if sources is None else sources
    if not isinstance(sources, dict) or set(sources).difference(names):
        raise ValueError("every source override must name a selected profile")
    overrides = {name: Path(file).resolve(strict=True) for name, file in sources.items()}
    output = Path(output).absolute()
    if output.exists() or output.is_symlink():
        raise ValueError("choose a new delivery directory")
    source = Path(source).resolve(strict=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".stillloom-deliver-", dir=output.parent) as tmp:
        bundle = Path(tmp) / "files"
        bundle.mkdir()
        encodes = {}
        items = []
        for name, size in zip(names, sizes):
            movie = bundle / f"{name}.mp4"
            master = overrides.get(name, source)
            key = master, size
            if key in encodes:
                prior, result = encodes[key]
                shutil.copyfile(prior, movie)
            else:
                result = export_video(master, movie, fps=fps, profile=name,
                                      fit=fit, focus=focus, background=background)
                encodes[key] = movie, result
            item = {"profile": name, "source": master.name, "file": movie.name, "width": size[0], "height": size[1],
                    "fps": result["fps"], "duration": result["duration"], "has_audio": result["has_audio"]}
            if name == "youtube-shorts" and result["duration"] > 180:
                item["advisory"] = "Longer than three minutes. Cut a shorter version for YouTube Shorts."
            items.append(item)
        manifest = {"version": 1, "source": source.name, "fit": fit, "focus": list(focus),
                    "background": background, "variants": items}
        (bundle / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        bundle.rename(output)
    return {"output": str(output), **manifest}
