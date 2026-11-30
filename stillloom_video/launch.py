"""Produce a portable, editable demo and a checked web player in one invocation."""

import json
import os
import shutil
import tempfile
from pathlib import Path

from .layout import reframe
from .media import probe, render
from .presets import starter_project
from .player import bundle
from .project import load_project
from .storyboard import storyboard


def launch(input: Path, output: Path, title: str, kind: str = "scenario",
           layout: str = "landscape") -> dict:
    from .verify import verify

    source = input.resolve(strict=True)
    output = output.absolute()
    if output.exists():
        raise ValueError("choose a new output directory for launch")
    if not title.strip():
        raise ValueError("launch requires a non-empty title")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".stillloom-launch-", dir=output.parent) as temp:
        workspace = Path(temp) / "launch"
        workspace.mkdir()
        if kind == "scenario":
            from .capture import capture
            capture(source, workspace / "take")
            shot = workspace / "take" / "project.json"
        elif kind in ("project", "recording"):
            take = workspace / "take"
            take.mkdir()
            if kind == "project":
                scene = load_project(source)
                media = Path(scene["source"])
                scene = json.loads(source.read_text("utf-8"))
            else:
                media = source
                scene = starter_project(media.name, probe(str(media))["duration"], "studio")
            copy = take / ("recording" + media.suffix.lower())
            shutil.copyfile(media, copy)
            scene["source"] = copy.name
            shot = take / "project.json"
            shot.write_text(json.dumps(scene, indent=2) + "\n", "utf-8")
        else:
            raise ValueError("kind must be scenario, project or recording")
        project = workspace / "edit.json"
        reframe(shot, project, layout)
        movie = workspace / "launch.mp4"
        render(load_project(project), movie)
        report = verify(project, movie, 5)
        if not report["passed"]:
            raise ValueError(f"render verification failed: {report}")
        # Keep the verification evidence portable when the package is moved.
        evidence = json.dumps(report, indent=2).replace(str(workspace.resolve()) + os.sep, "")
        (workspace / "verification.json").write_text(evidence + "\n", "utf-8")
        storyboard(movie, workspace / "storyboard.png", 6)
        bundle(movie, workspace / "player", title)
        workspace.rename(output)
    return {"directory": str(output), "project": str(output / "edit.json"),
            "movie": str(output / "launch.mp4"), "player": str(output / "player" / "index.html"),
            "storyboard": str(output / "storyboard.png"), "verification": str(output / "verification.json")}
