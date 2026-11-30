"""Command-line interface for agents and local use."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import cv2

from .media import probe, render
from .storyboard import storyboard
from .project import load_project, validate_duration


def parser():
    cli = argparse.ArgumentParser(
        prog="stillloom-video",
        description="Render a local screen recording with a JSON timeline. Results are JSON.",
    )
    commands = cli.add_subparsers(dest="command", required=True)
    info = commands.add_parser("probe", help="Read source dimensions, duration and audio availability")
    info.add_argument("source", type=Path)
    board = commands.add_parser("storyboard", help="Inspect an entire recording as timestamped thumbnails")
    board.add_argument("source", type=Path)
    board.add_argument("-o", "--output", type=Path, required=True)
    board.add_argument("--samples", type=int, default=9, help="Number of thumbnails, 1–36 (default 9)")
    init = commands.add_parser("init", help="Create a starter project with a window entrance")
    init.add_argument("source", type=Path)
    init.add_argument("-o", "--output", type=Path, required=True, metavar="PROJECT.json")
    for name, help_text in (
        ("check", "Validate the timeline and source media"),
        ("frame", "Preview one output frame as a PNG"),
        ("render", "Render the timeline to an MP4"),
    ):
        sub = commands.add_parser(name, help=help_text)
        sub.add_argument("project", type=Path)
        if name != "check":
            sub.add_argument("-o", "--output", type=Path, required=True)
        if name == "frame":
            sub.add_argument("--source", action="store_true", help="Show the recording before effects, for picking target coordinates")
            sub.add_argument("--at", type=float, required=True, metavar="SECONDS")
    return cli


def run(args):
    if args.command == "storyboard":
        return storyboard(args.source, args.output, args.samples)
    if args.command in ("init", "probe"):
        source = args.source.resolve(strict=True)
        info = probe(str(source))
        if args.command == "probe":
            return info
        if args.output.suffix.lower() != ".json":
            raise ValueError("init output must end in .json")
        project = {
            "version": 1,
            "source": os.path.relpath(source, args.output.parent.resolve()),
            "canvas": {"width": 1280, "height": 720, "fps": 30},
            "flyIn": {"duration": min(0.85, info["duration"]), "from": "left"},
            "zooms": [],
            "spotlights": [],
        }
        with args.output.open("x", encoding="utf-8") as out:
            out.write(json.dumps(project, indent=2) + "\n")
        return {"project": str(args.output.resolve()), "media": info}

    project = load_project(args.project)
    if args.command == "check":
        media = probe(project["source"])
        validate_duration(project, media["duration"])
        return {"valid": True, "media": media, "project": project}
    suffix = ".png" if args.command == "frame" else ".mp4"
    if args.output.suffix.lower() != suffix:
        raise ValueError(f"{args.command} output must end in {suffix}")
    if args.output.resolve() in (args.project.resolve(), Path(project["source"]).resolve()):
        raise ValueError("output must be separate from the project and source")
    if args.command == "frame" and args.source:
        media = probe(project["source"])
        validate_duration(project, media["duration"])
        # Keep the output clock so this plate and the edited preview sample the same frame.
        project = {
            **project, "zooms": [], "spotlights": [], "flyIn": None,
            "canvas": {**project["canvas"], "width": media["width"] + media["width"] % 2,
                       "height": media["height"] + media["height"] % 2, "radius": 0, "padding": 0},
        }
    return render(project, args.output, at=getattr(args, "at", None))


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        result = run(args)
    except (ValueError, OSError, RuntimeError, subprocess.SubprocessError, cv2.error) as error:
        print(json.dumps({"error": str(error)}), file=sys.stderr)
        return 1
    print(json.dumps(result))
    return 0
