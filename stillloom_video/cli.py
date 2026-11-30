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
from .project import load_project, source_plate, validate_duration


def parser():
    cli = argparse.ArgumentParser(
        prog="stillloom-video",
        description="Render a local screen recording with a JSON timeline. Results are JSON.",
    )
    commands = cli.add_subparsers(dest="command", required=True)
    commands.add_parser("devices", help="List desktop and microphone capture devices")
    commands.add_parser("doctor", help="Report installed encoders, speech and agent backends")
    info = commands.add_parser("probe", help="Read source dimensions, duration and audio availability")
    info.add_argument("source", type=Path)
    board = commands.add_parser("storyboard", help="Inspect an entire recording as timestamped thumbnails")
    board.add_argument("source", type=Path)
    board.add_argument("-o", "--output", type=Path, required=True)
    board.add_argument("--samples", type=int, default=9, help="Number of thumbnails, 1–36 (default 9)")
    init = commands.add_parser("init", help="Create a starter project with a window entrance")
    init.add_argument("source", type=Path)
    init.add_argument("--preset", choices=("fly-in", "studio", "orbit", "clean"), default="fly-in")
    init.add_argument("-o", "--output", type=Path, required=True, metavar="PROJECT.json")
    for name, help_text in (
        ("check", "Validate the timeline and source media"),
        ("frame", "Preview one output frame as a PNG"),
        ("render", "Render the timeline to an MP4"),
    ):
        sub = commands.add_parser(name, help=help_text)
        sub.add_argument("project", type=Path)
        if name != "check":
            sub.add_argument("--alpha", action="store_true", help="Transparent PNG or ProRes 4444 MOV")
            sub.add_argument("-o", "--output", type=Path, required=True)
        if name == "frame":
            sub.add_argument("--source", action="store_true", help="Show the recording before effects, for picking target coordinates")
            sub.add_argument("--at", type=float, required=True, metavar="SECONDS")
    capture = commands.add_parser("capture", help="Record a browser scenario and generate an editable project")
    capture.add_argument("scenario", type=Path)
    desktop = commands.add_parser("record-desktop", help="Record a display for a fixed duration")
    desktop.add_argument("--duration", required=True, type=float)
    desktop.add_argument("--display")
    desktop.add_argument("--audio", help="Input audio device")
    desktop.add_argument("--fps", type=int, default=30)
    sequence = commands.add_parser("assemble", help="Edit multiple shots into one launch movie")
    sequence.add_argument("sequence", type=Path)
    delivery = commands.add_parser("export", help="Encode MP4, WebM, GIF, animated WebP or a PNG poster")
    delivery.add_argument("source", type=Path)
    delivery.add_argument("--width", type=int)
    delivery.add_argument("--fps", type=int)
    presenter = commands.add_parser("presenter", help="Place a presenter recording over a finished movie")
    presenter.add_argument("source", type=Path)
    presenter.add_argument("camera", type=Path)
    presenter.add_argument("--corner", default="bottom-right",
                           choices=("top-left", "top-right", "bottom-left", "bottom-right"))
    presenter.add_argument("--shape", default="circle", choices=("circle", "rect", "rounded"))
    presenter.add_argument("--size", type=float, default=0.25)
    presenter.add_argument("--audio", default="source", choices=("source", "camera", "mix"))
    verify = commands.add_parser("verify", help="Compare a rendered movie with its project")
    verify.add_argument("project", type=Path)
    verify.add_argument("movie", type=Path)
    verify.add_argument("--samples", type=int, default=5)
    variant = commands.add_parser("reframe", help="Create an editable landscape, portrait or square version")
    variant.add_argument("project", type=Path)
    variant.add_argument("--layout", required=True, choices=("landscape", "portrait", "square"))
    variant.add_argument("--fit", default="focus", choices=("focus", "cover", "contain"),
                         help="focus reserves room for spotlight targets (default)")
    voice = commands.add_parser("narrate", help="Synthesize an offline voice-over WAV from a UTF-8 script")
    voice.add_argument("script", type=Path)
    voice.add_argument("--voice")
    voice.add_argument("--rate", type=int, default=170, help="Words per minute")
    subtitles = commands.add_parser("import-subtitles", help="Add SRT or WebVTT cues to a copy of a project")
    subtitles.add_argument("project", type=Path)
    subtitles.add_argument("captions", type=Path)
    speech = commands.add_parser("transcribe", help="Generate timed subtitles with local Whisper")
    speech.add_argument("source", type=Path)
    speech.add_argument("--model", default="tiny")
    speech.add_argument("--language")
    launch = commands.add_parser("launch", help="Build an editable demo, verified movie, storyboard and player")
    launch.add_argument("input", type=Path)
    launch.add_argument("--kind", choices=("scenario", "project", "recording"), default="scenario")
    launch.add_argument("--title", required=True)
    launch.add_argument("--layout", choices=("landscape", "portrait", "square"), default="landscape")
    player = commands.add_parser("bundle", help="Build a self-hostable player with chapters and captions")
    player.add_argument("source", type=Path)
    player.add_argument("--title", required=True)
    player.add_argument("--chapters", type=Path)
    player.add_argument("--captions", type=Path)
    player.add_argument("--language", default="en")
    for sub in (capture, desktop, sequence, delivery, presenter, variant, voice, subtitles, speech, player, launch):
        sub.add_argument("-o", "--output", required=True, type=Path)
    return cli


def run(args):
    if args.command == "launch":
        from .launch import launch
        return launch(args.input, args.output, args.title, args.kind, args.layout)
    if args.command == "bundle":
        from .player import bundle
        return bundle(args.source, args.output, args.title, args.chapters, args.captions, args.language)
    if args.command == "devices":
        from .desktop import list_devices
        return list_devices()
    if args.command == "doctor":
        from .doctor import doctor
        return doctor()
    if args.command == "capture":
        from .capture import capture
        return capture(args.scenario, args.output)
    if args.command == "record-desktop":
        from .desktop import record_desktop
        return record_desktop(args.output, args.duration, args.display, args.fps, args.audio)
    if args.command == "assemble":
        from .sequence import assemble
        return assemble(args.sequence, args.output)
    if args.command == "export":
        from .export import export_video
        return export_video(args.source, args.output, args.width, args.fps)
    if args.command == "presenter":
        from .presenter import presenter
        return presenter(args.source, args.camera, args.output, args.corner, args.size, args.shape, args.audio)
    if args.command == "verify":
        from .verify import verify
        return verify(args.project, args.movie, args.samples)
    if args.command == "import-subtitles":
        from .subtitles import import_subtitles
        return import_subtitles(args.project, args.captions, args.output)
    if args.command == "transcribe":
        from .subtitles import transcribe
        return transcribe(args.source, args.output, args.model, args.language)
    if args.command == "narrate":
        from .narration import narrate
        return narrate(args.script, args.output, args.voice, args.rate)
    if args.command == "storyboard":
        return storyboard(args.source, args.output, args.samples)
    if args.command in ("init", "probe"):
        source = args.source.resolve(strict=True)
        info = probe(str(source))
        if args.command == "probe":
            return info
        if args.output.suffix.lower() != ".json":
            raise ValueError("init output must end in .json")
        from .presets import starter_project
        project = starter_project(os.path.relpath(source, args.output.parent.resolve()),
                                  info["duration"], args.preset)
        with args.output.open("x", encoding="utf-8") as out:
            out.write(json.dumps(project, indent=2) + "\n")
        return {"project": str(args.output.resolve()), "media": info}

    if args.command == "reframe":
        from .layout import reframe
        return reframe(args.project, args.output, args.layout, args.fit)
    project = load_project(args.project)
    if args.command == "check":
        media = probe(project["source"])
        validate_duration(project, media["duration"])
        return {"valid": True, "media": media, "project": project}
    suffix = ".png" if args.command == "frame" else (".mov" if args.alpha else ".mp4")
    if args.output.suffix.lower() != suffix:
        raise ValueError(f"{args.command} output must end in {suffix}")
    if args.output.resolve() in (args.project.resolve(), Path(project["source"]).resolve()):
        raise ValueError("output must be separate from the project and source")
    if args.command == "frame" and args.source:
        media = probe(project["source"])
        validate_duration(project, media["duration"])
        project = source_plate(project, media)
    return render(project, args.output, at=getattr(args, "at", None), alpha=args.alpha)


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        result = run(args)
    except (ValueError, OSError, RuntimeError, subprocess.SubprocessError, cv2.error) as error:
        print(json.dumps({"error": str(error)}), file=sys.stderr)
        return 1
    print(json.dumps(result))
    return 1 if args.command == "verify" and not result["passed"] else 0
