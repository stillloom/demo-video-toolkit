"""Command-line interface for agents and local use."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import cv2

from .profiles import PROFILES
from .media import probe, render
from .storyboard import storyboard
from .project import load_project, source_plate, validate_duration


def parser():
    cli = argparse.ArgumentParser(
        prog="stillloom-video",
        description="Create, edit, inspect and deliver local video. Results are JSON.",
    )
    from importlib.metadata import version
    cli.add_argument("--version", action="version", version=version("stillloom-video"))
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
    delivery.add_argument("--profile", choices=tuple(PROFILES))
    delivery.add_argument("--height", type=int)
    adapt = commands.add_parser("adapt", help="Create an editable composition for another canvas")
    adapt.add_argument("composition", type=Path)
    adapt.add_argument("--profile", choices=tuple(PROFILES))
    adapt.add_argument("--width", type=int)
    adapt.add_argument("--height", type=int)
    adapt.add_argument("--overrides", type=Path, help="JSON patches keyed by layer ID")
    adapt.add_argument("-o", "--output", required=True, type=Path)
    commands.add_parser("profiles", help="List social and custom delivery canvas options")
    batch = commands.add_parser("deliver", help="Export a set of social MP4s and a manifest")
    batch.add_argument("source", type=Path)
    batch.add_argument("--profiles", dest="targets", nargs="+", choices=tuple(PROFILES))
    batch.add_argument("--fps", type=int)
    batch.add_argument("--variant", action="append", default=[], metavar="PROFILE=FILE",
                       help="Use an independently directed master for this profile (repeatable)")
    for sub in (delivery, batch):
        sub.add_argument("--fit", choices=("contain", "cover"), default="contain")
        sub.add_argument("--focus", nargs=2, type=float, default=(.5, .5), metavar=("X", "Y"))
        sub.add_argument("--background", default="#101218")
    safe = commands.add_parser("safe-area", help="Preview a movie or PNG with adjustable title-safe margins")
    safe.add_argument("source", type=Path)
    safe.add_argument("--at", type=float, default=0)
    safe.add_argument("--margins", type=float, nargs=4, default=(.07, .12, .15, .22),
                      metavar=("LEFT", "TOP", "RIGHT", "BOTTOM"))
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
    variant.add_argument("--layout", "--profile", choices=tuple(PROFILES))
    variant.add_argument("--width", type=int)
    variant.add_argument("--height", type=int)
    variant.add_argument("--fit", default="focus", choices=("focus", "cover", "contain"),
                         help="focus reserves room for spotlight targets (default)")
    voice = commands.add_parser("narrate", help="Synthesize an offline voice-over WAV from a UTF-8 script")
    voice.add_argument("script", type=Path)
    voice.add_argument("--voice")
    voice.add_argument("--rate", type=int, default=170, help="Words per minute")
    subtitles = commands.add_parser("import-subtitles", help="Add SRT or WebVTT cues to a copy of a project")
    subtitles.add_argument("project", type=Path)
    subtitles.add_argument("captions", type=Path)
    embed = commands.add_parser("embed-captions", help="Package a movie and switchable SRT or WebVTT captions in an MP4")
    embed.add_argument("source", type=Path)
    embed.add_argument("captions", type=Path)
    embed.add_argument("--language", default="eng", help="Three-letter MP4 language code (default: eng)")
    embed_ch = commands.add_parser("embed-chapters", help="Embed seekable MP4 chapter markers from a JSON chapter list")
    embed_ch.add_argument("source", type=Path)
    embed_ch.add_argument("chapters", type=Path)
    cue_cut = commands.add_parser("select-cues", help="Build an editable sequence from ordered SRT or WebVTT cue numbers")
    cue_cut.add_argument("source", type=Path)
    cue_cut.add_argument("captions", type=Path)
    cue_cut.add_argument("--cues", type=int, nargs="+", required=True, metavar="CUE",
                         help="1-based caption cue numbers in playback order")
    sync = commands.add_parser("sync-cameras", help="Align camera takes on a shared cue and emit an editable sequence")
    sync.add_argument("--camera", dest="cameras", action="append", required=True, metavar="NAME=PATH@CUE",
                      help="Camera take and shared cue timestamp in seconds (repeat for each camera)")
    sync.add_argument("--switch", dest="switches", action="append", default=None, metavar="CAMERA@SECONDS",
                      help="Angle switch on the synced overlap clock (repeatable)")
    sync.add_argument("--start", type=float, default=0.0, metavar="SECONDS",
                      help="Start of synced window on the overlap clock (default 0)")
    sync.add_argument("--end", type=float, metavar="SECONDS",
                      help="End of synced window on the overlap clock (default common overlap end)")
    sync.add_argument("--audio", metavar="CAMERA",
                      help="Keep continuous audio from one named camera across all switches")
    sync.add_argument("--width", type=int)
    sync.add_argument("--height", type=int)
    sync.add_argument("--fps", type=int)
    sync.add_argument("--fit", choices=("contain", "cover"), default="contain")
    sync.add_argument("--background", default="#000000")
    track = commands.add_parser("track-target", help="Follow a source rectangle and write an editable spotlight project")
    track.add_argument("source", type=Path)
    track.add_argument("--rect", type=float, nargs=4, required=True, metavar=("X", "Y", "W", "H"),
                       help="Normalized rectangle on the first tracked frame")
    track.add_argument("--start", type=float, default=0.0)
    track.add_argument("--end", type=float)
    speech = commands.add_parser("transcribe", help="Generate timed subtitles with local Whisper")
    speech.add_argument("source", type=Path)
    speech.add_argument("--model", default="tiny")
    speech.add_argument("--language")
    compare = commands.add_parser("compare", help="Compare a reference image to an exact displayed movie frame")
    compare.add_argument("reference", type=Path)
    compare.add_argument("movie", type=Path)
    compare.add_argument("--frame", type=int, default=0)
    compare.add_argument("--matte", default="#000000")
    analyze = commands.add_parser("analyze", help="Find visual shot changes and optionally write an editable cut list")
    analyze.add_argument("source", type=Path)
    analyze.add_argument("--threshold", type=float, default=.3)
    analyze.add_argument("--min-length", type=float, default=.4)
    analyze.add_argument("-o", "--output", type=Path)
    trim = commands.add_parser("cut", help="Cut out a time range and optionally change speed or hold the last frame")
    trim.add_argument("source", type=Path)
    trim.add_argument("--from", dest="start", type=float, default=0)
    trim.add_argument("--to", dest="end", type=float)
    trim.add_argument("--speed", type=float, default=1)
    trim.add_argument("--hold", type=float, default=0)
    join = commands.add_parser("join", help="Join clips or projects in order with optional transitions")
    join.add_argument("sources", nargs="+", type=Path)
    join.add_argument("--transition", default="cut")
    join.add_argument("--duration", type=float, default=.4)
    for edit in (trim, join):
        edit.add_argument("-o", "--output", required=True, type=Path)
        edit.add_argument("--fps", type=int)
    graph = commands.add_parser("graph", help="Run an authored FFmpeg video and audio filter graph")
    graph.add_argument("project", type=Path)
    graph.add_argument("-o", "--output", required=True, type=Path)
    mixer = commands.add_parser("mix", help="Mix and synthesize a multitrack soundtrack")
    mixer.add_argument("project", type=Path)
    mixer.add_argument("-o", "--output", required=True, type=Path)
    for command, summary in (("clean-audio", "Denoise and level a soundtrack"),
                             ("cut-silence", "Convert long pauses to an editable cut list")):
        audio_command = commands.add_parser(command, help=summary)
        audio_command.add_argument("source", type=Path)
        audio_command.add_argument("-o", "--output", required=True, type=Path)
        if command == "cut-silence":
            audio_command.add_argument("--threshold", type=float, default=-38)
            audio_command.add_argument("--gap", type=float, default=.8)
            audio_command.add_argument("--padding", type=float, default=.16)
    starter = commands.add_parser("start", help="List workflows or copy a runnable editing workspace")
    starter.add_argument("starter", nargs="?")
    starter.add_argument("-o", "--output", type=Path)
    commands.add_parser("operations", help="Discover composable recipe operations and their parameters")
    recipe = commands.add_parser("recipe", help="Plan, preview or run a reusable editing workflow")
    recipe.add_argument("recipe", type=Path)
    recipe.add_argument("--plan", action="store_true")
    recipe.add_argument("--until", help="Render through a named step for inspection")
    recipe.add_argument("--frame", metavar="STEP", help="Preview one PNG frame from a named step")
    recipe.add_argument("--at", type=float, metavar="SECONDS", help="Timestamp in seconds for --frame")
    recipe.add_argument("--bind", action="append", default=[], metavar="INPUT=PATH")
    recipe.add_argument("-o", "--output", type=Path)
    reference = commands.add_parser("guide", help="List installed authoring guides or read one as Markdown")
    reference.add_argument("topic", nargs="?")
    new = commands.add_parser("new", help="Write an editable, standalone starter scene")
    new.add_argument("template", choices=("python", "html", "composition", "soundtrack", "graph", "recipe"))
    new.add_argument("-o", "--output", type=Path, required=True)
    for name, help_text in (("program", "Render frames from a local Python authoring program"),
                            ("compose", "Render a layered JSON composition from an empty canvas")):
        sub = commands.add_parser(name, help=help_text)
        sub.add_argument("input", type=Path)
        sub.add_argument("-o", "--output", type=Path, required=True)
        sub.add_argument("--audio", type=Path, help="Use this soundtrack for this render")
        if name == "program":
            sub.add_argument("--params", type=Path, help="JSON object passed to the Python build(params) factory")
        sub.add_argument("--at", type=float, help="Render one PNG at this time in seconds")
    web = commands.add_parser("html", help="Render a local HTML/CSS/JavaScript scene in Chromium")
    web.add_argument("input", type=Path)
    web.add_argument("-o", "--output", type=Path, required=True)
    web.add_argument("--width", type=int, default=1280)
    web.add_argument("--height", type=int, default=720)
    web.add_argument("--fps", default="30", help="Frame rate, including fractions like 24000/1001")
    web.add_argument("--duration", type=float, required=True)
    web.add_argument("--at", type=float)
    web.add_argument("--audio", type=Path)
    launch = commands.add_parser("launch", help="Build an editable demo, verified movie, storyboard and player")
    launch.add_argument("input", type=Path)
    launch.add_argument("--kind", choices=("scenario", "project", "recording"), default="scenario")
    launch.add_argument("--title", required=True)
    launch.add_argument("--layout", "--profile", choices=tuple(PROFILES), default="landscape")
    player = commands.add_parser("bundle", help="Build a self-hostable player with chapters and captions")
    player.add_argument("source", type=Path)
    player.add_argument("--title", required=True)
    player.add_argument("--chapters", type=Path)
    player.add_argument("--captions", type=Path)
    player.add_argument("--language", default="en")
    for sub in (capture, desktop, sequence, delivery, batch, safe, presenter, variant, voice, subtitles, embed, embed_ch, cue_cut, sync, track, speech, player, launch):
        sub.add_argument("-o", "--output", required=True, type=Path)
    return cli


def run(args):
    if args.command == "start":
        from .starters import start
        return start(args.starter, args.output)
    if args.command == "operations":
        from .recipe import operations
        return operations()
    if args.command == "recipe":
        from .recipe import plan_recipe, recipe_frame, run_recipe
        bindings = {}
        for item in args.bind:
            name, separator, path = item.partition("=")
            if not name or not separator or not path or name in bindings:
                raise ValueError("each --bind needs one distinct INPUT=PATH")
            bindings[name] = path
        if args.plan:
            if args.frame is not None or args.at is not None or args.until is not None or args.output is not None:
                raise ValueError("--plan cannot be combined with --frame, --at, --until, or -o/--output")
            return plan_recipe(args.recipe, bindings)
        if args.frame is not None:
            if args.until is not None:
                raise ValueError("--frame cannot be combined with --until")
            if args.at is None:
                raise ValueError("--frame requires --at SECONDS")
            if args.output is None:
                raise ValueError("--frame requires -o/--output PNG")
            return recipe_frame(args.recipe, args.frame, args.at, args.output, bindings)
        if args.at is not None:
            raise ValueError("--at requires --frame STEP")
        if args.output is None:
            raise ValueError("recipe needs an output directory or --plan")
        return run_recipe(args.recipe, args.output, bindings, until=args.until)
    if args.command == "adapt":
        from .artboard import adapt
        return adapt(args.composition, args.output, args.profile, args.width, args.height, args.overrides)
    if args.command == "profiles":
        from .profiles import profiles
        return profiles()
    if args.command == "deliver":
        from .delivery import deliver
        sources = {}
        for entry in args.variant:
            name, separator, file = entry.partition("=")
            if not separator or not file or name in sources:
                raise ValueError("each --variant needs one distinct PROFILE=FILE")
            sources[name] = file
        return deliver(args.source, args.output, args.targets, fit=args.fit, focus=tuple(args.focus),
                       background=args.background, fps=args.fps, sources=sources)
    if args.command == "safe-area":
        from .safe_area import safe_area
        return safe_area(args.source, args.output, args.at, tuple(args.margins))
    if args.command == "compare":
        from .compare import compare
        return compare(args.reference, args.movie, args.frame, args.matte)
    if args.command == "analyze":
        from .analyze import analyze, analysis_sequence
        report = analyze(args.source, args.threshold, args.min_length)
        return analysis_sequence(report, args.output) if args.output else report
    if args.command == "cut":
        from .edit import cut
        return cut(args.source, args.output, args.start, args.end, args.speed, args.hold, args.fps)
    if args.command == "join":
        from .edit import join
        return join(args.sources, args.output, args.transition, args.duration, args.fps)
    if args.command == "graph":
        from .graph import render_graph
        return render_graph(args.project, args.output)
    if args.command == "mix":
        from .mixer import mix_audio
        return mix_audio(args.project, args.output)
    if args.command in ("clean-audio", "cut-silence"):
        from .audio import clean_audio, cut_silence
        if args.command == "clean-audio":
            return clean_audio(args.source, args.output)
        return cut_silence(args.source, args.output, args.threshold, args.gap, args.padding)
    if args.command == "guide":
        from .library import guide
        return guide(args.topic)
    if args.command == "new":
        from .library import new_scene
        return new_scene(args.template, args.output)
    if args.command == "program":
        from .frames import render_program
        params = json.loads(args.params.read_text("utf-8")) if args.params else None
        return render_program(args.input, args.output, args.at, audio=args.audio, params=params)
    if args.command == "compose":
        from .frames import compose
        return compose(args.input, args.output, args.at, audio=args.audio)
    if args.command == "html":
        from .frames import render_html
        return render_html(args.input, args.output, args.width, args.height, args.fps,
                           args.duration, args.at, args.audio)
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
        return export_video(args.source, args.output, args.width, args.fps, profile=args.profile,
                            height=args.height, fit=args.fit, focus=tuple(args.focus), background=args.background)
    if args.command == "presenter":
        from .presenter import presenter
        return presenter(args.source, args.camera, args.output, args.corner, args.size, args.shape, args.audio)
    if args.command == "verify":
        from .verify import verify
        return verify(args.project, args.movie, args.samples)
    if args.command == "track-target":
        from .tracking import track_target
        return track_target(args.source, args.output, args.rect, start=args.start, end=args.end)
    if args.command == "import-subtitles":
        from .subtitles import import_subtitles
        return import_subtitles(args.project, args.captions, args.output)
    if args.command == "embed-captions":
        from .export import embed_captions
        return embed_captions(args.source, args.captions, args.output, args.language)
    if args.command == "embed-chapters":
        from .export import embed_chapters
        return embed_chapters(args.source, args.chapters, args.output)
    if args.command == "select-cues":
        from .subtitles import select_cues
        return select_cues(args.source, args.captions, args.output, args.cues)
    if args.command == "sync-cameras":
        from .sync import sync_cameras
        cameras = []
        for entry in args.cameras:
            name, eq, rest = entry.partition("=")
            source, at, cue_text = rest.rpartition("@")
            if not name.strip() or not eq or not source.strip() or not at or not cue_text.strip():
                raise ValueError("each --camera needs NAME=PATH@CUE (for example wide=clip.mp4@2.4)")
            try:
                cue = float(cue_text)
            except ValueError as exc:
                raise ValueError(f"invalid cue timestamp in --camera {entry!r}: expected seconds") from exc
            cameras.append({"name": name.strip(), "source": source.strip(), "cue": cue})
        switches = None
        if args.switches is not None:
            switches = []
            for entry in args.switches:
                camera, at, time_text = entry.rpartition("@")
                if not camera.strip() or not at or not time_text.strip():
                    raise ValueError("each --switch needs CAMERA@SECONDS (for example detail@1.1)")
                try:
                    switch_at = float(time_text)
                except ValueError as exc:
                    raise ValueError(f"invalid switch timestamp in --switch {entry!r}: expected seconds") from exc
                switches.append({"camera": camera.strip(), "at": switch_at})
        return sync_cameras(
            cameras,
            args.output,
            switches=switches,
            start=args.start,
            end=args.end,
            audio=args.audio,
            width=args.width,
            height=args.height,
            fps=args.fps,
            fit=args.fit,
            background=args.background,
        )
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
        return reframe(args.project, args.output, args.layout, args.fit, width=args.width, height=args.height)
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
    return 1 if args.command in ("verify", "compare") and not result["passed"] else 0
