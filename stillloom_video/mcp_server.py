"""Local stdio MCP server for the Stillloom Demo Video Toolkit."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import tempfile
from typing import Any

from .media import probe as media_probe
from .media import render as media_render
from .project import load_project, source_plate, validate_duration
from .storyboard import storyboard as make_storyboard

try:
    from mcp.server.fastmcp import FastMCP, Image
    from mcp.types import TextContent

    HAS_MCP = True
except ImportError:  # pragma: no cover - optional extra
    FastMCP = None  # type: ignore[assignment]
    Image = None  # type: ignore[assignment]
    TextContent = None  # type: ignore[assignment]
    HAS_MCP = False

MCP_INSTALL_HINT = (
    "MCP support requires the optional 'mcp' extra. "
    "Install it with: pip install 'stillloom-video[mcp]'"
)

_SERVER_INSTRUCTIONS = (
    "Local Stillloom video editor. Call start() to discover runnable workflows; call start with a starter and a new output directory to get editable inputs and the next tool call. Use operations to build a custom recipe. "
    "Inspect recordings with probe and storyboard, validate JSON timelines with check, "
    "visually verify frames with frame (including source=True for normalized coordinate picking), "
    "capture scripted browser scenarios with capture, render shots with render, "
    "and assemble multi-shot launch movies with assemble."
)


def _ensure_mcp() -> None:
    if not HAS_MCP:
        raise RuntimeError(MCP_INSTALL_HINT)


def _validate_separate_output(output_path: Path, project_path: Path, source_path: str) -> None:
    if output_path.resolve() in (project_path.resolve(), Path(source_path).resolve()):
        raise ValueError("output must be separate from the project and source")


def _run_probe(source: str) -> dict[str, Any]:
    source_path = Path(source).resolve(strict=True)
    return media_probe(str(source_path))


def _run_check(project: str) -> dict[str, Any]:
    loaded = load_project(Path(project))
    media = media_probe(loaded["source"])
    validate_duration(loaded, media["duration"])
    return {"valid": True, "media": media, "project": loaded}


def _run_storyboard(source: str, output: str | None = None, samples: int = 9) -> tuple[dict[str, Any], bytes]:
    if output is not None:
        result = make_storyboard(Path(source), Path(output), samples)
        png_bytes = Path(result["output"]).read_bytes()
        return result, png_bytes

    with tempfile.TemporaryDirectory(prefix="stillloom-mcp-storyboard-") as tmpdir:
        tmp_path = Path(tmpdir) / "storyboard.png"
        result = make_storyboard(Path(source), tmp_path, samples)
        png_bytes = tmp_path.read_bytes()
    metadata = {k: v for k, v in result.items() if k != "output"}
    return metadata, png_bytes


def _run_frame(
    project: str,
    at: float,
    output: str | None = None,
    source: bool = False,
) -> tuple[dict[str, Any], bytes]:
    project_path = Path(project)
    loaded = load_project(project_path)
    if source:
        media = media_probe(loaded["source"])
        validate_duration(loaded, media["duration"])
        loaded = source_plate(loaded, media)

    if output is not None:
        output_path = Path(output)
        if output_path.suffix.lower() != ".png":
            raise ValueError("frame output must end in .png")
        _validate_separate_output(output_path, project_path, loaded["source"])
        result = media_render(loaded, output_path, at=at)
        png_bytes = Path(result["output"]).read_bytes()
        return result, png_bytes

    with tempfile.TemporaryDirectory(prefix="stillloom-mcp-frame-") as tmpdir:
        tmp_path = Path(tmpdir) / "frame.png"
        result = media_render(loaded, tmp_path, at=at)
        png_bytes = tmp_path.read_bytes()
    metadata = {k: v for k, v in result.items() if k != "output"}
    return metadata, png_bytes


def _run_render(project: str, output: str) -> dict[str, Any]:
    project_path = Path(project)
    output_path = Path(output)
    loaded = load_project(project_path)
    if output_path.suffix.lower() != ".mp4":
        raise ValueError("render output must end in .mp4")
    _validate_separate_output(output_path, project_path, loaded["source"])
    return media_render(loaded, output_path)


def _run_capture(scenario: str, output_dir: str) -> dict[str, Any]:
    try:
        from .capture import capture as run_capture
    except ModuleNotFoundError as exc:
        if exc.name == "stillloom_video.capture":
            raise RuntimeError("capture module is not available in this installation") from exc
        raise
    return run_capture(Path(scenario), Path(output_dir))


def _run_assemble(sequence: str, output: str) -> dict[str, Any]:
    try:
        from .sequence import assemble as run_assemble
    except ModuleNotFoundError as exc:
        if exc.name == "stillloom_video.sequence":
            raise RuntimeError("sequence assembly module is not available in this installation") from exc
        raise
    return run_assemble(Path(sequence), Path(output))


def create_server() -> Any:
    """Create and configure the local stdio FastMCP server."""
    _ensure_mcp()
    server = FastMCP(
        name="stillloom-video",
        instructions=_SERVER_INSTRUCTIONS,
        log_level="WARNING",
    )

    @server.tool(
        name="probe",
        description="Read display width, height, duration in seconds, and audio availability for a local media file.",
    )
    def probe(source: str) -> dict[str, Any]:
        return _run_probe(source)

    @server.tool(
        name="check",
        description="Validate a Stillloom JSON project file and check that all timeline effects fit the source duration.",
    )
    def check(project: str) -> dict[str, Any]:
        return _run_check(project)

    @server.tool(
        name="storyboard",
        description=(
            "Build a timestamped PNG contact sheet for a local recording or rendered movie. "
            "Returns JSON sample metadata and the PNG image; optionally saves the PNG to output."
        ),
        structured_output=False,
    )
    def storyboard(source: str, output: str | None = None, samples: int = 9) -> list[Any]:
        metadata, png_bytes = _run_storyboard(source, output=output, samples=samples)
        return [
            TextContent(type="text", text=json.dumps(metadata)),
            Image(data=png_bytes, format="png"),
        ]

    @server.tool(
        name="frame",
        description=(
            "Render a single PNG preview frame at timestamp `at` (seconds) from a Stillloom JSON project. "
            "Returns JSON frame metadata and real PNG image content. Set source=True to inspect the raw "
            "recording on the same output clock for picking normalized coordinates; optionally save to output."
        ),
        structured_output=False,
    )
    def frame(
        project: str,
        at: float,
        output: str | None = None,
        source: bool = False,
    ) -> list[Any]:
        metadata, png_bytes = _run_frame(project, at=at, output=output, source=source)
        return [
            TextContent(type="text", text=json.dumps(metadata)),
            Image(data=png_bytes, format="png"),
        ]

    @server.tool(
        name="render",
        description="Render a validated Stillloom JSON project to an H.264/AAC MP4 file at output.",
    )
    def render(project: str, output: str) -> dict[str, Any]:
        return _run_render(project, output)

    @server.tool(
        name="capture",
        description=(
            "Record a browser scenario JSON file into output_dir and generate an editable Stillloom project. "
            "Requires the optional Playwright capture extra."
        ),
    )
    def capture(scenario: str, output_dir: str) -> dict[str, Any]:
        return _run_capture(scenario, output_dir)

    @server.tool(
        name="assemble",
        description="Assemble a multi-shot sequence JSON file into a single launch movie at output.",
    )
    def assemble(sequence: str, output: str) -> dict[str, Any]:
        return _run_assemble(sequence, output)

    @server.tool(description="Capture or import a shot and produce an editable project, verified MP4, storyboard and web player.")
    def launch(input: Path, output: Path, title: str, kind: str = "scenario",
               layout: str = "landscape") -> dict:
        from .launch import launch as produce
        return produce(input, output, title, kind, layout)

    @server.tool(description="Check the movie's geometry, timing and sampled pixels against the project.")
    def verify(project: Path, movie: Path, samples: int = 5) -> dict:
        from .verify import verify as compare
        return compare(project, movie, samples)

    from .compare import compare
    server.add_tool(compare, description="Compare a reference PNG with an exact frame of any finished movie.")
    from .tracking import track_target
    server.add_tool(track_target, description="Follow a source rectangle and write editable spotlight keyframes.")
    from .analyze import analyze
    server.add_tool(analyze)
    from .edit import cut, join
    server.add_tool(cut)
    server.add_tool(join)
    from .graph import render_graph
    server.add_tool(render_graph, description="Apply a local FFmpeg filtergraph and encode its mapped output streams.")
    from .audio import clean_audio, cut_silence
    server.add_tool(clean_audio, description="Denoise and level a local soundtrack.")
    server.add_tool(cut_silence, description="Build an editable cut list from long quiet intervals.")
    @server.tool(description="Render a local HTML/CSS/JavaScript scene at the supplied frame rate.")
    def html(scene: Path, output: Path, width: int, height: int, duration: float,
             fps: float = 30, at: float | None = None, audio: Path | None = None) -> dict:
        from .frames import render_html
        return render_html(scene, output, width, height, fps, duration, at, audio)

    @server.tool(description="Render a layered audio project to a WAV soundtrack.")
    def mix(project: Path, output: Path) -> dict:
        from .mixer import mix_audio
        return mix_audio(project, output)

    from .library import guide, new_scene, read_document, save_document
    server.add_tool(read_document)
    server.add_tool(save_document)
    from .frames import compose
    server.add_tool(guide, description="List all authoring guides, or retrieve one as Markdown by topic.")
    server.add_tool(new_scene, description="Write an editable Python, HTML, composition JSON or soundtrack starter.")
    server.add_tool(compose, description="Render a general layered JSON composition or a preview frame at a timestamp.")
    @server.tool(structured_output=False, description="Inspect a layered composition frame as an inline straight-alpha PNG.")
    def compose_frame(project: Path, at: float) -> list[Any]:
        with tempfile.TemporaryDirectory(prefix="stillloom-preview-") as folder:
            image = Path(folder) / "frame.png"
            result = compose(project, image, at)
            result.pop("output", None)
            return [TextContent(type="text", text=json.dumps(result)),
                    Image(data=image.read_bytes(), format="png")]

    from .layout import reframe
    from .narration import narrate
    from .player import bundle
    from .doctor import doctor
    from .recipe import operations, plan_recipe
    from .starters import start
    server.add_tool(start)
    server.add_tool(operations)
    server.add_tool(plan_recipe)
    @server.tool(description="Run a local trusted edit recipe. Recipes can execute explicitly referenced Python programs and HTML.")
    def run_recipe(recipe: Path, output: Path, bindings: dict[str, str] | None = None,
                   until: str | None = None) -> dict:
        from .recipe import run_recipe as execute
        return execute(recipe, output, bindings, until=until)

    @server.tool(
        structured_output=False,
        description=(
            "Preview one fresh PNG frame at timestamp `at` (seconds) from a named recipe step "
            "(shot, compose, program, or html), computing only that step's transitive dependencies. "
            "Returns JSON frame metadata and inline PNG image content; optionally saves the PNG to output."
        ),
    )
    def recipe_frame(
        recipe: Path,
        step: str,
        at: float,
        bindings: dict[str, str] | None = None,
        output: Path | None = None,
    ) -> list[Any]:
        from .recipe import recipe_frame as preview_recipe_frame
        if output is not None:
            result = preview_recipe_frame(recipe, step, at, output, bindings)
            png_bytes = Path(result["output"]).read_bytes()
            return [
                TextContent(type="text", text=json.dumps(result)),
                Image(data=png_bytes, format="png"),
            ]
        with tempfile.TemporaryDirectory(prefix="stillloom-mcp-recipe-frame-") as folder:
            image = Path(folder) / "frame.png"
            result = preview_recipe_frame(recipe, step, at, image, bindings)
            png_bytes = image.read_bytes()
        metadata = {k: v for k, v in result.items() if k != "output"}
        return [
            TextContent(type="text", text=json.dumps(metadata)),
            Image(data=png_bytes, format="png"),
        ]
    from .profiles import profiles
    from .delivery import deliver
    @server.tool(description="Adapt an editable layered composition to a delivery profile with optional layer-specific overrides.")
    def adapt(composition: Path, output: Path, profile: str | None = None, width: int | None = None,
              height: int | None = None, overrides: Path | None = None) -> dict:
        from .artboard import adapt as adapt_layers
        return adapt_layers(composition, output, profile, width, height, overrides)
    server.add_tool(profiles)
    server.add_tool(deliver)
    @server.tool(structured_output=False, description="Inspect title-safe layout with editable left, top, right and bottom margins.")
    def safe_area(source: Path, at: float = 0, margins: tuple[float, float, float, float] = (.07, .12, .15, .22)) -> list[Any]:
        from .safe_area import safe_area as inspect_margins
        with tempfile.TemporaryDirectory(prefix="stillloom-guides-") as folder:
            png = Path(folder) / "review.png"
            result = inspect_margins(source, png, at, margins)
            result.pop("output", None)
            return [TextContent(type="text", text=json.dumps(result)), Image(data=png.read_bytes(), format="png")]
    from .export import embed_captions, embed_chapters, export_video
    from .presenter import presenter
    from .subtitles import import_subtitles, select_cues, transcribe
    from .sync import sync_cameras
    server.add_tool(embed_chapters, description="Embed an editable chapter list as native MP4 chapter markers.")
    server.add_tool(embed_captions, description="Package a movie with a switchable caption track for MP4 delivery.")
    server.add_tool(export_video, description="Encode a movie for delivery as MP4, WebM, GIF, animated WebP, or PNG.")
    server.add_tool(presenter, description="Composite a separate presenter video over the screen with optional audio ducking.")
    server.add_tool(import_subtitles, description="Turn SRT or WebVTT cues into editable captions in a new project.")
    server.add_tool(select_cues, description="Build an editable sequence JSON from ordered 1-based SRT or WebVTT cue numbers.")
    server.add_tool(sync_cameras, description="Align camera takes on a shared cue timestamp per camera and write an editable sequence JSON with angle switches.")
    server.add_tool(transcribe, description="Create timed subtitles locally using the optional speech extra. A named model may download on first use.")
    server.add_tool(doctor, description="Check locally installed rendering and speech tools.")
    server.add_tool(reframe, description="Create a new landscape, square or portrait project; focus fit reserves room for spotlight targets.")
    server.add_tool(narrate, description="Synthesize a local voice-over WAV from a text script.")
    server.add_tool(bundle, description="Build a self-hostable player directory with optional VTT captions and JSON chapters.")
    return server


def main(argv: list[str] | None = None) -> int:
    """Run the local Stillloom MCP server over stdio."""
    cli = argparse.ArgumentParser(
        prog="stillloom-video-mcp",
        description="Run the local stdio MCP server for Stillloom Demo Video Toolkit.",
    )
    cli.parse_args(argv)
    if not HAS_MCP:
        print(json.dumps({"error": MCP_INSTALL_HINT}), file=sys.stderr)
        return 1
    create_server().run(transport="stdio")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
