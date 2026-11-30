---
name: stillloom-video
description: Create and edit videos locally for an agent. Use for original motion graphics, layered compositions, audio mixing, FFmpeg graphs, screen demo capture, multi-clip editing, rendering, and visual inspection.
---

# Stillloom Demo Video Workflow

Produce deterministic, locally rendered product demos from existing screen recordings or scripted browser captures. Every timeline lives in plain JSON, and every edit can be verified pixel-by-pixel before encoding video.

## Choose an authoring surface

Read `stillloom-video guide` (or the MCP `guide` tool) for the installed reference. The `direction` guide covers shot selection, viewer attention, audio and reviewing the final cut. For an original animation choose layered JSON (`compose`), time-sampled HTML (`html`) or a Python frame function (`program`). Use `new composition|html|python|soundtrack -o FILE` for an editable starting point. Use `graph` when the edit needs a specific FFmpeg filter, stream map, mask or codec. Use `mix` to build a soundtrack. Inspect a preview at the intended reveal and render the final file with the same settings. The screen-specific workflow below also accepts the resulting clips.

## Prerequisites

- Python 3.10+ with `stillloom-video` installed (or run via `uvx`).
- `ffmpeg` (with `libx264`) and `ffprobe` on `PATH`.
- Optional extras:
  - `pip install '.[mcp]' from the toolkit checkout` for the local stdio MCP server (`stillloom-video-mcp`).
  - `pip install '.[capture]' from the toolkit checkout` and `python -m playwright install chromium` for scripted browser capture.

## Make a deliverable from one input

Use the `launch` tool or `stillloom-video launch <input> --kind scenario --title "Feature walkthrough" -o demo` to record and package a walkthrough. For a supplied movie set `--kind recording`. For an existing Stillloom project set `--kind project`. Choose `--layout portrait` when requested. The output includes an editable project, captured media, MP4, timestamped storyboard, sampled verification report and a self-hostable player. Review the outcome frame before giving the movie to the user.

## Choose MCP Tools or CLI

If the `stillloom-video` stdio MCP server is connected, prefer its tools (`probe`, `storyboard`, `check`, `frame`, `render`, `capture`, `assemble`): `storyboard` and `frame` return inline PNG images alongside JSON metadata so you can inspect framing directly.

Otherwise run the equivalent `stillloom-video` CLI subcommands. Every CLI command writes JSON to stdout and JSON errors to stderr with a nonzero exit code.

## Repeatable Launch Demo Workflow

### 1. Acquire or Inspect Raw Footage

Pick one starting path per shot:

- **Existing screen recording:** inspect media metadata and scan key moments with a contact sheet.
  - MCP: `probe(source="recording.mp4")` then `storyboard(source="recording.mp4", samples=9)`
  - CLI:
    ```sh
    stillloom-video probe recording.mp4
    stillloom-video storyboard recording.mp4 --samples 9 -o overview.png
    stillloom-video init recording.mp4 -o shot.json
    ```
- **Scripted browser scenario:** write a scenario JSON file and capture a repeatable take plus starter project into a working directory.
  - MCP: `capture(scenario="scenario.json", output_dir="takes/feature-a")`
  - CLI: `stillloom-video capture scenario.json -o takes/feature-a`
- **Desktop capture:** record a display for a fixed duration.
  - CLI: `stillloom-video record-desktop --duration 8 --fps 30 -o raw.mp4`

### 2. Locate Exact Timestamps and Normalized Coordinates

Uniform storyboard sampling can miss brief UI transitions. A click and its resulting toast, banner, or state change often happen at different times and on opposite sides of the viewport.

1. Read candidate timestamps from the storyboard output (`samples[].time` and `samples[].rect`).
2. Inspect full-resolution unedited source frames at those timestamps on the project's output clock:
   - MCP: `frame(project="shot.json", at=1.6, source=true)`
   - CLI: `stillloom-video frame shot.json --source --at 1.6 -o source-1.6.png`
3. Convert pixel locations in the source frame to normalized `[0, 1]` coordinates (origin at top-left):
   - Zoom center `[x / width, y / height]`
   - Spotlight rect `[left / width, top / height, box_width / width, box_height / height]`

### 3. Direct the Shot in JSON

Edit `shot.json` directly. Keep `source` relative to the JSON file so projects stay portable across machines.

```json
{
  "version": 1,
  "source": "recording.mp4",
  "canvas": {
    "width": 1280,
    "height": 720,
    "fps": 30,
    "padding": 0.085,
    "radius": 18,
    "background": ["#233755", "#82b7ac"]
  },
  "flyIn": {"start": 0, "duration": 0.9, "from": "left", "tilt": 24},
  "zooms": [
    {"start": 1.2, "end": 3.2, "center": [0.84, 0.36], "scale": 1.65, "ease": 0.4},
    {"start": 3.2, "end": 5.8, "center": [0.21, 0.59], "scale": 1.4, "ease": 0.45}
  ],
  "spotlights": [
    {"start": 3.35, "end": 5.7, "rect": [0.042, 0.53, 0.28, 0.12], "dim": 0.6, "feather": 0.015, "ease": 0.25}
  ]
}
```

Key constraints:
- `canvas.width` and `canvas.height` must be even integers.
- `zooms` spans must not overlap, and `ease` must be at most half the span length.
- All cues (`flyIn`, `zooms`, `spotlights`, and any optional `overlays`) must finish within the source video duration.

### 4. Validate and Visually Verify Before Rendering

Always validate and inspect key frames before encoding an MP4:

1. Validate timeline and source bounds:
   - MCP: `check(project="shot.json")`
   - CLI: `stillloom-video check shot.json`
2. Preview the key beats (`flyIn` mid-entrance, peak zoom on the interaction, peak spotlight on the result, and final settle):
   - MCP: `frame(project="shot.json", at=0.45)`, `frame(project="shot.json", at=2.2)`, `frame(project="shot.json", at=4.2)`
   - CLI: `stillloom-video frame shot.json --at 4.2 -o preview-4.2.png`
3. If framing is off (for example, edge clamping shifted a zoom target or a spotlight clips a label), edit one cue in `shot.json` and re-check the exact same timestamp. Preview sampling uses `floor(seconds * fps)` deterministically.

### 5. Render Shots, Assemble Launch Movie, and Deliver

1. Render each approved shot:
   - MCP: `render(project="shot.json", output="renders/shot-1.mp4")`
   - CLI: `stillloom-video render shot.json -o renders/shot-1.mp4`
2. Verify the encoded movie matches the directed project:
   - CLI: `stillloom-video verify shot.json renders/shot-1.mp4 --samples 5`
3. For multi-shot launch videos (optionally with offline narration via `stillloom-video narrate script.txt -o voice.wav`), author a `sequence.json` and assemble the final movie:
   - MCP: `assemble(sequence="sequence.json", output="launch.mp4")`
   - CLI: `stillloom-video assemble sequence.json -o launch.mp4`
4. Optional delivery variants:
   - Aspect-ratio variants: `stillloom-video reframe shot.json --layout portrait -o shot-portrait.json` (also `square`, `landscape`)
   - Picture-in-picture presenter: `stillloom-video presenter launch.mp4 camera.mp4 --corner bottom-right -o launch-pip.mp4`
   - Web/social formats & poster frame: `stillloom-video export launch.mp4 --width 960 -o launch.gif` (supports `.mp4`, `.webm`, `.gif`, `.webp`, `.png`)

## Guardrails

- Never point `-o` / `output` at the source recording or project JSON file.
- Avoid machine-specific absolute paths inside tracked project, scenario, or sequence JSON files; use relative paths.
- Keep all work local: `stillloom-video-mcp` runs exclusively over local stdio with no remote server or upload.
- When revising a demo, reuse the saved take and adjust JSON cues instead of re-recording unless the product behavior itself changed.

## Portable Installation

Copy or symlink `skills/stillloom-video` into your agent's skills directory:

- Project-local (Claude Code): `.claude/skills/stillloom-video/`
- User-global (Claude Code): `~/.claude/skills/stillloom-video/`
- Cross-agent standard path: `~/.agents/skills/stillloom-video/`

For a multiformat brief, use `profiles` to find exact canvases. Use `reframe` for editable screen-demo shots, `adapt` for layered compositions (supply layer-ID overrides when the story changes position), and `deliver` for a batch from a finished master. Inspect a reveal or caption using `safe-area` before handing over the files. Read `guide social` for examples.

For a reusable multi-step edit, discover callable parameters with `operations`, connect inputs and outputs in a recipe, then use `plan_recipe` and `run_recipe`. Reuse intermediate files when a change affects only later steps. The local CLI has the same workflow under `recipe`. See `guide recipes`.
