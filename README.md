# Stillloom Demo Video Toolkit

Turn an existing screen recording into a product demo with a JSON timeline. The local renderer flies a rounded window onto a gradient canvas, zooms to a source coordinate and spotlights a result while the footage keeps playing. An agent can inspect a PNG at any timestamp, change one cue and render the same shot again.

[Watch the six-second example](examples/settings-demo.mp4) · [Read its timeline](examples/settings.json) · [Explore the 233-entry research atlas](research/index.md)

## Render the example

Install Python 3.10+ and put FFmpeg and ffprobe on your PATH. The FFmpeg build needs the libx264 encoder. From a clone of this repository:

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install .
stillloom-video check examples/settings.json
stillloom-video frame examples/settings.json --at 4.2 -o preview.png
stillloom-video render examples/settings.json -o demo.mp4
```

With uv and FFmpeg already installed, an agent can run the CLI directly from GitHub against a local recording:

```sh
uvx --from git+https://github.com/stillloom/demo-video-toolkit.git stillloom-video init recording.mp4 -o edit.json
```

The example footage contains three states captured from the [settings fixture](research/fixture/settings.html). The button changes on the right and a confirmation appears on the left. The timeline directs attention to each in turn. To use your own footage:

```sh
stillloom-video storyboard recording.mp4 --samples 9 -o overview.png
stillloom-video probe recording.mp4
stillloom-video init recording.mp4 -o edit.json
stillloom-video frame edit.json --source --at 0 -o source.png
```

Start with the storyboard to find candidate moments, then inspect a full-resolution source PNG. The storyboard command accepts a source recording or an exported movie. Its JSON reports timestamps and thumbnail rectangles in sheet pixels. Within each thumbnail, divide local x and y by its width and height to get normalized target coordinates. Uniform sampling can miss short interactions. For a box at pixel (100, 200) with size 300 × 80 in a 1000 × 800 source, enter `[0.1, 0.25, 0.3, 0.1]`. Edit the generated file, run `check`, and use `frame` to inspect the entrance, click and result before rendering. Commands return JSON. Runtime and validation failures write a JSON error to stderr and exit nonzero. Projects resolve the source path relative to the JSON file. MP4 output uses H.264 video and includes the first audio stream as AAC when present.

## Direct a shot

| Field | What it controls |
|---|---|
| `canvas` | Output width, height and fps; two background colors; window padding as a fraction of the shorter canvas dimension; corner radius in output pixels. The window keeps the source aspect ratio. |
| `flyIn` | Entrance start and duration in seconds, direction (`left`, `right`, `bottom`) and tilt in degrees. Omit for a stationary window. |
| `zooms` | For each time span, supply magnification and a normalized source center. The camera clamps at the edges. Ease controls the time spent entering and leaving the zoom. Use separate, non-overlapping spans. |
| `spotlights` | One or more normalized source rectangles `[left, top, width, height]`. Each has its own time span, outside dimming, feather width as a fraction of the shorter source dimension, and fade time. The aperture follows its content through the zoom and window transform. |

Times use seconds from the first displayed video frame. Coordinates start at the top left. A still preview samples frame `floor(seconds × output fps)`; the MP4 applies lossy compression to those composited frames. The renderer works offline after installation. Version 0.1 supports a single source recording and explicit timing and targets.

## Research atlas

| Question | Research |
|---|---|
| What do the commercial recorders and demo makers actually do? | [Market and visual reference studies](research/demo-video-tools.md) · [Specialist recorder census](research/recorder-long-tail.md) · [Browser, mobile and Linux storefronts](research/browser-mobile-linux.md) |
| What can I record, render, export and keep for free? | [Recorder and editor limits](research/recorder-limits.md) · [Hosted tour and tutorial limits](research/tour-and-tutorial-limits.md) · [Editing and sharing](research/editing-and-sharing.md) · [Launch and animation tools](research/launch-video-limits.md) |
| What can an agent use or build on today? | [Agent editing, capture and rendering interfaces](research/agent-tools.md) · [Free tools and pinned upstream licenses](research/free-and-open.md) |
| How do fly-ins and spotlights look frame by frame? | [Four commercial motion studies](research/fly-in-studies.md) · [Zoom and spotlight pixel measurements](research/demo-video-tools.md#visual-reference-studies) · [Effect controls and comparison cases](research/effects.md) |
| Where are the additional listings and prices? | [Storefront and repository discovery methods](research/storefront-discovery.md) · [271 App Store listings](research/apple-storefronts.json) · [104 GitHub repositories](research/github-discovery.json) |

## Two results that change what to build

**A click and its result can be far apart.** In our browser fixture, the click landed near x=802 and the confirmation appeared near x=48 after 650 ms. Screenplay could resolve both by name and spotlight the result. Changing the background reused the take and preserved the 211-frame timeline. Agents working from existing MP4s need a way to specify that same result with a time and rectangle. [Fixture, reproduction steps and measurements](research/fixture/README.md) · [Rendered reference video](research/fixture/screenplay-reference.mp4)

**Requested zoom can differ from rendered zoom.** OpenScreen imported the same MP4 and inferred zero automatic zooms without pointer telemetry. A manually placed 1.8× zoom measured 1.25× on the 540p source. On a doubled source it measured 1.80×. A frame-inspection tool lets an agent catch this before shipping a video. [Controlled import experiment](research/fixture/README.md#importing-the-rendered-mp4-into-a-second-editor)

The research is dated 30 November 2026. The reviewed profiles, storefront listings and repository leads overlap. The lists include free proprietary tools, paid plans, open-source projects and historical products with status notes. Unpublished limits remain marked unknown. [License](LICENSE)
