# Stillloom Video

An end-to-end open-source video editing toolkit for AI agents. Start with footage, a browser workflow or an empty canvas. Cut and join clips, animate layered artwork, mix a soundtrack, inspect individual frames and encode the result locally. Claude Code, Cursor, Codex and other agents can use the same files and commands.

[Watch Pull the Thread](https://github.com/stillloom/demo-video-toolkit/releases/download/v0.4.0/pull-the-thread.mp4) · [Watch the four-scene reel](https://github.com/stillloom/demo-video-toolkit/releases/download/v0.3.0/stillloom-reel.mp4) · [Rebuild the reel](examples/make_reel.py) · [Watch a narrated screen demo](examples/weekly-launch.mp4) · [Edit its timeline](examples/weekly-launch.json) · [See feature coverage](docs/coverage.md)

[![A screen recording pulled into a copper knot](launch/product-hunt/media/thread-poster.jpg)](https://github.com/stillloom/demo-video-toolkit/releases/download/v0.4.0/pull-the-thread.mp4)

For a first render, run `stillloom-video start` to list runnable workflows. For example, `stillloom-video start effect -o my-edit` copies the footage, editable Python effect, soundtrack and recipe. Execute the returned `cli` argument list or the `mcp` tool call. To use your own recording, append `--bind footage=/path/to/recording.mp4` to the effect command or set `bindings.footage` in the MCP arguments.

## Choose how to author

| Starting point | What the agent controls |
|---|---|
| [Editable JSON composition](docs/composition.md) | Ordered layers, graphics, text, stills, clips and keyframed transforms on an empty canvas. |
| [Python frame function](docs/programs.md) | Supply every RGB or RGBA pixel, the frame clock, soundtrack and codec settings. Return Pillow images or NumPy arrays. |
| [HTML, CSS and JavaScript](docs/html.md) | Render a local page on the video clock. Animate DOM, SVG, canvas or WebGL and inspect any frame. |
| [FFmpeg graph](docs/graphs.md) | Connect the installed video and audio filters directly. Map streams, grade, key, composite, generate sound, and select codecs and encoder options. |
| [Recorded scenes](docs/sequence.md) | Align camera angles on a shared cue, trim, reorder, speed up, hold and transition between clips. Apply the screen-demo camera and annotation tools where they fit. |
| [Multitrack soundtrack](docs/mixer.md) | Place recorded audio and generated sounds on the timeline. Mix, pan, loop and fade, then use the WAV in any composition. |

Create a working Python scene and render a frame before encoding the movie:

```sh
stillloom-video new python -o study.py
stillloom-video program study.py --at 1.5 -o preview.png
stillloom-video program study.py -o study.mp4
```

Use `stillloom-video guide` to list installed authoring references. `stillloom-video guide programs` returns the frame-function contract. Starter templates are ordinary files that agents can edit and version.

## Combine tools into your own workflow

```sh
stillloom-video operations
stillloom-video recipe examples/social.recipe.json -o campaign
```

The [Python clip API](docs/clips.md) turns an existing movie into a frame source. Trim it, retime it, transform its pixels with your own function, move a transparent layer over it, then join it with another clip. The [editable color wipe](examples/color_wipe.py) uses those building blocks.

The recipe connects six steps. One score feeds two compositions, the vertical layout feeds three destinations, and a final step inspects the Shorts export. Replace an input, stop at any step, or register your own Python operation. [Recipe format and extension example](docs/recipes.md)

## Deliver a horizontal film, vertical Short and square cut

```sh
stillloom-video deliver master.mp4 -o social
```

This creates five named MP4 files and a manifest covering Reels, TikTok, YouTube Shorts, horizontal YouTube and square feeds. Use a subject-focused crop on a finished movie, or rearrange individual layers on an editable vertical artboard. [Profiles, framing and safe-area previews](docs/social.md)

## Cut and join existing footage

```sh
stillloom-video cut recording.mp4 --from 2 --to 6 -o opening.mp4
stillloom-video join opening.mp4 result.mp4 --transition fade --duration .3 -o final.mp4
```

[Cut and join reference](docs/edit.md)

## Use with an agent

With uv, FFmpeg and ffprobe installed, add the plugin in Claude Code:

```text
/plugin marketplace add stillloom/demo-video-toolkit
/plugin install stillloom-video@stillloom
```

For a CLI or MCP client, install from a clone and start with the bundled scenario:

```sh
python -m pip install '.[capture,mcp]'
python -m playwright install chromium
stillloom-video launch examples/weekly-summary.capture.json --title "Weekly summary" -o demo
```

Open `demo/player/index.html` to watch. The folder also contains `launch.mp4`, `edit.json`, the original take, a storyboard and a verification report. For existing footage, use `--kind recording`. For an authored shot, use `--kind project`.

Try this brief with your agent:

> Record the weekly-summary flow. Show the button press, then move attention to the confirmation when it appears. Make a vertical cut where the whole confirmation is readable. Show me the frame at that moment and export both movies.

[Agent setup](docs/agents.md) · [Portable skill](skills/stillloom-video/SKILL.md) · [Implemented features and remaining gaps](docs/coverage.md)

## Build a launch video

| Step | Commands and examples |
|---|---|
| Get footage | [Script a browser take](docs/capture.md), [record a desktop](docs/desktop.md), or import a local movie with `init`. |
| Direct the viewer | [Keyframe the window, pan, zoom, magnify, move a cursor or follow a result](docs/camera.md). [Track a moving target on imported footage](docs/camera.md#track-a-target-in-imported-footage). [Add titles, captions and redactions](docs/overlays.md). |
| Edit and narrate | [Assemble multiple shots, trim, retime, hold and mix tracks](docs/sequence.md). Generate an offline voice with `narrate`, [composite a presenter](docs/presenter.md), or [build a rough cut from caption cues](docs/subtitles.md#cut-a-recording-by-caption). |
| Inspect and deliver | [Verify a movie against its project](docs/verify.md), [encode web formats](docs/export.md), or export transparent PNG and ProRes 4444 layers. `bundle` creates a self-hostable player. |

```sh
stillloom-video reframe examples/settings.json --layout portrait -o vertical.json
stillloom-video render vertical.json -o vertical.mp4
stillloom-video render examples/settings.json --alpha -o window.mov
stillloom-video bundle examples/settings-demo.mp4 --title "Weekly summary" \
  --chapters examples/chapters.json -o player
```

Serve the `player` directory on any static web host. Pass a WebVTT file with `--captions subtitles.vtt --language en` for selectable captions. For a single MP4 with a switchable text track, use [embed-captions](docs/subtitles.md#deliver-one-mp4-with-switchable-captions). Use the same chapter list to [embed seekable chapters in an MP4](docs/export.md#embed-seekable-chapters). Chapter timestamps are relative to the finished movie.

## Render the example

Install Python 3.10+ and put FFmpeg and ffprobe on your PATH. The FFmpeg build needs the libx264 encoder. From a clone of this repository:

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install .
stillloom-video check examples/settings.json
stillloom-video frame examples/settings.json --at 4.2 -o preview.png
stillloom-video render examples/settings.json -o demo.mp4
stillloom-video assemble examples/weekly-narrated.sequence.json -o launch.mp4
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

Choose `init --preset studio` for browser chrome, `--preset orbit` for a rotating device, or `--preset clean` for an unframed shot. All presets expand into editable project fields.

## Direct a shot

| Field | What it controls |
|---|---|
| `canvas` | Output width, height and fps; two background colors; window padding as a fraction of the shorter canvas dimension; corner radius in output pixels. The window keeps the source aspect ratio. |
| `flyIn` | Entrance start and duration in seconds, direction (`left`, `right`, `bottom`) and tilt in degrees. Omit for a stationary window. |
| `zooms` | For each time span, supply magnification and a normalized source center. The camera clamps at the edges. Ease controls the time spent entering and leaving the zoom. Use separate, non-overlapping spans. |
| `spotlights` | One or more normalized source rectangles `[left, top, width, height]`. Each has its own time span, outside dimming, feather width as a fraction of the shorter source dimension, and fade time. The aperture follows its content through the zoom and window transform. |

Times use seconds from the first displayed video frame. Coordinates start at the top left. A still preview samples frame `floor(seconds × output fps)`; the MP4 applies lossy compression to those composited frames. The renderer works offline after installation. Each shot references one recording. A sequence joins shots into a longer edit. Subtitle glyph coverage depends on the installed fonts.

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
