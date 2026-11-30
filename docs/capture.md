# Browser Scenario Capture

`stillloom_video.capture.capture(scenario: Path, output: Path) -> dict` drives headless Chromium from a declarative JSON recipe, records a constant-FPS H.264 `source.mp4`, logs timestamped normalized element rectangles in `actions.json`, and compiles a validated Stillloom `project.json` with timed zooms and spotlights.

Recipes are strictly declarative: they support explicit browser actions and Playwright locators, and reject unknown keys, disallowed URL schemes, and arbitrary JavaScript evaluation.

## Prerequisites

- FFmpeg and `ffprobe` on `PATH` (with `libx264`).
- Optional Playwright Python package and Chromium browser binary. If Playwright is not installed, `stillloom_video.capture` still imports cleanly and raises a descriptive `RuntimeError` only when `capture()` is called.

```sh
python -m pip install "stillloom-video[capture]"
playwright install chromium
```

## Public API

```python
from pathlib import Path
from stillloom_video.capture import capture

summary = capture(
    Path("examples/weekly-summary.capture.json"),
    Path("takes/weekly-summary"),
)
```

`output` must point to a **new** directory. If `output` already exists (as a file, symlink, or directory), `capture()` raises `FileExistsError` without modifying it. If validation, browser automation, or video encoding fails, the temporary staging directory is removed and no partial `output` directory is created.

### Output directory layout

| File | Description |
|---|---|
| `source.mp4` | Constant-FPS H.264 (`yuv420p`) video recorded from headless Chromium at the scenario's viewport dimensions and `fps`. |
| `actions.json` | Timestamped normalized element rectangles (`[x, y, w, h]` in `[0, 1]`) for clicks, form/pointer steps, and explicit visible result selectors. |
| `project.json` | Validated Stillloom v1 project referencing `"source": "source.mp4"`, with `canvas`, optional `flyIn`, non-overlapping `zooms`, and `spotlights`. |

### Return value

`capture()` returns a JSON-serializable `dict`:

```json
{
  "output": "/abs/path/to/takes/weekly-summary",
  "source": "/abs/path/to/takes/weekly-summary/source.mp4",
  "actions": "/abs/path/to/takes/weekly-summary/actions.json",
  "project": "/abs/path/to/takes/weekly-summary/project.json",
  "media": {
    "width": 960,
    "height": 540,
    "duration": 4.933333333333334,
    "has_audio": false
  },
  "viewport": { "width": 960, "height": 540 },
  "action_count": 2,
  "zoom_count": 2,
  "spotlight_count": 1
}
```

## Capture Scenario Schema (Version 1)

JSON is parsed strictly: duplicate keys, non-finite numbers (`NaN`, `Infinity`), unknown keys, and booleans in numeric fields are rejected with `ValueError`.

### Top-level fields

| Field | Type | Required | Default | Description |
|---|---|---|---|---|
| `version` | integer | Yes | — | Must be `1`. |
| `url` | string | Yes | — | Target page: `http://` or `https://` URL, local file path (resolved relative to the scenario JSON file), or `file://` URI to an existing file. Disallowed schemes (`javascript:`, `data:`, `blob:`, `about:`, `ftp:`, etc.) are rejected. |
| `viewport` | object | No | `{"width": 1280, "height": 720}` | Browser viewport `{width, height}`. Both must be even integers in `[64, 7680]`. |
| `fps` | integer | No | `30` | Frame rate of `source.mp4` (and default `canvas.fps`), in `[1, 120]`. |
| `timeout` | number | No | `10.0` | Default timeout in seconds for navigation and selector waits, in `(0, 120]`. |
| `leadIn` | number | No | `0.5` | Initial hold in seconds after the page loads and before step 0 executes, in `[0, 30]`. |
| `tail` | number | No | `0.5` | Trailing hold in seconds after the final step completes, in `[0, 30]`. |
| `canvas` | object | No | Stillloom defaults | Stillloom `canvas` configuration (`width`, `height`, `fps`, `padding`, `background`, `radius`). Inherits scenario `fps` if `canvas.fps` is omitted. |
| `flyIn` | object or `null` | No | `{"start": 0, "duration": 0.85, "from": "left", "tilt": 24}` | Stillloom `flyIn` configuration, or `null` for a stationary window. Automatically clamped to fit within the recorded video duration. |
| `steps` | array | Yes | — | Non-empty ordered list of declarative step objects. |

### Declarative step actions

Every step requires `"action"` from this closed set. Arbitrary code execution or evaluation steps are not supported.

| Action | Required fields | Optional fields | Behavior & default effects |
|---|---|---|---|
| `click` | `selector` | `hold` (`0.5`), `timeout`, `zoom` (`true`), `spotlight` (`false`), `padding` (`0.01`) | Waits for element visibility, scrolls into view if needed, clips its bounding box to the viewport, clicks it (targeting the visible clipped center when partially off-edge), records an action entry, and holds. Emits a zoom by default (`scale: 1.5`, `lead: 0.2`, `duration: 1.4`). |
| `result` | `selector` | `duration` (`2.0`), `timeout`, `zoom` (`true`), `spotlight` (`true`), `padding` (`0.014`), `scroll` (`false`) | Waits for an explicit result selector to become visible (supporting delayed UI updates), captures the visible frame, clips its bounding box to the viewport, records an action entry, and holds for `duration`. Emits a spotlight (`dim: 0.64`, `feather: 0.016`, `ease: 0.25`) and a zoom (`scale: 1.35`, `lead: 0.0`) by default. |
| `fill` | `selector`, `text` | `clear` (`true`), `hold` (`0.4`), `timeout`, `zoom` (`true`), `spotlight` (`false`), `padding` (`0.01`) | Waits for the input, measures and clips its rect, enters `text`, records an action entry, and holds. Emits a zoom by default. |
| `hover` | `selector` | `hold` (`0.5`), `timeout`, `zoom` (`false`), `spotlight` (`false`), `padding` (`0.01`) | Moves the pointer over the element, records an action entry, and holds. |
| `press` | `key` | `selector`, `hold` (`0.3`), `timeout`, `zoom` (`false`), `spotlight` (`false`), `padding` (`0.01`) | Presses a keyboard key globally or on `selector`. If `selector` is provided, records an action entry; `zoom` and `spotlight` require `selector`. |
| `wait` | `duration` | — | Pauses recording for `duration` seconds (`(0, 60]`). |
| `navigate` | `url` | `hold` (`0.5`), `timeout` | Navigates to another allowed `http://`, `https://`, `file://`, or local path URL and holds. |

Selectors use standard Playwright locator syntax (for example `role=button[name='Enable summary']`, `text=Weekly summary enabled`, `#enable`, `[data-testid='save']`).

### `zoom` and `spotlight` step options

Each interactive or `result` step accepts `false` (disable), `true` (enable with defaults), or an object:

- **`zoom` object** (all fields optional):
  - `scale`: number in `[1.0, 8.0]`
  - `ease`: number in `[0, 60]` (clamped to `<= (end - start) / 2` in `project.json`)
  - `lead`: number in `[0, 10]` (seconds before the action timestamp to start zooming in)
  - `duration`: number in `(0, 60]` (overrides default zoom span)
- **`spotlight` object** (all fields optional):
  - `dim`: number in `[0.0, 1.0]`
  - `feather`: number in `[0.0, 1.0]`
  - `ease`: number in `[0, 60]` (clamped to `<= (end - start) / 2` in `project.json`)
  - `duration`: number in `(0, 60]` (overrides step hold/result duration)

`padding` expands the spotlight rectangle outward by `padding * min(viewport.width, viewport.height)` pixels on each side before clipping to `[0, 1]^2`.

## Viewport Clipping & Timing Guarantees

### Viewport clipping

1. Element bounding boxes are clipped against `[0, viewport.width] × [0, viewport.height]`.
2. Partially off-edge elements are retained with `"clipped": true`, normalized coordinates strictly satisfying `0 <= x <= 1`, `0 <= y <= 1`, `0 < w <= 1`, `0 < h <= 1`, `x + w <= 1`, and `y + h <= 1`. Clicks and hovers on clipped elements target the visible clipped center inside the viewport.
3. Elements completely outside the viewport or with zero visible area fail cleanly with `ValueError`.

### Timing and Stillloom validation

1. Recording begins after initial page load with a baseline screenshot anchored at `t = 0.0`, so `source.mp4` has no blank startup frames and exact constant FPS.
2. For `result` steps, the action timestamp is aligned so `floor(time * fps)` samples a frame where the result selector is already visible.
3. Overlapping zoom proposals from consecutive steps are automatically trimmed in chronological order so `zooms[i].end <= zooms[i+1].start` (handing off cleanly from a click zoom to a result zoom). Degenerate spans are dropped, `flyIn` and all effects are clamped within the probed `source.mp4` duration, and every `ease` is clamped to `<= span / 2`.
4. Before publishing `output`, `capture()` validates `project.json` with `stillloom_video.project.load_project` and `validate_duration` against the probed `source.mp4`.

## `actions.json` Schema

```json
{
  "version": 1,
  "scenario": "weekly-summary.capture.json",
  "url": "file:///.../research/fixture/settings.html",
  "source": "source.mp4",
  "viewport": { "width": 960, "height": 540 },
  "fps": 30,
  "duration": 4.933333333333334,
  "actions": [
    {
      "index": 0,
      "action": "click",
      "selector": "role=button[name='Enable summary']",
      "time": 1.0977,
      "end": 1.3851,
      "rect": [0.747705, 0.31114, 0.176253, 0.08831],
      "center": [0.835831, 0.355295],
      "clipped": false
    },
    {
      "index": 1,
      "action": "result",
      "selector": "text=Weekly summary enabled",
      "time": 2.2,
      "end": 4.4051,
      "rect": [0.05, 0.546354, 0.261621, 0.092766],
      "center": [0.18081, 0.592737],
      "clipped": false
    }
  ]
}
```

## Example Recipe

See [`examples/weekly-summary.capture.json`](../examples/weekly-summary.capture.json), which references the local settings fixture at [`research/fixture/settings.html`](../research/fixture/settings.html), clicks **Enable summary** on the right, waits for the delayed **Weekly summary enabled** confirmation on the left, and generates a ready-to-render Stillloom project.

## Clean Failure Behavior

| Condition | Exception | Side effects |
|---|---|---|
| `output` already exists | `FileExistsError` | Existing file/directory untouched |
| Invalid scenario JSON, unknown key, disallowed URL scheme, or offscreen element | `ValueError` | No `output` directory created |
| Missing scenario file or local HTML fixture | `FileNotFoundError` | No `output` directory created |
| Playwright not installed, Chromium missing, HTTP 4xx/5xx, selector timeout, or FFmpeg failure | `RuntimeError` | Browser closed, temp staging directory removed, no `output` directory created |
