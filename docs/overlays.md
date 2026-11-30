# Timed Overlays (`stillloom_video/overlays.py`)

Timed overlays let a Stillloom project layer captions, title cards, callouts, arrows, privacy redactions, and click ripples onto a recording using explicit normalized geometry and timestamps.

## Coordinate Spaces and Render Pipeline

Every overlay runs in one of two coordinate spaces (`"space"`):

- **`"source"`** — rendered by `draw_source(image, overlays, t)` **before** zoom, spotlights, rounded-window scaling, and 3D fly-in. Use this for layers that must stay locked to content in the recording (privacy redactions, click ripples, UI arrows, and UI callouts).
- **`"canvas"`** — rendered by `draw_canvas(image, overlays, t)` **after** camera transforms and fly-in. Use this for full-resolution frame graphics that should stay upright and stationary regardless of zoom or tilt (captions and title cards).

Every overlay type has a sensible default space and also accepts an explicit `"space": "source" | "canvas"` override. Within each space, active overlays are composited in list order.

## Timing and Coordinates

- **Coordinates** are normalized to `[0, 1]` from the top-left corner:
  - Point: `[x, y]` with `0 <= x <= 1`, `0 <= y <= 1`.
  - Rectangle: `[x, y, w, h]` with `0 <= x <= 1`, `0 <= y <= 1`, `w > 0`, `h > 0`, `x + w <= 1`, `y + h <= 1`.
  - Sizes, radii, thicknesses, and blur sigmas are normalized fractions of `min(width, height)` so overlays scale cleanly across landscape, portrait, and square renders.
- **Timing** uses seconds on the half-open interval `[start, end)` with `0 <= start < end`.
  - `ease` (where supported) smoothly fades an overlay in and out with a quintic smootherstep envelope and must satisfy `0 <= ease <= (end - start) / 2`.
  - At `t < start` or `t >= end` (including negative `t`), the overlay draws nothing.
- **Colors** are 6-digit hex strings (`"#rrggbb"`), normalized to lowercase.
- **Immutability**: `parse_overlays`, `draw_source`, and `draw_canvas` never mutate their input arrays, lists, or dicts. `draw_source` and `draw_canvas` always return a fresh `(H, W, 3)` `uint8` BGR `numpy.ndarray`.

## Python API

```python
from stillloom_video.overlays import parse_overlays, draw_source, draw_canvas

overlays = parse_overlays(raw_list)        # validates & returns JSON-serializable dicts
src_frame = draw_source(frame, overlays, t)
out_frame = draw_canvas(canvas, overlays, t)
```

- `parse_overlays(raw)` validates a JSON array (`list`) of overlay objects, rejects unknown keys, booleans for numbers, non-finite numbers, negative or out-of-frame geometry, and invalid spans, and returns a normalized, idempotent list of JSON-serializable dicts each containing explicit `type`, `space`, `start`, and `end`.
- `draw_source(image, overlays, t)` renders active `space == "source"` layers onto a copy of `image`.
- `draw_canvas(image, overlays, t)` renders active `space == "canvas"` layers onto a copy of `image`.

## Overlay Types

### 1. `caption` (default `space`: `"canvas"`)

Centered subtitle or lower-third pill with automatic word wrapping and frame-safe clamping. Optional `safeRect: [x, y, width, height]` confines the whole caption to a normalized region in its layer space, including its background.

| Field | Required | Default | Constraints |
|---|---|---|---|
| `type` | yes | — | `"caption"` |
| `start`, `end` | yes | — | `0 <= start < end` |
| `text` | yes | — | Non-empty string (supports `\n`) |
| `space` | no | `"canvas"` | `"canvas"` or `"source"` |
| `ease` | no | `min(0.2, span/2)` | `0 <= ease <= span / 2` |
| `position` | no | `"bottom"` | `"bottom"`, `"top"`, or `"center"` |
| `size` | no | `0.042` | `[0.015, 0.25]` of `min(W, H)` |
| `color` | no | `"#f8fafc"` | `#rrggbb` |
| `background` | no | `"#0f172a"` | `#rrggbb` |
| `opacity` | no | `0.86` | `[0, 1]` |
| `maxWidth` | no | `0.84` | `(0.1, 0.96]` of frame width |
| `align` | no | `"center"` | `"left"`, `"center"`, or `"right"` |

```json
{
  "type": "caption",
  "start": 1.0,
  "end": 3.5,
  "text": "Workspace changes sync in one click."
}
```

### 2. `title` (default `space`: `"canvas"`)

Full-frame slate (`rect` omitted or `null`) or bounded rounded title card (`rect` supplied) with bold headline and optional subtitle.

| Field | Required | Default | Constraints |
|---|---|---|---|
| `type` | yes | — | `"title"` |
| `start`, `end` | yes | — | `0 <= start < end` |
| `text` | yes | — | Non-empty headline string |
| `subtitle` | no | `null` | Non-empty string or `null` |
| `rect` | no | `null` | `[x, y, w, h]` inside `[0, 1]^2` or `null` (full frame) |
| `space` | no | `"canvas"` | `"canvas"` or `"source"` |
| `ease` | no | `min(0.3, span/2)` | `0 <= ease <= span / 2` |
| `size` | no | `0.075` | `[0.02, 0.30]` of `min(W, H)` |
| `color` | no | `"#f8fafc"` | `#rrggbb` |
| `background` | no | `"#0f172a"` | `#rrggbb` |
| `opacity` | no | `0.94` | `[0, 1]` |
| `align` | no | `"center"` | `"left"`, `"center"`, or `"right"` |

```json
{
  "type": "title",
  "start": 0.0,
  "end": 1.8,
  "text": "Settings Sync",
  "subtitle": "Automatic workspace backup"
}
```

### 3. `callout` (default `space`: `"source"`)

Annotated card with an accent border and an optional leader line and dot pointing to a target coordinate. Must specify **either** `at` (auto-sized pill clamped inside the frame) **or** `rect` (explicit bounding box), not both.

| Field | Required | Default | Constraints |
|---|---|---|---|
| `type` | yes | — | `"callout"` |
| `start`, `end` | yes | — | `0 <= start < end` |
| `text` | yes | — | Non-empty string |
| `at` / `rect` | exactly one | — | `at: [x, y]` or `rect: [x, y, w, h]` inside `[0, 1]^2` |
| `target` | no | `null` | `[tx, ty]` inside `[0, 1]^2` or `null` |
| `space` | no | `"source"` | `"source"` or `"canvas"` |
| `ease` | no | `min(0.2, span/2)` | `0 <= ease <= span / 2` |
| `size` | no | `0.036` | `[0.015, 0.20]` of `min(W, H)` |
| `color` | no | `"#f8fafc"` | `#rrggbb` |
| `background` | no | `"#111827"` | `#rrggbb` |
| `borderColor` | no | `"#38bdf8"` | `#rrggbb` |
| `opacity` | no | `0.92` | `[0, 1]` |
| `maxWidth` | no | `0.42` | `(0.1, 0.96]` (used with `at`) |
| `align` | no | `"left"` | `"left"`, `"center"`, or `"right"` |

```json
{
  "type": "callout",
  "start": 1.2,
  "end": 3.0,
  "text": "Save settings",
  "at": [0.62, 0.22],
  "target": [0.84, 0.36]
}
```

### 4. `arrow` (default `space`: `"source"`)

Anti-aliased straight or quadratic-curved pointer arrow with optional high-contrast outline casing.

| Field | Required | Default | Constraints |
|---|---|---|---|
| `type` | yes | — | `"arrow"` |
| `start`, `end` | yes | — | `0 <= start < end` |
| `from`, `to` | yes | — | `[x, y]` inside `[0, 1]^2`; must not be identical |
| `space` | no | `"source"` | `"source"` or `"canvas"` |
| `ease` | no | `min(0.2, span/2)` | `0 <= ease <= span / 2` |
| `color` | no | `"#f97316"` | `#rrggbb` |
| `outline` | no | `"#0f172a"` | `#rrggbb` or `null` |
| `thickness` | no | `0.008` | `(0, 0.08]` of `min(W, H)` |
| `headSize` | no | `0.032` | `(0, 0.25]` of `min(W, H)` |
| `curve` | no | `0.0` | `[-0.5, 0.5]` perpendicular bend |
| `opacity` | no | `1.0` | `[0, 1]` |

```json
{
  "type": "arrow",
  "start": 1.1,
  "end": 2.9,
  "from": [0.55, 0.26],
  "to": [0.80, 0.36],
  "curve": -0.18
}
```

### 5. `redaction` (default `space`: `"source"`)

Privacy mask over a normalized rectangle. Defaults to `"ease": 0.0` so sensitive pixels are fully covered on the first and last active frames without leaking through a fade.

| Field | Required | Default | Constraints |
|---|---|---|---|
| `type` | yes | — | `"redaction"` |
| `start`, `end` | yes | — | `0 <= start < end` |
| `rect` | yes | — | `[x, y, w, h]` inside `[0, 1]^2` |
| `mode` | no | `"blur"` | `"blur"` or `"solid"` |
| `color` | no | `"#0f172a"` | `#rrggbb` (used when `mode` is `"solid"`) |
| `blur` | no | `0.035` | `(0, 0.25]` Gaussian sigma fraction (used when `mode` is `"blur"`) |
| `radius` | no | `0.008` | `[0, 0.25]` corner radius fraction |
| `space` | no | `"source"` | `"source"` or `"canvas"` |
| `ease` | no | `0.0` | `0 <= ease <= span / 2` |

```json
{
  "type": "redaction",
  "start": 0.0,
  "end": 6.0,
  "rect": [0.05, 0.12, 0.28, 0.08],
  "mode": "blur",
  "blur": 0.04
}
```

### 6. `ripple` (default `space`: `"source"`)

Expanding concentric click-feedback rings with a brief center pulse over `[start, end)`.

| Field | Required | Default | Constraints |
|---|---|---|---|
| `type` | yes | — | `"ripple"` |
| `start`, `end` | yes | — | `0 <= start < end` |
| `at` | yes | — | `[x, y]` inside `[0, 1]^2` |
| `space` | no | `"source"` | `"source"` or `"canvas"` |
| `radius` | no | `0.065` | `(0, 0.5]` max radius fraction |
| `color` | no | `"#38bdf8"` | `#rrggbb` |
| `thickness` | no | `0.006` | `(0, 0.08]` stroke width fraction |
| `rings` | no | `2` | Integer in `[1, 4]` |
| `opacity` | no | `0.9` | `[0, 1]` |

```json
{
  "type": "ripple",
  "start": 2.1,
  "end": 2.75,
  "at": [0.84, 0.36],
  "rings": 2
}
```

## Text Rendering and International Characters

Text layout wraps on word boundaries, breaks long unbroken tokens (such as URLs or CJK sentences without spaces), and automatically shrinks text when needed to stay inside bounded `rect` cards or small frames.

Rendering selects the best available local rasterizer automatically:

1. **macOS CoreText** (`sys.platform == "darwin"`) — zero external dependencies, system UI regular/bold fonts with full OS-level Unicode script fallback (accented Latin, CJK, Cyrillic, Arabic, Devanagari, currency/punctuation).
2. **Pillow (`PIL.ImageFont`)** — when Pillow and a TrueType/OpenType system font are available on Linux/Windows/macOS.
3. **OpenCV Hershey fallback** — always available anywhere with `opencv-python-headless`; normalizes common punctuation and Latin diacritics via NFKD decomposition so accented text remains legible without TrueType fonts.
