# General JSON Composition (`stillloom_video/composition.py`)

`stillloom_video.composition` compiles an agent-authored JSON composition into a validated specification and a deterministic per-frame renderer — with no screen recording required. Compositions can combine geometric vector layers (`solid`, `rectangle`, `ellipse`), Unicode typography rendered through Pillow (`text`), alpha-transparent or opaque images (`image`), and trimmed/retimed video clips (`video`), plus one optional soundtrack file (`audio`).

Because `compile_composition()` produces straight-alpha RGBA frames directly in memory without running an FFmpeg encoder, the same engine powers both CLI and MCP rendering, frame previews, and transparent exports.

## Python API

```python
from pathlib import Path
from stillloom_video.composition import compile_composition, load_composition

# Validate JSON and referenced assets without holding runtime decoders.
spec = load_composition(Path("examples/composition.json"))

# Compile into (spec, renderer). Always close renderer in a finally block.
spec, renderer = compile_composition(Path("examples/composition.json"))
try:
    frame = renderer(0, 0.0)  # (height, width, 4) uint8 straight RGBA
finally:
    renderer.close()
```

### `compile_composition(path: Path) -> tuple[dict, CompositionRenderer]`

- **`spec`** is a JSON-serializable dictionary containing:
  - `version`: `1`
  - `width`: output canvas width in pixels (`int`)
  - `height`: output canvas height in pixels (`int`)
  - `fps`: frame rate (`int` when whole, `float` otherwise)
  - `duration`: total duration in seconds (`float`)
  - `frames`: `max(1, ceil(duration * fps - 1e-9))` (`int`)
  - `background`: normalized `[r, g, b, a]` list of four `0..255` integers
  - `canvas`: normalized canvas object (`width`, `height`, `fps`, `duration`, `background`)
  - `audio`: resolved absolute path string (`str`) if an audio file was specified, or `None`
  - `layers`: normalized list of layer specifications
- **`renderer(frame_index: int, time: float) -> numpy.ndarray`** returns a fresh C-contiguous `(height, width, 4)` `uint8` array in **straight RGBA** order (not premultiplied, not BGRA). Transparent pixels carry `[0, 0, 0, 0]`; semi-transparent pixels carry unpremultiplied `[R, G, B, A]`.
- **`renderer.close()`** is idempotent and releases any open video decoder processes and frame caches. `CompositionRenderer` also implements the context-manager protocol (`with renderer:`). Calling a renderer after `.close()` raises `RuntimeError`.

## Top-Level Schema

All relative paths (`audio`, `text.font`, `image.src`, `video.src`) resolve relative to the composition JSON file. Unknown keys, duplicate JSON keys, non-finite numbers (`NaN`, `Infinity`), and booleans in numeric fields are rejected.

```json
{
  "version": 1,
  "canvas": {
    "width": 1280,
    "height": 720,
    "fps": 30,
    "duration": 6.0,
    "background": "#090d1aff"
  },
  "audio": null,
  "layers": [
    {
      "id": "headline",
      "type": "text",
      "start": 0.0,
      "end": 6.0,
      "text": "Hello, world — 日本語",
      "fontSize": 64
    }
  ]
}
```

| Field | Required | Default | Description |
|---|---|---|---|
| `version` | Yes | — | Must be integer `1`. |
| `canvas` | Yes | — | Canvas geometry, frame rate, duration, and RGBA background. |
| `audio` | No | `null` | Optional path to a single local soundtrack file (validated via `ffprobe` for an audio stream with positive duration; resolved to an absolute string in `spec["audio"]`). |
| `layers` | Yes | — | Ordered JSON array of layer objects (may be empty `[]`). |

### `canvas`

| Field | Required | Default | Constraints |
|---|---|---|---|
| `width` | No | `1280` | Even integer in `16..7680`. |
| `height` | No | `720` | Even integer in `16..7680`. |
| `fps` | No | `30` | Finite number in `[1, 120]`. |
| `duration` | Yes | — | Finite number in `(0, 3600]` seconds. |
| `background` | No | `[0, 0, 0, 255]` | RGBA color. Use `[0, 0, 0, 0]` or `"#00000000"` for a transparent canvas. |

### RGBA Color Format

Every color field (`canvas.background`, `color`, `fill`, `stroke`, `background`) accepts:

- `"#RRGGBB"` — 6-digit hex (alpha defaults to `255`).
- `"#RRGGBBAA"` — 8-digit hex with alpha.
- `[r, g, b]` — three `0..255` integers (alpha defaults to `255`).
- `[r, g, b, a]` — four `0..255` integers.

All colors normalize to `[r, g, b, a]` in `spec`.

## Common Layer Properties

Every layer sits on the composition clock in canvas pixel coordinates (origin `(0, 0)` at top-left, `+x` right, `+y` down) and is active on the half-open interval `[start, end)`.

| Field | Default | Description |
|---|---|---|
| `type` | — (required) | One of `"solid"`, `"rectangle"`, `"ellipse"`, `"text"`, `"image"`, `"video"`. |
| `id` | omitted | Optional unique non-empty identifier string (no control characters). |
| `start` | `0.0` | Start time in seconds (`>= 0`). |
| `end` | `canvas.duration` | End time in seconds (`start < end <= canvas.duration`). |
| `z` | `0` | Finite z-index. Layers draw in ascending `(z, array_index)` order (higher `z` on top; ties keep array order). |
| `x`, `y` | `canvas.width / 2`, `canvas.height / 2` | Canvas pixel position of the layer's anchor point. |
| `anchor` | `[0.5, 0.5]` | Pivot in normalized layer coordinates `[ax, ay]`, or a preset string: `"center"`, `"top-left"`, `"top"`, `"top-right"`, `"left"`, `"right"`, `"bottom-left"`, `"bottom"`, `"bottom-right"`. |
| `scale` | `[1.0, 1.0]` | Uniform scale number or `[sx, sy]` in `[-100, 100]`. Mutually exclusive with `scaleX`/`scaleY`. Negative values mirror. |
| `scaleX`, `scaleY` | `1.0` | Per-axis scale in `[-100, 100]`. Mutually exclusive with `scale`. |
| `rotation` | `0.0` | Clockwise rotation in degrees around `anchor`. |
| `opacity` | `1.0` | Opacity multiplier in `[0.0, 1.0]`. |
| `clip` | `null` | Optional canvas-space clipping rectangle `[x, y, width, height]` or `{"x": x, "y": y, "width": w, "height": h, "radius": r}` (`width >= 0`, `height >= 0`, `radius >= 0`). Fractional or rounded clip edges are anti-aliased. |
| `keyframes` | `[]` | Optional ordered list of keyframe objects. |

Layers accept `blend` with `normal` (default), `multiply`, `screen`, `overlay`, `darken`, `lighten`, `difference`, `exclusion` or `add`. The mode affects the overlapping colors after transforms, opacity and clipping. Source-over alpha applies in every mode, including on a transparent canvas.

## Keyframes and Easing

Keyframes use composition-clock timestamps `at` within `[start, end]` in strictly increasing order. Each keyframe must animate at least one property (`x`, `y`, `scale`, `scaleX`, `scaleY`, `rotation`, `opacity`, `clip`, and `sourceTime` on `"video"` layers).

Each property forms its own sparse track across the keyframes that specify it:

- Before a property's first keyframe, its first keyframe value is held.
- After a property's last keyframe, its last keyframe value is held.
- Between consecutive keyframes `k[i]` and `k[i + 1]`, the segment interpolation is governed by `k[i].easing`:
  - **`"hold"`** — holds `k[i]`'s value on `[t_i, t_{i+1})` and steps cleanly at `t_{i+1}`.
  - **`"linear"`** (default) — linear interpolation `v0 + (v1 - v0) * u`.
  - **`"smooth"`** — cubic smoothstep `u * u * (3 - 2 * u)` with zero velocity at both endpoints.
  - **`[x1, y1, x2, y2]`** uses a cubic Bézier timing curve. Both x coordinates must be between 0 and 1. For example, `[0.16, 1, 0.3, 1]` accelerates quickly and settles gradually.

```json
"keyframes": [
  { "at": 0.2, "y": 420, "opacity": 0.0, "easing": "smooth" },
  { "at": 1.0, "y": 240, "opacity": 1.0, "easing": "hold" },
  { "at": 2.5, "y": 240, "opacity": 0.5 }
]
```

## Layer Types

### 1. `solid`

Solid RGBA fill rectangle. Defaults to the full canvas (`width = canvas.width`, `height = canvas.height`), centered at `(width/2, height/2)`.

| Field | Required | Default | Constraints |
|---|---|---|---|
| `color` | Yes | — | RGBA color. |
| `width` | No | `canvas.width` | `(0, 7680]` px. |
| `height` | No | `canvas.height` | `(0, 7680]` px. |

### 2. `rectangle`

Anti-aliased rectangle or rounded rectangle with optional fill and inward stroke. Must specify `fill` or a positive-width `stroke`.

| Field | Required | Default | Constraints |
|---|---|---|---|
| `width`, `height` | Yes | — | `(0, 7680]` px. |
| `fill` | No | `null` | RGBA color or `null`. |
| `stroke` | No | `null` | RGBA color or `null`. |
| `strokeWidth` | No | `2.0` if `stroke` else `0.0` | `>= 0` px. |
| `radius` | No | `0.0` | Corner radius `>= 0` px. |

### 3. `ellipse`

Anti-aliased ellipse or circle with optional fill and inward stroke. Must specify `fill` or a positive-width `stroke`.

| Field | Required | Default | Constraints |
|---|---|---|---|
| `width`, `height` | Yes | — | `(0, 7680]` px. |
| `fill` | No | `null` | RGBA color or `null`. |
| `stroke` | No | `null` | RGBA color or `null`. |
| `strokeWidth` | No | `2.0` if `stroke` else `0.0` | `>= 0` px. |

### 4. `text` (Unicode via Pillow)

Rasterizes Unicode text through Pillow (`PIL.ImageFont` / `PIL.ImageDraw`). Supports multi-line strings (`\n`), word wrapping with long-token/CJK line breaking, explicit TrueType/OpenType font paths, or automatic system font selection across `sans`, `serif`, and `mono` families (automatically switching to a wide-coverage Unicode font when non-Latin scripts appear unless an explicit `font` path is given).

| Field | Required | Default | Constraints |
|---|---|---|---|
| `text` | Yes | — | Non-empty string (no null bytes; `\r\n`/`\r` normalized to `\n`). |
| `fontSize` | No | `48.0` | `[4, 1000]` px. |
| `color` | No | `[255, 255, 255, 255]` | RGBA color. |
| `font` | No | `null` | Path to a local `.ttf`/`.otf`/`.ttc` file (validated at load time). |
| `family` | No | `"sans"` | `"sans"`, `"serif"`, or `"mono"` (used when `font` is `null`). |
| `weight` | No | `"regular"` | `"regular"` or `"bold"` (used when `font` is `null`). |
| `align` | No | `"left"` | `"left"`, `"center"`, or `"right"`. |
| `lineHeight` | No | `1.25` | `[0.5, 4.0]` multiplier of `fontSize`. |
| `maxWidth` | No | `null` | Wrapping width in px. When omitted and `width` is set, wraps to `width - 2 * padding[0]`. |
| `width`, `height` | No | `null` | Explicit box dimensions in px; when omitted, auto-sizes tightly to text + padding. |
| `background` | No | `null` | Optional RGBA fill behind the text box. |
| `padding` | No | `[0, 0]` | Non-negative number or `[px, py]` in px. |
| `radius` | No | `0.0` | Background corner radius `>= 0` px. |
| `stroke` | No | `null` | Optional RGBA text outline color. |
| `strokeWidth` | No | `2.0` if `stroke` else `0.0` | `[0, 100]` px. |

### 5. `image`

Loads local PNG (preserving full alpha), JPEG (respecting EXIF orientation), or other Pillow-supported images. Resampling and affine warping run in premultiplied float32 RGBA space so transparent edges never pick up dark halos.

| Field | Required | Default | Constraints |
|---|---|---|---|
| `src` | Yes | — | Local image file path, validated at compile time via Pillow. |
| `width`, `height` | No | natural cropped size | If one is omitted, aspect ratio is preserved from the cropped source. |
| `fit` | No | `"contain"` | `"contain"` (letterbox with transparent padding), `"cover"` (center-crop), or `"stretch"`. |
| `crop` | No | `null` | Normalized `[x, y, w, h]` inside `[0, 1]^2`, or pixel object `{"x", "y", "width", "height"}` inside the source dimensions. Normalized to `[x, y, w, h]` in `spec`. |
| `radius` | No | `0.0` | Optional rounded corner radius `>= 0` px. |

### 6. `video`

Decodes local video clips deterministically via FFmpeg (`-protocol_whitelist file`, square-pixel display scaling honoring SAR and rotation metadata, and alpha-channel preservation for formats such as ProRes 4444). Sequential frames stream from an open decoder pipe with a bounded LRU cache; out-of-order or backward jumps seek deterministically so any frame `(frame_index, time)` renders bit-for-bit identically regardless of request order.

| Field | Required | Default | Constraints |
|---|---|---|---|
| `src` | Yes | — | Local video file path, validated via `ffprobe`. |
| `width`, `height` | No | natural cropped display size | If one is omitted, aspect ratio is preserved from the cropped source. |
| `fit` | No | `"contain"` | `"contain"`, `"cover"`, or `"stretch"`. |
| `crop` | No | `null` | Normalized `[x, y, w, h]` or source-pixel `{"x", "y", "width", "height"}`. |
| `radius` | No | `0.0` | Rounded corner radius `>= 0` px. |
| `trimStart` | No | `0.0` | Start offset in source seconds (`0 <= trimStart < duration`). |
| `trimEnd` | No | source duration | End offset in source seconds (`trimStart < trimEnd <= duration`). |
| `speed` | No | `1.0` | Playback speed multiplier in `[0.05, 32.0]`. |
| `loop` | No | `false` | When `true`, wraps `(time - start) * speed` modulo `trimEnd - trimStart`; when `false`, holds the final trimmed frame. |
| `sourceTime` | No | `null` | Optional explicit source timestamp in `[trimStart, trimEnd]` (also keyframeable with `hold`/`linear`/`smooth` for freeze frames, speed ramps, or reverse playback). Overrides `trimStart + (time - start) * speed`. |

## Self-Contained Example

[`examples/composition.json`](../examples/composition.json) is a complete 6-second, 1280×720 @ 30 fps editorial motion-graphics scene with zero external file dependencies. It demonstrates ambient RGBA ellipses, a masked serif headline emerging through a canvas `clip` region, layered Pillow typography, a rotating geometric emblem, and staggered tracks exercising `smooth`, `linear`, and `hold` keyframe easing.
