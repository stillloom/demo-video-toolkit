# Editable Art Direction for Compositions (`stillloom_video/artboard.py`)

`stillloom_video.artboard` adapts a general layered JSON composition (`stillloom_video.composition`) to a new delivery canvas size while keeping the entire scene editable. Instead of baking a finished video and cropping or letterboxing pixels, `adapt()` writes a new validated `.json` composition that preserves every layer, effect, keyframe curve, clip region, typography setting, and external media reference.

## Python API

```python
from pathlib import Path
from stillloom_video.artboard import adapt

result = adapt(
    composition=Path("scenes/hero.json"),
    output=Path("variants/vertical/hero-reels.json"),
    profile="instagram-reels",
    overrides=Path("overrides/hero-vertical.json"),
)
```

### `adapt(composition, output, profile=None, width=None, height=None, overrides=None) -> dict`

| Parameter | Type | Description |
|---|---|---|
| `composition` | `Path` | Path to a valid source composition JSON file. |
| `output` | `Path` | Destination `.json` path (must be distinct from `composition`, `overrides`, and all referenced assets). |
| `profile` | `str \| None` | Optional named delivery profile resolved via `stillloom_video.profiles.resolve_size`. |
| `width` | `int \| None` | Optional target canvas width (even integer in `16..7680`). When combined with `profile`, scales height proportionally. |
| `height` | `int \| None` | Optional target canvas height (even integer in `16..7680`). When combined with `profile`, scales width proportionally. |
| `overrides` | `Path \| None` | Optional JSON file mapping layer IDs to per-target raw property patches applied after automatic layout. |

Returns a JSON-serializable summary dictionary containing `output`, `source`, `profile`, `width`, `height`, `source_width`, `source_height`, `scale`, `offset`, `layers`, and `overrides_applied`.

## Automatic Uniform Contain Layout

Given a source canvas `(W0, H0)` and target canvas `(W1, H1)`:

- Uniform scale factor: `s = min(W1 / W0, H1 / H0)`
- Centered origin offset: `ox = (W1 - W0 * s) / 2`, `oy = (H1 - H0 * s) / 2`

Every canvas coordinate `(x, y)` maps to `(ox + s * x, oy + s * y)`, and every linear pixel dimension scales by `s`:

- **Canvas**: `width` and `height` update to the target size; `fps`, `duration`, and `background` are preserved.
- **Static & keyframed transforms**: layer `x`, `y` and keyframe `x`, `y` map through `(ox + s * x, oy + s * y)`. Rotations, opacities, anchors, timing (`start`, `end`, `at`), `sourceTime`, and easings (`"hold"`, `"linear"`, `"smooth"`, and cubic Bézier `[x1, y1, x2, y2]`) are preserved unchanged.
- **Clips**: both static `clip` and keyframed `clip` rectangles (`[x, y, w, h]` or `{"x", "y", "width", "height", "radius"}`) map into the centered target canvas coordinates with `width`, `height`, and `radius` scaled by `s`.
- **Shapes & solids**: `width`, `height`, `radius`, and `strokeWidth` (including implicit default stroke widths when `stroke` is set) scale by `s`. A `solid` with omitted `width`/`height` receives explicit scaled dimensions matching the centered original canvas.
- **Typography (`text`)**: `fontSize` (including implicit default `48`), `maxWidth`, `width`, `height`, `padding` (scalar or `[px, py]`), `radius`, and `strokeWidth` scale by `s`. `lineHeight` remains unchanged because it is already relative to `fontSize`.
- **Images & video**: `width`, `height` (materialized from natural cropped dimensions when both are omitted), and `radius` scale by `s`. Source-space `crop`, `fit`, `trimStart`, `trimEnd`, `speed`, `loop`, and `sourceTime` are preserved.
- **Schema boundary clamping**: if extreme downscaling or upscaling would push a layer's `fontSize` outside `[4, 1000]`, text `strokeWidth` past `100`, or box dimensions past `7680`, the excess factor is folded cleanly into the layer's `scale` (and keyframed scale tracks) so the rendered visual size remains faithful while staying schema-valid.

## Asset & Audio Rebasing

All external file references — root `audio`, `image.src`, `video.src`, and `text.font` — are rebased as relative paths from `output.parent` to the resolved asset files. Relative `src` or `font` paths introduced by an overrides file are also rebased to `output.parent` so the adapted composition stays portable across directories.

## Per-Target Overrides File

An optional overrides JSON file maps existing layer `"id"` strings to raw property patches applied **after** automatic contain layout, in exact target-canvas pixel coordinates:

```json
{
  "subject": {
    "x": 540,
    "y": 780,
    "scale": 1.35
  },
  "headline": {
    "x": 540,
    "y": 1380,
    "fontSize": 72,
    "maxWidth": 900,
    "align": "center"
  },
  "reveal-bar": {
    "clip": null,
    "keyframes": [
      { "at": 0.2, "x": 160, "y": 1520, "easing": "smooth" },
      { "at": 1.0, "x": 540, "y": 1520 }
    ]
  }
}
```

Override rules:

- Unknown layer IDs are rejected with a `ValueError`.
- Layer `id` and `type` cannot be changed by a patch.
- `scale` and `scaleX`/`scaleY` are automatically reconciled when a patch switches between uniform and per-axis scaling.
- Setting `"clip": null` clears an inherited clip; providing `"keyframes"` or `"clip"` replaces them verbatim at the target canvas coordinates.
- If an `image` or `video` layer originally omitted both `width` and `height` and a patch sets only one axis, the other auto-synthesized axis is cleared so natural aspect ratio is preserved.

## Validation, Immutability, and Atomicity

- `composition.load_composition()` validates the source composition before adaptation and validates the staged adapted output before publishing it.
- Original `composition` and `overrides` documents are never modified.
- Output is staged to a temporary file beside `output` and published atomically with `os.replace()`. If validation fails, any pre-existing `output` file is untouched and no temporary files remain.
- Overwriting the source composition, the overrides file, or any referenced audio, image, video, or font file (including via symlinks or hard links) is rejected.
