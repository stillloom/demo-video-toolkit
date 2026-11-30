# HTML Scene Authoring (`stillloom_video/html_scene.py`)

The HTML scene backend lets agents and authors create deterministic, frame-addressable videos using standard web technologies — HTML, CSS, SVG, 2D Canvas, and WebGL — rendered locally in isolated headless Chromium without touching the user's browser profile.

## Install

HTML scene rendering uses the optional `capture` extra (Playwright sync API + bundled Chromium):

```sh
python -m pip install '.[capture]'
python -m playwright install chromium
```

## Python API

```python
from pathlib import Path
from stillloom_video.html_scene import open_html

with open_html(Path("examples/orbit.html"), width=1280, height=720, fps=30.0) as scene:
    frame_0 = scene(0, 0.0)       # (720, 1280, 4) uint8 RGBA ndarray
    frame_45 = scene(45, 1.5)     # arbitrary / out-of-order timestamps supported
```

You can also manage the lifecycle explicitly with `.close()`:

```python
scene = open_html(Path("examples/orbit.html"), 1280, 720, 30.0)
try:
    rgba = scene(15, 0.5)
finally:
    scene.close()
```

### Contract

- **`open_html(path: Path, width: int, height: int, fps: float)`** validates the file path, dimensions (`1..7680`), and positive finite `fps`, starts an isolated headless Chromium context (`device_scale_factor=1`), loads the page from a safe per-project local HTTP server, pauses animations, awaits fonts and images, and returns a callable `HtmlScene`.
- **`scene(frame_index: int, time: float) -> np.ndarray`** renders the exact requested frame and returns a fresh, C-contiguous `(height, width, 4)` `uint8` **RGBA** `numpy.ndarray` with straight alpha.
- **`.close()`** is idempotent and tears down the Chromium page, context, browser, Playwright runtime, and local HTTP server. Calling `scene(...)` after `.close()` raises `RuntimeError`.

## Authoring Rules

### 1. Deterministic Frame Hook (`window.renderFrame`)

Define `window.renderFrame` (synchronous or `async`) to drive DOM, SVG, 2D Canvas, or WebGL directly from frame time:

```html
<script>
  window.renderFrame = async ({ frame, time, width, height, fps }) => {
    // Derive every visual property purely from `time` / `frame`.
  };
</script>
```

| Field | Type | Description |
|---|---|---|
| `frame` | `number` (int) | Zero-based frame index (`frame_index`). |
| `time` | `number` (float) | Timestamp in seconds (`time >= 0`). |
| `width` | `number` (int) | Viewport width in pixels. |
| `height` | `number` (int) | Viewport height in pixels. |
| `fps` | `number` (float) | Target frames per second. |

To keep out-of-order seeks and previews pixel-identical:

- Compute state purely from `time` and `frame` instead of accumulating per-frame deltas.
- Avoid `Date.now()`, `performance.now()`, unseeded `Math.random()`, or background `requestAnimationFrame` loops that mutate state independently.

### 2. CSS Animations, Web Animations, and SVG SMIL

Pages do not have to define `window.renderFrame`. Before each capture:

- CSS `@keyframes` animations are automatically paused from initial load so short animations never expire before frame `0`.
- All tracked Web Animations (`document.getAnimations({ subtree: true })` and animations created via `Element.prototype.animate`) are paused and sought to `time * 1000` milliseconds — including when seeking backward after an animation has finished.
- SVG SMIL timelines (`<svg>` elements) are paused and sought with `setCurrentTime(time)`.

If both animations and `window.renderFrame` are present, animations are sought to `time` first and `await window.renderFrame(...)` runs immediately afterward so author code can inspect computed styles or override state.

### 3. Fonts, Images, and Paint Synchronization

After `window.renderFrame` resolves, the renderer awaits:

1. `document.fonts.ready` for local `@font-face` rules.
2. Load and `img.decode()` for eager `<img>` elements in `document.images`.
3. A `requestAnimationFrame` paint tick before capturing the PNG screenshot.

### 4. Transparent Backgrounds

Frames are captured with transparent backgrounds (`omit_background=True`) and decoded to 4-channel RGBA:

- Set `html, body { background: transparent; }` for floating graphics, overlays, or alpha-channel exports.
- Paint an opaque background element (or `body` background) when authoring a full-frame opaque scene.

### 5. Local Sibling Assets and Security

`open_html` serves the scene file and sibling assets from a temporary loopback-only (`127.0.0.1`, ephemeral port) HTTP server rooted at `path.parent`. This allows local ES modules (`<script type="module">`), `fetch("./data.json")`, CSS stylesheets, `@font-face` fonts, SVG images, and WebGL textures that browsers block under `file://`.

Security boundaries:

- Bound strictly to `127.0.0.1` and shut down on `.close()` (or startup failure).
- Every request requires a per-session random `X-Stillloom-Token` header attached only to the isolated Playwright browser context (unauthorized local requests receive HTTP `403`).
- Requests are canonicalized and confined strictly inside `path.parent` — `..` path traversal, escaping symlinks, and directory listings are rejected.
- No user browser profile, cookies, or open tabs are touched.

## Bundled Example (`examples/orbit.html`)

`examples/orbit.html` is a self-contained procedural SVG telemetry scene with zero remote dependencies or external fonts:

- Computes four Keplerian elliptical orbits, tapered motion trails, an inter-satellite optical relay lock, and a live dual-series SVG velocity/range chart purely from `{ frame, time, width, height, fps }`.
- Renders identically regardless of frame order and scales cleanly across viewports.
