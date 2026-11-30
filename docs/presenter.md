# Presenter Picture-in-Picture Layout

Composite a separate presenter camera recording over a finished launch or demo movie, with anti-aliased circular or rounded-rectangle framing, predictable corner margins, main-duration preservation, and automatic voice ducking when mixing audio.

## CLI usage

```sh
stillloom-video presenter demo.mp4 webcam.mp4 -o launch-with-presenter.mp4
```

Place a rounded rectangle in the top-left corner and mix presenter narration over the movie's audio (with automatic voice ducking):

```sh
stillloom-video presenter demo.mp4 webcam.mp4 \
  --corner top-left \
  --shape rect \
  --size 0.25 \
  --audio mix \
  -o launch-with-presenter.mp4
```

### CLI flags

| Flag | Default | Description |
|---|---|---|
| `source` | required | Finished main movie (MP4 or any FFmpeg-readable video). |
| `camera` | required | Separate presenter/webcam video recording. |
| `-o`, `--output` | required | Destination `.mp4` path (must differ from `source` and `camera`). |
| `--corner` | `bottom-right` | Corner anchor: `top-left`, `top-right`, `bottom-left`, or `bottom-right`. |
| `--shape` | `circle` | Presenter frame shape: `circle` (center-cropped square circle) or `rect` (aspect-preserving rounded rectangle). |
| `--size` | `0.25` | Overlay size as a fraction of the shorter output dimension (`0.05`–`0.9`). |
| `--audio` | `source` | Audio routing: `source`, `camera`, or `mix`. |

## Python API

```python
from pathlib import Path
from stillloom_video.presenter import presenter

result = presenter(
    source=Path("demo.mp4"),
    camera=Path("webcam.mp4"),
    output=Path("launch-with-presenter.mp4"),
    corner="bottom-right",
    size=0.25,
    shape="circle",
    audio="mix",
    margin=0.04,
    on_camera_end="hide",
    duck=True,
)
```

### Signature

```python
presenter(
    source: Path,
    camera: Path,
    output: Path,
    corner: str = "bottom-right",
    size: float = 0.25,
    shape: str = "circle",
    audio: str = "source",
    *,
    margin: float = 0.04,
    on_camera_end: str = "hide",
    duck: bool = True,
    duck_threshold: float = 0.015,
    duck_ratio: float = 10.0,
    duck_attack: float = 20.0,
    duck_release: float = 250.0,
    border: int = 0,
    border_color: str = "#ffffff",
    corner_radius: float | None = None,
) -> dict
```

### Keyword options

- `margin` (`0.0`–`0.4`, default `0.04`): Distance from the frame edges as a fraction of `min(width, height)`.
- `on_camera_end` (`"hide"` or `"hold"`, default `"hide"`): Behavior when `camera` is shorter than `source`. `"hide"` removes the presenter overlay once the camera ends; `"hold"` freezes the camera's last frame for the remainder of `source`.
- `duck` (`bool`, default `True`): In `audio="mix"` mode when both files contain audio, automatically ducks `source` audio beneath `camera` speech using FFmpeg `sidechaincompress`.
- `duck_threshold` (`0.001`–`1.0`, default `0.015`): Sidechain RMS threshold (≈ −36.5 dBFS) above which `source` audio begins ducking.
- `duck_ratio` (`1.0`–`20.0`, default `10.0`): Compression ratio applied to `source` audio while the presenter speaks.
- `duck_attack` (`0.01`–`2000.0`, default `20.0` ms): Time for ducking to engage once speech starts.
- `duck_release` (`0.01`–`9000.0`, default `250.0` ms): Time for `source` audio to recover after speech pauses or the camera ends.
- `border` (`0`–`32`, default `0`): Optional anti-aliased inner border width in pixels.
- `border_color` (default `"#ffffff"`): Hex color (`#RGB` or `#RRGGBB`) used when `border > 0`.
- `corner_radius` (`float | None`, default `None`): Corner radius in pixels for `shape="rect"` / `shape="rounded"`. Defaults to `12%` of the shorter overlay side; pass `0` for sharp 90° corners.

## Layout and duration rules

- **Circle (`shape="circle"`):** Center-crops the camera to a 1:1 square, scales it to an even diameter `round(min(width, height) * size)`, and applies an analytical anti-aliased circular alpha mask.
- **Rounded rectangle (`shape="rect"` or `"rounded"`):** Preserves the camera's display aspect ratio, targets height `round(min(width, height) * size)` (proportionally clamped if needed to fit inside margins), and applies an analytical anti-aliased rounded-rectangle mask.
- **Main duration preserved:** The output always preserves the main `source` movie's duration and frame cadence. Longer camera clips (video and audio) are clipped at `source`'s end. Shorter camera clips either disappear (`on_camera_end="hide"`) or freeze on their final frame (`on_camera_end="hold"`).
- **Atomic writes:** Encoding runs into a temporary file alongside `output` and replaces `output` only on success, so failed runs never overwrite an existing file.

## Audio routing and voice ducking

| `audio` | Source audio | Camera audio | Result |
|---|---|---|---|
| `"source"` | present | any | Main movie audio, trimmed/padded to `source` duration. |
| `"source"` | absent | any | Video-only output (`has_audio: false`). |
| `"camera"` | any | present | Camera audio, trimmed or silence-padded to `source` duration. |
| `"camera"` | any | absent | Video-only output (`has_audio: false`). |
| `"mix"` | present | present | Both tracks normalized to 48 kHz stereo and mixed (`normalize=0`, soft limiter at `0.95`). When `duck=True`, `sidechaincompress` ducks `source` whenever `camera` exceeds `duck_threshold` and releases smoothly when `camera` pauses or ends. |
| `"mix"` | one present | other absent | Falls back cleanly to the available audio track (`audio_ducked: false`). |
| `"mix"` | absent | absent | Video-only output (`has_audio: false`). |

## JSON output

`presenter()` returns a JSON-serializable dictionary describing the rendered movie and exact overlay placement:

```json
{
  "output": "/abs/path/to/launch-with-presenter.mp4",
  "format": "mp4",
  "width": 1280,
  "height": 720,
  "duration": 6.0,
  "source_duration": 6.0,
  "camera_duration": 4.2,
  "corner": "bottom-right",
  "size": 0.25,
  "shape": "circle",
  "margin": 29,
  "rect": [1071, 511, 180, 180],
  "on_camera_end": "hide",
  "audio": "mix",
  "has_audio": true,
  "audio_ducked": true
}
```

Use `rect` (`[x, y, width, height]` in output pixels) to verify the presenter bubble does not occlude buttons or callouts in the underlying launch video.
