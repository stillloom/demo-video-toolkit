# Composable Python Visual Clips (`stillloom_video.clips`)

`stillloom_video.clips` provides a small, frame-addressable Python SDK for composing procedural graphics, Pillow drawings, and real local video files into a single callable clip compatible with [`stillloom_video.frames.render_frames`](programs.md).

## Quickstart

```python
from pathlib import Path
from stillloom_video.clips import concatenate, open_clip, solid
from stillloom_video.frames import render_frames

with open_clip("intro.mp4") as intro, open_clip("demo.mp4") as demo:
    seq = concatenate([intro.trim(0.5, 2.5), demo.speed(1.5)])

    # Arbitrary per-pixel transform (image is an independent uint8 straight-RGBA copy).
    graded = seq.transform(lambda img, t: img)

    # Semi-transparent moving overlay starting at 0.5 s.
    badge = solid(160, 48, 2.0, (24, 24, 32, 200))
    final = graded.overlay(
        badge,
        x=lambda local_t: 24 + 80 * local_t,
        y=24,
        start=0.5,
        opacity=0.9,
    )

    render_frames(
        final,
        Path("output.mp4"),
        width=final.width,
        height=final.height,
        fps=30,
        duration=final.duration,
        audio=Path("soundtrack.wav"),
    )
```

Every `Clip` is directly callable as `clip(frame_index, time)` for `render_frames`, including single-frame PNG previews (`at=...`) and alpha-preserving containers (`.mov`, `.mkv`, `.webm`).

The [editable color wipe](../examples/color_wipe.py) samples an existing recording, grades its pixels, moves a divider and reveals the original footage. Run it with the [example recipe](../examples/color-wipe.recipe.json).

## Pixel Format & Alpha Normalization

Every call to `clip.frame_at(time)` or `clip(frame_index, time)` returns a **fresh, writable, C-contiguous `(height, width, 4)` `uint8` array in straight (non-premultiplied) RGBA order**.

Inputs returned from a custom `Clip(..., frame_at=...)` or `transform(callback)` are normalized as follows:

| Input returned by callback | Normalization behavior |
|---|---|
| `numpy.ndarray`, shape `(H, W, 4)`, `dtype=uint8` | Interpreted as straight RGBA and copied into a fresh C-contiguous array. |
| `numpy.ndarray`, shape `(H, W, 3)`, `dtype=uint8` | Interpreted as opaque RGB; copied with an alpha channel filled with `255`. |
| `PIL.Image.Image` of size `(width, height)` | Converted via `.convert("RGBA")` to straight `uint8` RGBA (including unpremultiplying Pillow `"RGBa"` images) and copied. |
| Any other dtype, shape, size, or object | Raises `ValueError` immediately (float arrays are never silently truncated). |

- **Independent copies**: mutating a frame returned by `frame_at()` or passed into `transform(callback)` never affects cached decoder frames, `solid()` templates, or upstream clips.
- **Alpha-preserving compositing**: `overlay()` converts only the overlapping canvas region to premultiplied `float32` for Porter-Duff source-over blending (`out = src + dst * (1 - src_a)`), then unpremultiplies back to straight `uint8` RGBA (with RGB zeroed wherever output alpha is `0`). Pixels outside the overlay footprint remain bit-for-bit untouched.

## API Reference

All combinators are available both as methods on `Clip` and as module-level functions in `stillloom_video.clips`.

### `Clip`

```python
class Clip:
    def __init__(
        self,
        width: int,
        height: int,
        duration: float,
        frame_at: Callable[[float], Any],
        *,
        on_close: Callable[[], None] | None = None,
    ) -> None: ...
```

- Properties: `width: int`, `height: int`, `duration: float`, `closed: bool`.
- `clip.frame_at(time: float) -> np.ndarray` — evaluates at `time >= 0.0` seconds and returns a normalized straight-RGBA copy. Raises `RuntimeError` if closed.
- `clip(frame_index: int, time: float) -> np.ndarray` — `frames.render_frames`-compatible entry point (validates non-negative integer `frame_index` and delegates to `frame_at(time)`).
- `clip.close() -> None` and `with clip:` — idempotently closes any resource owned directly by the clip (`on_close`).

### Constructors

```python
def solid(
    width: int,
    height: int,
    duration: float,
    color: str | Sequence[int] = (0, 0, 0, 255),
) -> Clip: ...
```

Creates a constant-color straight-RGBA clip. `color` accepts `(r, g, b)`, `(r, g, b, a)`, `"#RRGGBB"`, or `"#RRGGBBAA"`.

```python
def open_clip(path: str | os.PathLike[str]) -> VideoClip: ...
```

Opens a local video file as a seekable, closeable `VideoClip` (a subclass of `Clip` with read-only `path: Path`, `has_alpha: bool`, `stream_fps: float`, and `vfr: bool` properties). Reuses `stillloom_video.composition`'s validated local-only (`-protocol_whitelist file`) `ffprobe`/FFmpeg decoding pipeline:

- **Display geometry & alpha**: honors non-square SAR and rotation metadata (`lanczos` scaling to square display pixels) and preserves straight alpha from alpha-bearing streams (e.g. ProRes 4444 `.mov`, FFV1 `bgra` `.mkv`).
- **Variable frame rate (VFR) clock normalization**: probes exact packet presentation timestamps (`pts * time_base`, skipping discarded packets, sorted in display order, and shifted so frame `0` sits at `t = 0.0`) and decodes native frames with `-fps_mode passthrough` (no `fps=` resampling). Querying `clip.frame_at(t)` selects the latest frame whose normalized PTS is `<= t` (within a `1e-6 s` rounding margin), so VFR screen recordings match native playback timing. If a container lacks packet timestamps, `open_clip()` falls back to constant-rate decoding at `stream_fps`.
- **Deterministic seeks**: sequential reads stream from a single FFmpeg pipe with a bounded LRU cache; backward or long forward seeks restart cleanly at `select=gte(n, target)` so out-of-order frames match sequential decoding bit-for-bit.

### Combinators

```python
clip.trim(start: float = 0.0, end: float | None = None) -> Clip
trim(clip: Clip, start: float = 0.0, end: float | None = None) -> Clip
```

Returns a subclip over `[start, end)` (`end` defaults to `clip.duration`). Sampling at or past the trimmed duration holds the final frame inside `[start, end)` without leaking the frame at `end`.

```python
clip.speed(factor: float) -> Clip
speed(clip: Clip, factor: float) -> Clip
```

Retimes playback by `factor > 0` (`duration = clip.duration / factor`; `factor > 1` speeds up, `factor < 1` slows down).

```python
clip.transform(callback: Callable[[np.ndarray, float], Any]) -> Clip
transform(clip: Clip, callback: Callable[[np.ndarray, float], Any]) -> Clip
```

Calls `callback(image, time)` for every frame, where `image` is a fresh `(height, width, 4)` `uint8` straight-RGBA copy safe to modify in place. The returned array or `PIL.Image.Image` is normalized using the standard `Clip` alpha contract.

```python
clip.overlay(
    child: Clip,
    x: int | float | Callable[[float], int | float] = 0,
    y: int | float | Callable[[float], int | float] = 0,
    start: float = 0.0,
    opacity: float | Callable[[float], float] = 1.0,
    *, blend: str = "normal",
) -> Clip

overlay(
    base: Clip,
    child: Clip,
    x: int | float | Callable[[float], int | float] = 0,
    y: int | float | Callable[[float], int | float] = 0,
    start: float = 0.0,
    opacity: float | Callable[[float], float] = 1.0,
    *, blend: str = "normal",
) -> Clip
```

Use `blend="screen"` to lighten overlapping colors. Available modes are `normal`, `multiply`, `screen`, `overlay`, `darken`, `lighten`, `difference`, `exclusion` and `add`.

Composites `child` over `base` during `[start, start + child.duration)` at top-left canvas offset `(x, y)` (negative and off-canvas coordinates clip cleanly; integer offsets take an exact pixel path and fractional offsets use premultiplied sub-pixel warping). When `x`, `y`, or `opacity` is a callable, it receives the child's local time `local_t = time - start` in `[0, child.duration)`.

```python
def concatenate(clips: Iterable[Clip]) -> Clip: ...
```

Joins one or more same-sized (`(width, height)`) clips sequentially end-to-end. Durations accumulate with exact decimal arithmetic (`Fraction(str(d))`) so `render_frames(..., duration=joined.duration)` avoids floating-point phantom extra frames.

## Source Lifetime & Cleanup

`open_clip(path)` spawns an FFmpeg subprocess on demand and uses anonymous unlinked stderr descriptors (`tempfile.TemporaryFile`), leaving zero temporary files on disk.

- Always close `open_clip` sources with a `with` statement (or `contextlib.ExitStack` when opening a dynamic list of files).
- Derived clips (`trim`, `speed`, `transform`, `overlay`, `concatenate`) **borrow** their upstream clips and do not close them. Keep source `with open_clip(...)` blocks open until `render_frames()` finishes.
- Calling `frame_at()` on a closed `VideoClip` (or any derived clip referencing it) raises `RuntimeError`.

```python
from contextlib import ExitStack
from stillloom_video.clips import concatenate, open_clip

with ExitStack() as stack:
    sources = [stack.enter_context(open_clip(p)) for p in video_paths]
    joined = concatenate([s.trim(0.0, 2.0) for s in sources])
    render_frames(joined, "reel.mp4", width=joined.width, height=joined.height, fps=30, duration=joined.duration)
```

## Audio Separation: Attaching & Mixing Soundtracks

`stillloom_video.clips` is a **visual-only** pipeline:

- `Clip` produces RGBA pixels only; `open_clip()` decodes only the video stream.
- Operations like `trim()`, `speed()`, `overlay()`, and `concatenate()` do not transform or mix audio.

Handle audio explicitly using Stillloom's existing audio tools and pass the final soundtrack to `render_frames(..., audio=...)`:

1. **Attach an existing audio or media file directly** (automatically trimmed or silence-padded to the encoded video length):

   ```python
   from pathlib import Path
   from stillloom_video.frames import render_frames

   render_frames(
       composed,
       Path("final.mp4"),
       width=composed.width,
       height=composed.height,
       fps=30,
       duration=composed.duration,
       audio=Path("voiceover.wav"),
   )
   ```

2. **Mix multiple tracks (source clip audio, narration, music, fades, sidechain ducking)** with [`stillloom_video.mixer.mix_audio`](mixer.md), then attach the rendered WAV:

   ```python
   import json
   from pathlib import Path
   from stillloom_video.mixer import mix_audio
   from stillloom_video.frames import render_frames

   mix_project = Path("score.json")
   mix_project.write_text(json.dumps({
       "version": 1,
       "duration": composed.duration,
       "sampleRate": 48000,
       "channels": 2,
       "tracks": [
           {
               "name": "voice",
               "type": "file",
               "file": "intro.mp4",
               "trimStart": 0.5,
               "trimEnd": 2.5,
               "start": 0.0,
           },
           {
               "name": "music",
               "type": "file",
               "file": "bed.wav",
               "loop": True,
               "volume": 0.35,
               "fadeOut": 0.5,
               "ducking": {"source": "voice", "amount": 0.6},
           },
       ],
   }))

   score_wav = Path("score.wav")
   mix_audio(mix_project, score_wav)

   render_frames(
       composed,
       Path("final.mp4"),
       width=composed.width,
       height=composed.height,
       fps=30,
       duration=composed.duration,
       audio=score_wav,
   )
   ```

3. **Clean noisy dialogue** before attaching or mixing using [`stillloom_video.audio.clean_audio`](audio.md):

   ```python
   from pathlib import Path
   from stillloom_video.audio import clean_audio

   clean_audio(Path("raw_voice.wav"), Path("clean_voice.wav"))
   ```
