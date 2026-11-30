# Launch Video Delivery (`export`)

Convert a rendered movie or raw recording into web and launch delivery assets from one local command. The output format is inferred from the destination file extension.

For destination-specific dimensions, crop placement, portrait art direction and batch exports, use the [social delivery guide](social.md).

## CLI usage

```sh
stillloom-video export demo.mp4 -o launch.mp4 --width 1280
stillloom-video export demo.mp4 -o launch.webm --width 1280
stillloom-video export demo.mp4 -o preview.gif --width 720 --fps 15
stillloom-video export demo.mp4 -o preview.webp --width 720 --fps 15
stillloom-video export demo.mp4 -o poster.png --width 1280
```

Options:

- `--width N`: target output width in pixels (`2`–`7680`). Height scales proportionally from the square-pixel display aspect ratio. MP4 and WebM (`yuv420p`) require an even `--width` and round the derived height to the nearest even integer.
- `--fps N`: target output frame rate (`1`–`120`). Omit to keep the source frame rate for MP4/WebM or cap at `15` fps for GIF/WebP.

## Supported formats

| Extension | Video codec | Audio codec | Default fps | Loop | Notes |
|---|---|---|---|---|---|
| `.mp4` | H.264 (`libx264`, `yuv420p`, `+faststart`) | AAC (`192k`) when source has audio | Source fps | — | Broadest player and social platform compatibility |
| `.webm` | VP9 (`libvpx-vp9`, `yuv420p`, CRF 30) | Opus (`128k`) when source has audio | Source fps | — | Smaller web video embeds with audio preserved |
| `.gif` | GIF (`palettegen` + `paletteuse`, 256 colors) | None | `min(source_fps, 15)` | Infinite (`0`) | Per-clip diff palette with Bayer dithering for crisp UI |
| `.webp` | Animated WebP (lossy Q80) | None | `min(source_fps, 15)` | Infinite (`0`) | Uses FFmpeg `libwebp_anim`/`libwebp`, falls back to `img2webp` or OpenCV RIFF muxing |
| `.png` | PNG (lossless) | None | Single frame | — | Automatically picks a representative non-blank frame |

## Rotation, square pixels, and audio sync

Every export inspects the source with `ffprobe` and runs FFmpeg with `-autorotate`, `setpts=PTS-STARTPTS`, Lanczos scaling, and `setsar=1`.

- Display-matrix and legacy `rotate` metadata are baked into upright pixels with no leftover rotation tag.
- Non-square sample aspect ratios (`SAR != 1:1`) are normalized to square pixels (`SAR 1:1`) before scaling.
- When the source has audio, MP4 and WebM align the first audio stream to the video start time and pad or trim it to the exported video duration. Silent sources produce video-only MP4 and WebM files.

## Poster PNG selection

For `.png` exports, `export_video` samples up to 9 candidate frames across the middle 15%–85% of the video (or the full span for very short clips) in a single FFmpeg pass, scores each candidate for luminance contrast, edge detail, and color variety while penalizing near-black and near-white frames, and extracts the winning frame at the target resolution. The chosen timestamp is returned in `time`.

## Atomic writes and source protection

All exports write to a hidden temporary file in the destination directory and promote it with `os.replace` only after encoding succeeds. On validation or encoder failure, any pre-existing file at the output path is left untouched and temporary files are removed. Exporting onto the source file—including through symlinks, hardlinks, or case-insensitive path aliases—is rejected with a `ValueError`.

## Python API

```python
from pathlib import Path
from stillloom_video.export import export_video, write_captions

meta = export_video(
    Path("demo.mp4"),
    Path("dist/launch.webm"),
    width=1280,
    fps=30,
)
```

Example JSON result (`.webm`):

```json
{
  "output": "/abs/path/dist/launch.webm",
  "source": "/abs/path/demo.mp4",
  "format": "webm",
  "video_codec": "vp9",
  "audio_codec": "opus",
  "has_audio": true,
  "width": 1280,
  "height": 720,
  "fps": 30,
  "duration": 6.066667,
  "bytes": 284192
}
```

Poster PNG returns `time` (seconds) instead of `fps` and `duration`. Animated GIF and WebP include `"loop": 0`.

### Optional caption sidecars

`write_captions(cues, output)` writes WebVTT (`.vtt`) or SubRip (`.srt`) sidecars atomically from timed cues:

```python
write_captions(
    [
        {"start": 0.0, "end": 2.4, "text": "Open settings and toggle sync."},
        {"start": 2.5, "end": 5.0, "text": "Changes confirm immediately."},
    ],
    Path("dist/launch.vtt"),
)
```

Cues are validated (`end > start`, non-negative finite times, non-empty text without `-->`), sorted by `(start, end)`, and written atomically.

## Embed seekable chapters

Give viewers chapter navigation in a downloadable MP4. Edit the titles and start
times in [chapters.json](../examples/chapters.json). Each `at` is measured in
seconds on the finished edit. Start the first chapter at zero. Later markers
must fall before the end of the movie and have distinct, increasing times
when rounded to milliseconds. The next marker ends the current chapter, and
the last chapter runs to the end of the movie. The HTML player accepts the same list.

The command replaces existing chapters and copies video, audio, and subtitle
tracks without re-encoding. Other data tracks are omitted. Python callers can use
`stillloom_video.export.embed_chapters(source, chapters, output)`. The MCP tool
is `embed_chapters` with the same three path arguments.

```sh
stillloom-video embed-chapters examples/settings.mp4 examples/chapters.json -o out/settings-chapters.mp4
ffprobe -v error -show_chapters -of json out/settings-chapters.mp4
ffmpeg -v error -ss 4.2 -i out/settings-chapters.mp4 -frames:v 1 out/confirmation.png
```

In a player with MP4 chapter support, jump to “Check the confirmation” to see
the enabled weekly summary. The FFmpeg command previews the picture at that
chapter boundary. Rebuild the [example recipe](../examples/chaptered-mp4.recipe.json)
to deliver the recording with both switchable captions and chapters:

```sh
stillloom-video recipe examples/chaptered-mp4.recipe.json -o out/weekly
```
