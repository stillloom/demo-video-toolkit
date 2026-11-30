# Audio Polish & Silence Cutting

`stillloom_video.audio` provides a compact local audio-polish workflow for launch demos built directly on FFmpeg and Stillloom's existing probe and sequence APIs:

- `clean_audio(source, output)` denoises and loudness-levels a recording while preserving its video stream and timing.
- `cut_silence(source, output, threshold=-38, gap=0.8, padding=0.16)` detects quiet stretches and writes a validated, editable Stillloom sequence JSON containing the retained segments.

## Python API

```python
from pathlib import Path
from stillloom_video.audio import clean_audio, cut_silence
from stillloom_video.sequence import assemble

clean_audio(Path("raw-demo.mp4"), Path("clean-demo.mp4"))
cut_silence(
    Path("clean-demo.mp4"),
    Path("edits/cut.sequence.json"),
    threshold=-38,
    gap=0.8,
    padding=0.16,
)
assemble(Path("edits/cut.sequence.json"), Path("polished-demo.mp4"))
```

## `clean_audio(source: Path, output: Path) -> dict`

Denoises and levels audio in local video or audio-only recordings without re-encoding video frames.

### Processing Pipeline

1. **Stream alignment**: For video inputs, aligns the audio stream onto the video clock (`audio_start - video_start`) using `atrim` / `adelay` and clamps the audio window to the video duration (`apad` + `atrim=end=duration`).
2. **Denoising**: Applies an 80 Hz high-pass filter (`highpass=f=80`) to cut mains hum and desk rumble, followed by FFmpeg's FFT denoiser (`afftdn=nf=-25`) for broadband background hiss.
3. **Two-pass EBU R128 loudness leveling**: Measures integrated loudness on the denoised audio first, then applies linear EBU R128 normalization (`loudnorm=I=-16:TP=-1.5:LRA=11:linear=true`, with `dual_mono=true` for mono stems) targeting `-16 LUFS` and `-1.5 dBTP`. If the track is digital silence (`<= -70 LUFS`), loudness normalization is skipped cleanly instead of boosting silence or producing NaN samples.
4. **Video and timing preservation**: Copies the source video stream directly (`-c:v copy`), restores the sample rate, clamps output audio duration to the source timeline, and preserves non-zero video start offsets.

### Supported Formats

- **Video sources** (must contain an audio stream): `.mp4`, `.mov`, `.mkv`, `.webm`.
- **Audio-only sources**: `.wav`, `.m4a`, `.mp3`, `.flac`, `.ogg`.

### Return Value

Returns a strictly finite JSON-serializable dictionary:

```json
{
  "output": "/abs/path/to/clean-demo.mp4",
  "source": "/abs/path/to/raw-demo.mp4",
  "format": "mp4",
  "has_video": true,
  "has_audio": true,
  "duration": 4.0,
  "sample_rate": 48000,
  "channels": 2,
  "normalized": true,
  "input_lufs": -29.19,
  "target_lufs": -16.0,
  "bytes": 124560
}
```

## `cut_silence(source: Path, output: Path, threshold: float = -38, gap: float = 0.8, padding: float = 0.16) -> dict`

Detects quiet stretches in a video recording and generates a validated Stillloom sequence JSON (`.json`) that keeps active segments with breathing-room padding so you can review, tweak trims, add transitions or overlays, and render with `stillloom_video.sequence.assemble`.

### Parameters

| Parameter | Type | Default | Constraints |
|---|---|---|---|
| `source` | `Path` | — | Existing local video file. |
| `output` | `Path` | — | Output path ending in `.json` (must not overwrite `source`). |
| `threshold` | `float` | `-38` | Silence detection threshold in dBFS (`-120` to `0`). |
| `gap` | `float` | `0.8` | Minimum quiet stretch duration in seconds (`> 0`) to consider for cutting. |
| `padding` | `float` | `0.16` | Seconds (`>= 0`) of breathing room kept before and after each retained speech segment. Overlapping padded segments are merged automatically. |

### Timing, Offsets, and Silent-Demo Safety

- **Audio start/end accounting**: Before running `silencedetect`, audio is aligned onto the `[0, duration]` video timeline (`audio_start - video_start`, `apad`, `atrim=end=duration`). Late audio starts, early audio starts, audio tracks shorter than video, leading silence, and trailing silence (including open-ended `silence_start` at EOF) are all mapped accurately to video `trimStart`/`trimEnd` coordinates.
- **Silent demos are never dropped**: Recordings with no audio track, completely silent audio tracks, sub-threshold background hum, or only brief sub-50 ms transient clicks fall back to retaining the full clip (`kept_full_clip: true`, single scene spanning `[0, duration]`).
- **Media-relative source rebasing**: Each scene's `file` field is rebased relative to `output.parent` via `os.path.relpath` so sequence files remain portable across directories.
- **Validated atomic writes**: The generated sequence JSON is written to a sibling temporary file, validated with `stillloom_video.sequence.load_sequence`, and moved into place with `os.replace`.

### Return Value

```json
{
  "sequence": "/abs/path/to/edits/cut.sequence.json",
  "output": "/abs/path/to/edits/cut.sequence.json",
  "source": "../clean-demo.mp4",
  "source_duration": 4.0,
  "retained_duration": 2.72,
  "removed_duration": 1.28,
  "threshold": -38.0,
  "gap": 0.8,
  "padding": 0.16,
  "kept_full_clip": false,
  "silences": [
    {"start": 1.2, "end": 2.8, "duration": 1.6}
  ],
  "segments": [
    {"name": "segment-1", "start": 0.0, "end": 1.36, "duration": 1.36},
    {"name": "segment-2", "start": 2.64, "end": 4.0, "duration": 1.36}
  ],
  "scenes": 2
}
```

## Safety Guarantees

- Neither `clean_audio` nor `cut_silence` ever overwrites its input file (including via symlinks or hardlinks).
- Both functions run FFmpeg/ffprobe locally without a shell (`stdin=DEVNULL`, `-nostdin`, `-xerror`, `-protocol_whitelist file`).
- Outputs are written to sibling temporary files and committed atomically via `os.replace`, leaving existing destination files untouched on any error.
