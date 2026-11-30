# Multitrack Audio Mixer (`stillloom_video/mixer.py`)

`stillloom_video.mixer` renders a strict JSON sound-design project into a lossless PCM WAV file (16-bit or 24-bit, mono or stereo). It supports an ordered list of unlimited tracks—each referencing local audio/media files or deterministic synthetic generators (`tone`, `noise`, `silence`)—with arbitrary clip placement, trimming, looping, volume, stereo panning, fades, piecewise-linear volume automation, and optional sidechain ducking.

Rendering runs in fixed-size floating-point blocks (`16384` frames per block, streaming local inputs via FFmpeg) so memory stays bounded even on long timelines.

## Python API

```python
from pathlib import Path
from stillloom_video.mixer import load_mix, mix_audio

spec = load_mix(Path("examples/soundtrack.json"))
result = mix_audio(Path("examples/soundtrack.json"), Path("soundtrack.wav"))
```

- `load_mix(path: Path) -> dict` parses, strictly validates, and normalizes a sound-design JSON file.
- `mix_audio(project: Path, output: Path) -> dict` validates the project, probes all referenced local audio files with `ffprobe`, renders block-by-block into a temporary WAV next to `output`, verifies the finished WAV header and exact frame count, and atomically moves it into place with `os.replace`.

If validation, probing, decoding, or verification fails, any existing file at `output` is left untouched.

## Project JSON Schema

All local file paths resolve relative to the JSON file's directory. Unknown keys, duplicate JSON keys, booleans in numeric fields, and non-finite numbers (`NaN`, `Infinity`) are rejected.

```json
{
  "version": 1,
  "duration": 5.5,
  "sampleRate": 48000,
  "channels": 2,
  "bitDepth": 16,
  "masterVolume": 0.95,
  "tracks": [
    {
      "name": "voiceover",
      "type": "file",
      "file": "voiceover.wav",
      "start": 0.75,
      "volume": 0.9,
      "fadeIn": 0.03,
      "fadeOut": 0.08
    },
    {
      "name": "bed",
      "type": "tone",
      "waveform": "sine",
      "frequency": 220,
      "start": 0.0,
      "duration": 5.5,
      "volume": 0.16,
      "pan": -0.25,
      "fadeIn": 0.45,
      "fadeOut": 0.9,
      "ducking": {
        "source": "voiceover",
        "amount": 0.6,
        "threshold": 0.02,
        "attack": 0.03,
        "release": 0.28
      }
    }
  ]
}
```

### Top-Level Fields

| Field | Required | Default | Constraints |
|---|---|---|---|
| `version` | Yes | — | Must be `1`. |
| `duration` | Yes | — | Positive finite number in seconds (`round(duration * sampleRate) >= 1`, fits within 32-bit RIFF WAV size limit). |
| `sampleRate` | Yes | — | Integer in `8000..192000`. |
| `channels` | No | `2` | `1` (mono) or `2` (stereo). |
| `bitDepth` | No | `16` | `16` (`pcm_s16le`) or `24` (`pcm_s24le`). |
| `masterVolume` | No | `1.0` | Linear gain multiplier in `[0.0, 8.0]`. |
| `tracks` | Yes | — | Non-empty ordered array of track objects (no track count limit). |

### Track Object

Each track in `tracks` has a unique `name` and specifies **either** a direct single source (`"type"`) **or** a multi-clip list (`"clips"`), mutually exclusive.

| Field | Required | Default | Constraints |
|---|---|---|---|
| `name` | Yes | — | Non-empty unique string (no control characters). |
| `mute` | No | `false` | Boolean. Muted tracks are still strictly validated but render digital silence. |
| `volume` | No | `1.0` | Linear track gain multiplier in `[0.0, 8.0]`. |
| `pan` | No | `0.0` | Stereo balance in `[-1.0, 1.0]` (`-1` full left, `0` center, `+1` full right). |
| `automation` | No | `[]` | Array of `{"at": seconds, "volume": gain}` keyframes on the project timeline (`0 <= at <= duration`, strictly increasing, `volume` in `[0.0, 8.0]`). |
| `ducking` | No | `null` | Optional sidechain ducking object (see below). |
| `type` / `clips` | Exactly one | — | Direct source type (`"file"`, `"tone"`, `"noise"`, `"silence"`) or non-empty array of clip objects. |

### Clip Placement, Trims, Fades & Looping

Both direct single-source tracks and entries inside `clips[]` accept:

| Field | Required | Default | Constraints |
|---|---|---|---|
| `type` | Yes | — | `"file"`, `"tone"`, `"noise"`, or `"silence"`. |
| `start` | No | `0.0` | Timeline placement in seconds (`0 <= start < duration`). |
| `duration` | No | — | Requested playback duration in seconds (`> 0`). Mutually exclusive with `end`. |
| `end` | No | — | Requested timeline end time in seconds (`> start`). Mutually exclusive with `duration`. |
| `trimStart` | No | `0.0` | Start offset into the source (`>= 0`, `< file duration` for files). |
| `trimEnd` | No | `null` | End offset into the source (`> trimStart`, `<= file duration` for files). |
| `loop` | No | `false` | Boolean. Repeats the trimmed source segment across the clip window until `duration`/`end` or project end. |
| `fadeIn` | No | `0.0` | Fade-in duration in seconds (`>= 0`). |
| `fadeOut` | No | `0.0` | Fade-out duration in seconds (`>= 0`). `fadeIn + fadeOut` must not exceed the clip's active audible duration. |
| `fadeCurve` | No | `"linear"` | `"linear"`, `"equalPower"` (quarter-sine), or `"smooth"` (raised cosine). |

Entries inside `clips[]` additionally support per-clip `volume` (`[0.0, 8.0]`, default `1.0`), `pan` (`[-1.0, 1.0]`, default `0.0`), and clip-local `automation` (`at >= 0`). Clips on the same track may overlap freely and are summed before track-level volume, pan, automation, and ducking are applied.

### Source Types

#### `"file"`
| Field | Required | Default | Constraints |
|---|---|---|---|
| `file` | Yes | — | Local audio (or media with audio) path resolved relative to the project JSON file. Decoded via FFmpeg with `-protocol_whitelist file`. |

#### `"tone"`
| Field | Required | Default | Constraints |
|---|---|---|---|
| `frequency` | Yes | — | Positive finite frequency strictly below Nyquist (`0 < frequency < sampleRate / 2`). |
| `endFrequency` | No | `null` | Optional linear chirp target frequency strictly below Nyquist. |
| `waveform` | No | `"sine"` | `"sine"`, `"square"`, `"triangle"`, or `"sawtooth"`. |
| `phase` | No | `0.0` | Initial phase offset in radians. |

#### `"noise"`
| Field | Required | Default | Constraints |
|---|---|---|---|
| `color` | No | `"white"` | `"white"` (flat), `"pink"` (~−3 dB/octave), or `"brown"` (~−6 dB/octave). |
| `seed` | No | `0` | Non-negative integer seed for deterministic `PCG64` generation. Identical seeds always yield bit-identical samples regardless of block boundaries. |

#### `"silence"`
Produces exact digital silence (`0.0`). Accepts no source-specific fields.

### Sidechain Ducking (`ducking`)

| Field | Required | Default | Constraints |
|---|---|---|---|
| `source` | Yes | — | Name of another track in `tracks`. Self-references and circular ducking graphs are rejected. |
| `amount` | No | `0.6` | Fractional gain reduction in `[0.0, 1.0]` when the sidechain is active (e.g. `0.6` reduces level to `0.4`). |
| `threshold` | No | `0.02` | Sidechain RMS threshold in `(0.0, 1.0]` above which ducking engages (ramps linearly from `threshold` to `2 * threshold`). |
| `attack` | No | `0.03` | Attack time constant in seconds `(0.0, 5.0]`. |
| `release` | No | `0.25` | Release time constant in seconds `(0.0, 10.0]`. |

Tracks are evaluated in topological order within each block so a track may duck under any other track regardless of array order, while reported track summaries preserve the declared order.

## Mixing, Pan Law & Safety

- **Sample-accurate placement**: Clip start and end positions map to integer sample indices `round(seconds * sampleRate)`.
- **0 dB-center cosine pan law**: For stereo output, `pan = 0` yields `(1.0, 1.0)` (bit-transparent for centered stereo files and exact peak levels for centered mono sources), `pan = -1` yields `(1.0, 0.0)` (full left), `pan = +1` yields `(0.0, 1.0)` (full right), and intermediate positions attenuate the opposite channel by `cos(|pan| * pi / 2)`.
- **Bounded memory**: Mixing processes `16384` frames per block in float64. Local audio clips open their FFmpeg decoder lazily when active and close it immediately upon completion. Short looped file segments (`<= 524288` frames within a 32 MB global budget) are cached as float32 for fast repetition; longer looped files stream cleanly across passes.
- **Input protection**: `output` must end in `.wav` and cannot resolve to (or hardlink/symlink to) the project JSON or any referenced input audio file.
- **Clipping telemetry**: Samples outside `[-1.0, 1.0]` are clamped before PCM quantization; the return dict reports `peak` (pre-clip maximum absolute amplitude) and `clippedSamples`.

## Return Value

```json
{
  "output": "/abs/path/to/soundtrack.wav",
  "format": "wav",
  "codec": "pcm_s16le",
  "sampleRate": 48000,
  "channels": 2,
  "bitDepth": 16,
  "frames": 264000,
  "duration": 5.5,
  "masterVolume": 0.95,
  "peak": 0.892,
  "clippedSamples": 0,
  "tracks": [
    {
      "name": "voiceover",
      "mute": false,
      "volume": 0.9,
      "pan": 0.0,
      "ducking": null,
      "clips": [
        {
          "type": "file",
          "source": "/abs/path/to/examples/voiceover.wav",
          "start": 0.75,
          "end": 4.069729166666667,
          "duration": 3.319729166666667,
          "loop": false
        }
      ]
    }
  ]
}
```

## Example Project

[examples/soundtrack.json](../examples/soundtrack.json) combines the bundled `examples/voiceover.wav` recording with a stereo-panned harmonic synth bed that ducks beneath the voice, a deterministic seeded pink-noise room layer, and a multi-clip UI cues track.
