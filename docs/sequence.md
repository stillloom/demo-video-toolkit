# Multi-Scene Sequence Assembly

`stillloom_video.sequence` assembles a JSON sequence of named scenes into one normalized H.264/AAC MP4 launch movie. Each scene references either a local video file or an existing Stillloom project JSON file, so directed shots (`flyIn`, `zooms`, `spotlights`) and raw recordings can be edited together in one deterministic pass.

## Python API

```python
from pathlib import Path
from stillloom_video.sequence import assemble

result = assemble(Path("examples/launch.sequence.json"), Path("launch.mp4"))
```

`assemble(sequence: Path, output: Path) -> dict` validates the sequence, renders any referenced Stillloom projects into an isolated temporary workspace using the existing renderer, normalizes every scene to a shared canvas, frame rate, and audio format, mixes optional narration and music overlays, verifies the finished MP4 with `ffprobe`, and atomically moves it into place.

If validation, rendering, encoding, or verification fails, any existing file at `output` is left untouched.

## Sequence JSON Schema

All file paths (`file`, `project`, `audio.narration.source`, `audio.music.source`) resolve relative to the sequence JSON file. Unknown keys, duplicate JSON keys, and non-finite numbers (`NaN`, `Infinity`) are rejected.

```json
{
  "version": 1,
  "canvas": {
    "width": 1280,
    "height": 720,
    "fps": 30,
    "fit": "contain",
    "background": "#14283d"
  },
  "audio": {
    "sampleRate": 48000,
    "channels": 2,
    "narration": {
      "source": "voiceover.wav",
      "gain": 1.0,
      "start": 0.25,
      "trimStart": 0,
      "trimEnd": null,
      "loop": false,
      "fadeIn": 0.05,
      "fadeOut": 0.1
    },
    "music": {
      "source": "bed.wav",
      "gain": 0.22,
      "start": 0,
      "loop": true,
      "fadeIn": 0.5,
      "fadeOut": 1.0
    }
  },
  "scenes": [
    {
      "name": "raw-overview",
      "file": "settings.mp4",
      "trimStart": 0,
      "trimEnd": 2.0,
      "speed": 1.25
    },
    {
      "name": "directed-walkthrough",
      "project": "settings.json",
      "trimStart": 0,
      "trimEnd": 5.9,
      "speed": 1.0,
      "holdLast": 0.6,
      "gain": 1.0,
      "fit": "contain"
    }
  ]
}
```

### Top-Level Fields

| Field | Required | Default | Description |
|---|---|---|---|
| `version` | Yes | — | Must be `1`. |
| `canvas` | No | `1280×720 @ 30fps`, `contain`, `#000000` | Shared output video geometry and frame rate. |
| `audio` | No | `48000 Hz`, stereo, no overlays | Shared audio format and optional `narration` / `music` tracks. |
| `scenes` | Yes | — | Non-empty ordered array of named scene definitions. |

### `canvas`

| Field | Type | Default | Constraints |
|---|---|---|---|
| `width` | integer | `1280` | Even integer in `64..7680`. |
| `height` | integer | `720` | Even integer in `64..7680`. |
| `fps` | integer | `30` | Integer in `1..120`. |
| `fit` | string | `"contain"` | `"contain"` (letterbox/pillarbox without distortion) or `"cover"` (scale and center-crop without distortion). |
| `background` | string | `"#000000"` | 6-digit hex color used to pad letterboxed or pillarboxed frames. |

### `scenes[]`

Scenes play strictly in array order. Every scene must have a unique `name` and specify **exactly one** of `file` or `project`.

| Field | Type | Default | Constraints |
|---|---|---|---|
| `name` | string | — | Required non-empty unique scene name (no control characters). |
| `file` | string | — | Path to a local video file. Mutually exclusive with `project`. |
| `project` | string | — | Path to a valid Stillloom project JSON file. Rendered via the existing Stillloom renderer before normalization. |
| `trimStart` | number | `0` | Start offset in source clip seconds (`>= 0`, `< clip duration`). |
| `trimEnd` | number \| null | `null` | End offset in source clip seconds (`> trimStart`, `<= clip duration`). `null` or omitted plays to clip end. |
| `speed` | number | `1.0` | Playback speed multiplier in `[0.25, 8.0]`. Scales both video and clip audio (`atempo`). |
| `holdLast` | number | `0` | Seconds in `[0, 300]` to freeze the final frame of the trimmed clip. Audio is padded with silence during the hold. |
| `gain` | number | `1.0` | Linear gain multiplier in `[0.0, 8.0]` for the scene's own audio (`0` mutes clip audio). |
| `fit` | string | `canvas.fit` | Optional per-scene `"contain"` or `"cover"` override. |

#### Scene Timing Formula

- Source segment duration: `segment = (trimEnd ?? clipDuration) - trimStart`
- Played duration: `played = segment / speed` (must be at least one output frame, `1 / fps`)
- Output frames: `playedFrames = round(played * fps)` and `holdFrames = round(holdLast * fps)`
- Scene duration in output: `(playedFrames + holdFrames) / fps`

### `audio`

| Field | Type | Default | Constraints |
|---|---|---|---|
| `sampleRate` | integer | `48000` | Integer in `8000..192000`. |
| `channels` | integer | `2` | `1` (mono) or `2` (stereo). |
| `narration` | object \| null | `null` | Optional narration audio overlay. |
| `music` | object \| null | `null` | Optional background music audio overlay. |

Each overlay (`narration` or `music`) supports:

| Field | Type | Default | Constraints |
|---|---|---|---|
| `source` | string | — | Required local audio (or media with audio) file path. |
| `gain` | number | `1.0` | Linear gain multiplier in `[0.0, 8.0]`. |
| `start` | number | `0` | Start time on the assembled movie timeline (`>= 0`, `< total duration`). |
| `trimStart` | number | `0` | Start offset in source audio seconds (`>= 0`, `< audio duration`). |
| `trimEnd` | number \| null | `null` | End offset in source audio seconds (`> trimStart`, `<= audio duration`). |
| `loop` | boolean | `false` | If `true`, repeats the trimmed overlay until the end of the movie. |
| `fadeIn` | number | `0` | Fade-in duration in seconds (`>= 0`). |
| `fadeOut` | number | `0` | Fade-out duration in seconds (`>= 0`). `fadeIn + fadeOut` must not exceed the active overlay duration. |

## Normalization & Audio Mixing Rules

- **Aspect ratio**: Source display dimensions account for sample aspect ratio (SAR) and rotation metadata. Every scene is scaled with Lanczos filtering to square pixels (`setsar=1`) and either padded (`contain`) or center-cropped (`cover`) to `canvas.width × canvas.height` without stretching.
- **Frame rate & pixel format**: Mixed frame rates are normalized to constant `canvas.fps` and `yuv420p` H.264 (`libx264`).
- **No audio**: If no scene contains an audio stream and neither `narration` nor `music` is set, the output MP4 omits the audio track (`has_audio: false`).
- **Mixed audio + silent clips**: If any scene has audio or any overlay is provided, every silent scene receives matching digital silence so multi-clip concatenation stays in exact A/V sync.
- **Gain mixing**: Overlays and the concatenated scene audio bed are mixed without automatic `amix` attenuation (`normalize=0`), so declared linear `gain` values are preserved directly.

## Safety & Verification

- **Local-only FFmpeg**: All `ffmpeg` and `ffprobe` invocations run without a shell (`stdin=DEVNULL`, `-nostdin`, `-xerror`) with `-protocol_whitelist file` enforced on every local input.
- **Input protection**: `output` must end in `.mp4` and must not resolve to the sequence file, any scene clip, any referenced project, any project source, or any audio overlay.
- **Atomic verified output**: The assembled MP4 is encoded to a temporary file next to `output`, verified with `ffprobe` (existence, dimensions, frame count, duration, and audio stream presence/sample rate/channels/duration), and moved into place via `os.replace`.

## Return Value

`assemble()` returns a JSON-serializable dictionary:

```json
{
  "output": "/abs/path/to/launch.mp4",
  "format": "mp4",
  "width": 1280,
  "height": 720,
  "fps": 30,
  "frames": 243,
  "duration": 8.1,
  "has_audio": false,
  "audio": null,
  "scenes": [
    {
      "name": "raw-overview",
      "sourceType": "file",
      "source": "/abs/path/to/examples/settings.mp4",
      "start": 0.0,
      "end": 1.6,
      "duration": 1.6,
      "trimStart": 0.0,
      "trimEnd": 2.0,
      "speed": 1.25,
      "holdLast": 0.0,
      "frames": 48,
      "has_audio": false
    }
  ]
}
```

## Example Sequence

[examples/launch.sequence.json](../examples/launch.sequence.json) combines the raw capture (`examples/settings.mp4`, 960×540) at 1.25× speed with the directed Stillloom project (`examples/settings.json`, 1280×720) and a 0.6s hold on the final spotlighted frame.

## Transition between scenes

Put `"transition": {"type": "fade", "duration": 0.4}` on an incoming scene. The effect overlaps its beginning with the preceding scene's ending, and fades both audio tracks across the same interval. Supported transitions include `fade`, `fadeblack`, `dissolve`, `wipeleft`, `wiperight`, `slideleft`, `slideright`, `smoothup` and `circleopen`. Durations round to whole frames and each affected scene must retain a frame outside its transitions. The assembly result reports the adjusted scene start times, which can also be used for player chapters.

## Synchronize camera angles

Mark one event visible or audible in every take, such as a clap, flash or button
press. Read its timestamp in seconds from each **source**. Two cameras can see
the same event at different file timestamps because recording started at
different times. A single cue aligns recordings that run at the same speed.
For long takes, check a second event near the end for clock drift.

The [editable camera edit](../examples/settings-angles.recipe.json) uses the original
notification-settings recording and a cropped view that starts one second
later. The button first changes to “Saving…” at 2.4 seconds in the wide take
and 1.4 seconds in the detail take. The edit cuts in to show the button change
and returns to the wide view for the confirmation. To reproduce the detail
take from the repository root:

```sh
ffmpeg -ss 1 -i examples/settings.mp4 -vf crop=576:324:384:30 \
  -an -c:v libx264 -crf 15 settings-button.mp4
```

Watch the [five-second assembled edit](media/settings-angles.mp4), or rebuild it
and inspect the detail shot:

```sh
stillloom-video recipe examples/settings-angles.recipe.json -o angles
ffmpeg -ss 1.5 -i angles/preview.mp4 -frames:v 1 detail.png
```

To revise the camera choices, change the recipe's `switches`. For the same
edit without a recipe, run:

```sh
stillloom-video sync-cameras --camera wide=examples/settings.mp4@2.4 \
  --camera detail=examples/settings-button.mp4@1.4 \
  --switch detail@1 --switch wide@2 -o edit.json
stillloom-video assemble edit.json -o preview.mp4
```

Time zero is the first instant covered by **all** cameras. Here it maps to
1 second in the wide take and 0 seconds in the detail take. The first camera
opens the edit. Switch times and optional `--start` and `--end` are seconds
from this common origin. Cuts use the output frame clock. By default, audio
follows the selected angle. Pass `--audio NAME` to keep one camera's recorded
audio across cuts. Both example takes are silent.

Python exposes `stillloom_video.sync.sync_cameras`, and MCP exposes
`sync_cameras`. Pass the recipe's camera and switch arrays, replace each
source reference with its local path, and supply an output JSON path.
