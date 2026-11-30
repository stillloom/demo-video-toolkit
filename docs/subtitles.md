# Subtitles and local transcription

Stillloom supports both sidecar subtitle files (`.srt` and `.vtt`) and burned-in timed captions inside a project timeline. You can author captions by hand, generate them locally with `faster-whisper`, or import an existing subtitle file into a copy of a project for frame-by-frame inspection and rendering.

## Optional local transcription

Local speech-to-text uses `faster-whisper` (`>=1.1,<2`) through the optional `speech` extra:

```sh
python -m pip install 'stillloom-video[speech]'
```

Check `ffmpeg`, `ffprobe`, and whether `faster-whisper` is available without triggering any downloads:

```sh
stillloom-video doctor
```

Transcribe any local video or audio file with an audio stream to SubRip (`.srt`) or WebVTT (`.vtt`):

```sh
stillloom-video transcribe recording.mp4 -o captions.vtt
stillloom-video transcribe voiceover.wav --model base --language en -o captions.srt
```

Defaults and behavior:

- **Execution defaults:** `device="cpu"` and `compute_type="int8"`, with `model="tiny"` unless `--model` is supplied.
- **Model downloads:** Running `transcribe` with a model that is not yet cached locally intentionally triggers a one-time download through `faster-whisper`. Subsequent runs reuse the local cache offline. Other commands (`doctor`, `import-subtitles`, `check`, `frame`, `render`) never download models.
- **Audio extraction:** `transcribe` verifies an audio stream exists with `ffprobe`, extracts the first audio stream to temporary 16 kHz mono 16-bit PCM WAV via `ffmpeg`, decodes it to normalized float32 samples for `faster-whisper`, and removes the temporary WAV when finished.
- **Timestamp rounding and bounds:** Segment times are rounded half-up to integer milliseconds before splitting into hours, minutes, and seconds, so boundary values such as `59.9996` roll over cleanly to `00:01:00,000` (`.srt`) or `00:01:00.000` (`.vtt`). Segment end times are clamped to the extracted audio duration so generated captions import cleanly without exceeding timeline bounds.
- **Atomicity:** Output files are written to a sibling temporary file, synced, and renamed into place. Validation, extraction, or transcription errors leave any existing destination file untouched.

A generated `.vtt` sidecar can also be passed directly to `stillloom-video bundle --captions captions.vtt` for closed captions in the portable HTML player.

## Import captions into a project

Turn an `.srt` or `.vtt` file into editable timed caption overlays in a copy of an existing project:

```sh
stillloom-video import-subtitles examples/settings.json captions.vtt -o out/subtitled.json
stillloom-video check out/subtitled.json
stillloom-video frame out/subtitled.json --at 1.5 -o out/preview.png
stillloom-video render out/subtitled.json -o out/subtitled.mp4
```

What `import-subtitles` does:

1. Validates the input project with `load_project` and parses all cues from the `.srt` or `.vtt` file.
2. Preserves all existing project layers (`canvas`, `flyIn`, `zooms`, `spotlights`, `cursor`, `loupes`, `poses`, and any existing `overlays`) and appends the imported cues to `overlays`.
3. Rebases `source` relative to the output JSON directory so the copied project remains portable when written to a different folder.
4. Validates the generated copy with `load_project` before atomically committing the output file, leaving the source project, caption file, and any existing output untouched on error.

Run `stillloom-video check` (or `validate_duration`) to confirm all imported caption cues finish within the source video duration.

## Supported subtitle formats

- **SubRip (`.srt`):** UTF-8 (with or without BOM), numeric cue index, `HH:MM:SS,mmm --> HH:MM:SS,mmm` timing line (comma millisecond separator), and one or more text lines separated by blank lines.
- **WebVTT (`.vtt`):** UTF-8 (with or without BOM) starting with a `WEBVTT` header followed by a blank line, optional cue identifiers, `HH:MM:SS.mmm` or `MM:SS.mmm` timestamps (dot millisecond separator), optional cue settings (`align:center`, `line:85%`, etc.), and one or more text lines. `NOTE`, `STYLE`, and `REGION` blocks are ignored.
- Inline subtitle formatting tags (such as `<i>`, `<b>`, `<c>`, `<v>`, and inline WebVTT timestamps) are stripped and HTML entities are unescaped into plain caption text. Every cue must have `end > start` and non-empty text.

## Caption overlay format

Each imported cue is emitted into `project["overlays"]` as a minimal `caption` overlay accepted by `stillloom_video.overlays.parse_overlays`:

```json
{
  "type": "caption",
  "start": 0.5,
  "end": 2.4,
  "text": "Turn on weekly summaries."
}
```

When loaded by `load_project`, `stillloom_video.overlays.parse_overlays` normalizes defaults (`space: "canvas"`, `position: "bottom"`, `align: "center"`, `size: 0.042`, `color: "#f8fafc"`, `background: "#0f172a"`, `opacity: 0.86`, `maxWidth: 0.84`, and `ease: min(0.2, (end - start) / 2)`). You can edit any imported overlay entry in the generated project JSON to customize styling or placement.

## Python API

```python
from pathlib import Path
from stillloom_video.subtitles import import_subtitles, transcribe

transcribe(Path("recording.mp4"), Path("captions.vtt"), model="tiny", language="en")
import_subtitles(Path("edit.json"), Path("captions.vtt"), Path("edit-captioned.json"))
```

## Cut a recording by caption

Use `select-cues` to make a rough cut from an SRT or VTT sidecar. Cue numbers
start at 1 and follow file order. Read the caption text, then pass the numbers
in playback order. Each selected cue contributes its source interval to the
sequence. Gaps between selections drop out, and audio follows the picture.

For example, show the confirmation first, then the action that triggered it:

```sh
stillloom-video select-cues examples/weekly-launch.mp4 examples/weekly-captions.vtt --cues 3 2 -o out/edit.json
stillloom-video assemble out/edit.json -o out/confirmation-first.mp4
```

Adjust `trimStart` and `trimEnd` in the generated scenes to include a breath
or tighten a cut. Selection works at cue granularity. For a cut within a
spoken line, adjust its trim against the recording. Caption times must use
the source recording's clock.

For the same edit and render in one command, run
`stillloom-video recipe examples/confirmation-first.recipe.json -o out/cue-demo`.
Python and MCP expose `select_cues`, and recipes use `select-cues`.

## Deliver one MP4 with switchable captions

Package the original weekly settings demo with a text track that viewers can
toggle in a player with MP4 subtitle support. The video and audio streams are
copied, so packaging takes no additional video encode. The output contains
one subtitle track. Earlier subtitle tracks in the input movie are replaced.

```sh
stillloom-video embed-captions examples/settings.mp4 examples/weekly-captions.vtt --language eng -o out/weekly-captioned.mp4
ffmpeg -v error -i out/weekly-captioned.mp4 -map 0:s:0 -f srt -
```

Use plain-text SRT or WebVTT cues in playback order, with each cue ending
before or at the next cue's start and within the movie duration. Use a
three-letter language code such as `eng` or `fra`. Edit the example VTT and
run `stillloom-video recipe examples/captioned-mp4.recipe.json -o out/delivery`
to rebuild the file. Open it in VLC, select the English subtitle track, and
seek to 4.2 seconds to preview “Check the confirmation”.

The Python function is `stillloom_video.export.embed_captions`. The MCP tool
is `embed_captions` and accepts the same source, captions, output and language.

For a quick captioned frame using an FFmpeg build with the `subtitles`
filter, decode from the start so the subtitle renderer sees the movie clock:

```sh
ffmpeg -i out/weekly-captioned.mp4 -vf subtitles=out/weekly-captioned.mp4 -ss 4.5 -frames:v 1 out/confirmation.png
```

For a portrait delivery, reframe and render the project first, then run
`embed-captions` on that finished MP4. Caption timestamps carry over when
the edit keeps the original timing.

```sh
stillloom-video reframe examples/settings.json --profile portrait --width 360 -o out/phone.json
stillloom-video render out/phone.json -o out/phone.mp4
stillloom-video embed-captions out/phone.mp4 examples/weekly-captions.vtt -o out/phone-captioned.mp4
```
