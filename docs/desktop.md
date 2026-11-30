# Local Desktop Capture

`stillloom_video.desktop` records a bounded local desktop clip directly to an H.264/AAC `.mp4` using the installed `ffmpeg` and `ffprobe` binaries. The resulting MP4 uses even dimensions, square pixels (`setsar=1`), `yuv420p`, and `+faststart`, so it feeds straight into `stillloom-video probe`, `storyboard`, `init`, `frame`, and `render`.

## Public API

```python
from pathlib import Path
from stillloom_video.desktop import list_devices, record_desktop

devices = list_devices()
result = record_desktop(
    output=Path("recording.mp4"),
    duration=5.0,
    display=None,   # platform default display
    fps=30,         # integer 1–120
    audio=None,     # explicit opt-in; None never opens an audio device
)
```

### `record_desktop(output, duration, display=None, fps=30, audio=None) -> dict`

| Parameter | Type | Constraints & defaults |
|---|---|---|
| `output` | `Path` | Must end in `.mp4`, must not be a directory, and must not resolve to any protected input file. Parent directories are created only after argument validation succeeds. |
| `duration` | `float` | Bounded finite number in seconds: `0.1 <= duration <= 3600` (`MIN_DURATION` to `MAX_DURATION`). |
| `display` | `str \| None` | Optional platform display selector. `None` uses the platform default (`Capture screen 0` on macOS, `$DISPLAY` on Linux, `desktop` on Windows). |
| `fps` | `int` | Target integer frame rate: `1 <= fps <= 120` (default `30`). |
| `audio` | `str \| None` | Explicit optional audio device. `None` (default) disables audio capture (`-an`) and never opens a microphone or loopback device. |

On success, `record_desktop` returns a JSON-serializable dictionary verified with `ffprobe`:

```json
{
  "output": "/abs/path/to/recording.mp4",
  "format": "mp4",
  "platform": "darwin",
  "backend": "avfoundation",
  "display": "Capture screen 0",
  "audio": null,
  "audio_backend": null,
  "width": 1440,
  "height": 900,
  "fps": 30,
  "requested_duration": 5.0,
  "duration": 5.0,
  "has_audio": false
}
```

### `list_devices() -> dict`

Discovers available displays and audio inputs for the current OS without starting a recording:

```json
{
  "platform": "darwin",
  "backend": "avfoundation",
  "audio_backends": ["avfoundation"],
  "displays": [
    {"id": "1", "name": "Capture screen 0", "default": true}
  ],
  "video_devices": [
    {"id": "0", "name": "FaceTime HD Camera", "kind": "camera"},
    {"id": "1", "name": "Capture screen 0", "kind": "screen"}
  ],
  "audio_devices": [
    {"id": "0", "name": "MacBook Pro Microphone", "backend": "avfoundation", "spec": "avfoundation:0"}
  ],
  "notes": []
}
```

## Platform Backends and Device Naming

Audio is strictly opt-in. Cross-platform audio prefixes (for example `pulse:default` on macOS or `avfoundation:0` on Linux) fail fast with `ValueError`.

| Platform | Video backend | Default `display` | Valid `display` values | Optional `audio` naming |
|---|---|---|---|---|
| macOS (`darwin`) | `avfoundation` | `Capture screen 0` | Screen name or index (e.g. `Capture screen 0`, `1`). Must not include `:` so audio cannot be smuggled into `display`. | `<index-or-name>` or `avfoundation:<index-or-name>` (e.g. `0`, `avfoundation:0`, `BlackHole 2ch`). |
| Linux (`linux`) | `x11grab` | `$DISPLAY` | X11 display string containing `:` (e.g. `:0`, `:0.0`, `:99.0`, `:0.0+100,200`). | `pulse:<source>` (default backend when unprefixed, including PipeWire-Pulse) or `alsa:<device>` (e.g. `pulse:default`, `alsa:hw:0,0`). |
| Windows (`win32`) | `gdigrab` | `desktop` | `desktop`, `title=<window title>`, or `hwnd=<handle>`. | `<device>`, `audio=<device>`, `dshow:<device>`, or `dshow:audio=<device>` (all normalized to DirectShow `-f dshow -i audio=<device>`). |

### Platform Notes & Permissions

- **macOS (`avfoundation`)**: Screen capture requires **System Settings → Privacy & Security → Screen Recording** permission for the terminal or runner process. Optional audio capture additionally requires **Microphone** permission (or a loopback virtual device such as BlackHole for system audio). Cursors are captured via `-capture_cursor 1`.
- **Linux (`x11grab`)**: Requires an active X11 server, XWayland `DISPLAY`, or headless `Xvfb`. If `WAYLAND_DISPLAY` is set without `DISPLAY`, `record_desktop` raises a descriptive `RuntimeError`. `list_devices()` inspects `$DISPLAY` and `/tmp/.X11-unix/X*` for displays, and uses `pactl list short sources` and `arecord -l` when installed for audio discovery. Cursors are captured via `-draw_mouse 1`.
- **Windows (`gdigrab` + `dshow`)**: `display="desktop"` captures the virtual desktop across monitors; `title=<window>` or `hwnd=<handle>` captures a single window. `list_devices()` queries FFmpeg's DirectShow device list for audio inputs. Cursors are captured via `-draw_mouse 1`.

## Reliability & Safety Guarantees

- **Atomic outputs**: FFmpeg encodes into a private temporary file in `output.parent` (`.<name>.<random>.tmp.mp4`). Only after FFmpeg exits cleanly and `ffprobe` confirms a valid MP4 (including an audio stream whenever `audio` was requested) is the file synced and committed via `os.replace`. Failed, timed-out, or interrupted runs remove the temp file and leave any pre-existing file at `output` untouched.
- **No silent input overwrites**: Outputs must end in `.mp4`, cannot be a directory, and are rejected if they resolve to or hardlink to any protected input path.
- **Bounded capture & watchdog timeout**: Every FFmpeg command enforces `-t <duration>` on output streams, backed by a Python watchdog timeout (`max(duration * 2 + 15, duration + 30)` seconds) so stalled capture devices cannot hang forever.
- **Robust shutdown**: On timeout, cancellation, or `KeyboardInterrupt`, the runner stops FFmpeg gracefully (`q\n` on stdin → `SIGINT` on POSIX → `SIGTERM` → `SIGKILL`), preventing orphaned background capture processes and cleaning up temporary files.
- **Even dimensions**: Video output runs through `scale=trunc(iw/2)*2:trunc(ih/2)*2,setsar=1` so odd-sized windows or custom X11 displays never fail H.264 `yuv420p` encoding.

## Offline Verification

`tests/test_desktop.py` verifies platform command assembly for macOS, Linux, and Windows, device list parsers, input validation, atomic failure preservation, and graceful shutdown without ever capturing the user's real desktop or microphone. End-to-end FFmpeg/ffprobe tests run offline using synthetic `lavfi` inputs (`testsrc2` with odd dimensions + `sine`), and an isolated headless `Xvfb` capture test runs automatically on Linux when `Xvfb` is installed.
