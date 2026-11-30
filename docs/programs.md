# Draw a video frame by frame

Use a Python program when you need control over every pixel. The only required inputs are an output clock, a canvas size and a function that draws an image. A screen recording is optional.

```sh
stillloom-video new python -o study.py
stillloom-video program study.py --at 1.5 -o frame.png
stillloom-video program study.py -o study.mp4
```

The installed example draws four oscillators through a closed period. Change their equations, colors or timing directly. A minimal program looks like this:

```python
from PIL import Image, ImageDraw

VIDEO = {"width": 960, "height": 540, "fps": "24000/1001", "duration": 3}

def frame(index, seconds):
    image = Image.new("RGBA", (960, 540), (0, 0, 0, 0))
    x = round(seconds * 280)
    ImageDraw.Draw(image).ellipse((x, 210, x + 80, 290), fill="#ffa264")
    return image
```

`frame` receives the integer frame index and time in seconds. Return a Pillow image or height × width × 3 RGB / × 4 straight RGBA NumPy uint8 array. The encoder streams frames in order and keeps the canvas at its declared size. A PNG preview calls only the requested frame. Use the supplied clock and seeded randomness for reproducible frames. Paths in `VIDEO["audio"]` resolve relative to the program.

| Output | Default encoding |
|---|---|
| MP4 | H.264, alpha composited over `matte` (RGB, default black), AAC if a soundtrack is supplied |
| MOV | ProRes 4444 with straight alpha and PCM audio |
| WebM | VP9 with alpha and Opus audio |
| MKV | Lossless FFV1 with alpha and FLAC audio |
| PNG | Straight-alpha still, selected with `--at` |

Use `VIDEO["codec"]`, `VIDEO["pixel_format"]` and `VIDEO["codec_options"]` for an installed FFmpeg encoder's controls. For example, `{"codec": "libx264", "pixel_format": "yuv444p", "codec_options": {"crf": "14", "preset": "slow"}}` preserves more color detail in UI text. The selected container must support the codecs. FFmpeg reports unsupported combinations. A soundtrack is trimmed or padded with silence to the final frame boundary.

To embed the same renderer in an application or an agent, call `from stillloom_video import render_frames` followed by `render_frames(frame, output_path, **VIDEO)`. Authoring programs run with the current Python process's local access. The JSON compositor handles projects that should remain data.

## Direct timing and motion

`stillloom_video.motion` exposes CSS-style cubic Bézier timing, a damped spring, and scalar keyframe interpolation. A Bézier curve uses normalized progress while a spring uses seconds and can overshoot. The same time input produces the same value when scrubbing backward.

```python
from stillloom_video.motion import cubic_bezier, interpolate, spring

reveal = cubic_bezier(min(seconds / .75, 1), .16, 1, .3, 1)
card_scale = .92 + .08 * spring(seconds, stiffness=190, damping=17)
subtitle_y = interpolate(seconds, [0, .35, 2.5], [490, 450, 450])
```

Check a frame at the start, the first interior hold, the reveal and the end. For a small moving target, inspect the frame at the actual click and the first frame showing the outcome. Use these checks to choose type size, easing and pacing for the content.

To use a generated soundtrack without editing the program, pass `--audio score.wav` to `program`, `html` or `compose`. For a complete example that assembles clips from all three interfaces, use the installed examples directory returned by `stillloom-video guide` and run `python make_reel.py -o reel.mp4` there.

## Reuse the same program with new parameters

A scene can define `build(params)` instead of module-level `VIDEO` and `frame`. Return a pair containing the encoder settings and a frame callback. A context manager may yield the pair to keep a decoder, model or other resource open for the render and close it even after an error.

```python
from PIL import Image

def build(params):
    width, height = params.get("size", [1920, 1080])
    color = params.get("color", "#151c23")
    settings = {"width": width, "height": height, "fps": 30, "duration": 2}
    return settings, lambda index, seconds: Image.new("RGB", (width, height), color)
```

Each program runs in a fresh local Python interpreter, so scenes may use different versions of their own helper modules. The process has the same filesystem permissions as the caller. Run `stillloom-video program scene.py --params look.json -o movie.mp4`. In a recipe, set `args.params` directly. A parameter can reference a file from an earlier editing step.
