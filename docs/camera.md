# Direct a camera move

Use `canvas.fit: "contain"` to keep an entire source window visible. Use `"cover"` to fill the padded window and crop overflow around the source center. Both preserve the source aspect ratio. To make a vertical cut of a landscape demo, run:

```sh
stillloom-video reframe examples/settings.json --layout portrait -o vertical.json
stillloom-video frame vertical.json --at 4.2 -o confirmation.png
stillloom-video render vertical.json -o vertical.mp4
```

In a cover layout, a zoom with scale 1 can pan between targets at the original magnification. The camera clamps to the recorded pixels at the edges. A scale above 1 also zooms in. Use a cue's `center` as its starting target and optional `keyframes` to follow subsequent positions:

```json
{"start": 1, "end": 5, "scale": 1.5, "ease": 0.25, "center": [0.85, 0.4],
 "keyframes": [{"at": 3, "center": [0.2, 0.6]}]}
```

A spotlight can follow a moving control or change size. Give it a source-space `rect`, followed by keyframes with `at` and `rect`. Times are absolute seconds in the shot and must increase. Each track uses smooth interpolation and holds its final target until the cue ends. `ease` separately controls entering and leaving the effect. Inspect both sides of a cut whenever the intended action and its result are far apart.

## Generate voice-over

```sh
stillloom-video narrate examples/voiceover.txt -o voiceover.wav
```

Pass the WAV to the sequence's narration track. Set `--voice` to an installed voice and `--rate` to the desired words per minute (80–400). macOS uses its installed speech synthesizer. Other systems use eSpeak NG or eSpeak on PATH. Voice selection and pronunciation depend on installed language packs.

The default `reframe --fit focus` uses the extents of spotlight rectangles and nearby camera targets to choose the window's aspect ratio. It can leave space above and below a portrait window to fit a long confirmation label. Inspect the result between cues, particularly during camera travel. Pass `--fit cover` for a full-height crop or `--fit contain` to keep the entire source visible. Set `canvas.frame` to `plain`, `browser` or `device` for a frameless card, a window with a title bar or a dark bezel. The chrome follows the screen through the fly-in.

## Direct a pointer and a magnifier

Set `cursor` on footage recorded with the system cursor hidden. The track interpolates source positions, lands on each keyframe and draws a ripple when a key has `click: true`. The first and last points hold to the interval boundaries. Existing pointers baked into imported footage remain visible.

```json
{
  "cursor": {"start": 0, "end": 4, "size": 0.05,
    "keyframes": [{"at": 0, "point": [0.5, 0.6]},
                  {"at": 1.5, "point": [0.84, 0.36], "click": true}]},
  "loupes": [{"start": 0.8, "end": 2.5, "center": [0.84, 0.36],
              "scale": 2, "radius": 0.12}]
}
```

A loupe magnifies pixels inside a circular lens and preserves the surrounding screen. Radius and pointer size are fractions of the source's shorter edge. Both are applied to the screen before the camera moves.

## Tilt, orbit or push in on the screen

Use `poses` to animate the entire window, its chrome and its shadow. Each pose has an absolute time and optional `pitch`, `yaw` and `roll` in degrees, `x` and `y` displacement as fractions of the canvas, `scale` and `opacity`. Omitted fields take the neutral value at that key. The renderer smoothly interpolates complete poses, and holds the first and last pose outside their keyframe range.

```json
{"poses": [{"at": 0, "yaw": -32, "pitch": 10, "x": -0.2, "scale": 0.84},
           {"at": 1.4},
           {"at": 3.8},
           {"at": 5.4, "yaw": 16, "x": 0.04, "scale": 1.08}]}
```

## Track a target in imported footage

Select a distinctive label, icon or textured object in the first frame of the interval.
Measure its left, top, width and height as fractions of the source width and height.
For example, follow the “Weekly summary” label as the settings recording pans upward:

```sh
stillloom-video recipe examples/track-target.recipe.json -o tracking-demo
stillloom-video verify tracking-demo/track.json tracking-demo/tracked.mp4
```

For another recording, run the tracking step directly:

```sh
stillloom-video track-target take.mp4 --rect 0.09 0.36 0.25 0.1 --start 1 --end 3 -o tracked.json
stillloom-video frame tracked.json --at 2 -o review.png
stillloom-video render tracked.json -o tracked.mp4
```

The project plays the full recording. The spotlight follows the selected patch during the requested interval.
Adjust its initial `rect` or later `keyframes` in the JSON, or copy the spotlight into another project for the same source.
If the match loses confidence, the spotlight ends at that frame. The tracking report sets `stopped_early` and gives the time in `lost_at`. The tracker follows translations at a fixed size. Repeated icons can give ambiguous matches. Split the interval at cuts or occlusions and select a fresh patch when its appearance changes.

Python and MCP expose `track_target`. Recipes use the operation name `track-target`.
