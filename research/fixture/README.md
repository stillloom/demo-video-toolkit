# Can an agent revise a spotlight demo without filming it again?

**Tested with Screenplay 0.1.7 on macOS.** An agent was given an original local settings page. Pressing a button changes its label immediately, then shows a confirmation 650 ms later in a different part of the page. Four flat color patches aid pixel sampling. The scenario clicks the button and spotlights the confirmation. It contains no hand-entered target coordinates. [Original scene](settings.html) · [Scenario](scenario.json) · [Reference MP4](screenplay-reference.mp4) · [Pinned Screenplay source](https://github.com/gmpetrov/agent-screenplay/tree/b1a5da340898bb9ba56dbf0b1fc496f6557549d8)

| Check | Observed result |
|---|---|
| Rehearse | The CLI resolved both the button and the delayed confirmation in a local browser. |
| Record | The saved take located the click at source (802.4, 191.9). The confirmation's bounding box was (48.0, 295.0, 251.2, 50.1), in source CSS pixels. |
| Inspect | The storyboard sampled the right-side button at 1.6 s and the left-side confirmation at 4.4 s. The latter remained legible inside the bright mask while the recording around it was dimmed. |
| Export | FFprobe reported H.264, YUV420p, 960 × 540, 30 fps, 211 frames, 7.033333 seconds. The final output includes framing, zoom and a spotlight supplied by Screenplay. |
| Revise | Changed only the background from the glacier preset to solid #6f4082, then used the render command. Both exports had 211 frames. The SHA-256 of the saved take JSON stayed identical. In decoded frame 132, pixel (2,2) changed from RGB (131,179,245) to (112,64,130); (500,200) stayed (109,112,121) and (180,259) stayed (211,233,221). |

### Repeat the test

In a scratch copy of this folder, use Node 20+ and a Screenplay-compatible Chromium installation. The upstream command names below use its published version. We built the matching source revision in a temporary directory and used local FFmpeg 8.0.1 and Node 24.13.1.

```sh
npx --yes agent-screenplay@0.1.7 check scenario.json --json
npx --yes agent-screenplay@0.1.7 record scenario.json --json
```

Keep the capture directory. Change the background field in the scenario, then run:

```sh
npx --yes agent-screenplay@0.1.7 render scenario.json --json
```

This exercise verifies a style-only revision on one captured browser interaction. Timing and fonts can differ by host. A captured take already contains element boxes, so it does not establish that a tool can infer the same target from an arbitrary MP4.

## Importing the rendered MP4 into a second editor

**Tested with OpenScreen 2.4.0 for Apple silicon.** We used the release executable to import the Screenplay MP4 as ordinary footage. It had no cursor sidecar. The visible pointer and spotlight in the source were already baked in. The test asks whether OpenScreen can add another directed camera move and what magnification it actually renders. The download matched the release SHA-256 `b4051852434dded2dcff2f358ad94978bd7149fffe2c5c19d1711c4a53ce1845`. [Release](https://github.com/getopenscreen/openscreen/releases/tag/v2.4.0) · [Versioned CLI reference](https://github.com/getopenscreen/openscreen/blob/v2.4.0/website/docs/cli.md)

| Operation | Result |
|---|---|
| Load version-2 project with only a source path and empty editor | The info command found the media, no cursor capture mode, zero zooms and zero annotations. |
| Export with automatic zoom enabled | The CLI reported zero regions from telemetry. Export still succeeded, retaining 211 video frames and adding a silent AAC stream to the video-only input. |
| Add one manual zoom at normalized (0.23, 0.49), 3.0–5.7 s | On the 960 × 540 source, nominal depths 3 and 6 (1.8× and 5×) both yielded a measured 1.250× across all six sampled interior frames. At frame 132 the depth-3 fit had 164 inliers. |
| Repeat with doubled input dimensions | After scaling the source to 1920 × 1080, the depth-3 result at frame 132 measured 1.800× against the corresponding 1080p baseline, with 368 inliers. Upscaling this control image did not add detail. |

OpenScreen's compositor limits a zoom using source dimensions, crop and the screen's resting size. Its scale function caps magnification at two output pixels per source pixel, with a 1080-pixel reference short side. This explains why a preset and the resulting image can differ. For an agent interface, report both the requested scale and effective scale when a quality policy clamps the move. [Scale calculation](https://github.com/getopenscreen/openscreen/blob/v2.4.0/src/lib/ai-edition/timeline/zoom-scale.ts) · [Compositor](https://github.com/getopenscreen/openscreen/blob/v2.4.0/src/native/sceneDescription.ts)

To reproduce, place an OpenScreen project beside the supplied MP4. Use an absolute source path, export once with an empty editor, then add the region below and export again. Use `export file.openscreen -o output.mp4 --fps 30 --quality source --json` for the 540p pair. For the 1080p pair, scale the source to 1920 × 1080 first and use `--quality good`. Compare corresponding decoded grayscale frames with SIFT, nearest-neighbor ratio 0.70 and partial-affine RANSAC at 2 px. Use the length of the transform's first column. The six 540p interior frame numbers were 98, 105, 120, 132, 150 and 162. Frames 0, 60 and 200 of the depth-3 run matched the baseline at 1.000×.

```json
{
  "version": 2,
  "media": { "screenVideoPath": "/absolute/path/to/screenplay-reference.mp4" },
  "editor": {
    "zoomRegions": [{
      "id": "result", "startMs": 3000, "endMs": 5700, "depth": 3,
      "focus": { "cx": 0.23, "cy": 0.49 },
      "focusMode": "manual", "source": "manual"
    }]
  }
}
```
