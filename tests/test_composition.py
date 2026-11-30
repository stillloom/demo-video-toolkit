"""Comprehensive tests for stillloom_video.composition."""

from __future__ import annotations

import json
import math
from pathlib import Path
import struct
import subprocess
import tempfile
import unittest
import wave

import numpy as np
from PIL import Image

from stillloom_video.composition import (
    CompositionRenderer,
    compile_composition,
    load_composition,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
EXAMPLE_COMPOSITION = REPO_ROOT / "examples" / "composition.json"


def _write_json(path: Path, payload: dict) -> Path:
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def _make_wav(path: Path, duration: float = 0.5, sample_rate: int = 16000) -> Path:
    n_samples = max(1, int(round(duration * sample_rate)))
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        frames = bytearray()
        for i in range(n_samples):
            sample = int(8000 * math.sin(2.0 * math.pi * 440.0 * i / sample_rate))
            frames.extend(struct.pack("<h", sample))
        wf.writeframes(bytes(frames))
    return path


def _make_numbered_video(
    path: Path,
    frame_colors: list[tuple[int, int, int]],
    *,
    width: int = 64,
    height: int = 48,
    fps: int = 10,
) -> Path:
    """Create a small deterministic MP4 where each frame has a distinct solid RGB color."""
    raw = bytearray()
    for r, g, b in frame_colors:
        block = np.empty((height, width, 3), dtype=np.uint8)
        block[:, :, 0] = r
        block[:, :, 1] = g
        block[:, :, 2] = b
        raw.extend(block.tobytes())

    cmd = [
        "ffmpeg",
        "-nostdin",
        "-hide_banner",
        "-v",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{width}x{height}",
        "-r",
        str(fps),
        "-i",
        "pipe:0",
        "-c:v",
        "libx264",
        "-preset",
        "ultrafast",
        "-crf",
        "0",
        "-pix_fmt",
        "yuv444p",
        str(path),
    ]
    res = subprocess.run(cmd, input=bytes(raw), capture_output=True, check=False)
    if res.returncode != 0:
        raise RuntimeError(f"failed to synthesize test video: {res.stderr.decode('utf-8', 'replace')}")
    return path


class CompositionCanvasAndStraightAlphaTest(unittest.TestCase):
    def test_empty_layers_and_straight_rgba_background(self):
        with tempfile.TemporaryDirectory() as tmp:
            comp_path = _write_json(
                Path(tmp) / "comp.json",
                {
                    "version": 1,
                    "canvas": {
                        "width": 64,
                        "height": 48,
                        "fps": 24,
                        "duration": 1.5,
                        "background": [12, 34, 56, 128],
                    },
                    "layers": [],
                },
            )
            spec, renderer = compile_composition(comp_path)
            try:
                self.assertIsInstance(renderer, CompositionRenderer)
                self.assertEqual(spec["width"], 64)
                self.assertEqual(spec["height"], 48)
                self.assertEqual(spec["fps"], 24)
                self.assertAlmostEqual(spec["duration"], 1.5)
                self.assertEqual(spec["frames"], 36)
                self.assertIsNone(spec["audio"])
                self.assertEqual(spec["background"], [12, 34, 56, 128])
                json.dumps(spec)

                frame = renderer(0, 0.0)
                self.assertEqual(frame.shape, (48, 64, 4))
                self.assertEqual(frame.dtype, np.uint8)
                self.assertTrue(frame.flags["C_CONTIGUOUS"])
                # Straight RGBA preserves unpremultiplied RGB even when alpha < 255.
                np.testing.assert_array_equal(frame[10, 10], [12, 34, 56, 128])

                # Mutating returned frame must not affect subsequent renders.
                frame[:] = 255
                frame2 = renderer(0, 0.0)
                np.testing.assert_array_equal(frame2[10, 10], [12, 34, 56, 128])
            finally:
                renderer.close()

    def test_transparent_canvas_straight_alpha_compositing(self):
        with tempfile.TemporaryDirectory() as tmp:
            comp_path = _write_json(
                Path(tmp) / "comp.json",
                {
                    "version": 1,
                    "canvas": {
                        "width": 64,
                        "height": 64,
                        "fps": 10,
                        "duration": 1.0,
                        "background": "#00000000",
                    },
                    "layers": [
                        {
                            "type": "solid",
                            "anchor": "top-left",
                            "x": 16,
                            "y": 16,
                            "width": 32,
                            "height": 32,
                            "color": [200, 100, 50, 255],
                            "opacity": 0.5,
                        }
                    ],
                },
            )
            _, renderer = compile_composition(comp_path)
            try:
                frame = renderer(0, 0.0)
                np.testing.assert_array_equal(frame[0, 0], [0, 0, 0, 0])
                # Unpremultiplied straight RGBA must stay [200, 100, 50] with alpha ~128.
                px = frame[24, 24]
                self.assertTrue(abs(int(px[0]) - 200) <= 1)
                self.assertTrue(abs(int(px[1]) - 100) <= 1)
                self.assertTrue(abs(int(px[2]) - 50) <= 1)
                self.assertTrue(abs(int(px[3]) - 128) <= 1)
            finally:
                renderer.close()


class CompositionShapesAndTextTest(unittest.TestCase):
    def test_rectangle_ellipse_and_z_order(self):
        with tempfile.TemporaryDirectory() as tmp:
            comp_path = _write_json(
                Path(tmp) / "comp.json",
                {
                    "version": 1,
                    "canvas": {
                        "width": 120,
                        "height": 120,
                        "fps": 10,
                        "duration": 1.0,
                        "background": "#00000000",
                    },
                    "layers": [
                        {
                            "id": "front-by-z",
                            "type": "ellipse",
                            "z": 10,
                            "x": 60,
                            "y": 60,
                            "width": 60,
                            "height": 60,
                            "fill": "#00ff00ff",
                            "stroke": "#ffffffff",
                            "strokeWidth": 4,
                        },
                        {
                            "id": "back-by-z",
                            "type": "rectangle",
                            "z": 1,
                            "x": 60,
                            "y": 60,
                            "width": 100,
                            "height": 100,
                            "fill": "#ff0000ff",
                            "radius": 20,
                        },
                    ],
                },
            )
            _, renderer = compile_composition(comp_path)
            try:
                frame = renderer(0, 0.0)
                # Rounded corner of the 100x100 rect at (10, 10) should be transparent.
                self.assertEqual(frame[10, 10, 3], 0)
                # Outside the ellipse but inside the red rectangle -> red.
                np.testing.assert_array_equal(frame[25, 25], [255, 0, 0, 255])
                # Center covered by higher-z green ellipse -> green.
                np.testing.assert_array_equal(frame[60, 60], [0, 255, 0, 255])
                # Stroke ring on ellipse edge (r=30, strokeWidth=4 -> x=60, y=31..33) -> white.
                self.assertGreater(int(frame[32, 60, 0]), 200)
                self.assertGreater(int(frame[32, 60, 1]), 200)
                self.assertGreater(int(frame[32, 60, 2]), 200)
            finally:
                renderer.close()

    def test_unicode_text_via_pillow_wrapping_and_pill(self):
        with tempfile.TemporaryDirectory() as tmp:
            comp_path = _write_json(
                Path(tmp) / "comp.json",
                {
                    "version": 1,
                    "canvas": {
                        "width": 480,
                        "height": 240,
                        "fps": 10,
                        "duration": 1.0,
                        "background": "#000000ff",
                    },
                    "layers": [
                        {
                            "id": "unicode-banner",
                            "type": "text",
                            "x": 240,
                            "y": 120,
                            "text": "Café — 日本語テスト · Привет €99",
                            "fontSize": 28,
                            "maxWidth": 360,
                            "color": "#38bdf8ff",
                            "background": "#1e293bff",
                            "padding": [18, 12],
                            "radius": 10,
                            "align": "center",
                            "stroke": "#0f172aff",
                            "strokeWidth": 1,
                        }
                    ],
                },
            )
            _, renderer = compile_composition(comp_path)
            try:
                frame = renderer(0, 0.0)
                # Count bright cyan text ink pixels to prove Pillow rendered glyphs cleanly.
                cyan_mask = (frame[:, :, 2] > 180) & (frame[:, :, 1] > 120)
                self.assertGreater(int(cyan_mask.sum()), 250)
                # Background pill is rendered (slate blue pixels distinct from pure black).
                pill_mask = (frame[:, :, 0] == 30) & (frame[:, :, 1] == 41) & (frame[:, :, 2] == 59)
                self.assertGreater(int(pill_mask.sum()), 2000)
            finally:
                renderer.close()


class CompositionImagesTransformsAndClippingTest(unittest.TestCase):
    def test_png_alpha_jpeg_crop_and_fit_modes(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            # 4-quadrant RGBA PNG (40x20): TL=red opaque, TR=green 50% alpha, BL=blue opaque, BR=transparent.
            png_arr = np.zeros((20, 40, 4), dtype=np.uint8)
            png_arr[:10, :20] = [255, 0, 0, 255]
            png_arr[:10, 20:] = [0, 255, 0, 128]
            png_arr[10:, :20] = [0, 0, 255, 255]
            png_arr[10:, 20:] = [0, 0, 0, 0]
            Image.fromarray(png_arr, "RGBA").save(base / "quads.png")

            # Solid orange JPEG (40x20).
            jpg_arr = np.full((20, 40, 3), [240, 120, 10], dtype=np.uint8)
            Image.fromarray(jpg_arr, "RGB").save(base / "photo.jpg", quality=95)

            comp_path = _write_json(
                base / "comp.json",
                {
                    "version": 1,
                    "canvas": {
                        "width": 200,
                        "height": 100,
                        "fps": 10,
                        "duration": 1.0,
                        "background": "#00000000",
                    },
                    "layers": [
                        # Crop only top-right semi-transparent green quadrant using normalized crop.
                        {
                            "id": "png-cropped",
                            "type": "image",
                            "src": "quads.png",
                            "anchor": "top-left",
                            "x": 10,
                            "y": 10,
                            "width": 40,
                            "height": 40,
                            "crop": [0.5, 0.0, 0.5, 0.5],
                            "fit": "contain",
                        },
                        # JPEG in a square 40x40 box with contain -> transparent top/bottom letterbox.
                        {
                            "id": "jpg-contain",
                            "type": "image",
                            "src": "photo.jpg",
                            "anchor": "top-left",
                            "x": 60,
                            "y": 10,
                            "width": 40,
                            "height": 40,
                            "fit": "contain",
                        },
                        # Same JPEG in 40x40 box with cover -> fills full 40x40 box.
                        {
                            "id": "jpg-cover",
                            "type": "image",
                            "src": "photo.jpg",
                            "anchor": "top-left",
                            "x": 110,
                            "y": 10,
                            "width": 40,
                            "height": 40,
                            "fit": "cover",
                        },
                        # Pixel-rect crop of bottom-left blue quadrant.
                        {
                            "id": "png-pixel-crop",
                            "type": "image",
                            "src": "quads.png",
                            "anchor": "top-left",
                            "x": 160,
                            "y": 10,
                            "width": 20,
                            "height": 20,
                            "crop": {"x": 0, "y": 10, "width": 20, "height": 10},
                            "fit": "stretch",
                        },
                    ],
                },
            )
            _, renderer = compile_composition(comp_path)
            try:
                frame = renderer(0, 0.0)
                # png-cropped: 20x10 cropped region contained inside 40x40 -> occupies y=20..40, transparent at y=12.
                self.assertEqual(frame[12, 30, 3], 0)
                px = frame[30, 30]
                self.assertLess(int(px[0]), 5)
                self.assertGreater(int(px[1]), 250)
                self.assertTrue(abs(int(px[3]) - 128) <= 2)

                # jpg-contain: top letterbox row (y=12) transparent; center row (y=30) orange opaque.
                self.assertEqual(frame[12, 80, 3], 0)
                self.assertEqual(frame[30, 80, 3], 255)
                self.assertGreater(int(frame[30, 80, 0]), 220)

                # jpg-cover: top row (y=12) and center row (y=30) both opaque orange.
                self.assertEqual(frame[12, 130, 3], 255)
                self.assertGreater(int(frame[12, 130, 0]), 220)

                # png-pixel-crop: blue opaque at (170, 20).
                np.testing.assert_array_equal(frame[20, 170], [0, 0, 255, 255])
            finally:
                renderer.close()

    def test_anchor_rotation_scale_and_animated_clip(self):
        with tempfile.TemporaryDirectory() as tmp:
            comp_path = _write_json(
                Path(tmp) / "comp.json",
                {
                    "version": 1,
                    "canvas": {
                        "width": 160,
                        "height": 160,
                        "fps": 10,
                        "duration": 2.0,
                        "background": "#000000ff",
                    },
                    "layers": [
                        # 60x10 horizontal bar anchored at top-left (0, 0.5), rotated 90 deg CW -> points straight down!
                        {
                            "id": "rotated-bar",
                            "type": "solid",
                            "anchor": [0.0, 0.5],
                            "x": 80,
                            "y": 40,
                            "width": 60,
                            "height": 10,
                            "rotation": 90,
                            "color": "#ff0000ff",
                        },
                        # Animated wipe clip over a green bar.
                        {
                            "id": "wiped-bar",
                            "type": "solid",
                            "anchor": "top-left",
                            "x": 20,
                            "y": 120,
                            "width": 100,
                            "height": 20,
                            "color": "#00ff00ff",
                            "keyframes": [
                                {"at": 0.0, "clip": [20, 120, 0, 20], "easing": "linear"},
                                {"at": 1.0, "clip": [20, 120, 100, 20]},
                            ],
                        },
                    ],
                },
            )
            _, renderer = compile_composition(comp_path)
            try:
                f0 = renderer(0, 0.0)
                # Rotated bar should be red below (80, 40) down to y=99, and black to the right at (110, 40).
                np.testing.assert_array_equal(f0[70, 80], [255, 0, 0, 255])
                np.testing.assert_array_equal(f0[40, 110], [0, 0, 0, 255])
                # At t=0, clip width=0 -> green bar completely hidden.
                np.testing.assert_array_equal(f0[130, 30], [0, 0, 0, 255])

                # At t=0.5, clip width=50 (x in [20, 70]) -> green at x=50, black at x=90.
                f_mid = renderer(5, 0.5)
                np.testing.assert_array_equal(f_mid[130, 50], [0, 255, 0, 255])
                np.testing.assert_array_equal(f_mid[130, 90], [0, 0, 0, 255])

                # At t=1.0, clip width=100 -> green at x=90.
                f_end = renderer(10, 1.0)
                np.testing.assert_array_equal(f_end[130, 90], [0, 255, 0, 255])
            finally:
                renderer.close()


class CompositionKeyframesEasingTest(unittest.TestCase):
    def test_hold_linear_smooth_and_timing_bounds(self):
        with tempfile.TemporaryDirectory() as tmp:
            comp_path = _write_json(
                Path(tmp) / "comp.json",
                {
                    "version": 1,
                    "canvas": {
                        "width": 200,
                        "height": 96,
                        "fps": 20,
                        "duration": 2.0,
                        "background": "#000000ff",
                    },
                    "layers": [
                        {
                            "id": "hold-dot",
                            "type": "solid",
                            "start": 0.2,
                            "end": 1.6,
                            "anchor": "center",
                            "y": 16,
                            "width": 6,
                            "height": 6,
                            "color": "#ff0000ff",
                            "keyframes": [
                                {"at": 0.2, "x": 20, "easing": "hold"},
                                {"at": 1.0, "x": 180},
                            ],
                        },
                        {
                            "id": "linear-dot",
                            "type": "solid",
                            "start": 0.0,
                            "end": 2.0,
                            "anchor": "center",
                            "y": 48,
                            "width": 6,
                            "height": 6,
                            "color": "#00ff00ff",
                            "keyframes": [
                                {"at": 0.0, "x": 20, "easing": "linear"},
                                {"at": 1.0, "x": 180},
                            ],
                        },
                        {
                            "id": "smooth-dot",
                            "type": "solid",
                            "start": 0.0,
                            "end": 2.0,
                            "anchor": "center",
                            "y": 80,
                            "width": 6,
                            "height": 6,
                            "color": "#0000ffff",
                            "keyframes": [
                                {"at": 0.0, "x": 20, "easing": "smooth"},
                                {"at": 1.0, "x": 180},
                            ],
                        },
                    ],
                },
            )
            _, renderer = compile_composition(comp_path)
            try:
                def centroid_x(frame: np.ndarray, row: int, channel: int) -> float:
                    xs = np.where(frame[row, :, channel] > 128)[0]
                    self.assertGreater(len(xs), 0)
                    return float(xs.mean())

                # Before hold-dot start (t=0.1) and at end (t=1.6): inactive.
                self.assertEqual(int(renderer(2, 0.1)[16, :, 0].max()), 0)
                self.assertEqual(int(renderer(32, 1.6)[16, :, 0].max()), 0)

                # Hold stays at x=20 at t=0.95, jumps to x=180 at t=1.0.
                self.assertAlmostEqual(centroid_x(renderer(19, 0.95), 16, 0), 19.5, delta=1.5)
                self.assertAlmostEqual(centroid_x(renderer(20, 1.0), 16, 0), 179.5, delta=1.5)

                # At u=0.25 (t=0.25): linear is at 20 + 160*0.25 = 60, smooth is at 20 + 160*0.15625 = 45.
                f25 = renderer(5, 0.25)
                lin_x = centroid_x(f25, 48, 1)
                smo_x = centroid_x(f25, 80, 2)
                self.assertAlmostEqual(lin_x, 59.5, delta=1.5)
                self.assertAlmostEqual(smo_x, 44.5, delta=1.5)
                self.assertLess(smo_x, lin_x - 10.0)

                # At u=0.5 (t=0.5): both linear and smooth meet at x=100.
                f50 = renderer(10, 0.5)
                self.assertAlmostEqual(centroid_x(f50, 48, 1), 99.5, delta=1.5)
                self.assertAlmostEqual(centroid_x(f50, 80, 2), 99.5, delta=1.5)

                # After last keyframe (t=1.5): clamped at x=180.
                f15 = renderer(30, 1.5)
                self.assertAlmostEqual(centroid_x(f15, 48, 1), 179.5, delta=1.5)
                self.assertAlmostEqual(centroid_x(f15, 80, 2), 179.5, delta=1.5)
            finally:
                renderer.close()


class CompositionVideoAndAudioTest(unittest.TestCase):
    def test_video_trim_speed_loop_source_time_and_determinism(self):
        # 12 frames at 10 fps (1.2s), each with a clearly separated red channel value (20, 40, ..., 240).
        colors = [(20 * (i + 1), 10, 250 - 18 * i) for i in range(12)]
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            vid = _make_numbered_video(base / "clip.mp4", colors, width=64, height=48, fps=10)
            wav = _make_wav(base / "track.wav", duration=0.8)

            comp_path = _write_json(
                base / "comp.json",
                {
                    "version": 1,
                    "canvas": {
                        "width": 160,
                        "height": 64,
                        "fps": 10,
                        "duration": 1.0,
                        "background": "#000000ff",
                    },
                    "audio": "track.wav",
                    "layers": [
                        # Left slot: trimmed [0.2, 0.8] (frames 2..7), speed=2.0, loop=True.
                        {
                            "id": "vid-fast-loop",
                            "type": "video",
                            "src": "clip.mp4",
                            "anchor": "top-left",
                            "x": 8,
                            "y": 8,
                            "width": 64,
                            "height": 48,
                            "trimStart": 0.2,
                            "trimEnd": 0.8,
                            "speed": 2.0,
                            "loop": True,
                        },
                        # Right slot: keyframed reverse sourceTime from 0.9s down to 0.1s.
                        {
                            "id": "vid-reverse",
                            "type": "video",
                            "src": "clip.mp4",
                            "anchor": "top-left",
                            "x": 88,
                            "y": 8,
                            "width": 64,
                            "height": 48,
                            "trimStart": 0.1,
                            "trimEnd": 1.0,
                            "keyframes": [
                                {"at": 0.0, "sourceTime": 0.9, "easing": "linear"},
                                {"at": 0.8, "sourceTime": 0.1},
                            ],
                        },
                    ],
                },
            )
            spec, renderer = compile_composition(comp_path)
            try:
                self.assertEqual(spec["audio"], str(wav.resolve()))
                self.assertEqual(spec["layers"][0]["src"], str(vid.resolve()))

                # Render all 10 frames sequentially.
                seq_frames = [renderer(i, i / 10.0) for i in range(10)]

                # Check left slot (trimStart=0.2 -> frame 2 R=60; at t=0.1 speed=2 -> src_t=0.4 -> frame 4 R=100;
                # at t=0.3 speed=2 -> elapsed=0.6 % 0.6 = 0.0 -> wraps back to frame 2 R=60!).
                self.assertAlmostEqual(int(seq_frames[0][30, 30, 0]), 60, delta=6)
                self.assertAlmostEqual(int(seq_frames[1][30, 30, 0]), 100, delta=6)
                self.assertAlmostEqual(int(seq_frames[2][30, 30, 0]), 140, delta=6)
                self.assertAlmostEqual(int(seq_frames[3][30, 30, 0]), 60, delta=6)

                # Check right slot (reverse playback: t=0 -> src_t=0.9 frame 9 R=200; t=0.8 -> src_t=0.1 frame 1 R=40).
                self.assertAlmostEqual(int(seq_frames[0][30, 110, 0]), 200, delta=6)
                self.assertAlmostEqual(int(seq_frames[4][30, 110, 0]), 120, delta=6)
                self.assertAlmostEqual(int(seq_frames[8][30, 110, 0]), 40, delta=6)

                # Now render in scrambled out-of-order sequence on a fresh renderer and assert BIT-EXACT match!
                _, renderer_rand = compile_composition(comp_path)
                try:
                    for idx in (9, 2, 7, 0, 5, 8, 1, 4, 6, 3, 0, 9):
                        out_of_order = renderer_rand(idx, idx / 10.0)
                        np.testing.assert_array_equal(seq_frames[idx], out_of_order)
                finally:
                    renderer_rand.close()
            finally:
                renderer.close()

            # .close() is idempotent and calling after close raises RuntimeError.
            renderer.close()
            with self.assertRaises(RuntimeError):
                renderer(0, 0.0)

    def test_video_hold_last_crop_cover_and_sparse_keyframes(self):
        # 6 frames at 10 fps (0.6s), left half red-ish, right half blue-ish, brightening per frame.
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            raw = bytearray()
            for i in range(6):
                img = np.zeros((32, 64, 3), dtype=np.uint8)
                img[:, :32] = [40 * (i + 1), 0, 0]
                img[:, 32:] = [0, 0, 40 * (i + 1)]
                raw.extend(img.tobytes())
            vid = base / "split.mp4"
            res = subprocess.run(
                [
                    "ffmpeg",
                    "-nostdin",
                    "-hide_banner",
                    "-v",
                    "error",
                    "-y",
                    "-f",
                    "rawvideo",
                    "-pix_fmt",
                    "rgb24",
                    "-s",
                    "64x32",
                    "-r",
                    "10",
                    "-i",
                    "pipe:0",
                    "-c:v",
                    "libx264",
                    "-preset",
                    "ultrafast",
                    "-crf",
                    "0",
                    "-pix_fmt",
                    "yuv444p",
                    str(vid),
                ],
                input=bytes(raw),
                capture_output=True,
                check=False,
            )
            self.assertEqual(res.returncode, 0)

            comp_path = _write_json(
                base / "comp.json",
                {
                    "version": 1,
                    "canvas": {
                        "width": 120,
                        "height": 64,
                        "fps": 29.97,
                        "duration": 1.0,
                        "background": "#00000000",
                    },
                    "layers": [
                        {
                            "id": "right-half-hold",
                            "type": "video",
                            "src": "split.mp4",
                            "anchor": "top-left",
                            "x": 10,
                            "y": 10,
                            "width": 32,
                            "height": 32,
                            "crop": [0.5, 0.0, 0.5, 1.0],
                            "fit": "cover",
                            "trimStart": 0.1,
                            "trimEnd": 0.4,
                            "loop": False,
                            "keyframes": [
                                {"at": 0.0, "x": 10, "easing": "linear"},
                                {"at": 0.5, "opacity": 0.5, "easing": "linear"},
                                {"at": 1.0, "x": 50, "opacity": 1.0},
                            ],
                        },
                        {
                            "id": "zero-scale-hidden",
                            "type": "solid",
                            "color": "#ff00ffff",
                            "scale": 0.0,
                        },
                    ],
                },
            )
            spec, renderer = compile_composition(comp_path)
            with renderer:
                self.assertAlmostEqual(spec["fps"], 29.97)
                # At t=0.0: x=10, opacity clamped to first keyframe (0.5), frame 1 -> right half blue=80.
                f0 = renderer(0, 0.0)
                self.assertLess(int(f0[25, 25, 0]), 10)
                self.assertAlmostEqual(int(f0[25, 25, 2]), 80, delta=6)
                self.assertAlmostEqual(int(f0[25, 25, 3]), 128, delta=3)
                # At t=0.9 (past trimEnd=0.4): holds last trimmed frame (frame 3 -> blue=160), x near 46.
                f_late = renderer(27, 0.9)
                self.assertAlmostEqual(int(f_late[25, 62, 2]), 160, delta=8)
                self.assertGreater(int(f_late[25, 62, 3]), 220)


class CompositionValidationTest(unittest.TestCase):
    def test_missing_and_corrupt_files_give_clear_errors(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            with self.assertRaises(FileNotFoundError):
                compile_composition(base / "does-not-exist.json")

            with self.assertRaises(ValueError):
                compile_composition(base)  # directory

            bad_json = base / "bad.json"
            bad_json.write_text("{not valid json", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "invalid JSON"):
                compile_composition(bad_json)

            dup_json = base / "dup.json"
            dup_json.write_text('{"version": 1, "version": 1}', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "duplicate JSON key"):
                compile_composition(dup_json)

            nan_json = base / "nan.json"
            nan_json.write_text('{"version": 1, "canvas": {"duration": NaN}, "layers": []}', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "non-finite"):
                compile_composition(nan_json)

            # Bad image file.
            (base / "broken.png").write_bytes(b"not a png image")
            comp = _write_json(
                base / "bad_img.json",
                {
                    "version": 1,
                    "canvas": {"duration": 1.0},
                    "layers": [{"type": "image", "src": "broken.png"}],
                },
            )
            with self.assertRaisesRegex(ValueError, "not a valid readable image"):
                compile_composition(comp)

            # Bad font file.
            (base / "broken.ttf").write_bytes(b"not a font")
            comp = _write_json(
                base / "bad_font.json",
                {
                    "version": 1,
                    "canvas": {"duration": 1.0},
                    "layers": [{"type": "text", "text": "Hi", "font": "broken.ttf"}],
                },
            )
            with self.assertRaisesRegex(ValueError, "not a valid readable font"):
                compile_composition(comp)

            # Audio-only WAV passed as video src.
            _make_wav(base / "only_audio.wav")
            comp = _write_json(
                base / "wav_as_vid.json",
                {
                    "version": 1,
                    "canvas": {"duration": 1.0},
                    "layers": [{"type": "video", "src": "only_audio.wav"}],
                },
            )
            with self.assertRaisesRegex(ValueError, "no video stream"):
                compile_composition(comp)

            # Video-only MP4 passed as audio track.
            _make_numbered_video(base / "silent.mp4", [(20, 40, 60)] * 4)
            comp = _write_json(
                base / "vid_as_audio.json",
                {
                    "version": 1,
                    "canvas": {"duration": 1.0},
                    "audio": "silent.mp4",
                    "layers": [],
                },
            )
            with self.assertRaisesRegex(ValueError, "no audio stream"):
                compile_composition(comp)

            # Missing audio file.
            comp = _write_json(
                base / "missing_audio.json",
                {
                    "version": 1,
                    "canvas": {"duration": 1.0},
                    "audio": "nope.wav",
                    "layers": [],
                },
            )
            with self.assertRaisesRegex(ValueError, "does not exist"):
                compile_composition(comp)

    def test_schema_rejects_invalid_values(self):
        invalid_payloads = [
            {"version": 2, "canvas": {"duration": 1.0}, "layers": []},
            {"version": 1, "canvas": {}, "layers": []},  # missing duration
            {"version": 1, "canvas": {"duration": 0.0}, "layers": []},
            {"version": 1, "canvas": {"duration": 1.0, "width": 101}, "layers": []},  # odd width
            {"version": 1, "canvas": {"duration": 1.0, "fps": True}, "layers": []},  # bool fps
            {"version": 1, "canvas": {"duration": 1.0, "background": "#fff"}, "layers": []},
            {"version": 1, "canvas": {"duration": 1.0}, "layers": [], "extra": 1},
            {"version": 1, "canvas": {"duration": 1.0}, "layers": [{"type": "polygon"}]},
            {"version": 1, "canvas": {"duration": 1.0}, "layers": [{"type": "solid"}]},  # missing color
            {
                "version": 1,
                "canvas": {"duration": 1.0},
                "layers": [{"type": "rectangle", "width": 40, "height": 40}],  # no fill/stroke
            },
            {
                "version": 1,
                "canvas": {"duration": 1.0},
                "layers": [{"type": "ellipse", "width": 40, "height": 40, "strokeWidth": 0}],
            },
            {
                "version": 1,
                "canvas": {"duration": 1.0},
                "layers": [{"type": "text", "text": "   "}],
            },
            {
                "version": 1,
                "canvas": {"duration": 1.0},
                "layers": [{"type": "solid", "color": "#ffffff", "start": 0.5, "end": 1.5}],  # past duration
            },
            {
                "version": 1,
                "canvas": {"duration": 2.0},
                "layers": [
                    {"type": "solid", "id": "dup", "color": "#ffffff"},
                    {"type": "solid", "id": "dup", "color": "#000000"},
                ],
            },
            {
                "version": 1,
                "canvas": {"duration": 2.0},
                "layers": [
                    {
                        "type": "solid",
                        "color": "#ffffff",
                        "scale": 2.0,
                        "scaleX": 1.0,
                    }
                ],
            },
            {
                "version": 1,
                "canvas": {"duration": 2.0},
                "layers": [
                    {
                        "type": "solid",
                        "color": "#ffffff",
                        "keyframes": [{"at": 0.5}],  # no animated property
                    }
                ],
            },
            {
                "version": 1,
                "canvas": {"duration": 2.0},
                "layers": [
                    {
                        "type": "solid",
                        "color": "#ffffff",
                        "keyframes": [
                            {"at": 1.0, "x": 100},
                            {"at": 0.5, "x": 200},  # decreasing timestamp
                        ],
                    }
                ],
            },
            {
                "version": 1,
                "canvas": {"duration": 2.0},
                "layers": [
                    {
                        "type": "solid",
                        "color": "#ffffff",
                        "keyframes": [{"at": 0.5, "sourceTime": 0.2}],  # video-only prop
                    }
                ],
            },
            {
                "version": 1,
                "canvas": {"duration": 2.0},
                "layers": [
                    {
                        "type": "solid",
                        "color": "#ffffff",
                        "keyframes": [{"at": 0.5, "x": 100, "easing": "bounce"}],
                    }
                ],
            },
        ]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "invalid.json"
            for idx, payload in enumerate(invalid_payloads):
                with self.subTest(case=idx, payload=payload):
                    _write_json(path, payload)
                    with self.assertRaises(ValueError):
                        load_composition(path)

    def test_renderer_validates_callback_arguments(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = _write_json(
                Path(tmp) / "comp.json",
                {"version": 1, "canvas": {"width": 32, "height": 32, "duration": 1.0}, "layers": []},
            )
            _, renderer = compile_composition(path)
            with renderer:
                with self.assertRaises(ValueError):
                    renderer(-1, 0.0)
                with self.assertRaises(ValueError):
                    renderer(True, 0.0)  # type: ignore[arg-type]
                with self.assertRaises(ValueError):
                    renderer(0, -0.1)
                with self.assertRaises(ValueError):
                    renderer(0, float("nan"))


class BundledExampleCompositionTest(unittest.TestCase):
    def test_example_composition_has_no_external_files_and_renders_deterministically(self):
        spec_loaded = load_composition(EXAMPLE_COMPOSITION)
        spec, renderer = compile_composition(EXAMPLE_COMPOSITION)
        with renderer:
            self.assertEqual(spec_loaded, spec)
            self.assertEqual(spec["width"], 1280)
            self.assertEqual(spec["height"], 720)
            self.assertEqual(spec["fps"], 30)
            self.assertAlmostEqual(spec["duration"], 6.0)
            self.assertIsNone(spec["audio"])
            # Confirm zero external media/font references in the bundled example.
            for layer in spec["layers"]:
                self.assertNotIn(layer["type"], ("image", "video"))
                if layer["type"] == "text":
                    self.assertIsNone(layer["font"])

            early = renderer(6, 0.2)
            mid = renderer(60, 2.0)
            late = renderer(135, 4.5)
            for frame in (early, mid, late):
                self.assertEqual(frame.shape, (720, 1280, 4))
                self.assertEqual(frame.dtype, np.uint8)
                self.assertTrue(frame.flags["C_CONTIGUOUS"])
                self.assertEqual(int(frame[:, :, 3].min()), 255)

            # Motion visibly progresses across timestamps.
            self.assertFalse(np.array_equal(early, mid))
            self.assertFalse(np.array_equal(mid, late))

            # Out-of-order re-render matches bit-for-bit.
            np.testing.assert_array_equal(early, renderer(6, 0.2))
            np.testing.assert_array_equal(late, renderer(135, 4.5))


if __name__ == "__main__":
    unittest.main()
