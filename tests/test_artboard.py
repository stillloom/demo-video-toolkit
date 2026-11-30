"""Comprehensive tests for stillloom_video.artboard."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import shutil
import struct
import subprocess
import tempfile
import unittest
import wave

import numpy as np
from PIL import Image

from stillloom_video.artboard import adapt
from stillloom_video.composition import (
    _FONT_TABLE,
    compile_composition,
    load_composition,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
EXAMPLE_COMPOSITION = REPO_ROOT / "examples" / "composition.json"


def _write_json(path: Path, payload: object) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return path


def _make_wav(path: Path, duration: float = 0.5, sample_rate: int = 16000) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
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


def _make_solid_png(path: Path, width: int, height: int, rgba: tuple[int, int, int, int]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.full((height, width, 4), rgba, dtype=np.uint8)
    Image.fromarray(arr, "RGBA").save(path)
    return path


def _make_numbered_video(
    path: Path,
    frame_colors: list[tuple[int, int, int]],
    *,
    width: int = 64,
    height: int = 48,
    fps: int = 10,
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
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
        raise RuntimeError(
            f"failed to synthesize test video: {res.stderr.decode('utf-8', 'replace')}"
        )
    return path


def _find_system_ttf() -> Path | None:
    for candidates in _FONT_TABLE.values():
        for font_str, _ in candidates:
            p = Path(font_str)
            if p.is_file() and p.suffix.lower() in (".ttf", ".otf", ".ttc"):
                return p
    return None


class ArtboardContainLayoutTest(unittest.TestCase):
    def test_uniform_contain_preserves_geometry_strokes_fonts_clips_and_keyframes(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            img = _make_solid_png(base / "assets" / "logo.png", 80, 40, (255, 40, 40, 255))
            vid = _make_numbered_video(
                base / "assets" / "clip.mp4",
                [(20, 200, 40), (40, 220, 60), (60, 240, 80), (80, 250, 100)],
                width=64,
                height=32,
                fps=10,
            )
            wav = _make_wav(base / "assets" / "bed.wav", duration=0.8)

            comp_doc = {
                "version": 1,
                "canvas": {
                    "width": 1280,
                    "height": 720,
                    "fps": 30,
                    "duration": 2.0,
                    "background": "#0a0e1aff",
                },
                "audio": "assets/bed.wav",
                "layers": [
                    {
                        "id": "backdrop",
                        "type": "solid",
                        "color": "#111827ff",
                    },
                    {
                        "id": "card",
                        "type": "rectangle",
                        "x": 320,
                        "y": 180,
                        "width": 400,
                        "height": 200,
                        "fill": "#1e293bff",
                        "stroke": "#38bdf8ff",
                        "radius": 24,
                        "clip": [100, 50, 500, 300],
                        "keyframes": [
                            {
                                "at": 0.0,
                                "x": 200,
                                "y": 180,
                                "scale": 0.8,
                                "rotation": -10,
                                "opacity": 0.5,
                                "clip": {"x": 100, "y": 50, "width": 200, "height": 300, "radius": 16},
                                "easing": [0.16, 1.0, 0.3, 1.0],
                            },
                            {
                                "at": 1.0,
                                "x": 320,
                                "y": 240,
                                "scale": 1.0,
                                "rotation": 0,
                                "opacity": 1.0,
                                "clip": {"x": 100, "y": 50, "width": 500, "height": 300, "radius": 16},
                            },
                        ],
                    },
                    {
                        "id": "badge-ring",
                        "type": "ellipse",
                        "x": 960,
                        "y": 540,
                        "width": 120,
                        "height": 120,
                        "stroke": "#f59e0bff",
                        "strokeWidth": 6,
                    },
                    {
                        "id": "caption",
                        "type": "text",
                        "anchor": "top-left",
                        "x": 100,
                        "y": 560,
                        "text": "Hello Stillloom",
                        "maxWidth": 600,
                        "padding": [20, 10],
                        "radius": 12,
                        "background": "#0f172aff",
                        "stroke": "#000000ff",
                        "lineHeight": 1.35,
                    },
                    {
                        "id": "logo",
                        "type": "image",
                        "src": "assets/logo.png",
                        "x": 640,
                        "y": 360,
                        "radius": 8,
                    },
                    {
                        "id": "demo-clip",
                        "type": "video",
                        "src": "assets/clip.mp4",
                        "x": 900,
                        "y": 240,
                        "width": 320,
                        "height": 160,
                        "fit": "cover",
                        "crop": [0.1, 0.1, 0.8, 0.8],
                        "radius": 12,
                        "trimStart": 0.1,
                        "trimEnd": 0.35,
                        "speed": 1.5,
                        "loop": True,
                        "keyframes": [
                            {"at": 0.0, "sourceTime": 0.1, "easing": "linear"},
                            {"at": 1.0, "sourceTime": 0.3},
                        ],
                    },
                ],
            }
            comp_path = _write_json(base / "scene.json", comp_doc)
            original_bytes = comp_path.read_bytes()

            out_path = base / "variants" / "reels" / "scene-vertical.json"
            result = adapt(comp_path, out_path, profile="instagram-reels")

            # Original document untouched.
            self.assertEqual(comp_path.read_bytes(), original_bytes)

            # 1280x720 -> 1080x1920: scale = 0.84375, ox = 0, oy = 656.25.
            s = 1080 / 1280
            oy = (1920 - 720 * s) / 2.0
            self.assertEqual(result["width"], 1080)
            self.assertEqual(result["height"], 1920)
            self.assertEqual(result["profile"], "instagram-reels")
            self.assertAlmostEqual(result["scale"], s, places=6)
            self.assertAlmostEqual(result["offset"][0], 0.0, places=6)
            self.assertAlmostEqual(result["offset"][1], oy, places=6)
            self.assertEqual(result["overrides_applied"], [])

            # Adapted output validates via load_composition and resolves all rebased assets.
            adapted_spec = load_composition(out_path)
            self.assertEqual(adapted_spec["width"], 1080)
            self.assertEqual(adapted_spec["height"], 1920)
            self.assertEqual(adapted_spec["audio"], str(wav.resolve()))

            raw_out = json.loads(out_path.read_text(encoding="utf-8"))
            self.assertEqual(raw_out["audio"], os.path.relpath(wav.resolve(), out_path.parent.resolve()))
            by_id = {layer["id"]: layer for layer in raw_out["layers"]}

            # Solid omitted dimensions scaled to centered authored canvas (1080 x 607.5).
            self.assertAlmostEqual(by_id["backdrop"]["width"], 1280 * s, places=5)
            self.assertAlmostEqual(by_id["backdrop"]["height"], 720 * s, places=5)

            # Rectangle: geometry, omitted default strokeWidth (2.0), radius, static & keyframed clips, Bezier easing.
            card = by_id["card"]
            self.assertAlmostEqual(card["x"], 320 * s, places=5)
            self.assertAlmostEqual(card["y"], oy + 180 * s, places=5)
            self.assertAlmostEqual(card["width"], 400 * s, places=5)
            self.assertAlmostEqual(card["height"], 200 * s, places=5)
            self.assertAlmostEqual(card["strokeWidth"], 2.0 * s, places=5)
            self.assertAlmostEqual(card["radius"], 24 * s, places=5)
            self.assertAlmostEqual(card["clip"][0], 100 * s, places=5)
            self.assertAlmostEqual(card["clip"][1], oy + 50 * s, places=5)
            self.assertAlmostEqual(card["clip"][2], 500 * s, places=5)
            self.assertAlmostEqual(card["clip"][3], 300 * s, places=5)
            kf0 = card["keyframes"][0]
            self.assertAlmostEqual(kf0["x"], 200 * s, places=5)
            self.assertAlmostEqual(kf0["y"], oy + 180 * s, places=5)
            self.assertEqual(kf0["scale"], 0.8)
            self.assertEqual(kf0["rotation"], -10)
            self.assertEqual(kf0["opacity"], 0.5)
            self.assertEqual(kf0["easing"], [0.16, 1.0, 0.3, 1.0])
            self.assertAlmostEqual(kf0["clip"]["x"], 100 * s, places=5)
            self.assertAlmostEqual(kf0["clip"]["y"], oy + 50 * s, places=5)
            self.assertAlmostEqual(kf0["clip"]["width"], 200 * s, places=5)
            self.assertAlmostEqual(kf0["clip"]["height"], 300 * s, places=5)
            self.assertAlmostEqual(kf0["clip"]["radius"], 16 * s, places=5)

            # Ellipse explicit strokeWidth scaled.
            ring = by_id["badge-ring"]
            self.assertAlmostEqual(ring["strokeWidth"], 6 * s, places=5)
            self.assertAlmostEqual(ring["width"], 120 * s, places=5)

            # Text: omitted default fontSize (48.0), omitted default strokeWidth (2.0), maxWidth, padding, radius, lineHeight unchanged.
            cap = by_id["caption"]
            self.assertAlmostEqual(cap["fontSize"], 48.0 * s, places=5)
            self.assertAlmostEqual(cap["strokeWidth"], 2.0 * s, places=5)
            self.assertAlmostEqual(cap["maxWidth"], 600 * s, places=5)
            self.assertAlmostEqual(cap["padding"][0], 20 * s, places=5)
            self.assertAlmostEqual(cap["padding"][1], 10 * s, places=5)
            self.assertAlmostEqual(cap["radius"], 12 * s, places=5)
            self.assertEqual(cap["lineHeight"], 1.35)

            # Image with omitted natural size gets explicit scaled box + rebased relative src.
            logo = by_id["logo"]
            self.assertEqual(logo["src"], os.path.relpath(img.resolve(), out_path.parent.resolve()))
            self.assertAlmostEqual(logo["width"], 80 * s, places=5)
            self.assertAlmostEqual(logo["height"], 40 * s, places=5)
            self.assertAlmostEqual(logo["radius"], 8 * s, places=5)

            # Video: crop/trim/speed/loop/sourceTime preserved, src rebased.
            vlayer = by_id["demo-clip"]
            self.assertEqual(vlayer["src"], os.path.relpath(vid.resolve(), out_path.parent.resolve()))
            self.assertEqual(vlayer["crop"], [0.1, 0.1, 0.8, 0.8])
            self.assertEqual(vlayer["trimStart"], 0.1)
            self.assertEqual(vlayer["trimEnd"], 0.35)
            self.assertEqual(vlayer["speed"], 1.5)
            self.assertTrue(vlayer["loop"])
            self.assertEqual(vlayer["keyframes"][0]["sourceTime"], 0.1)
            self.assertEqual(vlayer["keyframes"][1]["sourceTime"], 0.3)

    def test_bundled_example_adapts_to_vertical_and_ultrawide(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            vert = base / "example-reels.json"
            wide = base / "example-ultrawide.json"

            adapt(EXAMPLE_COMPOSITION, vert, profile="instagram-reels", width=540)
            adapt(EXAMPLE_COMPOSITION, wide, profile="ultrawide", height=360)

            spec_v, rend_v = compile_composition(vert)
            spec_w, rend_w = compile_composition(wide)
            with rend_v, rend_w:
                self.assertEqual((spec_v["width"], spec_v["height"]), (540, 960))
                self.assertEqual((spec_w["width"], spec_w["height"]), (854, 360))
                fv = rend_v(30, 1.0)
                fw = rend_w(30, 1.0)
                self.assertEqual(fv.shape, (960, 540, 4))
                self.assertEqual(fw.shape, (360, 854, 4))

    def test_extreme_downscale_clamps_font_into_scale_factor(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            comp = _write_json(
                base / "tiny_font.json",
                {
                    "version": 1,
                    "canvas": {"width": 1280, "height": 720, "duration": 1.0},
                    "layers": [
                        {
                            "id": "micro",
                            "type": "text",
                            "text": "Small print",
                            "fontSize": 10,
                            "x": 640,
                            "y": 360,
                        }
                    ],
                },
            )
            out = base / "thumb.json"
            # 1280x720 -> 160x90 (scale = 0.125): 10 * 0.125 = 1.25 < 4.0 min fontSize.
            adapt(comp, out, width=160, height=90)
            spec = load_composition(out)
            layer = spec["layers"][0]
            self.assertGreaterEqual(layer["fontSize"], 4.0)
            # Effective rendered font height = fontSize * scale == 10 * 0.125 == 1.25.
            self.assertAlmostEqual(layer["fontSize"] * layer["scale"][0], 1.25, places=4)

    def test_extreme_upscale_clamps_max_dimension_and_scales_scalar_padding(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            comp = _write_json(
                base / "large_glow.json",
                {
                    "version": 1,
                    "canvas": {"width": 1280, "height": 720, "duration": 1.0},
                    "layers": [
                        {
                            "id": "huge-glow",
                            "type": "ellipse",
                            "x": 640,
                            "y": 360,
                            "width": 5000,
                            "height": 4000,
                            "fill": "#0ea5e944",
                            "keyframes": [
                                {"at": 0.0, "scale": 1.0, "easing": "linear"},
                                {"at": 1.0, "scale": 1.2},
                            ],
                        },
                        {
                            "id": "pill",
                            "type": "text",
                            "text": "Badge",
                            "fontSize": 20,
                            "padding": 10,
                            "background": "#111827ff",
                        },
                    ],
                },
            )
            out = base / "4k.json"
            adapt(comp, out, profile="youtube-4k")  # 3840x2160 -> s = 3.0
            spec = load_composition(out)
            by_id = {layer["id"]: layer for layer in spec["layers"]}
            glow = by_id["huge-glow"]
            self.assertLessEqual(glow["width"], 7680.0)
            self.assertAlmostEqual(glow["width"] * glow["scale"][0], 15000.0, places=2)
            self.assertAlmostEqual(glow["height"] * glow["scale"][1], 12000.0, places=2)
            self.assertAlmostEqual(glow["width"] * glow["keyframes"][1]["scaleX"], 18000.0, places=2)

            raw = json.loads(out.read_text(encoding="utf-8"))
            raw_pill = next(layer for layer in raw["layers"] if layer["id"] == "pill")
            self.assertEqual(raw_pill["padding"], 30)
            self.assertEqual(raw_pill["fontSize"], 60)


class ArtboardRenderAndOverridesTest(unittest.TestCase):
    def test_real_wide_and_vertical_frames_prove_rearrangement_and_asset_rebasing(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            src_dir = base / "source_project"
            assets_dir = src_dir / "assets"

            # Real PNG subject (bright green), alternate PNG badge (bright magenta), real MP4, real WAV, optional real font.
            subject_png = _make_solid_png(assets_dir / "subject.png", 120, 80, (20, 235, 60, 255))
            alt_badge_png = _make_solid_png(assets_dir / "alt_badge.png", 40, 40, (240, 30, 220, 255))
            video_mp4 = _make_numbered_video(
                assets_dir / "broll.mp4",
                [(25, 90, 235), (25, 110, 245), (25, 130, 255), (25, 150, 255)],
                width=64,
                height=48,
                fps=10,
            )
            audio_wav = _make_wav(assets_dir / "score.wav", duration=0.6)

            sys_font = _find_system_ttf()
            local_font: Path | None = None
            if sys_font is not None:
                local_font = assets_dir / f"custom{sys_font.suffix}"
                shutil.copyfile(sys_font, local_font)

            caption_layer: dict = {
                "id": "caption",
                "type": "text",
                "anchor": "center",
                "x": 200,
                "y": 170,
                "text": "LAUNCH NOW",
                "fontSize": 22,
                "color": "#38bdf8ff",
                "background": "#0f172aff",
                "padding": [12, 6],
                "maxWidth": 260,
                "align": "center",
            }
            if local_font is not None:
                caption_layer["font"] = f"assets/{local_font.name}"

            comp_path = _write_json(
                src_dir / "master.json",
                {
                    "version": 1,
                    "canvas": {
                        "width": 400,
                        "height": 200,
                        "fps": 10,
                        "duration": 1.0,
                        "background": "#080a10ff",
                    },
                    "audio": "assets/score.wav",
                    "layers": [
                        {
                            "id": "subject",
                            "type": "image",
                            "src": "assets/subject.png",
                            "anchor": "center",
                            "x": 120,
                            "y": 90,
                            "width": 120,
                            "height": 80,
                            "scale": 1.0,
                        },
                        {
                            "id": "broll",
                            "type": "video",
                            "src": "assets/broll.mp4",
                            "anchor": "center",
                            "x": 300,
                            "y": 90,
                            "width": 96,
                            "height": 72,
                        },
                        caption_layer,
                        {
                            "id": "highlight-bar",
                            "type": "rectangle",
                            "anchor": "top-left",
                            "x": 40,
                            "y": 20,
                            "width": 120,
                            "height": 20,
                            "fill": "#f59e0bff",
                            "clip": [40, 20, 60, 20],
                            "keyframes": [
                                {"at": 0.0, "x": 40, "easing": "linear"},
                                {"at": 1.0, "x": 160},
                            ],
                        },
                    ],
                },
            )

            # 1) Adapt to a wider canvas (480x200) in a different directory without overrides.
            wide_out = base / "deliverables" / "wide" / "master-wide.json"
            wide_res = adapt(comp_path, wide_out, width=480, height=200)
            self.assertEqual((wide_res["width"], wide_res["height"]), (480, 200))
            self.assertEqual(wide_res["offset"], [40, 0])

            # 2) Adapt to a vertical canvas (240x420) WITHOUT overrides (control) and WITH overrides (art-directed).
            vert_auto_out = base / "deliverables" / "vertical" / "auto" / "master-vert-auto.json"
            adapt(comp_path, vert_auto_out, width=240, height=420)

            overrides_path = _write_json(
                base / "art_direction" / "vertical-overrides.json",
                {
                    # Enlarge subject and move it near upper-center of vertical frame.
                    "subject": {
                        "x": 120,
                        "y": 130,
                        "scaleX": 2.0,
                        "scaleY": 2.0,
                    },
                    # Move caption intentionally into the bottom band (y=360) with larger type.
                    "caption": {
                        "x": 120,
                        "y": 360,
                        "fontSize": 28,
                        "maxWidth": 210,
                    },
                    # Replace clip (clear it) and replace keyframes at exact vertical canvas coordinates.
                    "highlight-bar": {
                        "anchor": "center",
                        "y": 40,
                        "width": 160,
                        "height": 24,
                        "clip": None,
                        "keyframes": [
                            {"at": 0.0, "x": 60, "easing": "linear"},
                            {"at": 1.0, "x": 180},
                        ],
                    },
                    # Also swap broll? Keep broll at mid-lower area to test video rebasing intact.
                    "broll": {
                        "x": 120,
                        "y": 255,
                        "width": 160,
                        "height": 90,
                    },
                },
            )
            overrides_bytes = overrides_path.read_bytes()

            vert_dir_out = base / "deliverables" / "vertical" / "directed" / "master-vert.json"
            vert_res = adapt(
                comp_path,
                vert_dir_out,
                width=240,
                height=420,
                overrides=overrides_path,
            )
            self.assertEqual(overrides_path.read_bytes(), overrides_bytes)
            self.assertEqual(
                set(vert_res["overrides_applied"]),
                {"subject", "caption", "highlight-bar", "broll"},
            )

            # Verify rebased relative paths in nested vertical output resolve to real source assets.
            vert_raw = json.loads(vert_dir_out.read_text(encoding="utf-8"))
            self.assertFalse(Path(vert_raw["audio"]).is_absolute())
            self.assertEqual((vert_dir_out.parent / vert_raw["audio"]).resolve(), audio_wav.resolve())
            vert_layers = {layer["id"]: layer for layer in vert_raw["layers"]}
            self.assertFalse(Path(vert_layers["subject"]["src"]).is_absolute())
            self.assertEqual((vert_dir_out.parent / vert_layers["subject"]["src"]).resolve(), subject_png.resolve())
            self.assertEqual((vert_dir_out.parent / vert_layers["broll"]["src"]).resolve(), video_mp4.resolve())
            if local_font is not None:
                self.assertFalse(Path(vert_layers["caption"]["font"]).is_absolute())
                self.assertEqual((vert_dir_out.parent / vert_layers["caption"]["font"]).resolve(), local_font.resolve())

            # Render real wide frame, auto-vertical frame, and art-directed vertical frame at t=0.5.
            _, wide_renderer = compile_composition(wide_out)
            _, vert_auto_renderer = compile_composition(vert_auto_out)
            _, vert_dir_renderer = compile_composition(vert_dir_out)
            with wide_renderer, vert_auto_renderer, vert_dir_renderer:
                wide_frame = wide_renderer(5, 0.5)
                vert_auto_frame = vert_auto_renderer(5, 0.5)
                vert_dir_frame = vert_dir_renderer(5, 0.5)

            self.assertEqual(wide_frame.shape, (200, 480, 4))
            self.assertEqual(vert_auto_frame.shape, (420, 240, 4))
            self.assertEqual(vert_dir_frame.shape, (420, 240, 4))

            # Wide frame: pillarbox background at x=10, green subject centered at (40 + 120, 90) = (160, 90).
            np.testing.assert_array_equal(wide_frame[90, 10], [8, 10, 16, 255])
            self.assertGreater(int(wide_frame[90, 160, 1]), 200)  # bright green subject
            self.assertGreater(int(wide_frame[90, 340, 2]), 200)  # blue video broll at x=40+300=340

            # Auto-vertical frame (240x420): authored 400x200 scaled by 0.6 -> 240x120 centered at y in [150, 270].
            # Top band (y=40) and bottom band (y=360) must be pure background!
            np.testing.assert_array_equal(vert_auto_frame[40, 120], [8, 10, 16, 255])
            np.testing.assert_array_equal(vert_auto_frame[360, 120], [8, 10, 16, 255])
            auto_green_pixels = int(
                ((vert_auto_frame[:, :, 1] > 200) & (vert_auto_frame[:, :, 0] < 60)).sum()
            )

            # Directed vertical frame:
            # 1) Highlight bar moved to y=40 and at t=0.5 interpolated to x=120 with clip cleared -> amber at (120, 40)!
            amber_px = vert_dir_frame[40, 120]
            self.assertGreater(int(amber_px[0]), 220)
            self.assertGreater(int(amber_px[1]), 130)
            self.assertLess(int(amber_px[2]), 40)

            # 2) Subject enlarged (scale 2.0 on 72x48 -> 144x96) and centered at (120, 130)!
            self.assertGreater(int(vert_dir_frame[130, 120, 1]), 200)
            dir_green_pixels = int(
                ((vert_dir_frame[:, :, 1] > 200) & (vert_dir_frame[:, :, 0] < 60)).sum()
            )
            self.assertGreater(dir_green_pixels, auto_green_pixels * 3)

            # 3) Video broll repositioned to (120, 255) -> blue pixels there!
            self.assertGreater(int(vert_dir_frame[255, 120, 2]), 200)

            # 4) Caption moved intentionally to bottom band (y in [320, 400]) -> cyan text ink pixels present!
            bottom_band = vert_dir_frame[320:400, :, :]
            cyan_ink_dir = int(((bottom_band[:, :, 2] > 180) & (bottom_band[:, :, 1] > 120)).sum())
            cyan_ink_auto = int(
                ((vert_auto_frame[320:400, :, 2] > 180) & (vert_auto_frame[320:400, :, 1] > 120)).sum()
            )
            self.assertEqual(cyan_ink_auto, 0)
            self.assertGreater(cyan_ink_dir, 150)

            # Also test override swapping src relative to overrides file gets rebased properly.
            swap_overrides = _write_json(
                base / "art_direction" / "swap-src.json",
                {
                    "subject": {
                        "src": "../source_project/assets/alt_badge.png",
                        "width": 80,
                        "height": 80,
                    }
                },
            )
            swap_out = base / "deliverables" / "square" / "swapped.json"
            adapt(comp_path, swap_out, profile="square", width=200, overrides=swap_overrides)
            _, swap_rend = compile_composition(swap_out)
            with swap_rend:
                sf = swap_rend(0, 0.0)
                # Magenta pixels prove alt_badge.png was rebased and rendered.
                magenta = ((sf[:, :, 0] > 200) & (sf[:, :, 2] > 180) & (sf[:, :, 1] < 60)).sum()
                self.assertGreater(int(magenta), 1000)

    def test_override_reconciles_scale_and_synthesized_media_dimensions(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            _make_solid_png(base / "wide_img.png", 100, 50, (255, 0, 0, 255))
            comp = _write_json(
                base / "comp.json",
                {
                    "version": 1,
                    "canvas": {"width": 400, "height": 200, "duration": 1.0},
                    "layers": [
                        {
                            "id": "pic",
                            "type": "image",
                            "src": "wide_img.png",
                            "scaleX": 1.2,
                            "scaleY": 1.2,
                        },
                        {
                            "id": "box",
                            "type": "rectangle",
                            "width": 100,
                            "height": 50,
                            "fill": "#ffffffff",
                            "scale": [1.5, 2.0],
                        },
                    ],
                },
            )
            ov = _write_json(
                base / "ov.json",
                {
                    # Override scaleX/scaleY layer with uniform scale + single-axis width override.
                    "pic": {"scale": 1.0, "width": 160},
                    # Override scale=[1.5, 2.0] layer with only scaleX -> preserves scaleY=2.0.
                    "box": {"scaleX": 0.5},
                },
            )
            out = base / "out.json"
            adapt(comp, out, width=200, height=200, overrides=ov)
            spec = load_composition(out)
            layers = {layer["id"]: layer for layer in spec["layers"]}
            # Natural aspect of wide_img.png is 2:1 -> width=160 gives height=80!
            self.assertAlmostEqual(layers["pic"]["width"], 160.0)
            self.assertAlmostEqual(layers["pic"]["height"], 80.0)
            self.assertEqual(layers["pic"]["scale"], [1.0, 1.0])
            self.assertEqual(layers["box"]["scale"], [0.5, 2.0])


class ArtboardValidationAndSafetyTest(unittest.TestCase):
    def test_rejects_unknown_ids_and_invalid_overrides(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            comp = _write_json(
                base / "comp.json",
                {
                    "version": 1,
                    "canvas": {"width": 128, "height": 128, "duration": 1.0},
                    "layers": [
                        {"id": "title", "type": "text", "text": "Hi"},
                        {"type": "solid", "color": "#000000ff"},
                    ],
                },
            )
            out = base / "out.json"

            # Unknown layer ID.
            ov_unknown = _write_json(base / "ov_unknown.json", {"missing-layer": {"x": 50}})
            with self.assertRaisesRegex(ValueError, "unknown layer id"):
                adapt(comp, out, profile="square", overrides=ov_unknown)
            self.assertFalse(out.exists())

            # Overrides not a JSON object.
            ov_list = _write_json(base / "ov_list.json", [{"id": "title"}])
            with self.assertRaisesRegex(ValueError, "JSON object"):
                adapt(comp, out, profile="square", overrides=ov_list)

            # Layer patch not a JSON object.
            ov_bad_patch = _write_json(base / "ov_bad_patch.json", {"title": "not-an-object"})
            with self.assertRaisesRegex(ValueError, "JSON object"):
                adapt(comp, out, profile="square", overrides=ov_bad_patch)

            # Mutating layer type or id rejected.
            ov_type = _write_json(base / "ov_type.json", {"title": {"type": "solid"}})
            with self.assertRaisesRegex(ValueError, "cannot change layer 'type'"):
                adapt(comp, out, profile="square", overrides=ov_type)

            ov_id = _write_json(base / "ov_id.json", {"title": {"id": "other"}})
            with self.assertRaisesRegex(ValueError, "cannot change layer 'id'"):
                adapt(comp, out, profile="square", overrides=ov_id)

            # Conflicting scale and scaleX in patch rejected.
            ov_scale = _write_json(base / "ov_scale.json", {"title": {"scale": 1.0, "scaleX": 2.0}})
            with self.assertRaisesRegex(ValueError, "cannot specify both"):
                adapt(comp, out, profile="square", overrides=ov_scale)

            # Missing overrides file.
            with self.assertRaises(FileNotFoundError):
                adapt(comp, out, profile="square", overrides=base / "nope.json")

            # Directory passed as overrides.
            with self.assertRaises(ValueError):
                adapt(comp, out, profile="square", overrides=base)

    def test_prevents_overwriting_inputs_and_preserves_existing_output_atomically(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            img = _make_solid_png(base / "pic.png", 32, 32, (255, 0, 0, 255))
            wav = _make_wav(base / "sound.wav", duration=0.4)
            comp = _write_json(
                base / "comp.json",
                {
                    "version": 1,
                    "canvas": {"width": 128, "height": 128, "duration": 1.0},
                    "audio": "sound.wav",
                    "layers": [{"id": "pic", "type": "image", "src": "pic.png"}],
                },
            )
            ov = _write_json(base / "ov.json", {"pic": {"x": 64}})

            # Cannot overwrite source composition directly.
            with self.assertRaisesRegex(ValueError, "cannot overwrite"):
                adapt(comp, comp, profile="square")

            # Cannot overwrite source composition via symlink.
            comp_link = base / "link_to_comp.json"
            comp_link.symlink_to(comp)
            with self.assertRaisesRegex(ValueError, "cannot overwrite"):
                adapt(comp, comp_link, profile="square")

            # Cannot overwrite source composition via hard link.
            comp_hardlink = base / "hardlink_to_comp.json"
            os.link(comp, comp_hardlink)
            with self.assertRaisesRegex(ValueError, "cannot overwrite"):
                adapt(comp, comp_hardlink, profile="square")

            # Cannot overwrite overrides file.
            with self.assertRaisesRegex(ValueError, "cannot overwrite"):
                adapt(comp, ov, profile="square", overrides=ov)

            # Cannot overwrite an asset (even if named .json via symlink).
            asset_link = base / "pic_alias.json"
            asset_link.symlink_to(img)
            with self.assertRaisesRegex(ValueError, "cannot overwrite"):
                adapt(comp, asset_link, profile="square")

            audio_link = base / "audio_alias.json"
            audio_link.symlink_to(wav)
            with self.assertRaisesRegex(ValueError, "cannot overwrite"):
                adapt(comp, audio_link, profile="square")

            # Non-.json output rejected.
            with self.assertRaisesRegex(ValueError, r"\.json"):
                adapt(comp, base / "out.txt", profile="square")

            # Existing directory named *.json rejected.
            dir_out = base / "folder.json"
            dir_out.mkdir()
            with self.assertRaisesRegex(ValueError, "directory"):
                adapt(comp, dir_out, profile="square")

            # Target dimensions below composition minimum rejected.
            with self.assertRaises(ValueError):
                adapt(comp, base / "too_small.json", width=12, height=12)

            # Unknown profile or missing custom dims rejected via profiles.resolve_size.
            with self.assertRaises(ValueError):
                adapt(comp, base / "bad_profile.json", profile="nonexistent")
            with self.assertRaises(ValueError):
                adapt(comp, base / "no_size.json")

            # Atomic failure: pre-existing output file stays intact and zero temp files remain.
            existing_out = _write_json(base / "existing.json", {"keep": "original"})
            bad_ov = _write_json(base / "bad_ov.json", {"pic": {"opacity": 9.9}})
            with self.assertRaises(ValueError):
                adapt(comp, existing_out, profile="square", overrides=bad_ov)
            self.assertEqual(json.loads(existing_out.read_text(encoding="utf-8")), {"keep": "original"})
            leftover = list(base.glob(".stillloom-artboard-*"))
            self.assertEqual(leftover, [])


if __name__ == "__main__":
    unittest.main()
