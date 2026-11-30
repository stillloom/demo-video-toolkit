"""Unit, graphics, validation, and compositor-integration tests for overlays."""

from __future__ import annotations

import copy
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from stillloom_video.compositor import Compositor
from stillloom_video import overlays as ov_mod
from stillloom_video.overlays import draw_canvas, draw_source, parse_overlays
from stillloom_video.project import load_project, validate_duration


def _hex_bgr_u8(hex_color: str) -> np.ndarray:
    raw = hex_color.lstrip("#")
    return np.array(
        [int(raw[4:6], 16), int(raw[2:4], 16), int(raw[0:2], 16)], dtype=np.uint8
    )


class OverlayValidationTest(unittest.TestCase):
    def test_empty_list_and_idempotent_normalization_for_all_types(self):
        self.assertEqual(parse_overlays([]), [])

        raw = [
            {"type": "caption", "start": 0, "end": 2, "text": "Hello\r\nworld"},
            {"type": "title", "start": 0, "end": 1.5, "text": "Intro", "subtitle": "Walkthrough"},
            {"type": "callout", "start": 0.5, "end": 2.5, "text": "Save", "at": [0.7, 0.3], "target": [0.85, 0.4]},
            {"type": "callout", "start": 0.5, "end": 2.5, "text": "Box", "rect": [0.1, 0.2, 0.3, 0.15]},
            {"type": "arrow", "start": 1, "end": 3, "from": [0.2, 0.2], "to": [0.8, 0.6]},
            {"type": "redaction", "start": 0, "end": 4, "rect": [0.1, 0.1, 0.2, 0.1]},
            {"type": "ripple", "start": 1.2, "end": 1.9, "at": [0.5, 0.5]},
        ]
        snapshot = copy.deepcopy(raw)
        parsed = parse_overlays(raw)

        # Input must remain untouched.
        self.assertEqual(raw, snapshot)

        # Every entry has explicit start, end, type, space and is JSON-serializable.
        self.assertEqual(len(parsed), len(raw))
        json.dumps(parsed)
        self.assertEqual([o["space"] for o in parsed], [
            "canvas", "canvas", "source", "source", "source", "source", "source",
        ])
        self.assertEqual(parsed[0]["text"], "Hello\nworld")
        self.assertEqual(parsed[5]["ease"], 0.0)
        self.assertEqual(parsed[5]["mode"], "blur")
        for item in parsed:
            self.assertIn("start", item)
            self.assertIn("end", item)
            self.assertGreater(item["end"], item["start"])

        # Idempotent re-parsing.
        self.assertEqual(parse_overlays(parsed), parsed)

    def test_explicit_space_and_color_normalization(self):
        parsed = parse_overlays([
            {"type": "caption", "space": "source", "start": 0, "end": 1, "text": "Pinned", "color": "#AABBCC"},
            {"type": "arrow", "space": "canvas", "start": 0, "end": 1, "from": [0, 0], "to": [1, 1], "outline": None},
        ])
        self.assertEqual(parsed[0]["space"], "source")
        self.assertEqual(parsed[0]["color"], "#aabbcc")
        self.assertEqual(parsed[1]["space"], "canvas")
        self.assertIsNone(parsed[1]["outline"])

    def test_reject_invalid_and_out_of_bounds_inputs(self):
        invalid_roots = [None, {}, "caption", 42, True]
        for bad in invalid_roots:
            with self.subTest(bad_root=bad):
                with self.assertRaises(ValueError):
                    parse_overlays(bad)

        invalid_entries = [
            "not-a-dict",
            {"start": 0, "end": 1},  # missing type
            {"type": "unknown", "start": 0, "end": 1},
            {"type": "caption", "start": 0, "end": 1, "text": "ok", "extra": 1},
            {"type": "caption", "start": -0.1, "end": 1, "text": "neg start"},
            {"type": "caption", "start": 1, "end": 1, "text": "zero span"},
            {"type": "caption", "start": 2, "end": 1, "text": "reversed span"},
            {"type": "caption", "start": True, "end": 2, "text": "bool start"},
            {"type": "caption", "start": 0, "end": float("nan"), "text": "nan end"},
            {"type": "caption", "start": 0, "end": float("inf"), "text": "inf end"},
            {"type": "caption", "start": 0, "end": 10**400, "text": "overflow"},
            {"type": "caption", "start": 0, "end": 1, "ease": -0.1, "text": "neg ease"},
            {"type": "caption", "start": 0, "end": 1, "ease": 0.6, "text": "ease > span/2"},
            {"type": "caption", "start": 0, "end": 1, "text": "   "},
            {"type": "caption", "start": 0, "end": 1, "text": "bad\x00null"},
            {"type": "caption", "start": 0, "end": 1, "text": "ok", "position": "left"},
            {"type": "caption", "start": 0, "end": 1, "text": "ok", "color": "#fff"},
            {"type": "caption", "start": 0, "end": 1, "text": "ok", "space": "world"},
            {"type": "caption", "start": 0, "end": 1, "text": "ok", "opacity": 1.2},
            {"type": "title", "start": 0, "end": 1, "text": "ok", "subtitle": "   "},
            {"type": "title", "start": 0, "end": 1, "text": "ok", "rect": [0.8, 0.1, 0.3, 0.2]},
            {"type": "callout", "start": 0, "end": 1, "text": "missing anchor"},
            {"type": "callout", "start": 0, "end": 1, "text": "both", "at": [0.5, 0.5], "rect": [0.1, 0.1, 0.2, 0.2]},
            {"type": "callout", "start": 0, "end": 1, "text": "oob at", "at": [-0.01, 0.5]},
            {"type": "callout", "start": 0, "end": 1, "text": "oob target", "at": [0.5, 0.5], "target": [1.05, 0.5]},
            {"type": "arrow", "start": 0, "end": 1, "from": [0.5, 0.5], "to": [0.5, 0.5]},
            {"type": "arrow", "start": 0, "end": 1, "from": [-0.1, 0.5], "to": [0.5, 0.5]},
            {"type": "arrow", "start": 0, "end": 1, "from": [0.1, 0.5], "to": [1.1, 0.5]},
            {"type": "arrow", "start": 0, "end": 1, "from": [0.1, 0.5], "to": [0.9, 0.5], "curve": 0.9},
            {"type": "arrow", "start": 0, "end": 1, "from": [0.1, 0.5], "to": [0.9, 0.5], "thickness": 0},
            {"type": "redaction", "start": 0, "end": 1, "rect": [0.1, 0.1, 0.0, 0.2]},
            {"type": "redaction", "start": 0, "end": 1, "rect": [0.1, 0.9, 0.2, 0.2]},
            {"type": "redaction", "start": 0, "end": 1, "rect": [0.1, 0.1, 0.2, 0.2], "mode": "mosaic"},
            {"type": "redaction", "start": 0, "end": 1, "rect": [0.1, 0.1, 0.2, 0.2], "blur": 0},
            {"type": "redaction", "start": 0, "end": 1, "rect": [0.1, 0.1, 0.2, 0.2], "radius": -0.01},
            {"type": "ripple", "start": 0, "end": 1, "at": [0.5, 1.01]},
            {"type": "ripple", "start": 0, "end": 1, "at": [0.5, 0.5], "rings": 0},
            {"type": "ripple", "start": 0, "end": 1, "at": [0.5, 0.5], "rings": 5},
            {"type": "ripple", "start": 0, "end": 1, "at": [0.5, 0.5], "rings": True},
            {"type": "ripple", "start": 0, "end": 1, "at": [0.5, 0.5], "radius": 0},
            {"type": "ripple", "start": 0, "end": 1, "at": [0.5, 0.5], "ease": 0.1},
        ]
        for entry in invalid_entries:
            with self.subTest(entry=entry):
                with self.assertRaises(ValueError):
                    parse_overlays([entry])

    def test_draw_rejects_bad_image_or_nonfinite_time(self):
        valid_img = np.zeros((64, 64, 3), dtype=np.uint8)
        for bad_img in (
            np.zeros((64, 64), dtype=np.uint8),
            np.zeros((64, 64, 4), dtype=np.uint8),
            np.zeros((0, 64, 3), dtype=np.uint8),
            "not-an-array",
        ):
            with self.assertRaises(ValueError):
                draw_source(bad_img, [], 0.0)
            with self.assertRaises(ValueError):
                draw_canvas(bad_img, [], 0.0)

        for bad_t in (float("nan"), float("inf"), float("-inf"), True, "1.0"):
            with self.assertRaises(ValueError):
                draw_source(valid_img, [], bad_t)
            with self.assertRaises(ValueError):
                draw_canvas(valid_img, [], bad_t)


class OverlayGraphicsTest(unittest.TestCase):
    def test_caption_safe_rect_contains_every_changed_pixel(self):
        base = np.zeros((400, 240, 3), dtype=np.uint8)
        layers = parse_overlays([{"type": "caption", "start": 0, "end": 2,
                                  "text": "The confirmation appears below.",
                                  "safeRect": [.1, .2, .7, .5], "ease": 0}])
        drawn = draw_canvas(base, layers, 1)
        y, x = np.where(drawn.any(axis=2))
        self.assertTrue(len(x))
        self.assertTrue((x >= 24).all() and (x < 192).all())
        self.assertTrue((y >= 80).all() and (y < 280).all())

    def setUp(self):
        self.base = np.full((360, 640, 3), 230, dtype=np.uint8)

    def test_inputs_are_immutable_even_when_readonly_and_noncontiguous(self):
        big = np.full((720, 1280, 3), 210, dtype=np.uint8)
        view = big[::2, ::2]
        view.setflags(write=False)
        before_bytes = view.tobytes()

        overlays = parse_overlays([
            {"type": "redaction", "start": 0, "end": 2, "rect": [0.1, 0.1, 0.2, 0.2], "mode": "solid"},
            {"type": "caption", "start": 0, "end": 2, "text": "Immutable input test"},
        ])
        ov_snapshot = copy.deepcopy(overlays)

        src = draw_source(view, overlays, 1.0)
        can = draw_canvas(view, overlays, 1.0)

        self.assertEqual(view.tobytes(), before_bytes)
        self.assertEqual(overlays, ov_snapshot)
        self.assertEqual(src.shape, view.shape)
        self.assertEqual(src.dtype, np.uint8)
        self.assertEqual(can.shape, view.shape)
        self.assertEqual(can.dtype, np.uint8)
        self.assertIsNot(src, view)
        self.assertIsNot(can, view)

        # Deterministic output across repeated calls.
        np.testing.assert_array_equal(src, draw_source(view, overlays, 1.0))
        np.testing.assert_array_equal(can, draw_canvas(view, overlays, 1.0))

    def test_half_open_timing_negative_time_and_space_isolation(self):
        overlays = parse_overlays([
            {"type": "redaction", "start": 1.0, "end": 2.0, "rect": [0.2, 0.2, 0.3, 0.3], "mode": "solid", "color": "#102030"},
            {"type": "caption", "start": 1.0, "end": 2.0, "ease": 0.2, "text": "Visible in window"},
        ])

        for inactive_t in (-5.0, -0.001, 0.0, 0.999, 2.0, 2.5):
            np.testing.assert_array_equal(draw_source(self.base, overlays, inactive_t), self.base)
            np.testing.assert_array_equal(draw_canvas(self.base, overlays, inactive_t), self.base)

        # Active at t=1.5: source draws redaction only; canvas draws caption only.
        src = draw_source(self.base, overlays, 1.5)
        can = draw_canvas(self.base, overlays, 1.5)
        np.testing.assert_array_equal(src[120, 200], _hex_bgr_u8("#102030"))
        np.testing.assert_array_equal(src[330, 320], self.base[330, 320])
        np.testing.assert_array_equal(can[120, 200], self.base[120, 200])
        self.assertLess(can[300:355, 160:480].mean(), 220)

        # Ease ramp: caption at mid-ease (t=1.1) is fainter than at plateau (t=1.5).
        can_mid = draw_canvas(self.base, overlays, 1.1)
        diff_mid = np.abs(can_mid.astype(float) - self.base).sum()
        diff_full = np.abs(can.astype(float) - self.base).sum()
        self.assertGreater(diff_mid, 0.0)
        self.assertLess(diff_mid, diff_full)

    def test_solid_and_blur_redactions_obscure_only_target_rect(self):
        # Construct sharp alternating stripes inside [x=64..192, y=72..144].
        img = np.full((360, 640, 3), 220, dtype=np.uint8)
        for x in range(64, 192):
            img[72:144, x] = (20, 20, 220) if (x // 4) % 2 == 0 else (240, 240, 240)
        orig_std = float(img[80:136, 72:184].std(axis=(0, 1)).max())
        self.assertGreater(orig_std, 100.0)

        blur_ov = parse_overlays([
            {"type": "redaction", "start": 0, "end": 2, "rect": [0.1, 0.2, 0.2, 0.2], "mode": "blur", "blur": 0.04, "radius": 0.0},
        ])
        blurred = draw_source(img, blur_ov, 1.0)
        # Per-channel spatial variance must collapse dramatically under blur.
        self.assertLess(float(blurred[80:136, 72:184].std(axis=(0, 1)).max()), 15.0)
        # Exterior pixels must remain byte-for-byte untouched.
        np.testing.assert_array_equal(blurred[:72, :], img[:72, :])
        np.testing.assert_array_equal(blurred[144:, :], img[144:, :])
        np.testing.assert_array_equal(blurred[:, :64], img[:, :64])
        np.testing.assert_array_equal(blurred[:, 192:], img[:, 192:])

        solid_ov = parse_overlays([
            {"type": "redaction", "start": 0, "end": 2, "rect": [0.1, 0.2, 0.2, 0.2], "mode": "solid", "color": "#224466", "radius": 0.0},
        ])
        solid = draw_source(img, solid_ov, 1.0)
        expected_bgr = _hex_bgr_u8("#224466")
        self.assertTrue(np.all(solid[72:144, 64:192] == expected_bgr))
        np.testing.assert_array_equal(solid[:72, :], img[:72, :])
        np.testing.assert_array_equal(solid[144:, :], img[144:, :])

    def test_click_ripple_expands_monotonically_and_clips_at_corners(self):
        ov = parse_overlays([
            {"type": "ripple", "start": 1.0, "end": 2.0, "at": [0.5, 0.5], "radius": 0.2, "rings": 1, "color": "#0088ff"},
        ])
        cx, cy = 320.0 - 0.5, 180.0 - 0.5
        yy, xx = np.mgrid[0:360, 0:640]
        dist = np.hypot(xx - cx, yy - cy)

        mean_radii = []
        for t in (1.12, 1.35, 1.70):
            frame = draw_source(self.base, ov, t)
            diff = np.abs(frame.astype(float) - self.base).sum(axis=2)
            # Exclude tiny center pulse when measuring expanding ring radius.
            ring_weights = np.where(dist > 8.0, diff, 0.0)
            self.assertGreater(ring_weights.sum(), 500.0)
            mean_r = float((ring_weights * dist).sum() / ring_weights.sum())
            mean_radii.append(mean_r)

        self.assertLess(mean_radii[0], mean_radii[1])
        self.assertLess(mean_radii[1], mean_radii[2])

        # Edge / corner clamping must never raise and must still paint visible pixels.
        corner_ov = parse_overlays([
            {"type": "ripple", "start": 0.0, "end": 1.0, "at": [0.0, 0.0], "radius": 0.15},
            {"type": "ripple", "start": 0.0, "end": 1.0, "at": [1.0, 1.0], "radius": 0.15},
        ])
        corner_frame = draw_source(self.base, corner_ov, 0.3)
        self.assertGreater(np.abs(corner_frame[:60, :60].astype(float) - self.base[:60, :60]).sum(), 100.0)
        self.assertGreater(np.abs(corner_frame[-60:, -60:].astype(float) - self.base[-60:, -60:]).sum(), 100.0)

    def test_straight_and_curved_arrows_render_along_expected_geometry(self):
        straight_ov = parse_overlays([
            {"type": "arrow", "start": 0, "end": 2, "ease": 0, "from": [0.2, 0.5], "to": [0.8, 0.5], "color": "#ff4400", "outline": None},
        ])
        straight = draw_source(self.base, straight_ov, 1.0)
        # Midpoint (320, 180) and near-tip (506, 180) must be painted orange.
        np.testing.assert_allclose(straight[180, 320], _hex_bgr_u8("#ff4400"), atol=3)
        np.testing.assert_allclose(straight[180, 504], _hex_bgr_u8("#ff4400"), atol=3)
        # Far off-line pixel stays untouched.
        np.testing.assert_array_equal(straight[60, 320], self.base[60, 320])

        curved_ov = parse_overlays([
            {"type": "arrow", "start": 0, "end": 2, "ease": 0, "from": [0.2, 0.5], "to": [0.8, 0.5], "curve": -0.35, "color": "#ff4400"},
        ])
        curved = draw_source(self.base, curved_ov, 1.0)
        # Straight chord midpoint should now be untouched; bowed arc above y=180 should be painted.
        np.testing.assert_array_equal(curved[180, 320], self.base[180, 320])
        arc_band = np.abs(curved[70:155, 310:330].astype(float) - self.base[70:155, 310:330])
        self.assertGreater(arc_band.sum(), 500.0)

    def test_captions_and_title_cards_placement_and_bounds(self):
        for pos, expected_slice, empty_slice in (
            ("top", slice(0, 120), slice(240, 360)),
            ("center", slice(120, 240), slice(0, 70)),
            ("bottom", slice(240, 360), slice(0, 120)),
        ):
            with self.subTest(position=pos):
                ov = parse_overlays([
                    {"type": "caption", "start": 0, "end": 2, "ease": 0, "position": pos, "text": "Position check"},
                ])
                out = draw_canvas(self.base, ov, 1.0)
                self.assertGreater(np.abs(out[expected_slice].astype(float) - self.base[expected_slice]).sum(), 5000.0)
                np.testing.assert_array_equal(out[empty_slice], self.base[empty_slice])

        # Bounded title card stays inside rect and renders both headline and subtitle.
        title_ov = parse_overlays([
            {
                "type": "title",
                "start": 0,
                "end": 2,
                "ease": 0,
                "text": "Launch Title",
                "subtitle": "Clean subtitle line",
                "rect": [0.2, 0.25, 0.6, 0.5],
                "background": "#0f172a",
                "color": "#ffffff",
                "opacity": 1.0,
            }
        ])
        titled = draw_canvas(self.base, title_ov, 1.0)
        # Outside rect must be completely untouched.
        np.testing.assert_array_equal(titled[:85, :], self.base[:85, :])
        np.testing.assert_array_equal(titled[275:, :], self.base[275:, :])
        # Inside rect has both dark background pixels and bright text pixels.
        card = titled[95:265, 135:505]
        self.assertGreater(int((card.mean(axis=2) < 40).sum()), 20000)
        self.assertGreater(int((card.mean(axis=2) > 180).sum()), 200)

        # Full-frame title card covers corners too.
        full_title = draw_canvas(
            self.base,
            parse_overlays([{"type": "title", "start": 0, "end": 2, "ease": 0, "text": "Full Slate", "opacity": 1.0, "background": "#101820"}]),
            1.0,
        )
        np.testing.assert_array_equal(full_title[0, 0], _hex_bgr_u8("#101820"))
        np.testing.assert_array_equal(full_title[-1, -1], _hex_bgr_u8("#101820"))

    def test_callouts_with_at_rect_target_and_edge_clamping(self):
        # Callout with target draws both box and target dot at [0.85, 0.75].
        ov = parse_overlays([
            {
                "type": "callout",
                "start": 0,
                "end": 2,
                "ease": 0,
                "text": "Important action",
                "at": [0.3, 0.25],
                "target": [0.85, 0.75],
                "borderColor": "#00ccff",
            }
        ])
        out = draw_source(self.base, ov, 1.0)
        tx, ty = int(0.85 * 640), int(0.75 * 360)
        target_patch = np.abs(out[ty - 8 : ty + 8, tx - 8 : tx + 8].astype(float) - 230.0)
        self.assertGreater(target_patch.sum(), 500.0)

        # Callout placed at extreme corner [0, 0] and [1, 1], plus target inside box, must never crash.
        edge_ov = parse_overlays([
            {"type": "callout", "start": 0, "end": 2, "ease": 0, "text": "Corner top-left", "at": [0.0, 0.0]},
            {"type": "callout", "start": 0, "end": 2, "ease": 0, "text": "Corner bottom-right", "at": [1.0, 1.0]},
            {"type": "callout", "start": 0, "end": 2, "ease": 0, "text": "Inside target", "rect": [0.35, 0.35, 0.3, 0.3], "target": [0.5, 0.5]},
        ])
        edge_out = draw_source(self.base, edge_ov, 1.0)
        self.assertGreater(np.abs(edge_out[:80, :220].astype(float) - 230.0).sum(), 2000.0)
        self.assertGreater(np.abs(edge_out[-80:, -220:].astype(float) - 230.0).sum(), 2000.0)

    def test_international_text_and_opencv_fallback_and_tiny_frames(self):
        samples = [
            "Café Résumé — €99",
            "日本語の字幕テスト",
            "Привет мир",
            "مرحبا بالعالم",
            "नमस्ते दुनिया",
            "SuperLongUnbreakableTokenWithoutSpacesForWrappingVerification1234567890",
        ]
        for text in samples:
            with self.subTest(text=text):
                ov = parse_overlays([
                    {
                        "type": "caption",
                        "start": 0,
                        "end": 2,
                        "ease": 0,
                        "text": text,
                        "background": "#000000",
                        "color": "#ffffff",
                        "opacity": 1.0,
                    }
                ])
                out = draw_canvas(self.base, ov, 1.0)
                # Both black pill and bright glyph ink must be present.
                pill_region = out[200:, :]
                self.assertGreater(int((pill_region.mean(axis=2) < 20).sum()), 300)
                self.assertGreater(int((pill_region.mean(axis=2) > 160).sum()), 20)

        # OpenCV Hershey fallback path must always produce readable masks without crashing.
        for text in ("Hello World", "Café Résumé — €99", "日本語テスト"):
            mask, w, h = ov_mod._render_line(text, 26.0, False, backend="opencv")
            self.assertGreater(mask.shape[0], 5)
            self.assertGreater(mask.shape[1], 5)
            self.assertGreater(int((mask > 0.2).sum()), 10)
            self.assertGreater(w, 0.0)
            self.assertGreater(h, 0.0)
        self.assertEqual(ov_mod._sanitize_hershey_text("Café — €99"), "Cafe -- EUR99")

        # Tiny 64x64 frame and narrow portrait 120x320 frame must render all types safely.
        all_types = parse_overlays([
            {"type": "redaction", "start": 0, "end": 2, "rect": [0.1, 0.1, 0.3, 0.3], "mode": "blur"},
            {"type": "ripple", "start": 0, "end": 2, "at": [0.5, 0.5]},
            {"type": "arrow", "start": 0, "end": 2, "from": [0.1, 0.9], "to": [0.9, 0.1], "curve": 0.2},
            {"type": "callout", "start": 0, "end": 2, "text": "Tiny frame callout", "at": [0.5, 0.5], "target": [0.9, 0.9]},
            {"type": "title", "start": 0, "end": 2, "text": "Title", "subtitle": "Sub", "rect": [0.1, 0.1, 0.8, 0.8]},
            {"type": "caption", "start": 0, "end": 2, "text": "A long caption on a tiny frame"},
        ])
        for shape in ((64, 64, 3), (320, 120, 3)):
            tiny = np.full(shape, 180, dtype=np.uint8)
            out = draw_canvas(draw_source(tiny, all_types, 0.5), all_types, 0.5)
            self.assertEqual(out.shape, shape)
            self.assertEqual(out.dtype, np.uint8)


class OverlayCompositorIntegrationTest(unittest.TestCase):
    def test_source_overlay_follows_zoom_while_canvas_overlay_stays_pinned(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "source.mp4").touch()
            proj_path = root / "scene.json"
            data = {
                "version": 1,
                "source": "source.mp4",
                "canvas": {
                    "width": 640,
                    "height": 360,
                    "fps": 30,
                    "padding": 0.0,
                    "radius": 0,
                    "background": ["#050505", "#050505"],
                },
                "zooms": [
                    {"start": 0.0, "end": 3.0, "center": [0.0, 0.5], "scale": 2.0, "ease": 0.1}
                ],
                "overlays": [
                    {
                        "type": "redaction",
                        "start": 0.0,
                        "end": 3.0,
                        "rect": [0.06, 0.44, 0.08, 0.12],
                        "mode": "solid",
                        "color": "#10f010",
                        "radius": 0.0,
                    },
                    {
                        "type": "caption",
                        "start": 0.0,
                        "end": 3.0,
                        "ease": 0.0,
                        "position": "bottom",
                        "text": "Pinned on canvas",
                        "background": "#000000",
                        "color": "#ffffff",
                        "opacity": 1.0,
                    },
                ],
            }
            proj_path.write_text(json.dumps(data), encoding="utf-8")
            project = load_project(proj_path)
            validate_duration(project, 3.0)

            source = np.full((360, 640, 3), 200, dtype=np.uint8)
            comp = Compositor(project, 640, 360)
            frame = comp.frame(source, 1.0)

            # Under 2x zoom clamped to left edge, source x=0.10 maps to canvas x=0.20 (px 128).
            np.testing.assert_allclose(frame[180, 128], _hex_bgr_u8("#10f010"), atol=4)
            # Caption sits centered at the bottom of the output canvas (not zoomed or shifted).
            cap_band = frame[305:336, 260:380]
            self.assertGreater(int((cap_band.mean(axis=2) < 30).sum()), 1500)
            self.assertGreater(int((cap_band.mean(axis=2) > 160).sum()), 40)
            # Caption pixels are identical to a direct canvas render over the same base color.
            direct = draw_canvas(source, project["overlays"], 1.0)
            np.testing.assert_array_equal(frame[300:345, 220:420], direct[300:345, 220:420])

            # Duration validation catches overlays extending past media duration.
            with self.assertRaises(ValueError):
                validate_duration(project, 2.5)


if __name__ == "__main__":
    unittest.main()
