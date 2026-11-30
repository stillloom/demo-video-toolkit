"""Real PNG and FFmpeg integration tests for stillloom_video.safe_area."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

import numpy as np
from PIL import Image

from stillloom_video.safe_area import (
    DEFAULT_MARGINS,
    _BORDER_INNER_RGB,
    _BORDER_OUTER_RGB,
    _border_thickness,
    safe_area,
)


def _make_color_sequence_mp4(
    path: Path,
    frame_colors: list[tuple[int, int, int]],
    *,
    width: int = 80,
    height: int = 60,
    fps: int = 10,
    ts_offset: float = 0.0,
    bframes: int = 0,
) -> Path:
    """Encode a real H.264 MP4 where each frame is a distinct solid RGB color."""
    raw = bytearray()
    for r, g, b in frame_colors:
        block = np.empty((height, width, 3), dtype=np.uint8)
        block[:, :] = (r, g, b)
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
    ]
    if ts_offset != 0.0:
        cmd.extend(["-output_ts_offset", str(ts_offset)])
    cmd.extend(
        [
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-crf",
            "0",
            "-bf",
            str(bframes),
            "-pix_fmt",
            "yuv444p",
            f"file:{path}",
        ]
    )
    res = subprocess.run(cmd, input=bytes(raw), capture_output=True, check=False)
    if res.returncode != 0:
        raise RuntimeError(f"failed synthesizing test MP4: {res.stderr.decode('utf-8', 'replace')}")
    return path


class SafeAreaPngTest(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_png_default_margins_untouched_interior_and_distinct_edge_tints(self) -> None:
        # Patterned image where every pixel has a unique/known value so any unintended
        # modification inside safe_rect is immediately detected.
        w, h = 240, 320
        yy, xx = np.mgrid[0:h, 0:w]
        src_arr = np.stack(
            [
                (xx * 255 // max(1, w - 1)).astype(np.uint8),
                (yy * 255 // max(1, h - 1)).astype(np.uint8),
                (((xx + yy) * 127) // max(1, w + h - 2) + 40).astype(np.uint8),
            ],
            axis=2,
        )
        src_path = self.root / "frame.png"
        out_path = self.root / "nested" / "review.png"
        Image.fromarray(src_arr, mode="RGB").save(src_path)

        result = safe_area(src_path, out_path)

        # JSON-serializable metadata with required fields and planning-guide framing.
        encoded = json.dumps(result)
        self.assertIsInstance(encoded, str)
        self.assertEqual(result["source"], str(src_path.resolve()))
        self.assertEqual(result["output"], str(out_path.resolve()))
        self.assertEqual(result["width"], w)
        self.assertEqual(result["height"], h)
        self.assertEqual(result["at"], 0.0)
        self.assertEqual(
            result["margins"],
            {
                "left": DEFAULT_MARGINS[0],
                "top": DEFAULT_MARGINS[1],
                "right": DEFAULT_MARGINS[2],
                "bottom": DEFAULT_MARGINS[3],
            },
        )
        expected_x0 = round(w * 0.07)
        expected_y0 = round(h * 0.12)
        expected_w = (w - round(w * 0.15)) - expected_x0
        expected_h = (h - round(h * 0.22)) - expected_y0
        self.assertEqual(result["safe_rect"], [expected_x0, expected_y0, expected_w, expected_h])
        self.assertIn("planning guide", result["note"].lower())
        self.assertIn("not a platform guarantee", result["note"].lower())

        with Image.open(out_path) as img:
            self.assertEqual(img.format, "PNG")
            self.assertEqual(img.mode, "RGB")
            self.assertEqual(img.size, (w, h))
            out_arr = np.asarray(img)

        x0, y0, sw, sh = result["safe_rect"]
        x1, y1 = x0 + sw, y0 + sh
        border = _border_thickness(w, h, sw, sh)

        # Every single pixel strictly inside the outlined safe_rect must be bit-for-bit untouched.
        np.testing.assert_array_equal(
            out_arr[y0 + border : y1 - border, x0 + border : x1 - border],
            src_arr[y0 + border : y1 - border, x0 + border : x1 - border],
        )

        # Border sits strictly inside safe_rect on all four sides.
        np.testing.assert_array_equal(out_arr[y0, x0:x1], np.broadcast_to(_BORDER_OUTER_RGB, (sw, 3)))
        np.testing.assert_array_equal(
            out_arr[y1 - 1, x0:x1], np.broadcast_to(_BORDER_OUTER_RGB, (sw, 3))
        )
        np.testing.assert_array_equal(out_arr[y0:y1, x0], np.broadcast_to(_BORDER_OUTER_RGB, (sh, 3)))
        np.testing.assert_array_equal(
            out_arr[y0:y1, x1 - 1], np.broadcast_to(_BORDER_OUTER_RGB, (sh, 3))
        )
        if border > 1:
            np.testing.assert_array_equal(
                out_arr[y0 + 1, x0 + 1 : x1 - 1],
                np.broadcast_to(_BORDER_INNER_RGB, (sw - 2, 3)),
            )

    def test_four_excluded_edges_have_distinct_translucent_tints(self) -> None:
        # Check on both bright and dark uniform canvases that all four excluded edges
        # receive distinct tints AND remain translucent so underlying content shows through.
        w, h = 200, 200
        margins = (0.15, 0.15, 0.15, 0.15)
        for bg_name, bg_rgb in (("dark", (24, 24, 24)), ("light", (230, 230, 230))):
            src = self.root / f"{bg_name}.png"
            out = self.root / f"{bg_name}_out.png"
            Image.new("RGB", (w, h), bg_rgb).save(src)
            result = safe_area(src, out, margins=margins)
            arr = np.asarray(Image.open(out))

            x0, y0, sw, sh = result["safe_rect"]
            x1, y1 = x0 + sw, y0 + sh
            samples = {
                "left": tuple(int(c) for c in arr[h // 2, x0 // 2]),
                "top": tuple(int(c) for c in arr[y0 // 2, w // 2]),
                "right": tuple(int(c) for c in arr[h // 2, (x1 + w) // 2]),
                "bottom": tuple(int(c) for c in arr[(y1 + h) // 2, w // 2]),
            }
            # Every edge differs from the underlying solid color.
            for side, rgb in samples.items():
                self.assertNotEqual(rgb, bg_rgb, f"{side} edge was not tinted on {bg_name}")
            # All four edges are pairwise distinct colors.
            self.assertEqual(len(set(samples.values())), 4, f"duplicate edge tints on {bg_name}: {samples}")

        # Verify translucency: dark vs bright underlying stripes inside each excluded edge
        # must still show a strong brightness difference in the rendered inspection PNG.
        split = np.zeros((200, 200, 3), dtype=np.uint8)
        split[:, 100:] = 240  # left half black, right half near-white
        split[100:, :50] = 240  # bottom-left white so left edge also has both dark & bright
        split[100:, 150:] = 20  # bottom-right dark so right edge also has both dark & bright
        src_split = self.root / "split.png"
        out_split = self.root / "split_out.png"
        Image.fromarray(split, mode="RGB").save(src_split)
        safe_area(src_split, out_split, margins=(0.2, 0.2, 0.2, 0.2))
        arr = np.asarray(Image.open(out_split), dtype=np.int32)

        # Top edge: x=50 (black) vs x=150 (white)
        self.assertGreater(int(arr[15, 150].mean() - arr[15, 50].mean()), 100)
        # Bottom edge: x=75 (black) vs x=125 (white)
        self.assertGreater(int(arr[185, 125].mean() - arr[185, 75].mean()), 100)
        # Left edge: y=60 (black) vs y=140 (white)
        self.assertGreater(int(arr[140, 15].mean() - arr[60, 15].mean()), 100)
        # Right edge: y=60 (white) vs y=140 (dark)
        self.assertGreater(int(arr[60, 185].mean() - arr[140, 185].mean()), 100)

    def test_custom_margins_zero_margins_and_social_vertical_dimensions(self) -> None:
        # 1080x1920 vertical canvas with default margins
        src_hd = self.root / "reel.png"
        out_hd = self.root / "reel_safe.png"
        hd_arr = np.full((1920, 1080, 3), (30, 50, 70), dtype=np.uint8)
        hd_arr[500:700, 300:600] = (240, 200, 40)
        Image.fromarray(hd_arr, mode="RGB").save(src_hd)
        res_hd = safe_area(src_hd, out_hd)
        self.assertEqual(res_hd["safe_rect"], [76, 230, 842, 1268])
        out_hd_arr = np.asarray(Image.open(out_hd))
        np.testing.assert_array_equal(out_hd_arr[500:700, 300:600], hd_arr[500:700, 300:600])

        # Zero margins -> safe_rect equals full image, interior untouched
        src_zero = self.root / "zero.png"
        out_zero = self.root / "zero_safe.png"
        zero_arr = np.full((80, 100, 3), (90, 110, 130), dtype=np.uint8)
        Image.fromarray(zero_arr, mode="RGB").save(src_zero)
        res_zero = safe_area(src_zero, out_zero, margins=(0.0, 0.0, 0.0, 0.0))
        self.assertEqual(res_zero["safe_rect"], [0, 0, 100, 80])
        out_zero_arr = np.asarray(Image.open(out_zero))
        border = _border_thickness(100, 80, 100, 80)
        np.testing.assert_array_equal(
            out_zero_arr[border : 80 - border, border : 100 - border],
            zero_arr[border : 80 - border, border : 100 - border],
        )

    def test_rgba_png_preserves_alpha_in_interior_and_tints_transparent_edges(self) -> None:
        w, h = 120, 120
        rgba = np.zeros((h, w, 4), dtype=np.uint8)
        rgba[40:80, 40:80] = (10, 200, 120, 180)
        src = self.root / "alpha.png"
        out = self.root / "alpha_out.png"
        Image.fromarray(rgba, mode="RGBA").save(src)

        res = safe_area(src, out, margins=(0.15, 0.15, 0.15, 0.15))
        with Image.open(out) as img:
            self.assertEqual(img.mode, "RGBA")
            out_arr = np.asarray(img)

        x0, y0, sw, sh = res["safe_rect"]
        border = _border_thickness(w, h, sw, sh)
        np.testing.assert_array_equal(
            out_arr[y0 + border : y0 + sh - border, x0 + border : x0 + sw - border],
            rgba[y0 + border : y0 + sh - border, x0 + border : x0 + sw - border],
        )
        # Transparent excluded corner/top band becomes visibly tinted (alpha > 0).
        self.assertGreater(int(out_arr[5, 60, 3]), 50)


class SafeAreaMovieTest(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_movie_exact_playback_time_with_bframes_and_nonzero_start_time(self) -> None:
        # 6 frames at 10fps -> duration 0.6s, starting at PTS 1.25s with B-frames.
        colors = [
            (240, 20, 20),   # [0.0, 0.1) Red
            (20, 240, 20),   # [0.1, 0.2) Green
            (20, 20, 240),   # [0.2, 0.3) Blue
            (240, 240, 20),  # [0.3, 0.4) Yellow
            (20, 240, 240),  # [0.4, 0.5) Cyan
            (240, 20, 240),  # [0.5, 0.6) Magenta
        ]
        movie = _make_color_sequence_mp4(
            self.root / "timeline.mp4",
            colors,
            width=120,
            height=90,
            fps=10,
            ts_offset=1.25,
            bframes=2,
        )

        # Sample inside frame intervals, on exact boundaries, and near end of duration.
        cases = [
            (0.0, 0),
            (0.05, 0),
            (0.1, 1),
            (0.25, 2),
            (0.49, 4),
            (0.55, 5),
            (0.59, 5),
        ]
        for idx, (at_sec, expected_frame) in enumerate(cases):
            out = self.root / f"check_{idx}.png"
            res = safe_area(movie, out, at=at_sec)
            self.assertEqual(res["width"], 120)
            self.assertEqual(res["height"], 90)
            self.assertEqual(res["at"], at_sec)
            arr = np.asarray(Image.open(out))
            center_rgb = arr[45, 60]
            np.testing.assert_allclose(
                center_rgb,
                colors[expected_frame],
                atol=6,
                err_msg=f"wrong frame decoded at t={at_sec}s (expected index {expected_frame})",
            )

        # Outside duration must fail.
        for bad_at in (-0.01, 0.6, 0.61, 5.0):
            with self.assertRaises(ValueError, msg=f"expected failure for at={bad_at}"):
                safe_area(movie, self.root / f"bad_{bad_at}.png", at=bad_at)

    def test_vfr_movie_exact_playback_time(self) -> None:
        # Variable frame rate MP4: Red for [0.0, 0.2), Green for [0.2, 0.8), Blue for [0.8, 1.0).
        frames_info = [
            ("v0.png", (235, 30, 30), 0.2),
            ("v1.png", (30, 235, 30), 0.6),
            ("v2.png", (30, 30, 235), 0.2),
        ]
        lines = []
        for name, color, dur in frames_info:
            Image.new("RGB", (96, 64), color).save(self.root / name)
            lines.append(f"file '{name}'\nduration {dur}\n")
        lines.append("file 'v2.png'\n")
        concat_path = self.root / "vfr.txt"
        concat_path.write_text("".join(lines), encoding="utf-8")

        vfr_mp4 = self.root / "vfr.mp4"
        subprocess.run(
            [
                "ffmpeg",
                "-nostdin",
                "-v",
                "error",
                "-y",
                "-f",
                "concat",
                "-safe",
                "0",
                "-i",
                str(concat_path),
                "-fps_mode",
                "vfr",
                "-c:v",
                "libx264",
                "-crf",
                "0",
                "-pix_fmt",
                "yuv444p",
                str(vfr_mp4),
            ],
            check=True,
        )

        for at_sec, expected_rgb in (
            (0.15, (235, 30, 30)),
            (0.50, (30, 235, 30)),
            (0.85, (30, 30, 235)),
        ):
            out = self.root / f"vfr_{at_sec:.2f}.png"
            safe_area(vfr_mp4, out, at=at_sec)
            arr = np.asarray(Image.open(out))
            np.testing.assert_allclose(arr[32, 48], expected_rgb, atol=6)

    def test_movie_rotation_and_nonsquare_sar_oriented_display_aspect(self) -> None:
        # Stored 160x80 with top half red / bottom half blue, SAR 3:2, rotated 90 degrees CCW
        # => upright square-pixel display is 80x240, with left half red and right half blue
        # (or verify directly against FFmpeg's own -autorotate reference decode).
        raw = self.root / "raw_sar.mp4"
        rotated = self.root / "rot90_sar.mp4"
        subprocess.run(
            [
                "ffmpeg",
                "-nostdin",
                "-v",
                "error",
                "-y",
                "-f",
                "lavfi",
                "-i",
                "color=c=#e02020:s=160x40:r=10:d=0.4",
                "-f",
                "lavfi",
                "-i",
                "color=c=#2030e0:s=160x40:r=10:d=0.4",
                "-filter_complex",
                "[0:v][1:v]vstack=inputs=2,setsar=3/2[v]",
                "-map",
                "[v]",
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                str(raw),
            ],
            check=True,
        )
        subprocess.run(
            [
                "ffmpeg",
                "-nostdin",
                "-v",
                "error",
                "-y",
                "-display_rotation",
                "90",
                "-i",
                str(raw),
                "-c",
                "copy",
                str(rotated),
            ],
            check=True,
        )

        out = self.root / "oriented.png"
        res = safe_area(rotated, out, at=0.1, margins=(0.1, 0.1, 0.1, 0.1))
        self.assertEqual((res["width"], res["height"]), (80, 240))
        self.assertEqual(res["safe_rect"], [8, 24, 64, 192])

        arr = np.asarray(Image.open(out))
        self.assertEqual(arr.shape, (240, 80, 3))

        # Decode expected upright reference via FFmpeg directly and assert exact pixel match
        # throughout the safe interior (excluding border).
        ref_raw = subprocess.check_output(
            [
                "ffmpeg",
                "-nostdin",
                "-v",
                "error",
                "-autorotate",
                "-i",
                str(rotated),
                "-vf",
                "select=eq(n\\,1),scale=80:240:flags=lanczos,setsar=1",
                "-fps_mode",
                "passthrough",
                "-frames:v",
                "1",
                "-pix_fmt",
                "rgb24",
                "-f",
                "rawvideo",
                "pipe:1",
            ]
        )
        ref = np.frombuffer(ref_raw, dtype=np.uint8).reshape((240, 80, 3))
        x0, y0, sw, sh = res["safe_rect"]
        border = _border_thickness(80, 240, sw, sh)
        np.testing.assert_array_equal(
            arr[y0 + border : y0 + sh - border, x0 + border : x0 + sw - border],
            ref[y0 + border : y0 + sh - border, x0 + border : x0 + sw - border],
        )

        # Left side of upright interior is red; right side is blue (confirming actual 90° rotation).
        left_px = arr[120, 20]
        right_px = arr[120, 60]
        self.assertGreater(int(left_px[0]), 180)
        self.assertLess(int(left_px[2]), 80)
        self.assertGreater(int(right_px[2]), 180)
        self.assertLess(int(right_px[0]), 80)

    def test_edit_list_trimmed_mp4_skips_discarded_packets(self) -> None:
        colors = [
            (240, 20, 20),
            (20, 240, 20),
            (20, 20, 240),
            (240, 240, 20),
            (20, 240, 240),
            (240, 20, 240),
        ]
        full = _make_color_sequence_mp4(
            self.root / "full.mp4",
            colors,
            width=80,
            height=60,
            fps=10,
            bframes=2,
        )
        trimmed = self.root / "trimmed.mp4"
        subprocess.run(
            [
                "ffmpeg",
                "-nostdin",
                "-v",
                "error",
                "-y",
                "-ss",
                "0.2",
                "-i",
                str(full),
                "-c",
                "copy",
                str(trimmed),
            ],
            check=True,
        )
        # At playback t=0.0 -> original frame 2 (Blue); at t=0.25 -> original frame 4 (Cyan).
        for at_sec, expected_rgb in ((0.0, colors[2]), (0.25, colors[4])):
            out = self.root / f"trim_{at_sec:.2f}.png"
            safe_area(trimmed, out, at=at_sec)
            arr = np.asarray(Image.open(out))
            np.testing.assert_allclose(arr[30, 40], expected_rgb, atol=6)

    def test_safe_local_paths_with_special_characters(self) -> None:
        tricky_dir = self.root / "social 50% review"
        tricky_dir.mkdir()
        for name in ("clip:1.mp4", "-leading.mp4", "reel%02d#1?x=2.mp4"):
            movie = _make_color_sequence_mp4(
                tricky_dir / name,
                [(40, 180, 90), (180, 40, 90)],
                width=64,
                height=64,
                fps=10,
            )
            out = tricky_dir / f"out_{name}.png"
            res = safe_area(movie, out, at=0.1)
            self.assertEqual((res["width"], res["height"]), (64, 64))
            arr = np.asarray(Image.open(out))
            np.testing.assert_allclose(arr[32, 32], (180, 40, 90), atol=6)


class SafeAreaSafetyAndValidationTest(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

        self.png = self.root / "still.png"
        Image.new("RGB", (100, 100), (60, 80, 100)).save(self.png)

        self.mp4 = _make_color_sequence_mp4(
            self.root / "clip.mp4",
            [(100, 120, 140), (140, 120, 100)],
            width=80,
            height=60,
            fps=10,
        )

    def test_refuses_to_overwrite_source_directly_or_via_symlink(self) -> None:
        original_bytes = self.png.read_bytes()
        with self.assertRaisesRegex(ValueError, "overwrite"):
            safe_area(self.png, self.png)
        self.assertEqual(self.png.read_bytes(), original_bytes)

        link = self.root / "alias.png"
        os.symlink(self.png, link)
        with self.assertRaisesRegex(ValueError, "overwrite"):
            safe_area(self.png, link)
        self.assertEqual(self.png.read_bytes(), original_bytes)

    def test_atomic_failure_preserves_existing_output_without_temp_artifacts(self) -> None:
        out_dir = self.root / "out"
        out_dir.mkdir()
        existing = out_dir / "existing.png"
        existing.write_bytes(b"sentinel-existing-content")

        with self.assertRaises(ValueError):
            safe_area(self.mp4, existing, at=99.0)

        self.assertEqual(existing.read_bytes(), b"sentinel-existing-content")
        self.assertEqual(list(out_dir.iterdir()), [existing])

    def test_validation_errors(self) -> None:
        out = self.root / "review.png"

        # Missing / non-local / directory / bad extensions / corrupt files
        with self.assertRaises(FileNotFoundError):
            safe_area(self.root / "missing.mp4", out)
        with self.assertRaises(FileNotFoundError):
            safe_area(Path("http://example.com/video.mp4"), out)
        with self.assertRaises(ValueError):
            safe_area(self.root, out)
        with self.assertRaises(ValueError):
            safe_area(self.png, self.root / "review.jpg")
        with self.assertRaises(ValueError):
            safe_area(self.png, self.root)

        bad_ext = self.root / "notes.txt"
        bad_ext.write_text("not media", encoding="utf-8")
        with self.assertRaises(ValueError):
            safe_area(bad_ext, out)

        fake_png = self.root / "fake.png"
        fake_png.write_text("not actually a png", encoding="utf-8")
        with self.assertRaises(ValueError):
            safe_area(fake_png, out)

        renamed_jpg = self.root / "disguised.png"
        Image.new("RGB", (32, 32), (10, 20, 30)).save(renamed_jpg, format="JPEG")
        with self.assertRaises(ValueError):
            safe_area(renamed_jpg, out)

        audio_only = self.root / "audio_only.mp4"
        subprocess.run(
            [
                "ffmpeg",
                "-nostdin",
                "-v",
                "error",
                "-y",
                "-f",
                "lavfi",
                "-i",
                "sine=frequency=440:duration=0.3",
                "-c:a",
                "aac",
                str(audio_only),
            ],
            check=True,
        )
        with self.assertRaises(ValueError):
            safe_area(audio_only, out)

        uncreated_dir = self.root / "never_created"
        with self.assertRaises(ValueError):
            safe_area(self.mp4, uncreated_dir / "review.png", at=10.0)
        self.assertFalse(uncreated_dir.exists())

        # Invalid at values
        for bad_at in (-0.1, math.nan, math.inf, -math.inf, True, "0"):
            with self.assertRaises(ValueError):
                safe_area(self.mp4, out, at=bad_at)  # type: ignore[arg-type]

        # Non-zero at rejected for still PNG
        with self.assertRaises(ValueError):
            safe_area(self.png, out, at=0.5)

        # Invalid margins
        bad_margins = [
            (0.1, 0.1, 0.1),
            (0.1, 0.1, 0.1, 0.1, 0.1),
            (-0.05, 0.1, 0.1, 0.1),
            (1.0, 0.0, 0.0, 0.0),
            (0.5, 0.0, 0.5, 0.0),
            (0.6, 0.0, 0.5, 0.0),
            (0.0, 0.5, 0.0, 0.5),
            (0.0, math.nan, 0.0, 0.0),
            (0.0, math.inf, 0.0, 0.0),
            (True, 0.0, 0.0, 0.0),
            "0.1,0.1,0.1,0.1",
        ]
        for m in bad_margins:
            with self.assertRaises(ValueError, msg=f"expected ValueError for margins={m!r}"):
                safe_area(self.png, out, margins=m)  # type: ignore[arg-type]

        # Margins mathematically < 1.0 that still round to 0px interior on tiny image
        tiny = self.root / "tiny.png"
        Image.new("RGB", (4, 4), (10, 20, 30)).save(tiny)
        with self.assertRaises(ValueError):
            safe_area(tiny, out, margins=(0.49, 0.0, 0.49, 0.0))


if __name__ == "__main__":
    unittest.main()
