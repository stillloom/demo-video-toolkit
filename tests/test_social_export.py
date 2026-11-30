"""Real FFmpeg and ffprobe integration tests for fixed-canvas social video exports."""

from __future__ import annotations

import json
import math
from pathlib import Path
import subprocess
import tempfile
import unittest

import cv2
import numpy as np

from stillloom_video.export import export_video
from stillloom_video.media import _parse_rotation


def _ffprobe(path: Path) -> dict:
    raw = subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_format",
            "-show_streams",
            "-of",
            "json",
            str(path),
        ],
        stderr=subprocess.DEVNULL,
    )
    return json.loads(raw)


def _read_first_frame(path: Path) -> np.ndarray:
    cap = cv2.VideoCapture(str(path))
    try:
        ok, frame = cap.read()
    finally:
        cap.release()
    assert ok and frame is not None, f"failed to decode first frame of {path}"
    return frame


def _assert_bgr_close(
    testcase: unittest.TestCase,
    actual: np.ndarray,
    expected_bgr: tuple[int, int, int],
    tolerance: int = 18,
) -> None:
    diff = np.abs(actual.astype(int) - np.array(expected_bgr, dtype=int))
    testcase.assertTrue(
        bool(np.all(diff <= tolerance)),
        f"expected BGR near {expected_bgr}, got {actual.tolist()} (diff={diff.tolist()})",
    )


class SocialExportTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

    def _make_solid_with_center_square(self, path: Path, *, with_audio: bool = True) -> Path:
        # 320x180 (16:9): pure green background with a 60x60 white square in the exact center.
        cmd = [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "color=c=0x00ff00:s=320x180:r=20:d=0.6",
        ]
        if with_audio:
            cmd.extend(
                [
                    "-f",
                    "lavfi",
                    "-i",
                    "sine=frequency=440:sample_rate=44100:duration=0.6",
                ]
            )
        cmd.extend(["-vf", "drawbox=x=130:y=60:w=60:h=60:color=0xffffff:t=fill"])
        if with_audio:
            cmd.extend(
                [
                    "-c:v",
                    "libx264",
                    "-pix_fmt",
                    "yuv420p",
                    "-c:a",
                    "aac",
                ]
            )
        else:
            cmd.extend(["-an", "-c:v", "libx264", "-pix_fmt", "yuv420p"])
        cmd.append(str(path))
        subprocess.run(cmd, check=True)
        return path

    def _make_four_band_video(self, path: Path, *, vertical_bands: bool, with_audio: bool = False) -> Path:
        # Four 100px bands: red, green, blue, yellow.
        if vertical_bands:
            # 400x200 landscape with 4 vertical 100x200 stripes.
            size = "100x200"
            stack = "hstack=inputs=4"
        else:
            # 200x400 portrait with 4 horizontal 200x100 stripes.
            size = "200x100"
            stack = "vstack=inputs=4"

        cmd = [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            f"color=c=0xff0000:s={size}:r=10:d=0.4",
            "-f",
            "lavfi",
            "-i",
            f"color=c=0x00ff00:s={size}:r=10:d=0.4",
            "-f",
            "lavfi",
            "-i",
            f"color=c=0x0000ff:s={size}:r=10:d=0.4",
            "-f",
            "lavfi",
            "-i",
            f"color=c=0xffff00:s={size}:r=10:d=0.4",
        ]
        if with_audio:
            cmd.extend(
                [
                    "-f",
                    "lavfi",
                    "-i",
                    "sine=frequency=523:sample_rate=44100:duration=0.4",
                ]
            )
        cmd.extend(["-filter_complex", f"[0:v][1:v][2:v][3:v]{stack}[v]", "-map", "[v]"])
        if with_audio:
            cmd.extend(["-map", "4:a", "-c:a", "aac"])
        else:
            cmd.append("-an")
        cmd.extend(["-c:v", "libx264", "-pix_fmt", "yuv420p", str(path)])
        subprocess.run(cmd, check=True)
        return path

    def test_contain_letterbox_preserves_aspect_audio_and_background(self):
        source = self._make_solid_with_center_square(self.root / "landscape_av.mp4", with_audio=True)
        out = self.root / "reels.mp4"

        result = export_video(
            source,
            out,
            width=180,
            fps=15,
            profile="instagram-reels",
            fit="contain",
            background="#224466",
        )

        self.assertEqual(result["format"], "mp4")
        self.assertEqual(result["video_codec"], "h264")
        self.assertEqual(result["audio_codec"], "aac")
        self.assertTrue(result["has_audio"])
        self.assertEqual((result["width"], result["height"]), (180, 320))
        self.assertEqual(result["fps"], 15)
        self.assertAlmostEqual(result["duration"], 0.6, delta=0.05)
        self.assertEqual(result["profile"], "instagram-reels")
        self.assertEqual(result["fit"], "contain")
        self.assertEqual(result["focus"], [0.5, 0.5])
        self.assertEqual(result["background"], "#224466")
        self.assertEqual(result["bytes"], out.stat().st_size)

        meta = _ffprobe(out)
        streams = meta["streams"]
        self.assertEqual([s["codec_type"] for s in streams], ["video", "audio"])
        self.assertEqual((streams[0]["width"], streams[0]["height"]), (180, 320))
        self.assertEqual(streams[0]["pix_fmt"], "yuv420p")
        self.assertEqual(streams[0]["sample_aspect_ratio"], "1:1")
        self.assertEqual(_parse_rotation(streams[0]), 0.0)
        self.assertEqual(int(streams[0]["nb_frames"]), 9)
        self.assertEqual(streams[1]["codec_name"], "aac")
        self.assertAlmostEqual(float(streams[1]["duration"]), 0.6, delta=0.1)

        frame = _read_first_frame(out)
        self.assertEqual(frame.shape, (320, 180, 3))
        # #224466 in BGR is (0x66, 0x44, 0x22) = (102, 68, 34).
        _assert_bgr_close(self, frame[20, 90], (102, 68, 34))
        _assert_bgr_close(self, frame[300, 90], (102, 68, 34))
        # Content sits vertically centered: 180x101 inside 180x320 -> rows ~109..210.
        _assert_bgr_close(self, frame[160, 20], (0, 255, 0))
        _assert_bgr_close(self, frame[160, 160], (0, 255, 0))
        # White center square (60x60 in 320x180 -> ~34x34 in 180x101) stays square (no stretch).
        white_mask = (frame[:, :, 0] > 200) & (frame[:, :, 1] > 200) & (frame[:, :, 2] > 200)
        ys, xs = np.nonzero(white_mask)
        self.assertGreater(len(xs), 400)
        square_w = int(xs.max() - xs.min() + 1)
        square_h = int(ys.max() - ys.min() + 1)
        self.assertAlmostEqual(square_w / square_h, 1.0, delta=0.12)

    def test_cover_crop_respects_horizontal_and_vertical_subject_focus(self):
        horiz_src = self._make_four_band_video(self.root / "bands_h.mp4", vertical_bands=True)
        # 400x200 -> 100x200 cover: focus.x selects red (0.0), green (0.375), blue (0.625), yellow (1.0).
        expected_h = [
            ((0.0, 0.5), (0, 0, 255)),     # red
            ((0.375, 0.5), (0, 255, 0)),   # green
            ((0.625, 0.5), (255, 0, 0)),   # blue
            ((1.0, 0.5), (0, 255, 255)),   # yellow
        ]
        for idx, (focus, bgr) in enumerate(expected_h):
            out = self.root / f"cover_h_{idx}.mp4"
            res = export_video(
                horiz_src,
                out,
                width=100,
                height=200,
                fit="cover",
                focus=focus,
            )
            self.assertIsNone(res["profile"])
            self.assertEqual((res["width"], res["height"]), (100, 200))
            self.assertEqual(res["fit"], "cover")
            self.assertEqual(res["focus"], [focus[0], focus[1]])
            self.assertFalse(res["has_audio"])
            frame = _read_first_frame(out)
            self.assertEqual(frame.shape, (200, 100, 3))
            _assert_bgr_close(self, frame[100, 50], bgr)
            _assert_bgr_close(self, frame[100, 15], bgr)
            _assert_bgr_close(self, frame[100, 85], bgr)

        vert_src = self._make_four_band_video(self.root / "bands_v.mp4", vertical_bands=False)
        # 200x400 -> 200x100 cover: focus.y selects top red, second green, bottom yellow.
        expected_v = [
            ((0.5, 0.0), (0, 0, 255)),     # red
            ((0.5, 0.375), (0, 255, 0)),   # green
            ((0.5, 1.0), (0, 255, 255)),   # yellow
        ]
        for idx, (focus, bgr) in enumerate(expected_v):
            out = self.root / f"cover_v_{idx}.mp4"
            export_video(vert_src, out, width=200, height=100, fit="cover", focus=focus)
            frame = _read_first_frame(out)
            self.assertEqual(frame.shape, (100, 200, 3))
            _assert_bgr_close(self, frame[50, 100], bgr)
            _assert_bgr_close(self, frame[15, 100], bgr)
            _assert_bgr_close(self, frame[85, 100], bgr)

    def test_webm_fixed_canvas_with_profile_single_and_dual_axis_overrides(self):
        src = self._make_four_band_video(
            self.root / "bands_av.mp4", vertical_bands=True, with_audio=True
        )

        # Single-axis height override on 4:5 profile instagram-feed (1080x1350 -> 200x250).
        out_single = self.root / "feed.webm"
        res_single = export_video(
            src,
            out_single,
            fps=10,
            profile="instagram-feed",
            height=250,
            fit="cover",
            focus=(0.125, 0.5),
            background="#ABCDEF",
        )
        self.assertEqual(res_single["format"], "webm")
        self.assertEqual(res_single["video_codec"], "vp9")
        self.assertEqual(res_single["audio_codec"], "opus")
        self.assertTrue(res_single["has_audio"])
        self.assertEqual((res_single["width"], res_single["height"]), (200, 250))
        self.assertEqual(res_single["profile"], "instagram-feed")
        self.assertEqual(res_single["background"], "#abcdef")

        meta = _ffprobe(out_single)
        self.assertEqual([s["codec_name"] for s in meta["streams"]], ["vp9", "opus"])
        self.assertEqual((meta["streams"][0]["width"], meta["streams"][0]["height"]), (200, 250))
        self.assertEqual(meta["streams"][0]["sample_aspect_ratio"], "1:1")
        frame = _read_first_frame(out_single)
        # 400x200 scaled to 500x250, cropped to 200x250 at focus.x=0.125 -> crop_x=0 -> left is red, right is green.
        _assert_bgr_close(self, frame[125, 40], (0, 0, 255))
        _assert_bgr_close(self, frame[125, 160], (0, 255, 0))

        # Both width and height override preset aspect ratio.
        out_override = self.root / "override.webm"
        res_override = export_video(
            src,
            out_override,
            width=240,
            profile="youtube-shorts",
            height=120,
            fit="contain",
        )
        self.assertEqual((res_override["width"], res_override["height"]), (240, 120))
        self.assertEqual(res_override["profile"], "youtube-shorts")
        meta_override = _ffprobe(out_override)
        self.assertEqual(
            (meta_override["streams"][0]["width"], meta_override["streams"][0]["height"]),
            (240, 120),
        )

    def test_rotation_and_nonsquare_sar_normalized_before_contain_and_cover(self):
        # Stored 320x180: left half red, right half blue, SAR 3:2, display_rotation 90.
        # FFmpeg display rotation 90 is 90 deg CCW -> stored right (blue) becomes upright top,
        # stored left (red) becomes upright bottom, upright display is 180x480 (3:8 tall portrait).
        raw = self.root / "sar_split_raw.mp4"
        rotated = self.root / "sar_split_rot90.mp4"
        subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-y",
                "-f",
                "lavfi",
                "-i",
                "color=c=0xff0000:s=160x180:r=10:d=0.3",
                "-f",
                "lavfi",
                "-i",
                "color=c=0x0000ff:s=160x180:r=10:d=0.3",
                "-filter_complex",
                "[0:v][1:v]hstack=inputs=2,setsar=3/2[v]",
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

        # Contain into 240x240 square: upright 180x480 scales to 90x240 with 75px pillarboxes each side.
        out_contain = self.root / "rot_contain.mp4"
        res_contain = export_video(
            rotated,
            out_contain,
            width=240,
            height=240,
            fit="contain",
            background="#305070",
        )
        self.assertEqual((res_contain["width"], res_contain["height"]), (240, 240))
        stream = _ffprobe(out_contain)["streams"][0]
        self.assertEqual((stream["width"], stream["height"]), (240, 240))
        self.assertEqual(stream["sample_aspect_ratio"], "1:1")
        self.assertEqual(_parse_rotation(stream), 0.0)

        frame_c = _read_first_frame(out_contain)
        # Pillarboxes on left (x=25) and right (x=215) should be #305070 -> BGR (112, 80, 48).
        _assert_bgr_close(self, frame_c[120, 25], (112, 80, 48))
        _assert_bgr_close(self, frame_c[120, 215], (112, 80, 48))
        # Upright content center column (x=120): top is blue, bottom is red.
        _assert_bgr_close(self, frame_c[40, 120], (255, 0, 0))
        _assert_bgr_close(self, frame_c[200, 120], (0, 0, 255))

        # Cover into 240x240 square: upright 180x480 scales to 240x640, then crops vertically.
        out_top = self.root / "rot_cover_top.mp4"
        out_bot = self.root / "rot_cover_bot.mp4"
        export_video(rotated, out_top, width=240, height=240, fit="cover", focus=(0.5, 0.0))
        export_video(rotated, out_bot, width=240, height=240, fit="cover", focus=(0.5, 1.0))
        for p in (out_top, out_bot):
            s = _ffprobe(p)["streams"][0]
            self.assertEqual((s["width"], s["height"]), (240, 240))
            self.assertEqual(s["sample_aspect_ratio"], "1:1")
            self.assertEqual(_parse_rotation(s), 0.0)

        frame_top = _read_first_frame(out_top)
        frame_bot = _read_first_frame(out_bot)
        # Top crop (rows 0..240 of 640) lies wholly inside the upper blue half (rows 0..320).
        _assert_bgr_close(self, frame_top[120, 120], (255, 0, 0))
        # Bottom crop (rows 400..640 of 640) lies wholly inside the lower red half (rows 320..640).
        _assert_bgr_close(self, frame_bot[120, 120], (0, 0, 255))

    def test_profile_default_dimensions_and_unprofiled_preservation(self):
        src = self._make_solid_with_center_square(self.root / "short.mp4", with_audio=False)

        out_square = self.root / "square.mp4"
        res_sq = export_video(src, out_square, fps=5, profile="square")
        self.assertEqual((res_sq["width"], res_sq["height"]), (1080, 1080))
        self.assertEqual(res_sq["profile"], "square")
        self.assertEqual(res_sq["fit"], "contain")
        self.assertFalse(res_sq["has_audio"])
        meta_sq = _ffprobe(out_square)
        self.assertEqual([s["codec_type"] for s in meta_sq["streams"]], ["video"])
        self.assertEqual((meta_sq["streams"][0]["width"], meta_sq["streams"][0]["height"]), (1080, 1080))

        # Existing unprofiled formats continue to work unchanged without fixed-canvas metadata.
        for ext in (".mp4", ".webm", ".gif", ".webp", ".png"):
            out = self.root / f"unprofiled{ext}"
            res = export_video(src, out, width=160)
            self.assertEqual(res["width"], 160)
            self.assertNotIn("profile", res)
            self.assertNotIn("fit", res)
            self.assertGreater(res["bytes"], 0)

    def test_validation_and_format_restrictions(self):
        src = self._make_solid_with_center_square(self.root / "valid.mp4", with_audio=False)

        # Reject non-MP4/WebM when profile or height is supplied with clear instruction.
        for ext in (".gif", ".webp", ".png"):
            with self.assertRaisesRegex(ValueError, r"\.mp4.*\.webm"):
                export_video(src, self.root / f"bad_profile{ext}", profile="square")
            with self.assertRaisesRegex(ValueError, r"\.mp4.*\.webm"):
                export_video(src, self.root / f"bad_height{ext}", width=160, height=160)

        # profile=None with only height requires both width and height.
        with self.assertRaisesRegex(ValueError, "both width and height"):
            export_video(src, self.root / "height_only.mp4", height=320)

        # Unknown / invalid profile and invalid dimensions.
        with self.assertRaisesRegex(ValueError, "unknown delivery profile"):
            export_video(src, self.root / "bad.mp4", profile="unknown-profile")
        with self.assertRaisesRegex(ValueError, "profile must be a string"):
            export_video(src, self.root / "bad.mp4", profile=["square"])  # type: ignore[arg-type]
        with self.assertRaisesRegex(ValueError, "even integer"):
            export_video(src, self.root / "bad.mp4", profile="square", width=301)
        with self.assertRaisesRegex(ValueError, "even integer"):
            export_video(src, self.root / "bad.mp4", width=200, height=201)

        # Invalid fit (including stretch).
        for bad_fit in ("stretch", "fill", "", 123):
            with self.assertRaisesRegex(ValueError, "fit must be"):
                export_video(src, self.root / "bad.mp4", profile="square", fit=bad_fit)  # type: ignore[arg-type]

        # Invalid focus.
        for bad_focus in (
            (0.5,),
            (0.5, 0.5, 0.5),
            (-0.1, 0.5),
            (0.5, 1.1),
            (math.nan, 0.5),
            (0.5, math.inf),
            (True, 0.5),
            "0.5,0.5",
        ):
            with self.assertRaisesRegex(ValueError, "focus"):
                export_video(src, self.root / "bad.mp4", profile="square", focus=bad_focus)  # type: ignore[arg-type]

        # Invalid background.
        for bad_bg in ("101218", "#fff", "#101218ff", "#gggggg", "", 123456):
            with self.assertRaisesRegex(ValueError, "background"):
                export_video(src, self.root / "bad.mp4", profile="square", background=bad_bg)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
