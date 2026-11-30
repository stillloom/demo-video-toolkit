"""Real FFmpeg and ffprobe integration tests for launch video delivery exports."""

from __future__ import annotations

import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import cv2
import numpy as np

from stillloom_video.export import export_video, write_captions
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


def _parse_webp_animation(data: bytes) -> dict:
    assert data[:4] == b"RIFF" and data[8:12] == b"WEBP", "not a RIFF WEBP file"
    pos = 12
    end = len(data)
    info = {"vp8x_flags": None, "canvas": None, "loop": None, "frames": 0}
    while pos + 8 <= end:
        fourcc = data[pos : pos + 4]
        size = struct.unpack("<I", data[pos + 4 : pos + 8])[0]
        payload = data[pos + 8 : pos + 8 + size]
        if fourcc == b"VP8X" and len(payload) == 10:
            flags = struct.unpack("<I", payload[:4])[0]
            width = int.from_bytes(payload[4:7], "little") + 1
            height = int.from_bytes(payload[7:10], "little") + 1
            info["vp8x_flags"] = flags
            info["canvas"] = (width, height)
        elif fourcc == b"ANIM" and len(payload) == 6:
            _, loop_count = struct.unpack("<IH", payload)
            info["loop"] = loop_count
        elif fourcc == b"ANMF":
            info["frames"] += 1
        pos += 8 + size + (size & 1)
    return info


class ExportTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

        self.source_av = self.root / "demo_av.mp4"
        subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-y",
                "-f",
                "lavfi",
                "-i",
                "testsrc2=size=320x180:rate=24:duration=1",
                "-f",
                "lavfi",
                "-i",
                "sine=frequency=440:sample_rate=44100:duration=1",
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-c:a",
                "aac",
                str(self.source_av),
            ],
            check=True,
        )

        self.source_silent = self.root / "demo_silent.mp4"
        subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-y",
                "-f",
                "lavfi",
                "-i",
                "testsrc2=size=320x180:rate=24:duration=1",
                "-an",
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                str(self.source_silent),
            ],
            check=True,
        )

    def test_export_mp4_with_and_without_audio(self):
        out_av = self.root / "out" / "launch.mp4"
        result = export_video(self.source_av, out_av, width=240, fps=20)
        self.assertEqual(result["format"], "mp4")
        self.assertEqual(result["video_codec"], "h264")
        self.assertEqual(result["audio_codec"], "aac")
        self.assertTrue(result["has_audio"])
        self.assertEqual((result["width"], result["height"]), (240, 136))
        self.assertEqual(result["fps"], 20)
        self.assertEqual(result["bytes"], out_av.stat().st_size)

        meta = _ffprobe(out_av)
        streams = meta["streams"]
        self.assertEqual([s["codec_type"] for s in streams], ["video", "audio"])
        self.assertEqual(streams[0]["codec_name"], "h264")
        self.assertEqual(streams[0]["pix_fmt"], "yuv420p")
        self.assertEqual((streams[0]["width"], streams[0]["height"]), (240, 136))
        self.assertEqual(streams[0]["sample_aspect_ratio"], "1:1")
        self.assertEqual(int(streams[0]["nb_frames"]), 20)
        self.assertEqual(streams[1]["codec_name"], "aac")
        self.assertAlmostEqual(float(streams[1]["duration"]), 1.0, delta=0.1)

        out_silent = self.root / "silent.mp4"
        silent_res = export_video(self.source_silent, out_silent)
        self.assertFalse(silent_res["has_audio"])
        self.assertIsNone(silent_res["audio_codec"])
        silent_meta = _ffprobe(out_silent)
        self.assertEqual([s["codec_type"] for s in silent_meta["streams"]], ["video"])
        self.assertEqual(silent_meta["streams"][0]["codec_name"], "h264")

    def test_export_webm_vp9_opus_and_silent(self):
        out_webm = self.root / "launch.webm"
        result = export_video(self.source_av, out_webm, width=256, fps=15)
        self.assertEqual(result["format"], "webm")
        self.assertEqual(result["video_codec"], "vp9")
        self.assertEqual(result["audio_codec"], "opus")
        self.assertTrue(result["has_audio"])
        self.assertEqual((result["width"], result["height"]), (256, 144))

        meta = _ffprobe(out_webm)
        streams = meta["streams"]
        self.assertEqual([s["codec_type"] for s in streams], ["video", "audio"])
        self.assertEqual(streams[0]["codec_name"], "vp9")
        self.assertEqual((streams[0]["width"], streams[0]["height"]), (256, 144))
        self.assertEqual(streams[0]["sample_aspect_ratio"], "1:1")
        self.assertEqual(streams[1]["codec_name"], "opus")

        out_silent = self.root / "silent.webm"
        silent_res = export_video(self.source_silent, out_silent, width=256)
        self.assertFalse(silent_res["has_audio"])
        self.assertIsNone(silent_res["audio_codec"])
        silent_meta = _ffprobe(out_silent)
        self.assertEqual([s["codec_type"] for s in silent_meta["streams"]], ["video"])
        self.assertEqual(silent_meta["streams"][0]["codec_name"], "vp9")

    def test_export_gif_with_palette_and_loop(self):
        out_gif = self.root / "launch.gif"
        result = export_video(self.source_av, out_gif, width=200, fps=10)
        self.assertEqual(result["format"], "gif")
        self.assertEqual(result["video_codec"], "gif")
        self.assertIsNone(result["audio_codec"])
        self.assertFalse(result["has_audio"])
        self.assertEqual(result["loop"], 0)
        self.assertEqual((result["width"], result["height"]), (200, 112))
        self.assertEqual(result["fps"], 10)

        meta = _ffprobe(out_gif)
        self.assertEqual([s["codec_type"] for s in meta["streams"]], ["video"])
        self.assertEqual(meta["streams"][0]["codec_name"], "gif")
        self.assertEqual((meta["streams"][0]["width"], meta["streams"][0]["height"]), (200, 112))

        raw = out_gif.read_bytes()
        self.assertTrue(raw.startswith(b"GIF89a"))
        # NETSCAPE2.0 application extension with 16-bit loop count = 0 (infinite loop)
        self.assertIn(b"\x21\xff\x0bNETSCAPE2.0\x03\x01\x00\x00\x00", raw)

        cap = cv2.VideoCapture(str(out_gif))
        frames = []
        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                frames.append(frame)
        finally:
            cap.release()
        self.assertGreaterEqual(len(frames), 8)
        self.assertEqual(frames[0].shape, (112, 200, 3))
        self.assertGreater(np.abs(frames[0].astype(float) - frames[-1].astype(float)).mean(), 1.0)

    def test_export_animated_webp_and_muxer_fallback(self):
        out_webp = self.root / "launch.webp"
        result = export_video(self.source_av, out_webp, width=200, fps=10)
        self.assertEqual(result["format"], "webp")
        self.assertEqual(result["video_codec"], "webp")
        self.assertFalse(result["has_audio"])
        self.assertEqual(result["loop"], 0)
        self.assertEqual((result["width"], result["height"]), (200, 112))
        self.assertEqual(result["fps"], 10)

        meta = _ffprobe(out_webp)
        self.assertEqual(meta["streams"][0]["codec_name"], "webp")

        anim = _parse_webp_animation(out_webp.read_bytes())
        self.assertIsNotNone(anim["vp8x_flags"])
        self.assertTrue(anim["vp8x_flags"] & 0x02)
        self.assertEqual(anim["canvas"], (200, 112))
        self.assertEqual(anim["loop"], 0)
        self.assertGreaterEqual(anim["frames"], 8)

        ok, frames = cv2.imreadmulti(str(out_webp))
        self.assertTrue(ok)
        self.assertGreaterEqual(len(frames), 8)
        self.assertEqual(frames[0].shape, (112, 200, 3))
        self.assertGreater(np.abs(frames[0].astype(float) - frames[-1].astype(float)).mean(), 1.0)

        # Also verify the pure-Python RIFF muxer fallback when neither libwebp nor img2webp exists.
        out_fallback = self.root / "fallback.webp"
        with (
            mock.patch("stillloom_video.export._ffmpeg_webp_encoder", return_value=None),
            mock.patch("stillloom_video.export.shutil.which", return_value=None),
        ):
            fb_res = export_video(self.source_av, out_fallback, width=160, fps=8)
        self.assertEqual((fb_res["width"], fb_res["height"]), (160, 90))
        fb_meta = _ffprobe(out_fallback)
        self.assertEqual(fb_meta["streams"][0]["codec_name"], "webp")
        fb_anim = _parse_webp_animation(out_fallback.read_bytes())
        self.assertTrue(fb_anim["vp8x_flags"] & 0x02)
        self.assertEqual(fb_anim["canvas"], (160, 90))
        self.assertEqual(fb_anim["loop"], 0)
        self.assertGreaterEqual(fb_anim["frames"], 7)
        ok_fb, fb_frames = cv2.imreadmulti(str(out_fallback))
        self.assertTrue(ok_fb)
        self.assertEqual(fb_frames[0].shape, (90, 160, 3))

    def test_export_poster_png_selects_representative_frame(self):
        # Black intro (0.0-0.5s), colorful detailed middle (0.5-1.0s), black outro (1.0-1.5s).
        fade_clip = self.root / "fade.mp4"
        subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-y",
                "-f",
                "lavfi",
                "-i",
                "color=c=black:s=320x180:r=24:d=0.5",
                "-f",
                "lavfi",
                "-i",
                "testsrc2=size=320x180:rate=24:duration=0.5",
                "-f",
                "lavfi",
                "-i",
                "color=c=black:s=320x180:r=24:d=0.5",
                "-filter_complex",
                "[0:v][1:v][2:v]concat=n=3:v=1:a=0[v]",
                "-map",
                "[v]",
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                str(fade_clip),
            ],
            check=True,
        )

        poster = self.root / "poster.png"
        result = export_video(fade_clip, poster, width=240)
        self.assertEqual(result["format"], "png")
        self.assertEqual(result["video_codec"], "png")
        self.assertFalse(result["has_audio"])
        self.assertEqual((result["width"], result["height"]), (240, 135))
        self.assertGreaterEqual(result["time"], 0.45)
        self.assertLessEqual(result["time"], 1.05)

        meta = _ffprobe(poster)
        self.assertEqual(meta["streams"][0]["codec_name"], "png")
        self.assertEqual((meta["streams"][0]["width"], meta["streams"][0]["height"]), (240, 135))

        img = cv2.imread(str(poster))
        self.assertIsNotNone(img)
        self.assertEqual(img.shape, (135, 240, 3))
        self.assertGreater(float(img.mean()), 30.0)
        self.assertGreater(float(img.std()), 20.0)

    def test_rotation_and_nonsquare_pixels_are_baked_upright(self):
        # Stored 320x180 with SAR 3:2 and 90-degree rotation => upright square-pixel display is 180x480.
        raw = self.root / "sar_raw.mp4"
        rotated = self.root / "rotated_sar.mp4"
        subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-y",
                "-f",
                "lavfi",
                "-i",
                "testsrc2=size=320x180:rate=20:duration=0.5",
                "-vf",
                "setsar=3/2",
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

        mp4_out = self.root / "upright.mp4"
        res_mp4 = export_video(rotated, mp4_out)
        self.assertEqual((res_mp4["width"], res_mp4["height"]), (180, 480))
        mp4_stream = _ffprobe(mp4_out)["streams"][0]
        self.assertEqual((mp4_stream["width"], mp4_stream["height"]), (180, 480))
        self.assertEqual(mp4_stream["sample_aspect_ratio"], "1:1")
        self.assertEqual(_parse_rotation(mp4_stream), 0.0)

        webm_out = self.root / "upright_scaled.webm"
        res_webm = export_video(rotated, webm_out, width=120)
        self.assertEqual((res_webm["width"], res_webm["height"]), (120, 320))
        webm_stream = _ffprobe(webm_out)["streams"][0]
        self.assertEqual((webm_stream["width"], webm_stream["height"]), (120, 320))
        self.assertEqual(webm_stream["sample_aspect_ratio"], "1:1")
        self.assertEqual(_parse_rotation(webm_stream), 0.0)

        poster_out = self.root / "upright_poster.png"
        res_png = export_video(rotated, poster_out, width=90)
        self.assertEqual((res_png["width"], res_png["height"]), (90, 240))
        png_stream = _ffprobe(poster_out)["streams"][0]
        self.assertEqual((png_stream["width"], png_stream["height"]), (90, 240))

    def test_rotation_180_flips_pixels_and_handles_percent_paths(self):
        # Top half pure red, bottom half pure blue, tagged with 180-degree rotation.
        # After autorotation, top half must be blue and bottom half must be red.
        raw = self.root / "split_raw.mp4"
        rot180 = self.root / "split_180.mp4"
        subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-y",
                "-f",
                "lavfi",
                "-i",
                "color=c=red:s=160x60:r=10:d=0.3",
                "-f",
                "lavfi",
                "-i",
                "color=c=blue:s=160x60:r=10:d=0.3",
                "-filter_complex",
                "[0:v][1:v]vstack=inputs=2[v]",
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
                "180",
                "-i",
                str(raw),
                "-c",
                "copy",
                str(rot180),
            ],
            check=True,
        )

        tricky_dir = self.root / "100% launch assets"
        poster = tricky_dir / "poster 50%.png"
        webp = tricky_dir / "clip 50%.webp"
        export_video(rot180, poster)
        export_video(rot180, webp, fps=10)

        img = cv2.imread(str(poster))
        self.assertIsNotNone(img)
        self.assertEqual(img.shape, (120, 160, 3))
        # BGR format: blue has high channel 0, red has high channel 2.
        top_bgr = img[15, 80]
        bottom_bgr = img[105, 80]
        self.assertGreater(int(top_bgr[0]), 180)
        self.assertLess(int(top_bgr[2]), 60)
        self.assertGreater(int(bottom_bgr[2]), 180)
        self.assertLess(int(bottom_bgr[0]), 60)
        self.assertGreater(webp.stat().st_size, 0)

    def test_single_frame_and_odd_display_dimensions(self):
        # 160x90 with SAR 4:3 -> display width round(160*4/3)=213 (odd) x 90.
        odd_sar = self.root / "odd_sar_one_frame.mp4"
        subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-y",
                "-f",
                "lavfi",
                "-i",
                "testsrc2=size=160x90:rate=10:d=0.1",
                "-vf",
                "setsar=4/3",
                "-frames:v",
                "1",
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                str(odd_sar),
            ],
            check=True,
        )

        # MP4/WebM auto-round odd source display width (213 -> 214) when width is omitted.
        mp4_res = export_video(odd_sar, self.root / "odd.mp4")
        self.assertEqual((mp4_res["width"], mp4_res["height"]), (214, 90))
        self.assertEqual(_ffprobe(self.root / "odd.mp4")["streams"][0]["sample_aspect_ratio"], "1:1")

        # GIF, WebP, and PNG preserve exact 213x90 square-pixel display dimensions.
        for ext in (".gif", ".webp", ".png"):
            res = export_video(odd_sar, self.root / f"odd{ext}")
            self.assertEqual((res["width"], res["height"]), (213, 90))

    def test_prevent_overwriting_source_and_atomic_output_on_failure(self):
        original_bytes = self.source_av.read_bytes()

        with self.assertRaisesRegex(ValueError, "overwrite source"):
            export_video(self.source_av, self.source_av)

        symlink = self.root / "alias.mp4"
        symlink.symlink_to(self.source_av)
        with self.assertRaisesRegex(ValueError, "overwrite source"):
            export_video(self.source_av, symlink)

        hardlink = self.root / "hardlink.mp4"
        os.link(self.source_av, hardlink)
        with self.assertRaisesRegex(ValueError, "overwrite source"):
            export_video(self.source_av, hardlink)

        self.assertEqual(self.source_av.read_bytes(), original_bytes)

        existing = self.root / "existing.mp4"
        existing.write_bytes(b"keep-me-intact")
        corrupt = self.root / "corrupt.mp4"
        corrupt.write_bytes(b"not a valid video")
        with self.assertRaises((RuntimeError, ValueError)):
            export_video(corrupt, existing)
        self.assertEqual(existing.read_bytes(), b"keep-me-intact")
        leftovers = list(self.root.glob(".stillloom-export-*"))
        self.assertEqual(leftovers, [])

    def test_validation_errors(self):
        with self.assertRaisesRegex(ValueError, "unsupported export extension"):
            export_video(self.source_av, self.root / "out.avi")
        with self.assertRaisesRegex(ValueError, "even width"):
            export_video(self.source_av, self.root / "out.mp4", width=241)
        with self.assertRaisesRegex(ValueError, "even width"):
            export_video(self.source_av, self.root / "out.webm", width=241)
        with self.assertRaisesRegex(ValueError, "width must be"):
            export_video(self.source_av, self.root / "out.gif", width=0)
        with self.assertRaisesRegex(ValueError, "width must be an integer"):
            export_video(self.source_av, self.root / "out.gif", width=True)
        with self.assertRaisesRegex(ValueError, "fps must be"):
            export_video(self.source_av, self.root / "out.gif", fps=0)
        with self.assertRaisesRegex(ValueError, "fps must be"):
            export_video(self.source_av, self.root / "out.gif", fps=121)
        with self.assertRaisesRegex(ValueError, "fps must be an integer"):
            export_video(self.source_av, self.root / "out.gif", fps=False)
        with self.assertRaises(FileNotFoundError):
            export_video(self.root / "missing.mp4", self.root / "out.mp4")

        out_dir = self.root / "dir.mp4"
        out_dir.mkdir()
        with self.assertRaisesRegex(ValueError, "directory"):
            export_video(self.source_av, out_dir)

    def test_write_captions_vtt_and_srt(self):
        cues = [
            {"start": 1.25, "end": 3.5, "text": "Second cue\nwith two lines"},
            {"start": 0.0, "end": 1.2, "text": "  First cue  "},
        ]
        vtt_path = self.root / "subs" / "launch.vtt"
        vtt_res = write_captions(cues, vtt_path)
        self.assertEqual(vtt_res["format"], "vtt")
        self.assertEqual(vtt_res["cues"], 2)
        self.assertEqual(vtt_res["duration"], 3.5)
        self.assertEqual(
            vtt_path.read_text(encoding="utf-8"),
            "WEBVTT\n\n"
            "00:00:00.000 --> 00:00:01.200\n"
            "First cue\n\n"
            "00:00:01.250 --> 00:00:03.500\n"
            "Second cue\n"
            "with two lines\n",
        )

        srt_path = self.root / "subs" / "launch.srt"
        srt_res = write_captions(cues, srt_path)
        self.assertEqual(srt_res["format"], "srt")
        self.assertEqual(srt_res["cues"], 2)
        self.assertEqual(
            srt_path.read_text(encoding="utf-8"),
            "1\n"
            "00:00:00,000 --> 00:00:01,200\n"
            "First cue\n\n"
            "2\n"
            "00:00:01,250 --> 00:00:03,500\n"
            "Second cue\n"
            "with two lines\n",
        )

        with self.assertRaises(ValueError):
            write_captions([{"start": 2.0, "end": 1.0, "text": "bad"}], vtt_path)
        with self.assertRaises(ValueError):
            write_captions([{"start": 0.0, "end": 1.0, "text": "a --> b"}], vtt_path)
        with self.assertRaises(ValueError):
            write_captions(cues, self.root / "bad.ass")

    def test_cli_export_command(self):
        out = self.root / "cli_launch.webm"
        completed = subprocess.run(
            [
                sys.executable,
                "-m",
                "stillloom_video",
                "export",
                str(self.source_av),
                "--width",
                "240",
                "--fps",
                "12",
                "-o",
                str(out),
            ],
            cwd=self.root,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)
        payload = json.loads(completed.stdout)
        self.assertEqual(payload["format"], "webm")
        self.assertEqual(payload["video_codec"], "vp9")
        self.assertEqual(payload["audio_codec"], "opus")
        self.assertEqual(payload["width"], 240)
        self.assertEqual(payload["fps"], 12)
        meta = _ffprobe(out)
        self.assertEqual([s["codec_name"] for s in meta["streams"]], ["vp9", "opus"])


if __name__ == "__main__":
    unittest.main()
