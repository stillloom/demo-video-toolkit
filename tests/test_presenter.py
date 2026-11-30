"""Integration tests for picture-in-picture presenter layout and voice ducking."""

from __future__ import annotations

import json
import math
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from stillloom_video.presenter import presenter


def _make_video(
    path: Path,
    *,
    video_filter: str,
    audio_filter: str | None = None,
    duration: float = 1.0,
) -> Path:
    cmd = ["ffmpeg", "-nostdin", "-v", "error", "-y", "-f", "lavfi", "-i", video_filter]
    if audio_filter is not None:
        cmd.extend(["-f", "lavfi", "-i", audio_filter])
    cmd.extend(["-t", f"{duration:.6f}", "-c:v", "libx264", "-pix_fmt", "yuv420p"])
    if audio_filter is not None:
        cmd.extend(["-c:a", "aac", "-b:a", "192k"])
    else:
        cmd.append("-an")
    cmd.append(str(path))
    subprocess.run(cmd, check=True)
    return path


def _read_frames(path: Path) -> list[np.ndarray]:
    cap = cv2.VideoCapture(str(path))
    frames: list[np.ndarray] = []
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frames.append(frame)
    finally:
        cap.release()
    return frames


def _decode_audio_mono(path: Path, sample_rate: int = 48000) -> np.ndarray:
    pcm = subprocess.check_output(
        [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-i",
            str(path),
            "-vn",
            "-ac",
            "1",
            "-ar",
            str(sample_rate),
            "-f",
            "f32le",
            "pipe:1",
        ]
    )
    return np.frombuffer(pcm, dtype=np.float32)


def _band_rms(samples: np.ndarray, sample_rate: int, center_hz: float, half_width_hz: float = 25.0) -> float:
    window = np.hanning(len(samples))
    spectrum = np.abs(np.fft.rfft(samples * window)) / len(samples)
    freqs = np.fft.rfftfreq(len(samples), 1.0 / sample_rate)
    mask = (freqs >= center_hz - half_width_hz) & (freqs <= center_hz + half_width_hz)
    return float(np.sqrt(np.mean(spectrum[mask] ** 2)))


def _probe_streams(path: Path) -> list[dict]:
    raw = subprocess.check_output(
        ["ffprobe", "-v", "error", "-show_streams", "-of", "json", str(path)]
    )
    return json.loads(raw)["streams"]


class PresenterTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_circle_all_corners_center_crop_and_margins(self):
        # Solid red source (BGR ~ [0, 0, 255])
        src = _make_video(
            self.root / "src.mp4",
            video_filter="color=c=#e01010:s=320x180:r=20:d=0.5",
            duration=0.5,
        )
        # Widescreen 320x180 camera: blue left/right outer bars, bright green center square.
        # Center square crop should keep the green center and discard the blue side bars.
        cam = _make_video(
            self.root / "cam.mp4",
            video_filter=(
                "color=c=#1010e0:s=320x180:r=20:d=0.5,"
                "drawbox=x=70:y=0:w=180:h=180:color=#10e010:t=fill"
            ),
            duration=0.5,
        )

        for corner in ("top-left", "top-right", "bottom-left", "bottom-right"):
            out = self.root / f"circle_{corner}.mp4"
            info = presenter(src, cam, out, corner=corner, size=0.3, shape="circle", audio="source")
            self.assertEqual(info["width"], 320)
            self.assertEqual(info["height"], 180)
            self.assertEqual(info["corner"], corner)
            self.assertEqual(info["shape"], "circle")
            self.assertFalse(info["has_audio"])
            self.assertFalse(info["audio_ducked"])

            x, y, w, h = info["rect"]
            margin = info["margin"]
            self.assertEqual(w, h)
            self.assertGreater(margin, 0)
            if "left" in corner:
                self.assertEqual(x, margin)
            else:
                self.assertEqual(x, 320 - margin - w)
            if "top" in corner:
                self.assertEqual(y, margin)
            else:
                self.assertEqual(y, 180 - margin - h)

            frames = _read_frames(out)
            self.assertEqual(len(frames), 10)
            frame = frames[5]

            # Center of the circle must show the center-cropped green camera (not blue side bars)
            cx, cy = x + w // 2, y + h // 2
            center_bgr = frame[cy, cx]
            self.assertGreater(int(center_bgr[1]), 180, f"expected green at center for {corner}: {center_bgr}")
            self.assertLess(int(center_bgr[2]), 60)
            self.assertLess(int(center_bgr[0]), 60)

            # Bounding-box corner lies outside the inscribed circle -> must stay pure red source
            bbox_corner_bgr = frame[y + 1, x + 1]
            self.assertGreater(int(bbox_corner_bgr[2]), 180, f"expected red outside circle for {corner}: {bbox_corner_bgr}")
            self.assertLess(int(bbox_corner_bgr[1]), 60)

            # Edge margin pixel outside PiP must remain red source
            edge_x = 1 if "left" in corner else 318
            edge_y = 1 if "top" in corner else 178
            edge_bgr = frame[edge_y, edge_x]
            self.assertGreater(int(edge_bgr[2]), 180)
            self.assertLess(int(edge_bgr[1]), 60)

    def test_rect_preserves_aspect_ratio_rounding_sharp_and_border(self):
        src = _make_video(
            self.root / "src.mp4",
            video_filter="color=c=#e01010:s=320x180:r=15:d=0.4",
            duration=0.4,
        )
        # 16:9 camera with blue left third, green middle, yellow right third
        cam = _make_video(
            self.root / "cam.mp4",
            video_filter=(
                "color=c=#10e010:s=320x180:r=15:d=0.4,"
                "drawbox=x=0:y=0:w=90:h=180:color=#1010e0:t=fill"
            ),
            duration=0.4,
        )

        # Default rounded rect
        out_rounded = self.root / "rect.mp4"
        info = presenter(src, cam, out_rounded, corner="bottom-right", size=0.35, shape="rect")
        x, y, w, h = info["rect"]
        self.assertGreater(w, h)
        self.assertAlmostEqual(w / h, 16 / 9, delta=0.1)

        frame = _read_frames(out_rounded)[2]
        # Left interior shows blue side of camera (not square-cropped away!)
        left_inner = frame[y + h // 2, x + 10]
        self.assertGreater(int(left_inner[0]), 170)
        self.assertLess(int(left_inner[2]), 60)
        # Center shows green
        center = frame[y + h // 2, x + w // 2]
        self.assertGreater(int(center[1]), 170)
        # Extreme top-left corner pixel (x, y) is rounded off -> shows red source
        top_left_corner = frame[y, x]
        self.assertGreater(int(top_left_corner[2]), 170)

        # Sharp rectangle (corner_radius=0) fills the exact top-left corner pixel with blue camera
        out_sharp = self.root / "sharp.mp4"
        info_sharp = presenter(
            src, cam, out_sharp, corner="bottom-right", size=0.35, shape="rect", corner_radius=0
        )
        sx, sy, sw, sh = info_sharp["rect"]
        sharp_frame = _read_frames(out_sharp)[2]
        self.assertGreater(int(sharp_frame[sy + 1, sx + 1][0]), 170)

        # Optional border ring draws white border on top of circle while keeping exterior red
        out_border = self.root / "border.mp4"
        info_b = presenter(
            src,
            cam,
            out_border,
            corner="top-left",
            size=0.4,
            shape="circle",
            border=4,
            border_color="#ffffff",
        )
        bx, by, bw, bh = info_b["rect"]
        bframe = _read_frames(out_border)[2]
        ring_px = bframe[by + 1, bx + bw // 2]
        self.assertGreater(int(ring_px.min()), 200, f"expected white border ring: {ring_px}")
        outside_px = bframe[by + 1, bx + 1]
        self.assertGreater(int(outside_px[2]), 170)
        self.assertLess(int(outside_px[1]), 60)

        # 'rounded' alias works identically to 'rect'
        out_alias = self.root / "rounded_alias.mp4"
        info_alias = presenter(src, cam, out_alias, corner="bottom-right", size=0.35, shape="rounded")
        self.assertEqual(info_alias["rect"], info["rect"])

    def test_shorter_camera_hide_and_hold_preserve_main_duration(self):
        # 2.0s @ 30fps red source, 0.8s @ 15fps green camera
        src = _make_video(
            self.root / "src.mp4",
            video_filter="color=c=#e01010:s=320x180:r=30:d=2.0",
            duration=2.0,
        )
        cam = _make_video(
            self.root / "cam.mp4",
            video_filter="color=c=#10e010:s=160x120:r=15:d=0.8",
            duration=0.8,
        )

        # Mode 1: hide when camera ends (default)
        out_hide = self.root / "hide.mp4"
        info_hide = presenter(src, cam, out_hide, on_camera_end="hide")
        self.assertAlmostEqual(info_hide["duration"], 2.0, delta=0.08)
        self.assertEqual(info_hide["on_camera_end"], "hide")
        x, y, w, h = info_hide["rect"]
        cx, cy = x + w // 2, y + h // 2
        frames_hide = _read_frames(out_hide)
        self.assertEqual(len(frames_hide), 60)
        # Early frame (t=0.4s, frame 12): camera bubble visible (green)
        self.assertGreater(int(frames_hide[12][cy, cx][1]), 170)
        # Late frame (t=1.4s, frame 42): camera bubble hidden -> red source visible
        self.assertGreater(int(frames_hide[42][cy, cx][2]), 170)
        self.assertLess(int(frames_hide[42][cy, cx][1]), 60)

        # Mode 2: hold last camera frame until main video ends
        out_hold = self.root / "hold.mp4"
        info_hold = presenter(src, cam, out_hold, on_camera_end="hold")
        self.assertAlmostEqual(info_hold["duration"], 2.0, delta=0.08)
        self.assertEqual(info_hold["on_camera_end"], "hold")
        frames_hold = _read_frames(out_hold)
        self.assertEqual(len(frames_hold), 60)
        # Early and late frames both show green camera bubble
        self.assertGreater(int(frames_hold[12][cy, cx][1]), 170)
        self.assertGreater(int(frames_hold[42][cy, cx][1]), 170)

    def test_longer_camera_clipped_to_main_duration(self):
        src = _make_video(
            self.root / "src.mp4",
            video_filter="color=c=#e01010:s=320x180:r=25:d=1.0",
            audio_filter="aevalsrc=0.3*sin(2*PI*220*t):s=44100:d=1.0",
            duration=1.0,
        )
        cam = _make_video(
            self.root / "cam.mp4",
            video_filter="color=c=#10e010:s=160x120:r=30:d=3.0",
            audio_filter="aevalsrc=0.3*sin(2*PI*880*t):s=48000:d=3.0",
            duration=3.0,
        )

        out = self.root / "clipped.mp4"
        info = presenter(src, cam, out, audio="camera")
        self.assertAlmostEqual(info["duration"], 1.0, delta=0.08)
        self.assertAlmostEqual(info["source_duration"], 1.0, delta=0.05)
        self.assertAlmostEqual(info["camera_duration"], 3.0, delta=0.1)

        streams = _probe_streams(out)
        self.assertEqual([s["codec_type"] for s in streams], ["video", "audio"])
        self.assertAlmostEqual(float(streams[0]["duration"]), 1.0, delta=0.08)
        self.assertAlmostEqual(float(streams[1]["duration"]), 1.0, delta=0.08)

        frames = _read_frames(out)
        self.assertEqual(len(frames), 25)
        x, y, w, h = info["rect"]
        # Camera stays visible through the final frame of the main movie
        self.assertGreater(int(frames[-1][y + h // 2, x + w // 2][1]), 170)

    def test_audio_routing_source_camera_mix_and_silent_fallbacks(self):
        src = _make_video(
            self.root / "src.mp4",
            video_filter="color=c=#202020:s=240x136:r=20:d=1.0",
            audio_filter="aevalsrc=0.35*sin(2*PI*220*t):s=44100:d=1.0",
            duration=1.0,
        )
        cam = _make_video(
            self.root / "cam.mp4",
            video_filter="color=c=#10e010:s=160x120:r=20:d=1.0",
            audio_filter="aevalsrc=0.35*sin(2*PI*880*t):s=48000:d=1.0",
            duration=1.0,
        )
        silent = _make_video(
            self.root / "silent.mp4",
            video_filter="color=c=#1010e0:s=160x120:r=20:d=1.0",
            duration=1.0,
        )

        # audio='source' -> 220 Hz only
        out_src = self.root / "a_source.mp4"
        info_src = presenter(src, cam, out_src, audio="source")
        self.assertTrue(info_src["has_audio"])
        self.assertFalse(info_src["audio_ducked"])
        pcm_src = _decode_audio_mono(out_src)[9600:38400]
        self.assertGreater(_band_rms(pcm_src, 48000, 220), 0.01)
        self.assertLess(_band_rms(pcm_src, 48000, 880), 0.001)

        # audio='camera' -> 880 Hz only
        out_cam = self.root / "a_camera.mp4"
        info_cam = presenter(src, cam, out_cam, audio="camera")
        self.assertTrue(info_cam["has_audio"])
        self.assertFalse(info_cam["audio_ducked"])
        pcm_cam = _decode_audio_mono(out_cam)[9600:38400]
        self.assertLess(_band_rms(pcm_cam, 48000, 220), 0.001)
        self.assertGreater(_band_rms(pcm_cam, 48000, 880), 0.01)

        # audio='mix' without ducking -> both 220 Hz and 880 Hz strong
        out_mix = self.root / "a_mix.mp4"
        info_mix = presenter(src, cam, out_mix, audio="mix", duck=False)
        self.assertTrue(info_mix["has_audio"])
        self.assertFalse(info_mix["audio_ducked"])
        pcm_mix = _decode_audio_mono(out_mix)[9600:38400]
        self.assertGreater(_band_rms(pcm_mix, 48000, 220), 0.01)
        self.assertGreater(_band_rms(pcm_mix, 48000, 880), 0.01)

        # audio='mix' with silent camera falls back cleanly to source audio
        out_mix_src_only = self.root / "a_mix_src_only.mp4"
        info_ms = presenter(src, silent, out_mix_src_only, audio="mix")
        self.assertTrue(info_ms["has_audio"])
        self.assertFalse(info_ms["audio_ducked"])
        pcm_ms = _decode_audio_mono(out_mix_src_only)[9600:38400]
        self.assertGreater(_band_rms(pcm_ms, 48000, 220), 0.01)

        # audio='mix' with silent source falls back cleanly to camera audio
        out_mix_cam_only = self.root / "a_mix_cam_only.mp4"
        info_mc = presenter(silent, cam, out_mix_cam_only, audio="mix")
        self.assertTrue(info_mc["has_audio"])
        self.assertFalse(info_mc["audio_ducked"])
        pcm_mc = _decode_audio_mono(out_mix_cam_only)[9600:38400]
        self.assertGreater(_band_rms(pcm_mc, 48000, 880), 0.01)

        # audio='camera' with silent camera produces video-only output
        out_cam_silent = self.root / "a_cam_silent.mp4"
        info_cs = presenter(src, silent, out_cam_silent, audio="camera")
        self.assertFalse(info_cs["has_audio"])
        self.assertEqual([s["codec_type"] for s in _probe_streams(out_cam_silent)], ["video"])

    def test_automatic_voice_ducking_reduces_source_under_camera_voice(self):
        # 3.0s source with steady 220 Hz background tone
        src = _make_video(
            self.root / "src.mp4",
            video_filter="color=c=#202020:s=240x136:r=20:d=3.0",
            audio_filter="aevalsrc=0.4*sin(2*PI*220*t):s=44100:d=3.0",
            duration=3.0,
        )
        # 2.0s camera: [0..0.9s) silence, [0.9..2.0s) 880 Hz voice, then camera ends (padded silent 2.0..3.0s)
        cam = self.root / "cam.mp4"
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
                "color=c=#10e010:s=160x120:r=20:d=2.0",
                "-f",
                "lavfi",
                "-i",
                "anullsrc=r=48000:cl=mono:d=0.9",
                "-f",
                "lavfi",
                "-i",
                "aevalsrc=0.4*sin(2*PI*880*t):s=48000:c=mono:d=1.1",
                "-filter_complex",
                "[1:a][2:a]concat=n=2:v=0:a=1[a]",
                "-map",
                "0:v",
                "-map",
                "[a]",
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-c:a",
                "aac",
                "-b:a",
                "192k",
                str(cam),
            ],
            check=True,
        )

        out_duck = self.root / "ducked.mp4"
        out_flat = self.root / "flat.mp4"
        info_duck = presenter(src, cam, out_duck, audio="mix", duck=True)
        info_flat = presenter(src, cam, out_flat, audio="mix", duck=False)
        self.assertTrue(info_duck["audio_ducked"])
        self.assertFalse(info_flat["audio_ducked"])

        sr = 48000
        pcm_duck = _decode_audio_mono(out_duck, sr)
        pcm_flat = _decode_audio_mono(out_flat, sr)

        # Windows: [0.2, 0.7] silent cam, [1.2, 1.8] speaking cam, [2.4, 2.9] after cam ended
        w_silent = slice(int(0.2 * sr), int(0.7 * sr))
        w_voice = slice(int(1.2 * sr), int(1.8 * sr))
        w_after = slice(int(2.4 * sr), int(2.9 * sr))

        duck_220_silent = _band_rms(pcm_duck[w_silent], sr, 220)
        duck_220_voice = _band_rms(pcm_duck[w_voice], sr, 220)
        duck_220_after = _band_rms(pcm_duck[w_after], sr, 220)
        duck_880_voice = _band_rms(pcm_duck[w_voice], sr, 880)
        flat_220_voice = _band_rms(pcm_flat[w_voice], sr, 220)

        # Presenter voice at 880 Hz stays loud during speech
        self.assertGreater(duck_880_voice, 0.01)

        # Source 220 Hz ducks by > 10 dB during camera speech compared to silence and unducked mix
        drop_vs_silent_db = 20.0 * math.log10(max(duck_220_voice, 1e-9) / duck_220_silent)
        drop_vs_flat_db = 20.0 * math.log10(max(duck_220_voice, 1e-9) / flat_220_voice)
        self.assertLess(drop_vs_silent_db, -10.0, f"expected >10 dB ducking vs silence, got {drop_vs_silent_db:.1f} dB")
        self.assertLess(drop_vs_flat_db, -10.0, f"expected >10 dB ducking vs flat mix, got {drop_vs_flat_db:.1f} dB")

        # After camera ends, source 220 Hz recovers cleanly to within 2 dB of initial level
        recovery_db = 20.0 * math.log10(duck_220_after / duck_220_silent)
        self.assertGreater(recovery_db, -2.0, f"expected source audio recovery after camera ends, got {recovery_db:.1f} dB")

    def test_validation_and_atomic_output_protection(self):
        src = _make_video(
            self.root / "src.mp4",
            video_filter="color=c=red:s=160x90:r=10:d=0.3",
            duration=0.3,
        )
        cam = _make_video(
            self.root / "cam.mp4",
            video_filter="color=c=green:s=160x90:r=10:d=0.3",
            duration=0.3,
        )
        existing = self.root / "existing.mp4"
        existing.write_bytes(b"sentinel-bytes")

        invalid_calls = [
            dict(corner="center"),
            dict(shape="triangle"),
            dict(audio="both"),
            dict(size=0.0),
            dict(size=1.0),
            dict(size=True),
            dict(size=float("nan")),
            dict(margin=-0.1),
            dict(margin=0.5),
            dict(on_camera_end="loop"),
            dict(duck="yes"),
            dict(border=-1),
            dict(border=True),
            dict(border_color="not-a-color"),
        ]
        for kwargs in invalid_calls:
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ValueError):
                    presenter(src, cam, existing, **kwargs)
                self.assertEqual(existing.read_bytes(), b"sentinel-bytes")

        # Cannot overwrite source or camera, nor write non-.mp4
        with self.assertRaises(ValueError):
            presenter(src, cam, src)
        with self.assertRaises(ValueError):
            presenter(src, cam, cam)
        with self.assertRaises(ValueError):
            presenter(src, cam, self.root / "out.png")
        with self.assertRaises(FileNotFoundError):
            presenter(self.root / "missing.mp4", cam, self.root / "out.mp4")

    def test_cli_presenter_subcommand(self):
        src = _make_video(
            self.root / "movie.mp4",
            video_filter="color=c=#e01010:s=320x180:r=15:d=0.6",
            audio_filter="aevalsrc=0.3*sin(2*PI*220*t):s=48000:d=0.6",
            duration=0.6,
        )
        cam = _make_video(
            self.root / "cam.mp4",
            video_filter="color=c=#10e010:s=160x120:r=15:d=0.6",
            audio_filter="aevalsrc=0.3*sin(2*PI*880*t):s=48000:d=0.6",
            duration=0.6,
        )
        out = self.root / "launch.mp4"
        completed = subprocess.run(
            [
                sys.executable,
                "-m",
                "stillloom_video",
                "presenter",
                str(src),
                str(cam),
                "--corner",
                "top-left",
                "--shape",
                "circle",
                "--size",
                "0.3",
                "--audio",
                "mix",
                "-o",
                str(out),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)
        payload = json.loads(completed.stdout)
        self.assertEqual(payload["output"], str(out.resolve()))
        self.assertEqual(payload["corner"], "top-left")
        self.assertEqual(payload["shape"], "circle")
        self.assertEqual(payload["audio"], "mix")
        self.assertTrue(payload["has_audio"])
        self.assertTrue(payload["audio_ducked"])
        self.assertTrue(out.exists())

    def test_portrait_clamping_and_same_file_input(self):
        # Portrait 180x320 source + widescreen 320x180 camera with large size=0.8 in rect mode
        src = _make_video(
            self.root / "portrait.mp4",
            video_filter="color=c=#e01010:s=180x320:r=15:d=0.4",
            duration=0.4,
        )
        cam = _make_video(
            self.root / "wide.mp4",
            video_filter="color=c=#10e010:s=320x180:r=15:d=0.4",
            duration=0.4,
        )
        out = self.root / "clamped.mp4"
        info = presenter(src, cam, out, corner="bottom-right", size=0.8, shape="rect", margin=0.05)
        x, y, w, h = info["rect"]
        m = info["margin"]
        self.assertGreaterEqual(x, m)
        self.assertGreaterEqual(y, m)
        self.assertLessEqual(x + w, 180 - m)
        self.assertLessEqual(y + h, 320 - m)
        self.assertAlmostEqual(w / h, 16 / 9, delta=0.15)

        # Using the same file for both source and camera is allowed (as long as output is distinct)
        out_same = self.root / "same.mp4"
        info_same = presenter(src, src, out_same, corner="top-right", size=0.25, shape="circle")
        self.assertTrue(out_same.exists())
        self.assertEqual(info_same["width"], 180)
        self.assertEqual(info_same["height"], 320)


if __name__ == "__main__":
    unittest.main()
