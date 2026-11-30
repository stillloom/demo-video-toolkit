"""Integration coverage for the agent-facing CLI and the decoded output."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np


class RenderTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.source = self.root / "recording.mp4"
        subprocess.run([
            "ffmpeg", "-v", "error", "-f", "lavfi", "-i",
            "testsrc2=size=320x180:rate=24:duration=1", "-f", "lavfi", "-i",
            "sine=frequency=440:duration=1", "-c:v", "libx264", "-pix_fmt",
            "yuv420p", "-c:a", "aac", "-y", str(self.source),
        ], check=True)
        self.project = {
            "version": 1, "source": "recording.mp4",
            "canvas": {"width": 320, "height": 180, "fps": 30, "padding": 0.1},
            "flyIn": {"duration": 0.3},
            "zooms": [{"start": 0.3, "end": 1, "scale": 1.3, "center": [0.4, 0.6]}],
            "spotlights": [{"start": 0.4, "end": 1, "rect": [0.2, 0.4, 0.2, 0.3]}],
        }

    def cli(self, *args):
        (self.root / "edit.json").write_text(json.dumps(self.project))
        return subprocess.run([sys.executable, "-m", "stillloom_video", *args],
                              cwd=self.root, capture_output=True, text=True)

    def test_preview_matches_encoded_frame_and_audio_survives(self):
        for args in [
            ("check", "edit.json"),
            ("frame", "edit.json", "--at", "0.61", "-o", "preview.png"),
            ("render", "edit.json", "-o", "out.mp4"),
        ]:
            result = self.cli(*args)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIsInstance(json.loads(result.stdout), dict)
        movie = self.root / "out.mp4"
        meta = subprocess.check_output(["ffprobe", "-v", "error", "-show_streams",
                                       "-of", "json", str(movie)])
        streams = json.loads(meta)["streams"]
        self.assertEqual([s["codec_type"] for s in streams], ["video", "audio"])
        self.assertEqual(int(streams[0]["nb_frames"]), 30)
        self.assertAlmostEqual(float(streams[1]["duration"]), 1, delta=0.05)
        video = cv2.VideoCapture(str(movie))
        try:
            video.set(cv2.CAP_PROP_POS_FRAMES, 18)
            ok, frame = video.read()
        finally:
            video.release()
        self.assertTrue(ok)
        preview = cv2.imread(str(self.root / "preview.png"))
        self.assertLess(np.abs(frame.astype(float) - preview).mean(), 5)

    def test_storyboard_maps_samples_to_source_frames(self):
        result = self.cli("storyboard", "recording.mp4", "--samples", "3", "-o", "board.png")
        self.assertEqual(result.returncode, 0, result.stderr)
        samples = json.loads(result.stdout)["samples"]
        self.assertEqual([s["time"] for s in samples], [0, 14/30, 29/30])
        board = cv2.imread(str(self.root / "board.png"))
        for sample in samples:
            result = self.cli("frame", "edit.json", "--source", "--at", str(sample["time"]), "-o", "reference.png")
            self.assertEqual(result.returncode, 0, result.stderr)
            x, y, w, h = sample["rect"]
            thumbnail = board[y:y+h, x:x+w]
            reference = cv2.imread(str(self.root / "reference.png"))
            self.assertLess(np.abs(reference.astype(float) - thumbnail).mean(), 2)

    def test_source_preview_and_init(self):
        result = self.cli("init", "recording.mp4", "-o", "starter.json")
        self.assertEqual(result.returncode, 0, result.stderr)
        starter = json.loads((self.root / "starter.json").read_text())
        self.assertEqual(starter["source"], "recording.mp4")
        result = self.cli("frame", "starter.json", "--source", "--at", "0", "-o", "source.png")
        self.assertEqual(result.returncode, 0, result.stderr)
        raw = cv2.imread(str(self.root / "source.png"))
        cap = cv2.VideoCapture(str(self.source))
        try:
            ok, reference = cap.read()
        finally:
            cap.release()
        self.assertTrue(ok)
        self.assertEqual(raw.shape, reference.shape)
        self.assertLess(np.abs(reference.astype(float) - raw).mean(), 3)

    def test_rejected_timeline_preserves_existing_output(self):
        self.project["zooms"][0]["end"] = 2.0
        output = self.root / "out.mp4"
        output.write_bytes(b"previous output")
        result = self.cli("render", "edit.json", "-o", "out.mp4")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("error", json.loads(result.stderr))
        self.assertEqual(output.read_bytes(), b"previous output")

    def test_alpha_png_and_movie_preserve_shadow_and_transparency(self):
        for args in (("frame", "edit.json", "--at", ".6", "--alpha", "-o", "layer.png"),
                     ("render", "edit.json", "--alpha", "-o", "layer.mov")):
            result = self.cli(*args)
            self.assertEqual(result.returncode, 0, result.stderr)
        png = cv2.imread(str(self.root / "layer.png"), cv2.IMREAD_UNCHANGED)
        alpha = png[:, :, 3]
        self.assertEqual(alpha[0, 0], 0)
        self.assertEqual(alpha[90, 160], 255)
        self.assertGreater(((alpha > 0) & (alpha < 255)).sum(), 100)
        frame = subprocess.check_output(["ffmpeg", "-v", "error", "-ss", "0.6",
                                         "-i", str(self.root / "layer.mov"), "-frames:v", "1",
                                         "-vf", "alphaextract,format=gray", "-f", "rawvideo", "-"])
        decoded = np.frombuffer(frame, np.uint8).reshape(alpha.shape)
        self.assertLess(np.abs(decoded.astype(float) - alpha).mean(), 2)
