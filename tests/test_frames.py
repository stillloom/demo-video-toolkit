import json
import subprocess
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from stillloom_video import render_frames
from stillloom_video.graph import render_graph


class FramesTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.config = dict(width=96, height=64, fps="24000/1001", duration=.25)
        self.seen = []

    def paint(self, index, time):
        self.seen.append((index, time))
        pixels = np.zeros((64, 96, 4), np.uint8)
        pixels[:, index:index + 20] = (255, 70, 20, 255)
        return pixels

    def test_frame_clock_and_lossless_movie(self):
        path = self.root / "demo.mkv"
        report = render_frames(self.paint, path, **self.config)
        self.assertEqual(report["frames"], 6)
        self.assertEqual(self.seen[-1], (5, 5 * 1001 / 24000))
        raw = subprocess.check_output(["ffmpeg", "-v", "error", "-i", str(path), "-pix_fmt", "rgba",
                                       "-f", "rawvideo", "-"])
        frames = np.frombuffer(raw, dtype=np.uint8).reshape(6, 64, 96, 4)
        np.testing.assert_array_equal(frames[4], self.paint(4, 0))
        self.seen.clear()
        render_frames(self.paint, self.root / "frame.png", at=.18, **self.config)
        self.assertEqual(len(self.seen), 1)
        np.testing.assert_array_equal(np.array(Image.open(self.root / "frame.png")), frames[4])

    def test_audio_is_padded_and_video_uses_a_matte(self):
        track = self.root / "sound.wav"
        subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "sine=d=0.05", str(track)], check=True)
        movie = self.root / "flat.mp4"
        render_frames(self.paint, movie, audio=track, matte=(20, 70, 200), **self.config)
        streams = json.loads(subprocess.check_output(["ffprobe", "-v", "error", "-show_streams",
                                                      "-of", "json", str(movie)]))["streams"]
        self.assertEqual([s["codec_type"] for s in streams], ["video", "audio"])
        self.assertAlmostEqual(float(streams[1]["duration"]), .25, delta=.01)
        raw = subprocess.check_output(["ffmpeg", "-v", "error", "-i", str(movie), "-frames:v", "1",
                                       "-pix_fmt", "rgb24", "-f", "rawvideo", "-"])
        np.testing.assert_allclose(np.frombuffer(raw, np.uint8).reshape(64, 96, 3)[32, 40],
                                   [20, 70, 200], atol=5)

    def test_two_programs_can_import_different_local_helpers_with_the_same_name(self):
        from stillloom_video.frames import render_program
        for name, shade in (("first", 45), ("second", 173)):
            folder = self.root / name
            folder.mkdir()
            (folder / "palette.py").write_text(f"shade = {shade}\n")
            program = folder / "scene.py"
            program.write_text(
                "from PIL import Image\nfrom palette import shade\n"
                "VIDEO = dict(width=32, height=32, fps=10, duration=1)\n"
                "def frame(i,t): return Image.new('L', (32,32), shade)\n"
            )
            out = self.root / (name + ".png")
            render_program(program, out, at=0)
            with Image.open(out) as im:
                self.assertEqual(im.getpixel((0,0))[:3], (shade, shade, shade))

    def test_parameterized_program_closes_resources_after_success_and_failure(self):
        from stillloom_video.frames import render_program
        program = self.root / "scene.py"
        marker = self.root / "closed"
        program.write_text(
            "from contextlib import contextmanager\nfrom pathlib import Path\nfrom PIL import Image\n"
            "@contextmanager\ndef build(params):\n"
            "    try:\n"
            "        yield dict(width=64, height=64, duration=1, fps=10), "
            "lambda i,t: Image.new('RGB', (64,64), params['color'])\n"
            "    finally:\n        Path(params['marker']).touch()\n"
        )
        out = self.root / "custom.png"
        render_program(program, out, at=0, params={"color": "#103090", "marker": str(marker)})
        with Image.open(out) as im:
            self.assertEqual(im.getpixel((12, 12)), (16, 48, 144, 255))
        self.assertTrue(marker.exists())
        marker.unlink()
        with self.assertRaises(ValueError):
            render_program(program, out, at=0, params={"color": "invalid color", "marker": str(marker)})
        self.assertTrue(marker.exists())

    def test_bad_frame_preserves_existing_output(self):
        out = self.root / "previous.mp4"
        out.write_bytes(b"previous")
        with self.assertRaisesRegex(ValueError, "frame 1"):
            render_frames(lambda i, t: self.paint(i, t) if not i else np.zeros((2, 2)), out, **self.config)
        self.assertEqual(out.read_bytes(), b"previous")
        self.assertEqual(list(self.root.iterdir()), [out])

    def test_graph_without_source_generates_audio_and_video(self):
        path = self.root / "show.json"
        path.write_text(json.dumps({"version": 1, "filter": [
            "color=red:s=64x64:d=0.2[v]", "sine=frequency=220:d=0.2[a]"],
            "video": "[v]", "audio": "[a]"}))
        out = self.root / "show.mp4"
        self.assertGreater(render_graph(path, out)["bytes"], 100)
        with self.assertRaisesRegex(ValueError, "overwrite"):
            render_graph(path, path)

    def test_motion_curves_scrub_and_keep_endpoints(self):
        from stillloom_video.motion import cubic_bezier, interpolate, spring
        self.assertAlmostEqual(cubic_bezier(.25, 0, 0, 1, 1), .25)
        for damping in (5, 20, 32):
            self.assertAlmostEqual(spring(0, stiffness=100, damping=damping), 0)
            self.assertAlmostEqual(spring(20, stiffness=100, damping=damping), 1)
        self.assertGreater(spring(.35, stiffness=100, damping=5), 1)
        self.assertEqual(interpolate(1, [0, 1, 2], [0, 4, 3]), 4)
