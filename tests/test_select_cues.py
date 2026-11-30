import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import cv2

from stillloom_video.recipe import run_recipe
from stillloom_video.subtitles import select_cues


EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
SOURCE = EXAMPLES / "weekly-launch.mp4"


class SelectCuesTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.output = self.root / "edit.json"
        self.captions = self.root / "lines.srt"
        self.captions.write_text("7\n00:00:00,250 --> 00:00:00,750\nFirst line\n\n"
                                 "9\n00:00:01,000 --> 00:00:02,000\nSecond line\n")

    def test_cli_uses_file_positions_and_playback_order(self):
        subprocess.run([sys.executable, "-m", "stillloom_video", "select-cues", str(SOURCE),
                        str(self.captions), "--cues", "2", "1", "-o", str(self.output)],
                       check=True, capture_output=True)
        scenes = json.loads(self.output.read_text())["scenes"]
        self.assertEqual([(s["trimStart"], s["trimEnd"]) for s in scenes],
                         [(1, 2), (0.25, 0.75)])
        for scene in scenes:
            self.assertFalse(Path(scene["file"]).is_absolute())
            self.assertEqual((self.root / scene["file"]).resolve(), SOURCE)

    def test_invalid_selection_preserves_edit(self):
        self.output.write_text("saved edit")
        for cues in ([], [0], [3], [True], [1.5]):
            with self.subTest(cues=cues), self.assertRaises(ValueError):
                select_cues(source=SOURCE, captions=self.captions, output=self.output, cues=cues)
            self.assertEqual(self.output.read_text(), "saved edit")
        self.captions.write_text("1\n00:00:03,000 --> 00:01:00,000\nBeyond footage\n")
        with self.assertRaises(ValueError):
            select_cues(source=SOURCE, captions=self.captions, output=self.output, cues=[1])
        self.assertEqual(self.output.read_text(), "saved edit")

    def test_output_cannot_alias_caption_file(self):
        self.output.symlink_to(self.captions)
        original = self.captions.read_bytes()
        with self.assertRaises(ValueError):
            select_cues(source=SOURCE, captions=self.captions, output=self.output, cues=[1])
        self.assertTrue(self.output.is_symlink())
        self.assertEqual(self.captions.read_bytes(), original)

    def test_example_renders_audio_and_video(self):
        bundle = self.root / "bundle"
        run_recipe(EXAMPLES / "confirmation-first.recipe.json", bundle)
        probe = subprocess.check_output(["ffprobe", "-v", "error", "-show_entries",
                                         "stream=codec_type,duration", "-of", "json",
                                         str(bundle / "preview.mp4")])
        streams = {s["codec_type"]: float(s["duration"]) for s in json.loads(probe)["streams"]}
        for kind in ("video", "audio"):
            self.assertAlmostEqual(streams[kind], 3.5, delta=0.05)

        # Sample inside each retained cue to catch renders that keep input order.
        original = cv2.VideoCapture(str(SOURCE))
        rendered = cv2.VideoCapture(str(bundle / "preview.mp4"))
        self.addCleanup(original.release)
        self.addCleanup(rendered.release)
        for source_ms, output_ms in ((4400, 200), (1700, 1700)):
            original.set(cv2.CAP_PROP_POS_MSEC, source_ms)
            rendered.set(cv2.CAP_PROP_POS_MSEC, output_ms)
            ok, reference = original.read()
            self.assertTrue(ok)
            ok, frame = rendered.read()
            self.assertTrue(ok)
            self.assertLess(cv2.norm(reference, frame, cv2.NORM_L1) / frame.size, 8)
