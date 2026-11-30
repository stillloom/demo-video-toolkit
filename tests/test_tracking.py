import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import cv2
import numpy as np

from stillloom_video.project import load_project
from stillloom_video.recipe import run_recipe
from stillloom_video.tracking import track_target


class TrackingTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name).resolve()
        self.source = root / "moving.avi"
        self.output = root / "edits" / "spotlight.json"
        # The marker translates four pixels per frame, then disappears.
        writer = cv2.VideoWriter(str(self.source), cv2.VideoWriter_fourcc(*"MJPG"), 10, (160, 96))
        self.assertTrue(writer.isOpened())
        patch = np.random.default_rng(15).integers(0, 256, (24, 32, 3), dtype=np.uint8)
        try:
            for frame_index in range(12):
                frame = np.full((96, 160, 3), 30, dtype=np.uint8)
                left = 16 + 4 * frame_index
                if frame_index < 10:
                    frame[24:48, left:left + 32] = patch
                writer.write(frame)
        finally:
            writer.release()

    def test_cli_tracks_motion_in_a_selected_interval(self):
        subprocess.run([sys.executable, "-m", "stillloom_video", "track-target", str(self.source),
                        "--rect", "0.15", "0.25", "0.2", "0.25", "--start", "0.2",
                        "--end", "1", "-o", str(self.output)], check=True, capture_output=True)
        project = load_project(self.output)
        self.assertEqual(Path(project["source"]), self.source)
        self.assertFalse(Path(json.loads(self.output.read_text())["source"]).is_absolute())
        cue, = project["spotlights"]
        self.assertAlmostEqual(cue["start"], 0.2)
        self.assertAlmostEqual(cue["end"], 1)
        last = cue["keyframes"][-1]
        self.assertAlmostEqual(last["at"], 0.9)
        np.testing.assert_allclose(last["rect"], [52 / 160, 0.25, 0.2, 0.25], atol=1 / 96)

    def test_disappearing_target_ends_the_spotlight(self):
        result = track_target(self.source, self.output, (0.1, 0.25, 0.2, 0.25))
        self.assertTrue(result["stopped_early"])
        self.assertAlmostEqual(result["lost_at"], 1.0)
        cue, = load_project(self.output)["spotlights"]
        self.assertAlmostEqual(cue["end"], 1.0)
        self.assertLess(cue["keyframes"][-1]["at"], cue["end"])

    def test_invalid_inputs_preserve_existing_edit(self):
        self.output.parent.mkdir()
        self.output.write_text("existing")
        for rect, start, end in (([0.9, 0, 0.2, 1], 0, 1), ([0, 0, 1, 1], 1, 0),
                                 ([float("nan"), 0, 0.2, 1], 0, 1)):
            with self.subTest(rect=rect, start=start, end=end), self.assertRaises(ValueError):
                track_target(self.source, self.output, rect, start=start, end=end)
            self.assertEqual(self.output.read_text(), "existing")


class TrackingRecipeTests(unittest.TestCase):
    def test_published_recipe_tracks_the_panning_settings_label(self):
        recipe = Path(__file__).resolve().parents[1] / "examples" / "track-target.recipe.json"
        with tempfile.TemporaryDirectory() as temp:
            bundle = Path(temp).resolve() / "demo"
            run_recipe(recipe, bundle, until="track")
            project = load_project(bundle / "track.json")
            self.assertEqual(Path(project["source"]), bundle / "pan.mp4")
            cue, = project["spotlights"]
            last = cue["keyframes"][-1]
            # The example crop travels 40 source pixels per second vertically.
            self.assertAlmostEqual(cue["rect"][1] - last["rect"][1],
                                   40 * last["at"] / 432, delta=3 / 432)
