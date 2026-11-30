import json
import tempfile
import unittest
from pathlib import Path

from stillloom_video.launch import launch
from stillloom_video.sequence import assemble


EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "settings.mp4"


class LaunchTest(unittest.TestCase):
    def test_portable_kit_from_recording(self):
        with tempfile.TemporaryDirectory() as folder:
            destination = Path(folder) / "demo"
            result = launch(EXAMPLE, destination, "Weekly summary", kind="recording")
            for key in ("project", "movie", "player", "storyboard", "verification"):
                self.assertTrue(Path(result[key]).is_file(), key)
            report = json.loads(Path(result["verification"]).read_text())
            self.assertTrue(report["passed"])
            self.assertTrue((destination / report["source"]).is_file())
            self.assertIn("Weekly summary", Path(result["player"]).read_text())
            with self.assertRaisesRegex(ValueError, "new output"):
                launch(EXAMPLE, destination, "Retake", kind="recording")

    def test_overlap_has_frame_accurate_scene_times(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "sequence.json"
            scene = {"file": str(EXAMPLE), "trimEnd": 1}
            path.write_text(json.dumps({"version": 1, "canvas": {"width": 160, "height": 90, "fps": 20},
                                        "scenes": [{"name": "First", **scene}, {"name": "Second", **scene,
                                        "transition": {"type": "fade", "duration": .4}},
                                        {"name": "Third", **scene}]}))
            result = assemble(path, path.with_suffix(".mp4"))
            self.assertEqual(result["frames"], 52)
            self.assertEqual([s["start"] for s in result["scenes"]], [0, .6, 1.6])
