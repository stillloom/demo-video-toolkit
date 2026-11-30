import json
import tempfile
import unittest
from pathlib import Path

from stillloom_video.project import load_project


class ProjectTest(unittest.TestCase):
    def test_reject_ambiguous_agent_edits(self):
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            (directory / "input.mp4").touch()
            path = directory / "scene.json"
            cases = [
                {"canvas": {"fps": True}},
                {"canvas": {"padding": 10**400}},
                {"canvas": {"fps": float("nan")}},
                {"flyin": {"duration": 1}},
                {"spotlights": [{"start": 1, "end": 2, "rect": [.8, .1, .3, .2]}]},
                {"zooms": [
                    {"start": 0, "end": 1, "scale": 2, "center": [.5, .5]},
                    {"start": .8, "end": 2, "scale": 2, "center": [.3, .3]},
                ]},
            ]
            for fields in cases:
                with self.subTest(fields=fields):
                    path.write_text(json.dumps({"source": "input.mp4", "version": 1, **fields}))
                    with self.assertRaises(ValueError):
                        load_project(path)
