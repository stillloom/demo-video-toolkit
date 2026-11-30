import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from stillloom_video.compositor import Compositor
from stillloom_video.project import load_project


class ReframeTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.project = Path(temp.name) / "project.json"
        self.project.with_name("screen.mp4").touch()
        self.scene = {"version": 1, "source": "screen.mp4",
                      "canvas": {"width": 100, "height": 200, "fit": "cover",
                                 "padding": 0, "radius": 0}}
        self.plate = np.full((200, 400, 3), 200, dtype=np.uint8)
        self.plate[:, :50] = [20, 220, 40]
        self.plate[:, -50:] = [220, 40, 20]

    def compositor(self):
        self.project.write_text(json.dumps(self.scene))
        return Compositor(load_project(self.project), 400, 200)

    def test_portrait_camera_follows_edge_targets_at_unit_magnification(self):
        self.scene["zooms"] = [{"start": 0, "end": 4, "scale": 1, "ease": 0,
                                "center": [0, .5],
                                "keyframes": [{"at": 2, "center": [1, .5]}]}]
        comp = self.compositor()
        np.testing.assert_array_equal(comp.frame(self.plate, 0)[100, 10], [20, 220, 40])
        np.testing.assert_array_equal(comp.frame(self.plate, 2)[100, 90], [220, 40, 20])
        self.assertTrue((comp.frame(self.plate, 1) == 200).all())

    def test_spotlight_moves_in_source_space(self):
        self.scene["canvas"].update(width=400)
        self.scene["spotlights"] = [{"start": 0, "end": 3, "rect": [.1, .3, .1, .4],
                                     "keyframes": [{"at": 2, "rect": [.8, .3, .1, .4]}],
                                     "ease": 0, "feather": 0, "dim": .8}]
        comp = self.compositor()
        for time, index in ((0, 60), (1, 200), (2, 340)):
            frame = comp.frame(self.plate, time)
            self.assertGreater(frame[100, index].mean(), 190)
            self.assertLess(frame[10, index].mean(), 45)

    def test_browser_chrome_does_not_shift_loupe_or_redraw_plate(self):
        self.scene["canvas"].update(width=400, height=200, frame="browser", fit="contain")
        self.scene["loupes"] = [{"start": 0, "end": 2, "center": [.5, .5],
                                 "radius": .2, "scale": 2}]
        self.scene["cursor"] = {"start": 0, "end": 2, "keyframes": [
            {"at": 0, "point": [.1, .5]}, {"at": 1, "point": [.5, .5], "click": True}]}
        self.plate[80:120, 196:204] = 0
        original = self.plate.copy()
        comp = self.compositor()
        active = comp.frame(self.plate, 1)
        settled = comp.frame(self.plate, 2)
        self.assertGreater(np.count_nonzero(active != settled), 300)
        np.testing.assert_array_equal(self.plate, original)
