import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from stillloom_video.compositor import Compositor
from stillloom_video.project import load_project


class EffectTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        (self.folder / "source.mp4").touch()
        self.data = {
            "version": 1, "source": "source.mp4",
            "canvas": {"width": 640, "height": 360, "fps": 30, "padding": 0.0,
                       "radius": 0, "background": ["#050505", "#050505"]},
        }
        self.source = np.full((360, 640, 3), 200, dtype=np.uint8)

    def compositor(self):
        path = self.folder / "edit.json"
        path.write_text(json.dumps(self.data))
        return Compositor(load_project(path), 640, 360)

    def test_two_simultaneous_apertures_and_clean_exit(self):
        self.data["spotlights"] = [
            {"start": 1, "end": 3, "rect": [x, .4, .2, .2], "dim": .65,
             "feather": 0, "ease": .1} for x in (.1, .65)
        ]
        comp = self.compositor()
        lit = comp.frame(self.source, 2)
        self.assertGreater(lit[180, 125].mean(), 190)
        self.assertGreater(lit[180, 475].mean(), 190)
        self.assertLess(lit[60, 320].mean(), 100)
        np.testing.assert_array_equal(comp.frame(self.source, .5), comp.frame(self.source, 3.1))

    def test_fly_in_enters_and_holds(self):
        self.data["flyIn"] = {"start": 1, "duration": 1, "from": "right", "tilt": 30}
        comp = self.compositor()
        before = comp.frame(self.source, 0)
        mid = comp.frame(self.source, 1.5)
        settled = comp.frame(self.source, 2)
        self.assertLess(before.mean(), 12)
        self.assertLess(mid.mean(), settled.mean())
        self.assertGreater(mid.mean(), before.mean())
        np.testing.assert_array_equal(settled, comp.frame(self.source, 3))

    def test_zoom_at_edge_keeps_the_aperture_on_its_source(self):
        self.data["zooms"] = [
            {"start": 0, "end": 3, "center": [0, .5], "scale": 2, "ease": .1}
        ]
        self.data["spotlights"] = [
            {"start": 0, "end": 3, "rect": [.06, .44, .08, .12],
             "dim": .8, "feather": 0, "ease": .1}
        ]
        self.source[158:202, 39:90] = [10, 240, 10]
        result = self.compositor().frame(self.source, 1)
        # When the crop clamps left, the marker at x=.1 moves to x=.2.
        np.testing.assert_allclose(result[180, 128], [10, 240, 10], atol=3)
        self.assertGreater(result[180, 20].mean(), 25)
        self.assertLess(result[180, 20].mean(), 55)
