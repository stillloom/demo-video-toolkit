"""Exercise the cinematic starter through an agent's installed-file interfaces."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from PIL import Image

from stillloom_video.frames import render_program
from stillloom_video.recipe import plan_recipe
from stillloom_video.starters import start


class WeaveStarterTests(unittest.TestCase):
    def test_copy_and_preview_custom_shot_in_both_layouts(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = start("weave", root / "scene")
            recipe = root / "scene" / data["recipe"]
            inputs = plan_recipe(recipe)["inputs"]
            self.assertTrue(all(Path(path).is_file() for path in inputs.values()))
            for aspect, size in (("wide", (1280, 720)), ("portrait", (720, 1280))):
                with self.subTest(aspect=aspect):
                    output = root / f"{aspect}.png"
                    params = {
                        "source": inputs["source"],
                        "sound": False,
                        "aspect": aspect,
                        "strips": 12,
                        "foil": "#43ae98",
                        "title": "A different cut",
                    }
                    render_program(Path(inputs["scene"]), output, at=7.5, params=params)
                    with Image.open(output) as image:
                        self.assertEqual(image.size, size)
                        pixels = np.array(image.convert("RGB"), dtype=np.int16)
                        self.assertGreater(
                            np.count_nonzero(pixels[:, :, 1] > pixels[:, :, 0] + 15),
                            100,
                        )
            self.assertEqual(
                json.loads(recipe.read_text())["inputs"]["source"],
                "media/loom-take.mp4",
            )
