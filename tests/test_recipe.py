import json
from pathlib import Path
import tempfile
import unittest

from PIL import Image

from stillloom_video.library import save_document
from stillloom_video.recipe import operations, plan_recipe, run_recipe


class RecipeTests(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)
        self.scene = self.root / "scene.json"
        self.scene.write_text(json.dumps({"version": 1, "canvas": {"width": 64, "height": 64,
                              "duration": .2, "fps": 10}, "layers": [{"type": "solid", "color": "#ff6600"}]}))
        self.path = self.root / "edit.json"
        self.doc = {"version": 1, "inputs": {"scene": "scene.json"}, "steps": [
            {"id": "plate", "op": "compose", "args": {"path": {"ref": "scene"}, "at": 0}, "out": "frames/plate.png"},
            {"id": "marked", "op": "safe-area", "args": {"source": {"ref": "plate"}}, "out": "review.png"}]}
        save_document(self.path, self.doc, "recipe")

    def test_preview_binding_and_extension(self):
        self.assertIn("at", operations()["compose"]["args"])
        self.assertEqual(len(plan_recipe(self.path)["steps"]), 2)
        preview = self.root / "preview"
        report = run_recipe(self.path, preview, until="plate")
        self.assertEqual(len(report["artifacts"]), 1)
        with Image.open(preview / "frames/plate.png") as im:
            self.assertEqual(im.getpixel((32, 32))[:3], (255, 102, 0))
        def invert(source: Path, output: Path):
            with Image.open(source) as im:
                im.convert("RGB").point(lambda n: 255-n).save(output)
        self.doc["steps"].append({"id": "inverted", "op": "invert", "args": {"source": {"ref": "marked"}},
                                  "out": "inverted.png"})
        self.path.write_text(json.dumps(self.doc))
        output = self.root / "result"
        run_recipe(self.path, output, bindings={"scene": str(self.scene)}, extensions={"invert": invert})
        with Image.open(output / "inverted.png") as im:
            self.assertEqual(im.getpixel((32, 32)), (0, 153, 255))
        self.assertNotIn("stillloom-recipe-", (output / "manifest.json").read_text())

    def test_invalid_graph_or_failure_leaves_no_bundle(self):
        output = self.root / "bad"
        step = self.doc["steps"][-1]
        for change in ({"out": "../escape"}, {"out": "frames"}, {"op": "missing"},
                       {"args": {"source": {"ref": "later"}}}, {"args": {"source": {"ref": "plate", "file": "../a"}}},
                       {"args": {"source": {"ref": "plate"}, "bogus": 2}}, {"id": "scene"}):
            self.doc["steps"][-1] = {**step, **change}
            self.path.write_text(json.dumps(self.doc))
            with self.assertRaises(ValueError):
                run_recipe(self.path, output)
            self.assertFalse(output.exists())
        self.doc["steps"][-1] = {**step, "args": {"source": {"ref": "plate"}, "at": 99}}
        self.path.write_text(json.dumps(self.doc))
        with self.assertRaisesRegex(ValueError, "marked"):
            run_recipe(self.path, output)
        self.assertFalse(list(self.root.glob(".stillloom-recipe-*")))

    def test_alpha_blend_is_visible_through_composition(self):
        from stillloom_video.composition import compile_composition
        scene = json.loads(self.scene.read_text())
        scene["canvas"]["background"] = "#33669980"
        scene["layers"] = [{"type": "solid", "color": "#ff660080", "blend": "multiply"}]
        self.scene.write_text(json.dumps(scene))
        _, callback = compile_composition(self.scene)
        with callback:
            pixel = callback(0, 0)[32, 32]
        self.assertTrue(all(abs(int(a)-b) <= 1 for a,b in zip(pixel, (119,82,51,192))))
