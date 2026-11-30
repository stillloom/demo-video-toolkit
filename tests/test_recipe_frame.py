"""Dedicated tests for recipe frame previews across Python API, CLI, and MCP."""

from __future__ import annotations

import asyncio
import base64
import importlib.util
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np
from PIL import Image

from stillloom_video import cli
from stillloom_video.recipe import recipe_frame
from stillloom_video.starters import start

HAS_MCP = importlib.util.find_spec("mcp") is not None


def _make_color_clip(path: Path, color: str, *, width: int = 64, height: int = 64,
                     duration: float = 1.0, fps: int = 10) -> None:
    subprocess.run(
        [
            "ffmpeg", "-v", "error", "-y",
            "-f", "lavfi", "-i", f"color=c={color}:s={width}x{height}:r={fps}:d={duration}",
            "-c:v", "libx264", "-pix_fmt", "yuv420p",
            str(path),
        ],
        check=True,
    )


def _run_cli(argv: list[str]) -> tuple[int, dict]:
    stdout, stderr = io.StringIO(), io.StringIO()
    with mock.patch.object(sys, "stdout", stdout), mock.patch.object(sys, "stderr", stderr):
        code = cli.main(argv)
    stream = stdout.getvalue() if code == 0 else stderr.getvalue()
    return code, json.loads(stream)


class RecipeFrameTests(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)

    def test_poisoned_unrelated_step_skipped_and_nested_refs_and_bindings_work(self):
        poison_marker = self.root / "poison_ran.txt"
        poison_script = self.root / "poison.py"
        poison_script.write_text(
            "from pathlib import Path\n"
            "def build(params):\n"
            "    Path(params['marker']).write_text('ran')\n"
            "    raise RuntimeError('poisoned unrelated step should never execute')\n",
            encoding="utf-8",
        )

        # Target program reads two colors from an upstream dependency JSON file
        # referenced nested inside params lists/dicts, plus an overrideable bound JSON input.
        program = self.root / "checker.py"
        program.write_text(
            "import json\n"
            "from pathlib import Path\n"
            "from PIL import Image\n"
            "def build(params):\n"
            "    nested_path = Path(params['sources'][0]['spec']['path'])\n"
            "    palette = json.loads(Path(params['palette']).read_text('utf-8'))\n"
            "    adapted = json.loads(nested_path.read_text('utf-8'))\n"
            "    width = adapted['canvas']['width']\n"
            "    height = adapted['canvas']['height']\n"
            "    def frame(index, seconds):\n"
            "        color = palette['early'] if seconds < 0.5 else palette['late']\n"
            "        return Image.new('RGB', (width, height), color)\n"
            "    return {'width': width, 'height': height, 'fps': 10, 'duration': 1.0}, frame\n",
            encoding="utf-8",
        )

        scene = self.root / "scene.json"
        scene.write_text(
            json.dumps({
                "version": 1,
                "canvas": {"width": 64, "height": 64, "duration": 1.0, "fps": 10},
                "layers": [{"type": "solid", "color": "#112233"}],
            }),
            encoding="utf-8",
        )
        palette_default = self.root / "palette_default.json"
        palette_default.write_text(json.dumps({"early": "#ff0000", "late": "#0000ff"}), encoding="utf-8")
        palette_bound = self.root / "palette_bound.json"
        palette_bound.write_text(json.dumps({"early": "#00ff00", "late": "#ffff00"}), encoding="utf-8")

        recipe_path = self.root / "nested.recipe.json"
        recipe_doc = {
            "version": 1,
            "inputs": {
                "scene": "scene.json",
                "palette": "palette_default.json",
                "program": "checker.py",
                "poison": "poison.py",
            },
            "steps": [
                {
                    "id": "poison_upstream",
                    "op": "program",
                    "args": {"program": {"ref": "poison"}, "params": {"marker": str(poison_marker)}},
                    "out": "poison.mp4",
                },
                {
                    "id": "step_a",
                    "op": "adapt",
                    "args": {"composition": {"ref": "scene"}, "width": 80, "height": 60},
                    "out": "a/adapted.json",
                },
                {
                    "id": "step_b",
                    "op": "adapt",
                    "args": {"composition": {"ref": "step_a"}, "width": 48, "height": 32},
                    "out": "b/final.json",
                },
                {
                    "id": "target",
                    "op": "program",
                    "args": {
                        "program": {"ref": "program"},
                        "params": {
                            "palette": {"ref": "palette"},
                            "sources": [{"spec": {"path": {"ref": "step_b"}}}],
                        },
                    },
                    "out": "target.mp4",
                },
                {
                    "id": "poison_downstream",
                    "op": "program",
                    "args": {
                        "program": {"ref": "poison"},
                        "params": {"marker": str(poison_marker), "unused": {"ref": "target"}},
                    },
                    "out": "poison_after.mp4",
                },
            ],
        }
        recipe_path.write_text(json.dumps(recipe_doc, indent=2), encoding="utf-8")

        out_png = self.root / "preview.png"
        report_early = recipe_frame(recipe_path, "target", 0.1, out_png)
        self.assertFalse(poison_marker.exists())
        self.assertEqual(report_early["step"], "target")
        self.assertEqual(report_early["op"], "program")
        self.assertEqual(report_early["dependencies"], ["step_a", "step_b"])
        self.assertEqual((report_early["width"], report_early["height"]), (48, 32))
        with Image.open(out_png) as im:
            self.assertEqual(im.size, (48, 32))
            self.assertEqual(im.getpixel((10, 10))[:3], (255, 0, 0))

        # Re-render fresh PNG at a later timestamp with a bound palette input.
        report_late = recipe_frame(
            recipe_path,
            "target",
            0.7,
            out_png,
            bindings={"palette": str(palette_bound)},
        )
        self.assertFalse(poison_marker.exists())
        self.assertEqual(report_late["frame"], 7)
        with Image.open(out_png) as im:
            self.assertEqual(im.getpixel((10, 10))[:3], (255, 255, 0))

        # No leftover temp staging directories in output parent.
        self.assertFalse(list(self.root.glob(".stillloom-*")))
        self.assertFalse(list(self.root.glob("stillloom-recipe-frame-*")))

    def test_shot_compose_and_html_preview_operations(self):
        # 1. shot (with upstream reframe dependency + alpha=True)
        clip = self.root / "clip.mp4"
        _make_color_clip(clip, "0x2080d0", width=64, height=64, duration=1.0, fps=10)
        shot_proj = self.root / "shot.json"
        shot_proj.write_text(
            json.dumps({
                "version": 1,
                "source": "clip.mp4",
                "canvas": {"width": 64, "height": 64, "fps": 10, "padding": 0.1},
            }),
            encoding="utf-8",
        )

        # 2. compose (animated solid opacity/position so t=0 != t=0.6)
        comp_proj = self.root / "comp.json"
        comp_proj.write_text(
            json.dumps({
                "version": 1,
                "canvas": {"width": 64, "height": 64, "duration": 1.0, "fps": 10, "background": "#101010"},
                "layers": [
                    {
                        "type": "rectangle",
                        "anchor": [0, 0],
                        "x": 0,
                        "y": 0,
                        "width": 32,
                        "height": 64,
                        "fill": "#ee5522",
                        "keyframes": [
                            {"at": 0.0, "x": 0},
                            {"at": 0.8, "x": 32},
                        ],
                    }
                ],
            }),
            encoding="utf-8",
        )

        # 3. html scene that switches background color based on state.time
        html_file = self.root / "scene.html"
        html_file.write_text(
            "<!doctype html><html><body style='margin:0;width:64px;height:64px;background:#000'>"
            "<script>"
            "window.renderFrame = ({time}) => {"
            "  document.body.style.background = time < 0.5 ? 'rgb(20, 180, 90)' : 'rgb(180, 40, 200)';"
            "};"
            "</script></body></html>",
            encoding="utf-8",
        )

        recipe_path = self.root / "ops.recipe.json"
        recipe_path.write_text(
            json.dumps({
                "version": 1,
                "inputs": {
                    "shot_proj": "shot.json",
                    "comp_proj": "comp.json",
                    "html_scene": "scene.html",
                },
                "steps": [
                    {
                        "id": "reframed",
                        "op": "reframe",
                        "args": {"path": {"ref": "shot_proj"}, "width": 96, "height": 64},
                        "out": "reframed.json",
                    },
                    {
                        "id": "shot_step",
                        "op": "shot",
                        "args": {"project": {"ref": "reframed"}, "alpha": True},
                        "out": "shot.mov",
                    },
                    {
                        "id": "compose_step",
                        "op": "compose",
                        "args": {"path": {"ref": "comp_proj"}, "at": 0.0},
                        "out": "comp.png",
                    },
                    {
                        "id": "html_step",
                        "op": "html",
                        "args": {
                            "path": {"ref": "html_scene"},
                            "width": 64,
                            "height": 64,
                            "fps": 10,
                            "duration": 1.0,
                        },
                        "out": "html.mp4",
                    },
                ],
            }),
            encoding="utf-8",
        )

        # shot preview
        shot_png = self.root / "shot_preview.png"
        shot_res = recipe_frame(recipe_path, "shot_step", 0.3, shot_png)
        self.assertEqual(shot_res["op"], "shot")
        self.assertEqual(shot_res["dependencies"], ["reframed"])
        self.assertEqual((shot_res["width"], shot_res["height"]), (96, 64))
        with Image.open(shot_png) as im:
            self.assertEqual(im.size, (96, 64))
            self.assertEqual(im.mode, "RGBA")

        # compose preview overrides existing step `at` and produces fresh frame at 0.8s
        comp_png_0 = self.root / "comp_0.png"
        comp_png_8 = self.root / "comp_8.png"
        recipe_frame(recipe_path, "compose_step", 0.0, comp_png_0)
        comp_res = recipe_frame(recipe_path, "compose_step", 0.8, comp_png_8)
        self.assertEqual(comp_res["op"], "compose")
        self.assertEqual(comp_res["dependencies"], [])
        with Image.open(comp_png_0) as im0, Image.open(comp_png_8) as im8:
            # At t=0 rectangle covers x=10; at t=0.8 it has moved to x=32..64.
            self.assertEqual(im0.getpixel((10, 32))[:3], (238, 85, 34))
            self.assertEqual(im8.getpixel((10, 32))[:3], (16, 16, 16))
            self.assertEqual(im8.getpixel((48, 32))[:3], (238, 85, 34))

        # html preview
        html_png = self.root / "html_preview.png"
        html_res = recipe_frame(recipe_path, "html_step", 0.7, html_png)
        self.assertEqual(html_res["op"], "html")
        self.assertEqual(html_res["dependencies"], [])
        with Image.open(html_png) as im:
            r, g, b = im.getpixel((32, 32))[:3]
            self.assertGreater(r, 150)
            self.assertLess(g, 80)
            self.assertGreater(b, 170)

    def test_real_effect_starter_cli_and_bindings(self):
        workspace = self.root / "effect-workspace"
        starter = start("effect", workspace)
        recipe_path = workspace / starter["recipe"]

        frame_early = self.root / "wipe_early.png"
        code, early_res = _run_cli([
            "recipe", str(recipe_path), "--frame", "wipe", "--at", "0.2", "-o", str(frame_early),
        ])
        self.assertEqual(code, 0, early_res)
        self.assertEqual(early_res["step"], "wipe")
        self.assertEqual(early_res["op"], "program")
        self.assertEqual(early_res["dependencies"], ["music"])
        self.assertEqual(early_res["format"], "png")
        self.assertTrue(frame_early.is_file())

        frame_late = self.root / "wipe_late.png"
        code, late_res = _run_cli([
            "recipe", str(recipe_path), "--frame", "wipe", "--at", "2.2", "-o", str(frame_late),
        ])
        self.assertEqual(code, 0, late_res)
        with Image.open(frame_early) as im_early, Image.open(frame_late) as im_late:
            self.assertEqual(im_early.size, im_late.size)
            self.assertFalse(np.array_equal(np.array(im_early), np.array(im_late)))

        # Verify --bind footage=... works with the real effect program.
        alt_clip = self.root / "alt_footage.mp4"
        _make_color_clip(alt_clip, "0x10ee30", width=160, height=90, duration=3.0, fps=24)
        frame_bound = self.root / "wipe_bound.png"
        code, bound_res = _run_cli([
            "recipe", str(recipe_path),
            "--frame", "wipe", "--at", "2.6",
            "--bind", f"footage={alt_clip}",
            "-o", str(frame_bound),
        ])
        self.assertEqual(code, 0, bound_res)
        self.assertEqual((bound_res["width"], bound_res["height"]), (160, 90))
        with Image.open(frame_bound) as im_bound:
            self.assertEqual(im_bound.size, (160, 90))
            # Late in the wipe the original bright-green clip is revealed on the left.
            r, g, b = im_bound.getpixel((10, 45))[:3]
            self.assertGreater(g, 180)
            self.assertLess(r, 80)

    def test_output_preservation_and_overwrite_blocks(self):
        assets_dir = self.root / "assets_dir"
        assets_dir.mkdir()
        unused_png = self.root / "unused_logo.png"
        Image.new("RGB", (16, 16), (12, 34, 56)).save(unused_png)
        unused_bytes = unused_png.read_bytes()

        bound_png = self.root / "bound_logo.png"
        Image.new("RGB", (16, 16), (99, 88, 77)).save(bound_png)
        bound_bytes = bound_png.read_bytes()

        scene = self.root / "scene.json"
        scene.write_text(
            json.dumps({
                "version": 1,
                "canvas": {"width": 32, "height": 32, "duration": 0.5, "fps": 10},
                "layers": [{"type": "solid", "color": "#4488cc"}],
            }),
            encoding="utf-8",
        )
        recipe_path = self.root / "safe.recipe.json"
        recipe_path.write_text(
            json.dumps({
                "version": 1,
                "inputs": {
                    "scene": "scene.json",
                    "logo": "unused_logo.png",
                    "folder": "assets_dir",
                },
                "steps": [
                    {"id": "comp", "op": "compose", "args": {"path": {"ref": "scene"}}, "out": "comp.mp4"},
                    {"id": "review", "op": "safe-area", "args": {"source": {"ref": "comp"}}, "out": "review.png"},
                ],
            }),
            encoding="utf-8",
        )
        recipe_bytes = recipe_path.read_bytes()

        # Symlink and hardlink pointing to protected input asset.
        symlink_to_logo = self.root / "link_logo.png"
        symlink_to_logo.symlink_to(unused_png)
        hardlink_to_logo = self.root / "hard_logo.png"
        os.link(unused_png, hardlink_to_logo)

        # Block overwriting recipe, unused input PNG, bound input PNG, symlink/hardlink,
        # files inside an input directory, and directories.
        for bad_target in (
            recipe_path,
            unused_png,
            symlink_to_logo,
            hardlink_to_logo,
            assets_dir / "nested.png",
            assets_dir,
        ):
            with self.assertRaisesRegex(ValueError, "overwrite|directory"):
                recipe_frame(recipe_path, "comp", 0.0, bad_target)

        with self.assertRaisesRegex(ValueError, "overwrite"):
            recipe_frame(recipe_path, "comp", 0.0, bound_png, bindings={"logo": str(bound_png)})

        self.assertEqual(unused_png.read_bytes(), unused_bytes)
        self.assertEqual(bound_png.read_bytes(), bound_bytes)
        self.assertEqual(recipe_path.read_bytes(), recipe_bytes)
        self.assertFalse((assets_dir / "nested.png").exists())

        # Reject non-.png output, unsupported step op, unknown step, invalid at,
        # and preserve pre-existing output PNG on failure.
        existing = self.root / "existing.png"
        existing.write_bytes(b"original-preview-bytes")

        with self.assertRaisesRegex(ValueError, r"\.png"):
            recipe_frame(recipe_path, "comp", 0.0, self.root / "out.mp4")
        with self.assertRaisesRegex(ValueError, "does not support frame previews"):
            recipe_frame(recipe_path, "review", 0.0, existing)
        with self.assertRaisesRegex(ValueError, "unknown step"):
            recipe_frame(recipe_path, "missing", 0.0, existing)
        for bad_at in (-0.1, float("nan"), float("inf"), True, 99.0):
            with self.assertRaises(ValueError):
                recipe_frame(recipe_path, "comp", bad_at, existing)

        self.assertEqual(existing.read_bytes(), b"original-preview-bytes")

        # Runtime failure in target program or dependency step also preserves existing output.
        crash_prog = self.root / "crash.py"
        crash_prog.write_text(
            "VIDEO = {'width': 32, 'height': 32, 'fps': 10, 'duration': 1.0}\n"
            "def frame(i, t): raise RuntimeError('render crash')\n",
            encoding="utf-8",
        )
        crash_recipe = self.root / "crash.recipe.json"
        crash_recipe.write_text(
            json.dumps({
                "version": 1,
                "inputs": {"crash": "crash.py"},
                "steps": [
                    {"id": "dep", "op": "program", "args": {"program": {"ref": "crash"}}, "out": "dep.mp4"},
                    {"id": "target", "op": "program", "args": {"program": {"ref": "crash"}, "params": {"d": {"ref": "dep"}}}, "out": "t.mp4"},
                ],
            }),
            encoding="utf-8",
        )
        with self.assertRaisesRegex(ValueError, "step 'dep'"):
            recipe_frame(crash_recipe, "target", 0.0, existing)
        self.assertEqual(existing.read_bytes(), b"original-preview-bytes")

        with self.assertRaisesRegex(ValueError, "step 'dep'"):
            recipe_frame(crash_recipe, "dep", 0.0, existing)
        self.assertEqual(existing.read_bytes(), b"original-preview-bytes")

    def test_cli_rejects_incompatible_recipe_options(self):
        recipe_path = self.root / "dummy.recipe.json"
        recipe_path.write_text("{}", encoding="utf-8")
        out_png = self.root / "out.png"

        bad_invocations = [
            ["recipe", str(recipe_path), "--plan", "--frame", "comp", "--at", "0", "-o", str(out_png)],
            ["recipe", str(recipe_path), "--plan", "--frame", "comp"],
            ["recipe", str(recipe_path), "--plan", "--at", "0"],
            ["recipe", str(recipe_path), "--plan", "--until", "comp"],
            ["recipe", str(recipe_path), "--plan", "-o", str(self.root / "dir")],
            ["recipe", str(recipe_path), "--frame", "comp", "--until", "comp", "--at", "0", "-o", str(out_png)],
            ["recipe", str(recipe_path), "--frame", "comp", "-o", str(out_png)],
            ["recipe", str(recipe_path), "--frame", "comp", "--at", "0"],
            ["recipe", str(recipe_path), "--at", "0", "-o", str(self.root / "dir")],
            ["recipe", str(recipe_path), "--at", "0", "--until", "comp", "-o", str(self.root / "dir")],
        ]
        for argv in bad_invocations:
            code, payload = _run_cli(argv)
            self.assertEqual(code, 1, f"expected failure for {argv!r}")
            self.assertIn("error", payload, f"missing error key for {argv!r}")


@unittest.skipUnless(HAS_MCP, "optional mcp SDK is not installed")
class McpRecipeFrameTests(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)

    def test_mcp_recipe_frame_stdio_inline_png_and_errors(self):
        asyncio.run(self._exercise_mcp_recipe_frame())

    async def _exercise_mcp_recipe_frame(self):
        from mcp import ClientSession, StdioServerParameters
        from mcp.client.stdio import stdio_client

        workspace = self.root / "effect-mcp"
        starter = start("effect", workspace)
        recipe_path = workspace / starter["recipe"]

        params = StdioServerParameters(
            command=sys.executable,
            args=["-m", "stillloom_video.mcp_server"],
            cwd=str(self.root),
        )
        async with stdio_client(params) as (read_stream, write_stream):
            async with ClientSession(read_stream, write_stream) as session:
                await session.initialize()
                tools_result = await session.list_tools()
                tool_map = {tool.name: tool for tool in tools_result.tools}
                self.assertIn("recipe_frame", tool_map)
                props = tool_map["recipe_frame"].inputSchema["properties"]
                self.assertTrue({"recipe", "step", "at", "bindings", "output"}.issubset(props))

                # 1. Ephemeral inline PNG preview on the real effect starter
                res = await session.call_tool(
                    "recipe_frame",
                    {"recipe": str(recipe_path), "step": "wipe", "at": 1.2},
                )
                self.assertFalse(res.isError, res)
                meta = json.loads(self._first_text(res))
                self.assertEqual(meta["step"], "wipe")
                self.assertEqual(meta["op"], "program")
                self.assertEqual(meta["format"], "png")
                self.assertEqual(meta["dependencies"], ["music"])
                self.assertNotIn("output", meta)

                image_block = self._first_image(res)
                self.assertEqual(image_block.mimeType, "image/png")
                png_bytes = base64.b64decode(image_block.data)
                self.assertTrue(png_bytes.startswith(b"\x89PNG\r\n\x1a\n"))
                with Image.open(io.BytesIO(png_bytes)) as im:
                    self.assertEqual(im.size, (meta["width"], meta["height"]))

                # 2. Explicit output path + bindings
                alt_clip = self.root / "alt.mp4"
                _make_color_clip(alt_clip, "0xdd3344", width=96, height=64, duration=3.0, fps=24)
                saved_png = self.root / "saved.png"
                saved_res = await session.call_tool(
                    "recipe_frame",
                    {
                        "recipe": str(recipe_path),
                        "step": "wipe",
                        "at": 2.5,
                        "bindings": {"footage": str(alt_clip)},
                        "output": str(saved_png),
                    },
                )
                self.assertFalse(saved_res.isError, saved_res)
                saved_meta = json.loads(self._first_text(saved_res))
                self.assertEqual(saved_meta["output"], str(saved_png.resolve()))
                self.assertEqual((saved_meta["width"], saved_meta["height"]), (96, 64))
                self.assertEqual(
                    base64.b64decode(self._first_image(saved_res).data),
                    saved_png.read_bytes(),
                )

                # 3. Error on unsupported step preserves existing file and keeps session alive
                sentinel = self.root / "keep.png"
                sentinel.write_bytes(b"keep-me")
                bad_res = await session.call_tool(
                    "recipe_frame",
                    {
                        "recipe": str(recipe_path),
                        "step": "music",
                        "at": 0.5,
                        "output": str(sentinel),
                    },
                )
                self.assertTrue(bad_res.isError)
                self.assertEqual(sentinel.read_bytes(), b"keep-me")

                # Session remains healthy after an error.
                plan_res = await session.call_tool("plan_recipe", {"recipe": str(recipe_path)})
                self.assertFalse(plan_res.isError, plan_res)

    @staticmethod
    def _first_text(result) -> str:
        for block in result.content:
            if getattr(block, "type", None) == "text":
                return block.text
        raise AssertionError(f"no text content block in {result!r}")

    @staticmethod
    def _first_image(result):
        for block in result.content:
            if getattr(block, "type", None) == "image":
                return block
        raise AssertionError(f"no image content block in {result!r}")


if __name__ == "__main__":
    unittest.main()
