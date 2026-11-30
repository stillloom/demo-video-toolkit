"""Unit and end-to-end tests for CLI-independent browser scenario capture."""

from __future__ import annotations

import functools
import http.server
import importlib.util
import json
from pathlib import Path
import socketserver
import tempfile
import threading
import unittest
from unittest import mock

import cv2
import numpy as np

from stillloom_video.capture import (
    build_project,
    capture,
    clip_rect_to_viewport,
    load_scenario,
)
from stillloom_video.media import probe, render
from stillloom_video.project import load_project, validate_duration

_REPO_ROOT = Path(__file__).resolve().parent.parent
_EXAMPLE_SCENARIO = _REPO_ROOT / "examples" / "weekly-summary.capture.json"
_HAS_PLAYWRIGHT = importlib.util.find_spec("playwright") is not None


class _QuietHandler(http.server.SimpleHTTPRequestHandler):
    def log_message(self, format: str, *args: object) -> None:
        pass


class _StaticHTTPServer:
    def __init__(self, directory: Path) -> None:
        handler = functools.partial(_QuietHandler, directory=str(directory))
        self._httpd = socketserver.TCPServer(("127.0.0.1", 0), handler)
        self.port = self._httpd.server_address[1]
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)

    def __enter__(self) -> str:
        self._thread.start()
        return f"http://127.0.0.1:{self.port}"

    def __exit__(self, *args: object) -> None:
        self._httpd.shutdown()
        self._httpd.server_close()
        self._thread.join(timeout=5.0)


class CaptureUnitTest(unittest.TestCase):
    def setUp(self) -> None:
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.fixture = self.root / "page.html"
        self.fixture.write_text("<!doctype html><html><body><button>Go</button></body></html>")

    def _write_scenario(self, payload: dict | str, name: str = "scene.capture.json") -> Path:
        path = self.root / name
        if isinstance(payload, str):
            path.write_text(payload, encoding="utf-8")
        else:
            path.write_text(json.dumps(payload), encoding="utf-8")
        return path

    def test_rejects_arbitrary_eval_and_invalid_recipes(self) -> None:
        valid_base = {
            "version": 1,
            "url": "page.html",
            "steps": [{"action": "click", "selector": "button"}],
        }
        bad_cases = [
            {**valid_base, "eval": "window.x = 1"},
            {**valid_base, "script": "alert(1)"},
            {**valid_base, "steps": [{"action": "evaluate", "expression": "1+1"}]},
            {**valid_base, "steps": [{"action": "click", "selector": "button", "eval": "1"}]},
            {**valid_base, "url": "javascript:alert(1)"},
            {**valid_base, "url": "data:text/html,<h1>x</h1>"},
            {**valid_base, "url": "about:blank"},
            {**valid_base, "url": "https://"},
            {**valid_base, "viewport": {"width": 961, "height": 540}},
            {**valid_base, "fps": True},
            {**valid_base, "timeout": float("nan")},
            {**valid_base, "steps": []},
            {**valid_base, "steps": [{"action": "press", "key": "Enter", "zoom": True}]},
            {**valid_base, "version": 2},
        ]
        for case in bad_cases:
            with self.subTest(case=case):
                path = self._write_scenario(case)
                with self.assertRaises(ValueError):
                    load_scenario(path)

        dup_path = self._write_scenario(
            '{"version": 1, "version": 1, "url": "page.html", "steps": [{"action": "wait", "duration": 1}]}'
        )
        with self.assertRaises(ValueError):
            load_scenario(dup_path)

        missing_target = self._write_scenario({**valid_base, "url": "missing.html"})
        with self.assertRaises(FileNotFoundError):
            load_scenario(missing_target)

    def test_clipping_geometry_all_edges_and_offscreen(self) -> None:
        inside = clip_rect_to_viewport(
            {"x": 100.0, "y": 50.0, "width": 200.0, "height": 100.0},
            1000,
            500,
            padding=0.02,
        )
        self.assertFalse(inside["clipped"])
        self.assertEqual(inside["rect"], [0.1, 0.1, 0.2, 0.2])
        self.assertEqual(inside["center"], [0.2, 0.2])
        self.assertEqual(inside["paddedRect"], [0.09, 0.08, 0.22, 0.24])

        edge_cases = [
            # Left overflow
            ({"x": -40.0, "y": 100.0, "width": 140.0, "height": 50.0}, [0.0, 0.2, 0.1, 0.1]),
            # Right overflow
            ({"x": 900.0, "y": 100.0, "width": 200.0, "height": 50.0}, [0.9, 0.2, 0.1, 0.1]),
            # Top overflow
            ({"x": 200.0, "y": -25.0, "width": 100.0, "height": 75.0}, [0.2, 0.0, 0.1, 0.1]),
            # Bottom overflow
            ({"x": 200.0, "y": 450.0, "width": 100.0, "height": 120.0}, [0.2, 0.9, 0.1, 0.1]),
            # Oversized on all 4 sides
            ({"x": -50.0, "y": -50.0, "width": 1200.0, "height": 700.0}, [0.0, 0.0, 1.0, 1.0]),
        ]
        for raw_box, expected_rect in edge_cases:
            with self.subTest(raw_box=raw_box):
                clipped = clip_rect_to_viewport(raw_box, 1000, 500, padding=0.05)
                self.assertTrue(clipped["clipped"])
                self.assertEqual(clipped["rect"], expected_rect)
                for r in (clipped["rect"], clipped["paddedRect"]):
                    x, y, w, h = r
                    self.assertGreaterEqual(x, 0.0)
                    self.assertGreaterEqual(y, 0.0)
                    self.assertGreater(w, 0.0)
                    self.assertGreater(h, 0.0)
                    self.assertLessEqual(x + w, 1.0)
                    self.assertLessEqual(y + h, 1.0)
                vx, vy = clipped["visibleCenterPx"]
                self.assertGreater(vx, 0.0)
                self.assertLess(vx, 1000.0)
                self.assertGreater(vy, 0.0)
                self.assertLess(vy, 500.0)

        # Rounding near right/bottom edge must never exceed 1.0.
        near_edge = clip_rect_to_viewport(
            {"x": 958.9999, "y": 538.9999, "width": 20.0, "height": 20.0},
            960,
            540,
            padding=0.01,
        )
        self.assertTrue(near_edge["clipped"])
        self.assertLessEqual(near_edge["rect"][0] + near_edge["rect"][2], 1.0)
        self.assertLessEqual(near_edge["rect"][1] + near_edge["rect"][3], 1.0)
        self.assertLessEqual(near_edge["paddedRect"][0] + near_edge["paddedRect"][2], 1.0)
        self.assertLessEqual(near_edge["paddedRect"][1] + near_edge["paddedRect"][3], 1.0)

        # Completely offscreen or degenerate boxes must fail cleanly.
        invalid_boxes = [
            None,
            {"x": -200.0, "y": 50.0, "width": 100.0, "height": 40.0},
            {"x": 1000.0, "y": 50.0, "width": 100.0, "height": 40.0},
            {"x": 50.0, "y": -100.0, "width": 100.0, "height": 100.0},
            {"x": 50.0, "y": 500.0, "width": 100.0, "height": 40.0},
            {"x": 50.0, "y": 50.0, "width": 0.0, "height": 40.0},
            {"x": 50.0, "y": 50.0, "width": 40.0, "height": -5.0},
        ]
        for bad_box in invalid_boxes:
            with self.subTest(bad_box=bad_box):
                with self.assertRaises(ValueError):
                    clip_rect_to_viewport(bad_box, 1000, 500)

    def test_timing_resolution_trims_overlaps_and_clamps_to_duration(self) -> None:
        scenario_path = self._write_scenario(
            {
                "version": 1,
                "url": "page.html",
                "flyIn": {"start": 0.0, "duration": 2.0, "from": "left", "tilt": 20},
                "steps": [{"action": "wait", "duration": 0.5}],
            }
        )
        parsed = load_scenario(scenario_path)

        # Fractional duration where naive rounding would exceed media duration.
        duration = 14 / 3.0  # 4.666666666666667
        actions = [
            {
                "index": 0,
                "action": "click",
                "selector": "#btn1",
                "time": 1.0,
                "end": 1.5,
                "rect": [0.7, 0.3, 0.2, 0.1],
                "center": [0.8, 0.35],
                "clipped": False,
                "_zoom": {"scale": 1.8, "ease": 0.5, "lead": 0.2, "duration": 2.0},
                "_spotlight": None,
            },
            {
                "index": 1,
                "action": "result",
                "selector": "#status",
                "time": 1.6,
                "end": 5.5,  # intentionally exceeds duration
                "rect": [0.05, 0.5, 0.3, 0.12],
                "center": [0.2, 0.56],
                "clipped": False,
                "_spotlightRect": [0.04, 0.48, 0.32, 0.16],
                "_zoom": {"scale": 1.4, "ease": 2.0, "lead": 0.0, "duration": None},
                "_spotlight": {"dim": 0.6, "feather": 0.015, "ease": 2.0, "duration": None},
            },
            {
                "index": 2,
                "action": "result",
                "selector": "#badge",
                "time": 2.2,
                "end": 3.8,
                "rect": [0.6, 0.6, 0.2, 0.1],
                "center": [0.7, 0.65],
                "clipped": False,
                "_spotlightRect": [0.59, 0.59, 0.22, 0.12],
                "_zoom": None,
                "_spotlight": {"dim": 0.5, "feather": 0.01, "ease": 0.2, "duration": None},
            },
        ]

        project = build_project(parsed, actions, duration, source="source.mp4")

        # Validate through Stillloom's actual project loader & duration checker.
        (self.root / "source.mp4").touch()
        proj_path = self.root / "project.json"
        proj_path.write_text(json.dumps(project), encoding="utf-8")
        loaded = load_project(proj_path)
        validate_duration(loaded, duration)

        # Zooms must be strictly non-overlapping and trimmed cleanly.
        zooms = loaded["zooms"]
        self.assertEqual(len(zooms), 2)
        self.assertLessEqual(zooms[0]["end"], zooms[1]["start"])
        self.assertAlmostEqual(zooms[0]["end"], 1.6, places=4)
        self.assertLessEqual(zooms[0]["ease"], (zooms[0]["end"] - zooms[0]["start"]) / 2.0)
        self.assertLessEqual(zooms[1]["end"], duration)
        self.assertLessEqual(zooms[1]["ease"], (zooms[1]["end"] - zooms[1]["start"]) / 2.0)

        # Simultaneous spotlights are both preserved and clamped to duration.
        self.assertEqual(len(loaded["spotlights"]), 2)
        for sp in loaded["spotlights"]:
            self.assertLessEqual(sp["end"], duration)
            self.assertLessEqual(sp["ease"], (sp["end"] - sp["start"]) / 2.0)

        # Short video clamps flyIn duration cleanly.
        short_project = build_project(parsed, [], 0.5, source="source.mp4")
        proj_path.write_text(json.dumps(short_project), encoding="utf-8")
        short_loaded = load_project(proj_path)
        validate_duration(short_loaded, 0.5)
        self.assertLessEqual(
            short_loaded["flyIn"]["start"] + short_loaded["flyIn"]["duration"],
            0.5,
        )

    def test_clean_failure_on_existing_output_or_missing_playwright(self) -> None:
        scenario_path = self._write_scenario(
            {
                "version": 1,
                "url": "page.html",
                "steps": [{"action": "wait", "duration": 0.2}],
            }
        )

        # Existing directory is untouched.
        existing_dir = self.root / "existing_dir"
        existing_dir.mkdir()
        sentinel = existing_dir / "keep.txt"
        sentinel.write_text("do not delete")
        with self.assertRaises(FileExistsError):
            capture(scenario_path, existing_dir)
        self.assertEqual(sentinel.read_text(), "do not delete")

        # Existing file is untouched.
        existing_file = self.root / "existing_file"
        existing_file.write_text("keep")
        with self.assertRaises(FileExistsError):
            capture(scenario_path, existing_file)
        self.assertEqual(existing_file.read_text(), "keep")

        # Missing Playwright optional dependency fails cleanly without creating output.
        out_dir = self.root / "no_pw_out"
        with mock.patch.dict("sys.modules", {"playwright": None, "playwright.sync_api": None}):
            with self.assertRaises(RuntimeError) as ctx:
                capture(scenario_path, out_dir)
        self.assertIn("Playwright", str(ctx.exception))
        self.assertFalse(out_dir.exists())


@unittest.skipUnless(_HAS_PLAYWRIGHT, "optional playwright package is not installed")
class CaptureIntegrationTest(unittest.TestCase):
    def setUp(self) -> None:
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def test_research_fixture_example_end_to_end_timing_and_render(self) -> None:
        out_dir = self.root / "weekly-summary"
        result = capture(_EXAMPLE_SCENARIO, out_dir)

        self.assertTrue(out_dir.is_dir())
        source_mp4 = out_dir / "source.mp4"
        actions_json = out_dir / "actions.json"
        project_json = out_dir / "project.json"
        self.assertTrue(source_mp4.is_file())
        self.assertTrue(actions_json.is_file())
        self.assertTrue(project_json.is_file())

        self.assertEqual(result["output"], str(out_dir.resolve()))
        self.assertEqual(result["source"], str(source_mp4.resolve()))
        self.assertEqual(result["actions"], str(actions_json.resolve()))
        self.assertEqual(result["project"], str(project_json.resolve()))
        self.assertEqual(result["action_count"], 2)
        self.assertEqual(result["zoom_count"], 2)
        self.assertEqual(result["spotlight_count"], 1)

        media = probe(str(source_mp4))
        self.assertEqual((media["width"], media["height"]), (960, 540))
        self.assertGreater(media["duration"], 3.5)

        actions_doc = json.loads(actions_json.read_text(encoding="utf-8"))
        self.assertEqual(actions_doc["version"], 1)
        self.assertEqual(actions_doc["source"], "source.mp4")
        actions = actions_doc["actions"]
        self.assertEqual([a["action"] for a in actions], ["click", "result"])

        click_act, result_act = actions
        # Button is on the right; delayed confirmation is on the left.
        self.assertGreater(click_act["center"][0], 0.70)
        self.assertLess(result_act["center"][0], 0.35)
        self.assertFalse(click_act["clipped"])
        self.assertFalse(result_act["clipped"])
        # settings.html waits 650 ms before showing "Weekly summary enabled".
        self.assertGreaterEqual(result_act["time"] - click_act["time"], 0.55)
        self.assertGreater(result_act["end"] - result_act["time"], 1.8)

        # Verify project.json is a valid Stillloom timeline with non-overlapping zooms.
        project = load_project(project_json)
        validate_duration(project, media["duration"])
        self.assertEqual(len(project["zooms"]), 2)
        self.assertLessEqual(project["zooms"][0]["end"], project["zooms"][1]["start"])
        self.assertEqual(len(project["spotlights"]), 1)

        # Verify source video pixels match recorded timing: green confirmation absent
        # before click and visible at the recorded result timestamp.
        rx, ry, rw, rh = result_act["rect"]
        sample_x = int((rx + 0.004) * media["width"])
        sample_y = int((ry + 0.5 * rh) * media["height"])

        cap = cv2.VideoCapture(str(source_mp4))
        try:
            fps = cap.get(cv2.CAP_PROP_FPS)
            self.assertAlmostEqual(fps, 30.0, delta=0.5)

            cap.set(cv2.CAP_PROP_POS_FRAMES, int(max(0, click_act["time"] - 0.3) * fps))
            ok_before, frame_before = cap.read()
            self.assertTrue(ok_before)

            cap.set(cv2.CAP_PROP_POS_FRAMES, int(result_act["time"] * fps))
            ok_result, frame_result = cap.read()
            self.assertTrue(ok_result)
        finally:
            cap.release()

        # Before click: light neutral background (#edf0f2). At result: green border (#27865d) / tint (#d4eadc).
        b0, g0, r0 = [int(v) for v in frame_before[sample_y, sample_x]]
        b1, g1, r1 = [int(v) for v in frame_result[sample_y, sample_x]]
        self.assertLess(abs(g0 - r0), 15)
        self.assertGreater(g1 - r1, 15)

        # Verify Stillloom can render a frame from the generated project.json and that
        # the timed spotlight actively dims outside the result aperture at its midpoint.
        spot = project["spotlights"][0]
        mid_spot = 0.5 * (spot["start"] + spot["end"])
        preview_png = self.root / "spot-preview.png"
        clear_png = self.root / "clear-preview.png"
        frame_res = render(project, preview_png, at=mid_spot)
        render({**project, "spotlights": []}, clear_png, at=mid_spot)
        self.assertTrue(preview_png.is_file())
        self.assertEqual((frame_res["width"], frame_res["height"]), (1280, 720))
        spot_img = cv2.imread(str(preview_png))
        clear_img = cv2.imread(str(clear_png))
        self.assertIsNotNone(spot_img)
        self.assertIsNotNone(clear_img)
        self.assertLess(float(np.mean(spot_img)), float(np.mean(clear_img)) - 15.0)

    def test_web_url_fill_click_delayed_result_and_http_error(self) -> None:
        web_dir = self.root / "web"
        web_dir.mkdir()
        (web_dir / "index.html").write_text(
            """<!doctype html>
            <html>
            <body style="margin:0;background:#f4f6f8;font:18px sans-serif;padding:40px">
              <input id="name" placeholder="Team name" style="padding:8px;width:240px" />
              <button id="save" style="padding:8px 16px;margin-left:12px">Save</button>
              <div id="banner" style="display:none;margin-top:120px;padding:14px 20px;width:260px;background:#1d7a52;color:#fff"></div>
              <script>
                document.getElementById('save').addEventListener('click', () => {
                  const val = document.getElementById('name').value;
                  setTimeout(() => {
                    const b = document.getElementById('banner');
                    b.textContent = 'Saved ' + val;
                    b.style.display = 'block';
                  }, 350);
                });
              </script>
            </body>
            </html>""",
            encoding="utf-8",
        )

        with _StaticHTTPServer(web_dir) as base_url:
            scenario_path = self.root / "web.capture.json"
            scenario_path.write_text(
                json.dumps(
                    {
                        "version": 1,
                        "url": f"{base_url}/index.html",
                        "viewport": {"width": 640, "height": 360},
                        "fps": 24,
                        "leadIn": 0.2,
                        "tail": 0.2,
                        "flyIn": None,
                        "steps": [
                            {"action": "fill", "selector": "#name", "text": "Stillloom", "hold": 0.15},
                            {"action": "click", "selector": "#save", "hold": 0.1},
                            {"action": "result", "selector": "text=Saved Stillloom", "duration": 0.6},
                        ],
                    }
                ),
                encoding="utf-8",
            )

            out_dir = self.root / "web-take"
            res = capture(scenario_path, out_dir)
            self.assertEqual(res["action_count"], 3)

            actions = json.loads((out_dir / "actions.json").read_text())["actions"]
            self.assertEqual([a["action"] for a in actions], ["fill", "click", "result"])
            self.assertLess(actions[0]["time"], actions[1]["time"])
            self.assertGreaterEqual(actions[2]["time"] - actions[1]["time"], 0.25)

            project = load_project(out_dir / "project.json")
            media = probe(project["source"])
            validate_duration(project, media["duration"])
            self.assertIsNone(project["flyIn"])
            self.assertGreaterEqual(len(project["spotlights"]), 1)

            # HTTP 404 must fail cleanly without creating output.
            bad_scenario = self.root / "missing-web.capture.json"
            bad_scenario.write_text(
                json.dumps(
                    {
                        "version": 1,
                        "url": f"{base_url}/does-not-exist.html",
                        "steps": [{"action": "wait", "duration": 0.1}],
                    }
                ),
                encoding="utf-8",
            )
            bad_out = self.root / "web-404"
            with self.assertRaises(RuntimeError):
                capture(bad_scenario, bad_out)
            self.assertFalse(bad_out.exists())

    def test_browser_viewport_clipping_and_offscreen_failure(self) -> None:
        html_path = self.root / "clipped.html"
        html_path.write_text(
            """<!doctype html>
            <html>
            <body style="margin:0;overflow:hidden;width:640px;height:360px;background:#e8ecef">
              <button id="edge-btn" style="position:fixed;left:560px;top:120px;width:160px;height:48px;background:#155749;color:#fff;border:0">
                Edge Action
              </button>
              <div id="edge-result" style="display:none;position:fixed;left:-40px;top:310px;width:200px;height:90px;background:#27865d;color:#fff;padding:12px">
                Clipped Result
              </div>
              <div id="offscreen-result" style="position:fixed;left:-400px;top:40px;width:120px;height:40px;background:#900;color:#fff">
                Hidden Offscreen
              </div>
              <script>
                document.getElementById('edge-btn').addEventListener('click', () => {
                  document.getElementById('edge-result').style.display = 'block';
                });
              </script>
            </body>
            </html>""",
            encoding="utf-8",
        )

        clipped_scenario = self.root / "clipped.capture.json"
        clipped_scenario.write_text(
            json.dumps(
                {
                    "version": 1,
                    "url": "clipped.html",
                    "viewport": {"width": 640, "height": 360},
                    "fps": 24,
                    "leadIn": 0.15,
                    "tail": 0.15,
                    "flyIn": None,
                    "steps": [
                        {"action": "click", "selector": "#edge-btn", "hold": 0.15},
                        {"action": "result", "selector": "#edge-result", "duration": 0.5, "padding": 0.03},
                    ],
                }
            ),
            encoding="utf-8",
        )

        out_dir = self.root / "clipped-take"
        capture(clipped_scenario, out_dir)
        actions = json.loads((out_dir / "actions.json").read_text())["actions"]
        self.assertEqual(len(actions), 2)
        for act in actions:
            self.assertTrue(act["clipped"])
            x, y, w, h = act["rect"]
            self.assertGreaterEqual(x, 0.0)
            self.assertGreaterEqual(y, 0.0)
            self.assertGreater(w, 0.0)
            self.assertGreater(h, 0.0)
            self.assertLessEqual(x + w, 1.0)
            self.assertLessEqual(y + h, 1.0)

        # Verify right-clipped button stops at x+w == 1 and left/bottom-clipped result starts at x == 0 and ends at y+h == 1.
        self.assertAlmostEqual(actions[0]["rect"][0] + actions[0]["rect"][2], 1.0, places=4)
        self.assertEqual(actions[1]["rect"][0], 0.0)
        self.assertAlmostEqual(actions[1]["rect"][1] + actions[1]["rect"][3], 1.0, places=4)

        project = load_project(out_dir / "project.json")
        validate_duration(project, probe(project["source"])["duration"])
        spot = project["spotlights"][0]
        sx, sy, sw, sh = spot["rect"]
        self.assertLessEqual(sx + sw, 1.0)
        self.assertLessEqual(sy + sh, 1.0)

        # Render a frame to prove clipped spotlight composites cleanly.
        render(project, self.root / "clipped-spot.png", at=0.5 * (spot["start"] + spot["end"]))
        self.assertTrue((self.root / "clipped-spot.png").is_file())

        # Completely offscreen result must fail cleanly and leave no output directory.
        offscreen_scenario = self.root / "offscreen.capture.json"
        offscreen_scenario.write_text(
            json.dumps(
                {
                    "version": 1,
                    "url": "clipped.html",
                    "viewport": {"width": 640, "height": 360},
                    "leadIn": 0.1,
                    "tail": 0.1,
                    "steps": [{"action": "result", "selector": "#offscreen-result", "duration": 0.3}],
                }
            ),
            encoding="utf-8",
        )
        offscreen_out = self.root / "offscreen-take"
        with self.assertRaises(ValueError):
            capture(offscreen_scenario, offscreen_out)
        self.assertFalse(offscreen_out.exists())

    def test_selector_timeout_leaves_no_partial_output(self) -> None:
        html_path = self.root / "simple.html"
        html_path.write_text("<!doctype html><html><body><p>Hello</p></body></html>")
        scenario_path = self.root / "timeout.capture.json"
        scenario_path.write_text(
            json.dumps(
                {
                    "version": 1,
                    "url": "simple.html",
                    "viewport": {"width": 640, "height": 360},
                    "timeout": 0.4,
                    "leadIn": 0.1,
                    "steps": [{"action": "result", "selector": "#never-appears", "duration": 0.5}],
                }
            ),
            encoding="utf-8",
        )
        out_dir = self.root / "timeout-take"
        before_entries = set(p.name for p in self.root.iterdir())
        with self.assertRaises(RuntimeError):
            capture(scenario_path, out_dir)
        self.assertFalse(out_dir.exists())
        after_entries = set(p.name for p in self.root.iterdir())
        self.assertEqual(before_entries, after_entries)


if __name__ == "__main__":
    unittest.main()
