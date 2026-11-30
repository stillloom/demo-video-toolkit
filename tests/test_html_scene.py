"""Real-Chromium and unit tests for stillloom_video.html_scene."""

from __future__ import annotations

import http.client
import os
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import numpy as np

from stillloom_video import html_scene
from stillloom_video.html_scene import open_html

REPO_ROOT = Path(__file__).resolve().parents[1]
ORBIT_EXAMPLE = REPO_ROOT / "examples" / "orbit.html"


class HtmlSceneValidationTest(unittest.TestCase):
    def test_rejects_invalid_open_arguments(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            html_file = root / "scene.html"
            html_file.write_text("<!doctype html><html><body></body></html>", encoding="utf-8")

            with self.assertRaises(FileNotFoundError):
                open_html(root / "missing.html", 120, 80, 30.0)

            with self.assertRaises(ValueError):
                open_html(root, 120, 80, 30.0)

            for bad_w in (0, -10, True, 120.5, 99999):
                with self.subTest(bad_w=bad_w):
                    with self.assertRaises(ValueError):
                        open_html(html_file, bad_w, 80, 30.0)  # type: ignore[arg-type]

            for bad_h in (0, -1, False, 80.5, 99999):
                with self.subTest(bad_h=bad_h):
                    with self.assertRaises(ValueError):
                        open_html(html_file, 120, bad_h, 30.0)  # type: ignore[arg-type]

            for bad_fps in (0, -30, float("nan"), float("inf"), True, "30"):
                with self.subTest(bad_fps=bad_fps):
                    with self.assertRaises(ValueError):
                        open_html(html_file, 120, 80, bad_fps)  # type: ignore[arg-type]

    def test_missing_playwright_raises_helpful_runtime_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            html_file = Path(tmp) / "scene.html"
            html_file.write_text("<!doctype html><html><body></body></html>", encoding="utf-8")
            with mock.patch.object(
                html_scene,
                "_import_playwright",
                side_effect=RuntimeError("Playwright is required for HTML scene rendering."),
            ):
                with self.assertRaisesRegex(RuntimeError, "Playwright is required"):
                    open_html(html_file, 120, 80, 30.0)


class HtmlSceneChromiumTest(unittest.TestCase):
    def test_render_frame_hook_rgba_transparency_and_out_of_order(self):
        html = """<!doctype html>
<html>
<head>
<style>
  html, body { margin: 0; padding: 0; background: transparent; overflow: hidden; }
  #bar { position: absolute; top: 10px; left: 0px; width: 20px; height: 20px; background: rgb(255, 0, 0); }
  #green { position: absolute; top: 40px; left: 10px; width: 20px; height: 20px; background: rgb(0, 255, 0); }
  #blue { position: absolute; top: 40px; left: 40px; width: 20px; height: 20px; background: rgb(0, 0, 255); }
  #half { position: absolute; top: 40px; left: 70px; width: 20px; height: 20px; background: rgba(255, 128, 0, 0.5); }
</style>
</head>
<body>
  <div id="bar"></div>
  <div id="green"></div>
  <div id="blue"></div>
  <div id="half"></div>
  <script>
    window.__calls = [];
    window.renderFrame = async ({ frame, time, width, height, fps }) => {
      window.__calls.push({ frame, time, width, height, fps });
      await Promise.resolve();
      const x = Math.round(time * 100);
      document.getElementById("bar").style.transform = `translateX(${x}px)`;
    };
  </script>
</body>
</html>
"""
        with tempfile.TemporaryDirectory() as tmp:
            scene_path = Path(tmp) / "hook.html"
            scene_path.write_text(html, encoding="utf-8")

            scene = open_html(scene_path, 200, 100, 30.0)
            try:
                # Invalid frame args raise ValueError before touching browser
                with self.assertRaises(ValueError):
                    scene(-1, 0.0)
                with self.assertRaises(ValueError):
                    scene(0, -0.1)
                with self.assertRaises(ValueError):
                    scene(0, float("nan"))

                # Render intentionally out of order and repeat timestamps
                f_10_a = scene(30, 1.0)
                f_00_a = scene(0, 0.0)
                f_05_a = scene(15, 0.5)
                f_10_b = scene(30, 1.0)
                f_00_b = scene(0, 0.0)
                f_05_b = scene(15, 0.5)

                calls = scene._page.evaluate("window.__calls")
                self.assertEqual(
                    calls[0],
                    {"frame": 30, "time": 1.0, "width": 200, "height": 100, "fps": 30.0},
                )
                self.assertEqual(len(calls), 6)
            finally:
                scene.close()
                scene.close()  # idempotent

            with self.assertRaises(RuntimeError):
                scene(0, 0.0)

            for frame in (f_00_a, f_05_a, f_10_a):
                self.assertEqual(frame.shape, (100, 200, 4))
                self.assertEqual(frame.dtype, np.uint8)
                self.assertTrue(frame.flags["C_CONTIGUOUS"])

            # Verify exact RGBA channel order and transparent background
            self.assertEqual(tuple(int(c) for c in f_00_a[20, 10]), (255, 0, 0, 255))
            self.assertEqual(tuple(int(c) for c in f_00_a[50, 20]), (0, 255, 0, 255))
            self.assertEqual(tuple(int(c) for c in f_00_a[50, 50]), (0, 0, 255, 255))
            self.assertEqual(int(f_00_a[50, 80, 0]), 255)
            self.assertAlmostEqual(int(f_00_a[50, 80, 3]), 128, delta=2)
            self.assertEqual(tuple(int(c) for c in f_00_a[95, 195]), (0, 0, 0, 0))

            # Bar moved to x=50 at t=0.5 and x=100 at t=1.0
            self.assertEqual(tuple(int(c) for c in f_05_a[20, 60]), (255, 0, 0, 255))
            self.assertEqual(tuple(int(c) for c in f_05_a[20, 10]), (0, 0, 0, 0))
            self.assertEqual(tuple(int(c) for c in f_10_a[20, 110]), (255, 0, 0, 255))

            # Out-of-order pixel identity
            self.assertTrue(np.array_equal(f_00_a, f_00_b))
            self.assertTrue(np.array_equal(f_05_a, f_05_b))
            self.assertTrue(np.array_equal(f_10_a, f_10_b))
            self.assertFalse(np.array_equal(f_00_a, f_05_a))
            self.assertFalse(np.array_equal(f_05_a, f_10_a))

    def test_web_animations_and_css_keyframes_seek_out_of_order(self):
        html = """<!doctype html>
<html>
<head>
<style>
  html, body { margin: 0; padding: 0; background: transparent; overflow: hidden; }
  #cssBox {
    position: absolute; top: 10px; left: 0px; width: 24px; height: 24px;
    background: #00e5ff;
    animation: slideCss 1s linear;
  }
  @keyframes slideCss {
    from { transform: translateX(0px); }
    to { transform: translateX(100px); }
  }
  #waBox {
    position: absolute; top: 50px; left: 0px; width: 24px; height: 24px;
    background: #ff4081;
  }
</style>
</head>
<body>
  <div id="cssBox"></div>
  <div id="waBox"></div>
  <script>
    const anim = document.getElementById("waBox").animate(
      [{ transform: "translateX(0px)" }, { transform: "translateX(100px)" }],
      { duration: 1000, fill: "both" }
    );
    anim.pause();
  </script>
</body>
</html>
"""
        with tempfile.TemporaryDirectory() as tmp:
            scene_path = Path(tmp) / "anims.html"
            scene_path.write_text(html, encoding="utf-8")

            with open_html(scene_path, 160, 90, 30.0) as scene:
                # Seek mid, start, PAST end (1.5s > 1.0s), then back to mid and start
                f_mid_a = scene(15, 0.5)
                f_start_a = scene(0, 0.0)
                _f_past = scene(45, 1.5)
                f_mid_b = scene(15, 0.5)
                f_start_b = scene(0, 0.0)

            self.assertTrue(np.array_equal(f_mid_a, f_mid_b))
            self.assertTrue(np.array_equal(f_start_a, f_start_b))
            self.assertFalse(np.array_equal(f_start_a, f_mid_a))

            # At t=0.0 both boxes are near x=12; at t=0.5 both moved +50px to x=62
            self.assertGreater(int(f_start_a[22, 12, 3]), 250)
            self.assertEqual(int(f_start_a[22, 62, 3]), 0)
            self.assertGreater(int(f_mid_a[22, 62, 3]), 250)
            self.assertGreater(int(f_mid_a[62, 62, 3]), 250)
            self.assertEqual(int(f_mid_a[62, 12, 3]), 0)

    def test_canvas_2d_and_webgl_out_of_order(self):
        html = """<!doctype html>
<html>
<body style="margin:0;background:transparent;overflow:hidden;">
  <canvas id="c2d" width="80" height="80" style="position:absolute;top:0;left:0;"></canvas>
  <canvas id="cgl" width="80" height="80" style="position:absolute;top:0;left:80px;"></canvas>
  <script>
    const ctx = document.getElementById("c2d").getContext("2d");
    const gl = document.getElementById("cgl").getContext("webgl");
    if (!gl) throw new Error("WebGL unavailable");
    window.renderFrame = ({ time }) => {
      ctx.clearRect(0, 0, 80, 80);
      ctx.fillStyle = time >= 0.5 ? "#00ff00" : "#ff0000";
      ctx.fillRect(10, 10, 60, 60);

      gl.clearColor(time >= 0.5 ? 0.0 : 1.0, 0.0, time >= 0.5 ? 1.0 : 0.0, 1.0);
      gl.clear(gl.COLOR_BUFFER_BIT);
    };
  </script>
</body>
</html>
"""
        with tempfile.TemporaryDirectory() as tmp:
            scene_path = Path(tmp) / "canvas_gl.html"
            scene_path.write_text(html, encoding="utf-8")

            with open_html(scene_path, 160, 80, 30.0) as scene:
                f1_a = scene(30, 1.0)
                f0_a = scene(0, 0.0)
                f1_b = scene(30, 1.0)
                f0_b = scene(0, 0.0)

            self.assertTrue(np.array_equal(f0_a, f0_b))
            self.assertTrue(np.array_equal(f1_a, f1_b))
            # t=0: 2D red, WebGL red; t=1: 2D green, WebGL blue
            self.assertEqual(tuple(int(c) for c in f0_a[40, 40]), (255, 0, 0, 255))
            self.assertEqual(tuple(int(c) for c in f0_a[40, 120]), (255, 0, 0, 255))
            self.assertEqual(tuple(int(c) for c in f1_a[40, 40]), (0, 255, 0, 255))
            self.assertEqual(tuple(int(c) for c in f1_a[40, 120]), (0, 0, 255, 255))

    def test_local_sibling_assets_and_http_server_security(self):
        with tempfile.TemporaryDirectory() as outer_tmp:
            outer = Path(outer_tmp).resolve()
            secret_file = outer / "secret.txt"
            secret_file.write_text("top-secret", encoding="utf-8")

            project_dir = outer / "project"
            project_dir.mkdir()
            escaped_link = project_dir / "escape.txt"
            os.symlink(secret_file, escaped_link)

            (project_dir / "style.css").write_text(
                "html, body { margin: 0; background: transparent; }"
                "#box { position: absolute; top: 0; left: 0; width: 40px; height: 40px; }",
                encoding="utf-8",
            )
            (project_dir / "data.json").write_text('{"color": "#11aa44"}', encoding="utf-8")
            (project_dir / "helper.js").write_text(
                "export async function loadColor() {"
                "  const res = await fetch('./data.json');"
                "  return (await res.json()).color;"
                "}",
                encoding="utf-8",
            )
            (project_dir / "badge.svg").write_text(
                '<svg xmlns="http://www.w3.org/2000/svg" width="40" height="40">'
                '<rect width="40" height="40" fill="#2244ff"/></svg>',
                encoding="utf-8",
            )
            scene_path = project_dir / "index.html"
            scene_path.write_text(
                """<!doctype html>
<html>
<head><link rel="stylesheet" href="./style.css"></head>
<body>
  <div id="box"></div>
  <img id="badge" src="./badge.svg" style="position:absolute;top:0;left:50px;width:40px;height:40px;">
  <script type="module">
    import { loadColor } from "./helper.js";
    const color = await loadColor();
    document.getElementById("box").style.background = color;
  </script>
</body>
</html>
""",
                encoding="utf-8",
            )

            scene = open_html(scene_path, 120, 60, 30.0)
            port = scene._server.port
            token = scene._server.token
            try:
                frame = scene(0, 0.0)
                # CSS + ES module + fetch JSON painted #11aa44 -> (17, 170, 68, 255)
                self.assertEqual(tuple(int(c) for c in frame[20, 20]), (17, 170, 68, 255))
                # Sibling SVG <img> painted #2244ff -> (34, 68, 255, 255)
                self.assertEqual(tuple(int(c) for c in frame[20, 70]), (34, 68, 255, 255))
                # Untouched background stays transparent
                self.assertEqual(tuple(int(c) for c in frame[55, 115]), (0, 0, 0, 0))

                def probe(req_path: str, headers: dict[str, str]) -> int:
                    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=2.0)
                    try:
                        conn.request("GET", req_path, headers=headers)
                        resp = conn.getresponse()
                        resp.read()
                        return resp.status
                    finally:
                        conn.close()

                # Missing or wrong token rejected with 403
                self.assertEqual(probe("/data.json", {}), 403)
                self.assertEqual(probe("/data.json", {html_scene._TOKEN_HEADER: "wrong"}), 403)
                # Valid token accesses sibling file
                self.assertEqual(probe("/data.json", {html_scene._TOKEN_HEADER: token}), 200)
                # Traversal, encoded traversal, escaping symlink, and directory listing blocked
                for blocked in ("/../secret.txt", "/%2e%2e/secret.txt", "/escape.txt", "/"):
                    with self.subTest(blocked=blocked):
                        self.assertEqual(
                            probe(blocked, {html_scene._TOKEN_HEADER: token}),
                            404,
                        )
            finally:
                scene.close()

            # Server socket is closed after scene.close()
            with self.assertRaises(OSError):
                conn = http.client.HTTPConnection("127.0.0.1", port, timeout=1.0)
                try:
                    conn.request("GET", "/data.json")
                    conn.getresponse()
                finally:
                    conn.close()

    def test_render_frame_js_error_propagates_cleanly(self):
        html = """<!doctype html>
<html><body><script>
  window.renderFrame = () => { throw new Error("boom in renderFrame"); };
</script></body></html>
"""
        with tempfile.TemporaryDirectory() as tmp:
            scene_path = Path(tmp) / "broken.html"
            scene_path.write_text(html, encoding="utf-8")
            with open_html(scene_path, 64, 64, 30.0) as scene:
                with self.assertRaisesRegex(RuntimeError, "boom in renderFrame"):
                    scene(0, 0.0)

    def test_orbit_example_renders_deterministically_out_of_order(self):
        self.assertTrue(ORBIT_EXAMPLE.is_file(), f"missing example: {ORBIT_EXAMPLE}")
        with open_html(ORBIT_EXAMPLE, 640, 360, 30.0) as scene:
            f_20_a = scene(60, 2.0)
            f_00 = scene(0, 0.0)
            f_10 = scene(30, 1.0)
            f_20_b = scene(60, 2.0)

        for frame in (f_00, f_10, f_20_a):
            self.assertEqual(frame.shape, (360, 640, 4))
            self.assertEqual(frame.dtype, np.uint8)
            # Non-blank richly shaded scene
            self.assertGreater(float(frame[:, :, :3].std()), 15.0)

        # Out-of-order exact match and clear motion across timestamps
        self.assertTrue(np.array_equal(f_20_a, f_20_b))
        self.assertGreater(np.abs(f_00.astype(np.int16) - f_10.astype(np.int16)).mean(), 0.25)
        self.assertGreater(np.abs(f_10.astype(np.int16) - f_20_a.astype(np.int16)).mean(), 0.25)


if __name__ == "__main__":
    unittest.main()
