"""Real stdio MCP handshake and tool invocation tests for stillloom_video.mcp_server."""

from __future__ import annotations

import asyncio
import base64
import importlib.util
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import types
import unittest
from unittest import mock

import cv2
import numpy as np

import stillloom_video.mcp_server as mcp_server

HAS_MCP = importlib.util.find_spec("mcp") is not None


class McpModuleSmokeTest(unittest.TestCase):
    def test_module_exposes_entrypoint_and_server_factory(self):
        self.assertTrue(callable(mcp_server.main))
        self.assertTrue(callable(mcp_server.create_server))
        self.assertEqual(mcp_server.HAS_MCP, HAS_MCP)

    def test_missing_mcp_dependency_reports_clear_error(self):
        stderr = io.StringIO()
        with mock.patch.object(mcp_server, "HAS_MCP", False), mock.patch.object(sys, "stderr", stderr):
            code = mcp_server.main([])
        self.assertEqual(code, 1)
        payload = json.loads(stderr.getvalue())
        self.assertIn("stillloom-video[mcp]", payload["error"])


@unittest.skipUnless(HAS_MCP, "optional mcp SDK is not installed")
class McpStdioIntegrationTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.source = self.root / "recording.mp4"
        subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-f",
                "lavfi",
                "-i",
                "testsrc2=size=320x180:rate=24:duration=1",
                "-f",
                "lavfi",
                "-i",
                "sine=frequency=440:duration=1",
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-c:a",
                "aac",
                "-y",
                str(self.source),
            ],
            check=True,
        )
        self.project_path = self.root / "edit.json"
        self.project_path.write_text(
            json.dumps(
                {
                    "version": 1,
                    "source": "recording.mp4",
                    "canvas": {"width": 320, "height": 180, "fps": 30, "padding": 0.1},
                    "flyIn": {"duration": 0.3},
                    "zooms": [{"start": 0.3, "end": 1, "scale": 1.3, "center": [0.4, 0.6]}],
                    "spotlights": [{"start": 0.4, "end": 1, "rect": [0.2, 0.4, 0.2, 0.3]}],
                }
            ),
            encoding="utf-8",
        )

    def test_stdio_handshake_list_and_invoke_tools(self):
        asyncio.run(self._exercise_stdio_session())

    async def _exercise_stdio_session(self):
        from mcp import ClientSession, StdioServerParameters
        from mcp.client.stdio import stdio_client

        params = StdioServerParameters(
            command=sys.executable,
            args=["-m", "stillloom_video.mcp_server"],
            cwd=str(self.root),
        )

        async with stdio_client(params) as (read_stream, write_stream):
            async with ClientSession(read_stream, write_stream) as session:
                init_result = await session.initialize()
                self.assertEqual(init_result.serverInfo.name, "stillloom-video")

                tools_result = await session.list_tools()
                tool_map = {tool.name: tool for tool in tools_result.tools}
                expected_tools = {
                    "probe",
                    "check",
                    "storyboard",
                    "frame",
                    "render",
                    "capture",
                    "assemble",
                    "track_target",
                    "select_cues",
                    "embed_captions",
                    "embed_chapters",
                    "sync_cameras",
                }
                self.assertTrue(expected_tools.issubset(tool_map))
                self.assertIn("scenario", tool_map["capture"].inputSchema["properties"])
                self.assertIn("output_dir", tool_map["capture"].inputSchema["properties"])
                self.assertIn("sequence", tool_map["assemble"].inputSchema["properties"])
                self.assertIn("output", tool_map["assemble"].inputSchema["properties"])

                catalog = await session.call_tool("start", {})
                self.assertIn("effect", json.loads(self._first_text(catalog))["workflows"])
                workspace = str(self.root / "first edit")
                starter = await session.call_tool("start", {"starter": "effect", "output": workspace})
                next_call = json.loads(self._first_text(starter))["mcp"]
                result = await session.call_tool(next_call["name"], next_call["arguments"])
                self.assertFalse(result.isError, result)
                self.assertTrue((Path(workspace) / "render" / "wipe.mp4").is_file())
                collision = await session.call_tool("start", {"starter": "effect", "output": workspace})
                self.assertTrue(collision.isError)
                self.assertTrue((Path(workspace) / "render" / "wipe.mp4").is_file())

                # 1. probe
                probe_res = await session.call_tool("probe", {"source": str(self.source)})
                self.assertFalse(probe_res.isError, probe_res)
                probe_data = json.loads(self._first_text(probe_res))
                self.assertEqual(probe_data["width"], 320)
                self.assertEqual(probe_data["height"], 180)
                self.assertTrue(probe_data["has_audio"])
                self.assertAlmostEqual(probe_data["duration"], 1.0, delta=0.1)

                # 2. check
                check_res = await session.call_tool("check", {"project": str(self.project_path)})
                self.assertFalse(check_res.isError, check_res)
                check_data = json.loads(self._first_text(check_res))
                self.assertTrue(check_data["valid"])
                self.assertEqual(check_data["media"]["width"], 320)

                # 3. storyboard (returns JSON metadata + real PNG image content)
                board_path = self.root / "board.png"
                board_res = await session.call_tool(
                    "storyboard",
                    {"source": str(self.source), "output": str(board_path), "samples": 3},
                )
                self.assertFalse(board_res.isError, board_res)
                board_meta = json.loads(self._first_text(board_res))
                self.assertEqual(len(board_meta["samples"]), 3)
                board_image = self._first_image(board_res)
                self.assertEqual(board_image.mimeType, "image/png")
                board_bytes = base64.b64decode(board_image.data)
                self.assertTrue(board_bytes.startswith(b"\x89PNG\r\n\x1a\n"))
                self.assertEqual(board_bytes, board_path.read_bytes())

                # 3b. storyboard without output path (ephemeral preview)
                ephemeral_board_res = await session.call_tool(
                    "storyboard",
                    {"source": str(self.source), "samples": 2},
                )
                self.assertFalse(ephemeral_board_res.isError, ephemeral_board_res)
                ephemeral_board_meta = json.loads(self._first_text(ephemeral_board_res))
                self.assertEqual(len(ephemeral_board_meta["samples"]), 2)
                self.assertNotIn("output", ephemeral_board_meta)
                ephemeral_board_image = self._first_image(ephemeral_board_res)
                self.assertEqual(ephemeral_board_image.mimeType, "image/png")
                self.assertTrue(
                    base64.b64decode(ephemeral_board_image.data).startswith(b"\x89PNG\r\n\x1a\n")
                )

                # 4. frame (ephemeral preview returns real PNG image content without requiring output path)
                frame_res = await session.call_tool(
                    "frame",
                    {"project": str(self.project_path), "at": 0.5},
                )
                self.assertFalse(frame_res.isError, frame_res)
                frame_meta = json.loads(self._first_text(frame_res))
                self.assertEqual(frame_meta["format"], "png")
                self.assertEqual(frame_meta["width"], 320)
                self.assertEqual(frame_meta["height"], 180)
                self.assertEqual(frame_meta["frame"], 15)
                self.assertNotIn("output", frame_meta)

                frame_image = self._first_image(frame_res)
                self.assertEqual(frame_image.mimeType, "image/png")
                frame_bytes = base64.b64decode(frame_image.data)
                self.assertTrue(frame_bytes.startswith(b"\x89PNG\r\n\x1a\n"))
                decoded = cv2.imdecode(np.frombuffer(frame_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
                self.assertIsNotNone(decoded)
                self.assertEqual(decoded.shape, (180, 320, 3))

                # 5. frame with source=True and explicit output path
                source_png = self.root / "source.png"
                src_frame_res = await session.call_tool(
                    "frame",
                    {
                        "project": str(self.project_path),
                        "at": 0.0,
                        "source": True,
                        "output": str(source_png),
                    },
                )
                self.assertFalse(src_frame_res.isError, src_frame_res)
                src_image = self._first_image(src_frame_res)
                self.assertEqual(base64.b64decode(src_image.data), source_png.read_bytes())

                # 6. render
                out_mp4 = self.root / "demo.mp4"
                render_res = await session.call_tool(
                    "render",
                    {"project": str(self.project_path), "output": str(out_mp4)},
                )
                self.assertFalse(render_res.isError, render_res)
                render_meta = json.loads(self._first_text(render_res))
                self.assertEqual(render_meta["format"], "mp4")
                self.assertEqual(render_meta["frames"], 30)
                self.assertTrue(render_meta["has_audio"])
                self.assertTrue(out_mp4.is_file())
                self.assertGreater(out_mp4.stat().st_size, 0)

                # 7. Error handling keeps the stdio session alive
                bad_res = await session.call_tool(
                    "frame",
                    {"project": str(self.project_path), "at": 99.0},
                )
                self.assertTrue(bad_res.isError)
                still_alive = await session.call_tool("probe", {"source": str(self.source)})
                self.assertFalse(still_alive.isError)

    def test_capture_and_assemble_delegate_to_package_functions(self):
        asyncio.run(self._exercise_capture_and_assemble_delegation())

    async def _exercise_capture_and_assemble_delegation(self):
        server = mcp_server.create_server()
        captured_calls: list[tuple[Path, Path]] = []
        assembled_calls: list[tuple[Path, Path]] = []

        fake_capture = types.ModuleType("stillloom_video.capture")

        def _fake_capture(scenario: Path, output_dir: Path) -> dict:
            captured_calls.append((scenario, output_dir))
            return {"project": str(output_dir / "project.json"), "scenario": str(scenario)}

        fake_capture.capture = _fake_capture  # type: ignore[attr-defined]

        fake_sequence = types.ModuleType("stillloom_video.sequence")

        def _fake_assemble(sequence: Path, output: Path) -> dict:
            assembled_calls.append((sequence, output))
            return {"output": str(output), "sequence": str(sequence)}

        fake_sequence.assemble = _fake_assemble  # type: ignore[attr-defined]

        scenario_path = self.root / "scenario.json"
        take_dir = self.root / "take"
        sequence_path = self.root / "sequence.json"
        movie_path = self.root / "launch.mp4"

        with mock.patch.dict(
            sys.modules,
            {
                "stillloom_video.capture": fake_capture,
                "stillloom_video.sequence": fake_sequence,
            },
        ):
            cap_res = await server.call_tool(
                "capture",
                {"scenario": str(scenario_path), "output_dir": str(take_dir)},
            )
            asm_res = await server.call_tool(
                "assemble",
                {"sequence": str(sequence_path), "output": str(movie_path)},
            )

        self.assertEqual(captured_calls, [(scenario_path, take_dir)])
        self.assertEqual(assembled_calls, [(sequence_path, movie_path)])
        cap_payload = self._extract_structured_or_text(cap_res)
        asm_payload = self._extract_structured_or_text(asm_res)
        self.assertEqual(cap_payload["project"], str(take_dir / "project.json"))
        self.assertEqual(asm_payload["output"], str(movie_path))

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

    @staticmethod
    def _extract_structured_or_text(result) -> dict:
        if isinstance(result, tuple) and len(result) == 2 and isinstance(result[1], dict):
            return result[1]
        if isinstance(result, dict):
            return result
        for block in result:
            if getattr(block, "type", None) == "text":
                return json.loads(block.text)
        raise AssertionError(f"unexpected call_tool return value: {result!r}")


if __name__ == "__main__":
    unittest.main()
