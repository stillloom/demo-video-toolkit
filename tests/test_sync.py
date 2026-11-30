"""Tests for manual shared-cue camera angle synchronization."""

from __future__ import annotations

import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import cv2
import numpy as np

from stillloom_video.recipe import operations, plan_recipe, run_recipe
from stillloom_video.sequence import assemble, load_sequence
from stillloom_video.sync import sync_cameras


def _run_ffmpeg(*args: str) -> None:
    subprocess.run(
        ["ffmpeg", "-nostdin", "-hide_banner", "-v", "error", "-y", *args],
        stdin=subprocess.DEVNULL,
        check=True,
    )


def _make_two_phase_clip(
    path: Path,
    *,
    color_before: str,
    color_after: str,
    before_dur: float,
    after_dur: float,
    size: str = "320x180",
    fps: int = 30,
    audio_freq: float | None = None,
) -> Path:
    total = before_dur + after_dur
    cmd = [
        "-f", "lavfi", "-i", f"color=c={color_before}:size={size}:rate={fps}:duration={before_dur}",
        "-f", "lavfi", "-i", f"color=c={color_after}:size={size}:rate={fps}:duration={after_dur}",
    ]
    filter_parts = ["[0:v][1:v]concat=n=2:v=1:a=0[v]"]
    maps = ["-map", "[v]"]
    if audio_freq is not None:
        cmd.extend(["-f", "lavfi", "-i", f"sine=frequency={audio_freq}:sample_rate=48000:duration={total}"])
        maps.extend(["-map", "2:a"])
    cmd.extend(["-filter_complex", ";".join(filter_parts), *maps, "-c:v", "libx264", "-pix_fmt", "yuv420p"])
    if audio_freq is not None:
        cmd.extend(["-c:a", "aac", "-b:a", "128k"])
    else:
        cmd.append("-an")
    cmd.append(str(path))
    _run_ffmpeg(*cmd)
    return path


def _make_solid_clip(
    path: Path,
    *,
    color: str,
    duration: float,
    size: str = "320x180",
    fps: int = 30,
    audio_freq: float | None = None,
) -> Path:
    cmd = ["-f", "lavfi", "-i", f"color=c={color}:size={size}:rate={fps}:duration={duration}"]
    if audio_freq is not None:
        cmd.extend(["-f", "lavfi", "-i", f"sine=frequency={audio_freq}:sample_rate=48000:duration={duration}"])
    cmd.extend(["-c:v", "libx264", "-pix_fmt", "yuv420p"])
    if audio_freq is not None:
        cmd.extend(["-c:a", "aac", "-b:a", "128k"])
    else:
        cmd.append("-an")
    cmd.append(str(path))
    _run_ffmpeg(*cmd)
    return path


def _sample_bgr(path: Path, seconds: float) -> tuple[int, int, int]:
    cap = cv2.VideoCapture(str(path))
    try:
        cap.set(cv2.CAP_PROP_POS_MSEC, seconds * 1000.0)
        ok, frame = cap.read()
    finally:
        cap.release()
    if not ok:
        raise AssertionError(f"could not read frame at {seconds}s from {path}")
    h, w = frame.shape[:2]
    b, g, r = frame[h // 2, w // 2]
    return int(b), int(g), int(r)


def _decode_pcm(path: Path, sample_rate: int = 48000) -> np.ndarray:
    raw = subprocess.check_output(
        [
            "ffmpeg", "-nostdin", "-hide_banner", "-v", "error",
            "-i", str(path), "-vn", "-ac", "1", "-ar", str(sample_rate),
            "-f", "f32le", "pipe:1",
        ],
        stdin=subprocess.DEVNULL,
    )
    return np.frombuffer(raw, dtype=np.float32)


def _rms_window(pcm: np.ndarray, start_s: float, end_s: float, sample_rate: int = 48000) -> float:
    i0 = max(0, int(round(start_s * sample_rate)))
    i1 = min(len(pcm), int(round(end_s * sample_rate)))
    segment = pcm[i0:i1]
    return float(np.sqrt(np.mean(segment * segment))) if len(segment) else 0.0


class SyncCamerasTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._shared_dir = tempfile.TemporaryDirectory()
        root = Path(cls._shared_dir.name)
        # Wide starts at world T=0, cue (color flip) at T=2.0 -> wide t=2.0, duration=4.0, has audio.
        cls.wide = _make_two_phase_clip(
            root / "wide.mp4",
            color_before="#2040d0",  # blue
            color_after="#20c040",   # green
            before_dur=2.0,
            after_dur=2.0,
            size="320x180",
            fps=30,
            audio_freq=440.0,
        )
        # Detail starts at world T=1.0, cue (color flip) at T=2.0 -> detail t=1.0, duration=3.0, silent.
        cls.detail = _make_two_phase_clip(
            root / "detail.mp4",
            color_before="#d02020",  # red
            color_after="#e0d020",   # yellow
            before_dur=1.0,
            after_dur=2.0,
            size="240x136",
            fps=30,
            audio_freq=None,
        )
        # Third angle starts at world T=-0.5, cue at t=2.5, ends at world T=3.5 (duration=4.0).
        cls.side = _make_solid_clip(
            root / "side.mp4",
            color="#9020c0",  # purple
            duration=4.0,
            size="320x180",
            fps=30,
            audio_freq=None,
        )

    @classmethod
    def tearDownClass(cls) -> None:
        cls._shared_dir.cleanup()

    def setUp(self) -> None:
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.output = self.root / "angles.json"

    def test_sync_and_assemble_pixel_and_audio_alignment(self) -> None:
        result = sync_cameras(
            cameras=[
                {"name": "wide", "source": self.wide, "cue": 2.0},
                {"name": "detail", "source": self.detail, "cue": 1.0},
            ],
            output=self.output,
            switches=[
                {"camera": "detail", "at": 0.5},
                {"camera": "wide", "at": 2.0},
            ],
        )

        # Common overlap is 3.0s: 1.0s before cue + 2.0s after cue.
        self.assertAlmostEqual(result["overlap"]["duration"], 3.0, places=3)
        self.assertAlmostEqual(result["overlap"]["cue_at"], 1.0, places=3)
        self.assertEqual([s["camera"] for s in result["scenes"]], ["wide", "detail", "wide"])
        self.assertEqual(
            [(s["trimStart"], s["trimEnd"]) for s in result["scenes"]],
            [(1.0, 1.5), (0.5, 2.0), (3.0, 4.0)],
        )

        # Output JSON uses relative paths and passes sequence validation.
        doc = json.loads(self.output.read_text("utf-8"))
        for scene in doc["scenes"]:
            self.assertFalse(Path(scene["file"]).is_absolute())
        load_sequence(self.output)

        # Assemble and verify colors at every phase of the 3.0s movie.
        movie = self.root / "follow-audio.mp4"
        assembled = assemble(self.output, movie)
        self.assertAlmostEqual(assembled["duration"], 3.0, delta=0.05)

        # [0.0, 0.5): wide before cue -> blue (high B, low R/G)
        b, g, r = _sample_bgr(movie, 0.25)
        self.assertGreater(b, 150)
        self.assertLess(r, 80)
        # [0.5, 1.0): detail before cue -> red (high R, low B/G)
        b, g, r = _sample_bgr(movie, 0.75)
        self.assertGreater(r, 150)
        self.assertLess(b, 80)
        # [1.0, 2.0): detail after cue -> yellow (high R and G, low B)
        b, g, r = _sample_bgr(movie, 1.5)
        self.assertGreater(r, 150)
        self.assertGreater(g, 150)
        self.assertLess(b, 80)
        # [2.0, 3.0): wide after cue -> green (high G, low R/B)
        b, g, r = _sample_bgr(movie, 2.5)
        self.assertGreater(g, 150)
        self.assertLess(r, 80)
        self.assertLess(b, 80)

        # Default follow-camera audio: loud during wide (~0.088 RMS for lavfi sine), silent during detail.
        pcm = _decode_pcm(movie)
        self.assertGreater(_rms_window(pcm, 0.1, 0.4), 0.05)
        self.assertLess(_rms_window(pcm, 0.7, 1.8), 0.005)
        self.assertGreater(_rms_window(pcm, 2.2, 2.8), 0.05)

    def test_continuous_master_audio_across_silent_angle_switch(self) -> None:
        result = sync_cameras(
            cameras=[
                {"name": "wide", "source": self.wide, "cue": 2.0},
                {"name": "detail", "source": self.detail, "cue": 1.0},
            ],
            output=self.output,
            switches=[
                {"camera": "wide", "at": 0.0},
                {"camera": "detail", "at": 0.5},
                {"camera": "wide", "at": 2.0},
            ],
            audio="wide",
        )
        self.assertEqual(result["audio"], "wide")
        doc = json.loads(self.output.read_text("utf-8"))
        self.assertTrue(all(scene["gain"] == 0 for scene in doc["scenes"]))
        self.assertEqual(doc["audio"]["narration"]["trimStart"], 1.0)
        self.assertAlmostEqual(doc["audio"]["narration"]["trimEnd"], 4.0, delta=0.05)

        movie = self.root / "master-audio.mp4"
        assembled = assemble(self.output, movie)
        self.assertTrue(assembled["has_audio"])
        pcm = _decode_pcm(movie)
        # Continuous 440 Hz tone stays audible even while silent detail camera is shown.
        self.assertGreater(_rms_window(pcm, 0.1, 0.4), 0.05)
        self.assertGreater(_rms_window(pcm, 0.7, 1.8), 0.05)
        self.assertGreater(_rms_window(pcm, 2.2, 2.8), 0.05)

    def test_master_audio_preserves_delayed_stream_start(self) -> None:
        delayed = self.root / "late.mp4"
        _run_ffmpeg("-i", str(self.wide), "-itsoffset", "1", "-i", str(self.wide),
                    "-map", "0:v", "-map", "1:a", "-c", "copy", str(delayed))
        sync_cameras(
            cameras=[{"name": "wide", "source": delayed, "cue": 1},
                     {"name": "detail", "source": self.detail, "cue": 1}],
            output=self.output, audio="wide", switches=[{"camera": "detail", "at": 0.5}],
        )
        movie = self.root / "late-edit.mp4"
        assemble(self.output, movie)
        pcm = _decode_pcm(movie)
        self.assertLess(_rms_window(pcm, 0.2, 0.8), 0.005)
        self.assertGreater(_rms_window(pcm, 1.2, 1.8), 0.05)

    def test_fractional_switches_stay_on_one_frame_clock(self) -> None:
        sync_cameras(
            cameras=[{"name": "wide", "source": self.wide, "cue": 2},
                     {"name": "detail", "source": self.detail, "cue": 1}],
            output=self.output,
            switches=[{"camera": camera, "at": at} for camera, at in
                      [("detail", 0.046), ("wide", 0.092), ("detail", 0.138), ("wide", 0.184)]],
            end=0.24,
        )
        movie = assemble(self.output, self.root / "switches.mp4")
        self.assertEqual([scene["frames"] for scene in movie["scenes"]], [1, 2, 1, 2, 1])

    def test_three_cameras_window_slicing_and_default_switches(self) -> None:
        # wide: cue 2.0, dur 4.0 -> [-2.0, +2.0]
        # detail: cue 1.0, dur 3.0 -> [-1.0, +2.0]
        # side: cue 2.5, dur 4.0 -> [-2.5, +1.5]
        # Common overlap: before_cue=1.0, after_cue=1.5 -> duration=2.5, cue_at=1.0
        default_out = self.root / "default.json"
        default_res = sync_cameras(
            cameras=[
                {"name": "wide", "source": self.wide, "cue": 2.0},
                {"name": "detail", "source": self.detail, "cue": 1.0},
                {"name": "side", "source": self.side, "cue": 2.5},
            ],
            output=default_out,
        )
        self.assertAlmostEqual(default_res["overlap"]["before_cue"], 1.0, places=3)
        self.assertAlmostEqual(default_res["overlap"]["after_cue"], 1.5, places=3)
        self.assertAlmostEqual(default_res["overlap"]["duration"], 2.5, places=3)
        self.assertEqual(len(default_res["scenes"]), 1)
        self.assertEqual(default_res["scenes"][0]["camera"], "wide")
        self.assertEqual((default_res["scenes"][0]["trimStart"], default_res["scenes"][0]["trimEnd"]), (1.0, 3.5))

        # Slice window [0.5, 2.0] across all three cameras with custom scene names.
        sliced = sync_cameras(
            cameras=[
                {"name": "wide", "source": self.wide, "cue": 2.0},
                {"name": "detail", "source": self.detail, "cue": 1.0, "fit": "cover"},
                {"name": "side", "source": self.side, "cue": 2.5},
            ],
            output=self.output,
            switches=[
                {"camera": "wide", "at": 0.5, "name": "opening"},
                {"camera": "detail", "at": 1.0, "name": "cue-closeup"},
                {"camera": "side", "at": 1.5, "name": "side-reaction"},
            ],
            start=0.5,
            end=2.0,
            width=320,
            height=180,
            fps=30,
            fit="contain",
            background="#101820",
        )
        self.assertEqual(sliced["window"], {"start": 0.5, "end": 2.0, "duration": 1.5})
        self.assertEqual([s["name"] for s in sliced["scenes"]], ["opening", "cue-closeup", "side-reaction"])
        self.assertEqual(
            [(s["trimStart"], s["trimEnd"]) for s in sliced["scenes"]],
            [(1.5, 2.0), (1.0, 1.5), (3.0, 3.5)],
        )
        self.assertEqual(
            [(s["timelineStart"], s["timelineEnd"]) for s in sliced["scenes"]],
            [(0.0, 0.5), (0.5, 1.0), (1.0, 1.5)],
        )
        doc = json.loads(self.output.read_text("utf-8"))
        self.assertEqual(doc["canvas"]["background"], "#101820")
        self.assertEqual(doc["scenes"][1]["fit"], "cover")

        movie = self.root / "three-cam.mp4"
        assembled = assemble(self.output, movie)
        self.assertAlmostEqual(assembled["duration"], 1.5, delta=0.05)

    def test_project_and_video_camera_mix(self) -> None:
        proj = self.root / "directed-wide.json"
        proj.write_text(
            json.dumps(
                {
                    "version": 1,
                    "source": str(self.wide),
                    "canvas": {"width": 320, "height": 180, "fps": 30},
                }
            ),
            encoding="utf-8",
        )
        res = sync_cameras(
            cameras=[
                {"name": "directed", "source": proj, "cue": 2.0},
                {"name": "detail", "source": self.detail, "cue": 1.0},
            ],
            output=self.output,
            switches=[{"camera": "directed", "at": 0.0}, {"camera": "detail", "at": 1.0}],
            audio="directed",
        )
        self.assertEqual(res["cameras"][0]["sourceType"], "project")
        doc = json.loads(self.output.read_text("utf-8"))
        self.assertIn("project", doc["scenes"][0])
        self.assertIn("file", doc["scenes"][1])
        movie = self.root / "mixed.mp4"
        assembled = assemble(self.output, movie)
        self.assertAlmostEqual(assembled["duration"], 3.0, delta=0.05)
        self.assertTrue(assembled["has_audio"])

    def test_cli_sync_cameras_and_special_filename_chars(self) -> None:
        special = self.root / "cam@1=take.mp4"
        special.symlink_to(self.detail)
        completed = subprocess.run(
            [
                sys.executable, "-m", "stillloom_video", "sync-cameras",
                "--camera", f"wide={self.wide}@2.0",
                "--camera", f"detail={special}@1.0",
                "--switch", "detail@0.5",
                "--switch", "wide@2.0",
                "--audio", "wide",
                "-o", str(self.output),
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        payload = json.loads(completed.stdout)
        self.assertEqual(payload["audio"], "wide")
        self.assertEqual([s["camera"] for s in payload["scenes"]], ["wide", "detail", "wide"])

        # Malformed CLI camera spec fails with JSON error on stderr and preserves existing file.
        saved = self.output.read_text("utf-8")
        bad = subprocess.run(
            [
                sys.executable, "-m", "stillloom_video", "sync-cameras",
                "--camera", "wide=missing_at_cue.mp4",
                "--camera", f"detail={self.detail}@1.0",
                "-o", str(self.output),
            ],
            capture_output=True,
            text=True,
        )
        self.assertEqual(bad.returncode, 1)
        self.assertIn("error", json.loads(bad.stderr))
        self.assertEqual(self.output.read_text("utf-8"), saved)

    def test_recipe_integration_sync_then_assemble(self) -> None:
        ops = operations()
        self.assertIn("sync-cameras", ops)
        self.assertIn("cameras", ops["sync-cameras"]["args"])
        self.assertIn("switches", ops["sync-cameras"]["args"])

        recipe_path = self.root / "multicam.recipe.json"
        recipe_path.write_text(
            json.dumps(
                {
                    "version": 1,
                    "inputs": {
                        "wide": str(self.wide),
                        "detail": str(self.detail),
                    },
                    "steps": [
                        {
                            "id": "angles",
                            "op": "sync-cameras",
                            "args": {
                                "cameras": [
                                    {"name": "wide", "source": {"ref": "wide"}, "cue": 2.0},
                                    {"name": "detail", "source": {"ref": "detail"}, "cue": 1.0},
                                ],
                                "switches": [
                                    {"camera": "wide", "at": 0.0},
                                    {"camera": "detail", "at": 0.5},
                                    {"camera": "wide", "at": 2.0},
                                ],
                                "audio": "wide",
                            },
                            "out": "angles.json",
                        },
                        {
                            "id": "movie",
                            "op": "assemble",
                            "args": {"sequence": {"ref": "angles"}},
                            "out": "movie.mp4",
                        },
                    ],
                }
            ),
            encoding="utf-8",
        )
        plan = plan_recipe(recipe_path)
        self.assertEqual(len(plan["steps"]), 2)

        bundle = self.root / "out-bundle"
        report = run_recipe(recipe_path, bundle)
        self.assertEqual(len(report["artifacts"]), 2)
        self.assertTrue((bundle / "angles.json").is_file())
        self.assertTrue((bundle / "movie.mp4").is_file())
        b, g, r = _sample_bgr(bundle / "movie.mp4", 1.5)
        self.assertGreater(r, 150)
        self.assertGreater(g, 150)
        self.assertLess(b, 80)

    def test_validation_errors_preserve_existing_output(self) -> None:
        self.output.write_text("existing edit", encoding="utf-8")
        base_cams = [
            {"name": "wide", "source": self.wide, "cue": 2.0},
            {"name": "detail", "source": self.detail, "cue": 1.0},
        ]

        invalid_cases = [
            # Fewer than 2 cameras
            dict(cameras=[base_cams[0]]),
            # Duplicate camera names
            dict(cameras=[base_cams[0], {"name": "wide", "source": self.detail, "cue": 1.0}]),
            # Unknown camera key
            dict(cameras=[{**base_cams[0], "bogus": 1}, base_cams[1]]),
            # Bool / NaN / negative / out-of-range cue
            dict(cameras=[{**base_cams[0], "cue": True}, base_cams[1]]),
            dict(cameras=[{**base_cams[0], "cue": math.nan}, base_cams[1]]),
            dict(cameras=[{**base_cams[0], "cue": -0.1}, base_cams[1]]),
            dict(cameras=[{**base_cams[0], "cue": 99.0}, base_cams[1]]),
            # Zero common overlap (wide cue at 0, detail cue at end=3.0)
            dict(cameras=[{**base_cams[0], "cue": 0.0}, {**base_cams[1], "cue": 3.0}]),
            # Empty switches list
            dict(cameras=base_cams, switches=[]),
            # Unknown switch camera
            dict(cameras=base_cams, switches=[{"camera": "ghost", "at": 0.5}]),
            # Out-of-window switch times
            dict(cameras=base_cams, switches=[{"camera": "detail", "at": -0.1}]),
            dict(cameras=base_cams, switches=[{"camera": "detail", "at": 3.0}]),
            # Non-increasing switch times
            dict(cameras=base_cams, switches=[{"camera": "detail", "at": 1.5}, {"camera": "wide", "at": 1.0}]),
            # Duplicate consecutive camera
            dict(cameras=base_cams, switches=[{"camera": "wide", "at": 0.0}, {"camera": "wide", "at": 1.0}]),
            # Implicit opening camera repeated on first switch at > start
            dict(cameras=base_cams, switches=[{"camera": "wide", "at": 1.0}]),
            # Sub-frame segment duration (< 1/30s)
            dict(cameras=base_cams, switches=[{"camera": "wide", "at": 0.0}, {"camera": "detail", "at": 0.01}]),
            # Duplicate custom scene names
            dict(cameras=base_cams, switches=[
                {"camera": "wide", "at": 0.0, "name": "same"},
                {"camera": "detail", "at": 1.0, "name": "same"},
            ]),
            # Invalid window bounds
            dict(cameras=base_cams, start=3.0),
            dict(cameras=base_cams, start=1.5, end=1.0),
            dict(cameras=base_cams, end=5.0),
            # Audio camera unknown or silent
            dict(cameras=base_cams, audio="missing"),
            dict(cameras=base_cams, audio="detail"),
        ]

        for idx, kwargs in enumerate(invalid_cases):
            with self.subTest(case=idx, kwargs=kwargs), self.assertRaises(ValueError):
                sync_cameras(output=self.output, **kwargs)
            self.assertEqual(self.output.read_text("utf-8"), "existing edit")

        # Non-JSON output extension rejected.
        with self.assertRaises(ValueError):
            sync_cameras(cameras=base_cams, output=self.root / "angles.mp4")

    def test_output_cannot_alias_camera_or_project_source(self) -> None:
        proj = self.root / "cam.json"
        proj.write_text(
            json.dumps({"version": 1, "source": str(self.wide), "canvas": {"width": 320, "height": 180, "fps": 30}}),
            encoding="utf-8",
        )
        original = proj.read_bytes()

        # Direct overwrite of project file rejected.
        with self.assertRaises(ValueError):
            sync_cameras(
                cameras=[
                    {"name": "directed", "source": proj, "cue": 2.0},
                    {"name": "detail", "source": self.detail, "cue": 1.0},
                ],
                output=proj,
            )
        self.assertEqual(proj.read_bytes(), original)

        # Symlink alias to project file rejected.
        alias = self.root / "alias.json"
        alias.symlink_to(proj)
        with self.assertRaises(ValueError):
            sync_cameras(
                cameras=[
                    {"name": "directed", "source": proj, "cue": 2.0},
                    {"name": "detail", "source": self.detail, "cue": 1.0},
                ],
                output=alias,
            )
        self.assertTrue(alias.is_symlink())
        self.assertEqual(proj.read_bytes(), original)

    def test_mcp_tool_invocation(self) -> None:
        import asyncio
        import stillloom_video.mcp_server as mcp_server

        if not mcp_server.HAS_MCP:
            self.skipTest("optional mcp SDK is not installed")

        async def _call() -> dict:
            server = mcp_server.create_server()
            res = await server.call_tool(
                "sync_cameras",
                {
                    "cameras": [
                        {"name": "wide", "source": str(self.wide), "cue": 2.0},
                        {"name": "detail", "source": str(self.detail), "cue": 1.0},
                    ],
                    "output": str(self.output),
                    "switches": [{"camera": "detail", "at": 0.5}],
                },
            )
            if isinstance(res, tuple) and len(res) == 2 and isinstance(res[1], dict):
                return res[1]
            for block in res:
                if getattr(block, "type", None) == "text":
                    return json.loads(block.text)
            raise AssertionError(f"unexpected MCP result: {res!r}")

        payload = asyncio.run(_call())
        self.assertEqual([s["camera"] for s in payload["scenes"]], ["wide", "detail"])
        self.assertTrue(self.output.is_file())


if __name__ == "__main__":
    unittest.main()
