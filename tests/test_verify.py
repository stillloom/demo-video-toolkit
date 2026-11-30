"""Positive and negative controls for rendered pixel and structural verification."""

import json
from pathlib import Path
import subprocess
import tempfile
import unittest

from stillloom_video.media import render
from stillloom_video.project import load_project
from stillloom_video.verify import MAX_MAE, MIN_LUMA_PSNR, MIN_SSIM, verify


def _ffmpeg(*args: str) -> None:
    subprocess.run(
        ["ffmpeg", "-nostdin", "-hide_banner", "-v", "error", "-y", *args],
        check=True,
    )


class VerifyTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._tmpdir = tempfile.TemporaryDirectory()
        cls.root = Path(cls._tmpdir.name)

        # Synthetic 1.0s 24fps source WITH audio.
        cls.source_av = cls.root / "recording_av.mp4"
        _ffmpeg(
            "-f", "lavfi", "-i", "testsrc2=size=320x180:rate=24:duration=1",
            "-f", "lavfi", "-i", "sine=frequency=440:duration=1",
            "-c:v", "libx264", "-pix_fmt", "yuv420p",
            "-c:a", "aac",
            str(cls.source_av),
        )

        # Synthetic 1.0s 24fps source WITHOUT audio.
        cls.source_silent = cls.root / "recording_silent.mp4"
        _ffmpeg(
            "-f", "lavfi", "-i", "testsrc2=size=320x180:rate=24:duration=1",
            "-c:v", "libx264", "-pix_fmt", "yuv420p",
            "-an",
            str(cls.source_silent),
        )

        cls.project_data = {
            "version": 1,
            "source": "recording_av.mp4",
            "canvas": {
                "width": 320,
                "height": 180,
                "fps": 30,
                "padding": 0.1,
                "radius": 12,
                "background": ["#14283d", "#86aaa9"],
            },
            "flyIn": {"start": 0.0, "duration": 0.3, "from": "left", "tilt": 24.0},
            "zooms": [
                {"start": 0.3, "end": 0.9, "scale": 1.35, "center": [0.4, 0.6], "ease": 0.15}
            ],
            "spotlights": [
                {"start": 0.4, "end": 0.95, "rect": [0.2, 0.4, 0.25, 0.3], "dim": 0.65, "ease": 0.15}
            ],
        }
        cls.project_path = cls.root / "edit_av.json"
        cls.project_path.write_text(json.dumps(cls.project_data), encoding="utf-8")

        cls.movie_av = cls.root / "out_av.mp4"
        render(load_project(cls.project_path), cls.movie_av)

        cls.project_silent_data = {
            **cls.project_data,
            "source": "recording_silent.mp4",
        }
        cls.project_silent_path = cls.root / "edit_silent.json"
        cls.project_silent_path.write_text(json.dumps(cls.project_silent_data), encoding="utf-8")

        cls.movie_silent = cls.root / "out_silent.mp4"
        render(load_project(cls.project_silent_path), cls.movie_silent)

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmpdir.cleanup()

    def _assert_valid_json(self, report: dict) -> None:
        encoded = json.dumps(report, allow_nan=False)
        decoded = json.loads(encoded)
        self.assertIsInstance(decoded, dict)
        self.assertIsInstance(decoded["passed"], bool)
        self.assertIn("checks", decoded)
        self.assertIn("frames", decoded)
        self.assertIn("failures", decoded)
        # Never claim semantic readability.
        self.assertIn("does not verify semantic readability", decoded["note"].lower())

    # ---- Positive controls ----

    def test_positive_rendered_movie_with_audio_and_effects(self) -> None:
        report = verify(self.project_path, self.movie_av, samples=5)
        self._assert_valid_json(report)

        self.assertTrue(report["passed"], report["failures"])
        self.assertEqual(report["failures"], [])
        for name, check in report["checks"].items():
            self.assertTrue(check["passed"], f"check {name} failed: {check}")

        self.assertEqual(report["checks"]["dimensions"]["actual"], [320, 180])
        self.assertEqual(report["checks"]["audio"]["expected_present"], True)
        self.assertEqual(report["checks"]["audio"]["actual_present"], True)
        self.assertEqual(len(report["frames"]), 5)

        all_reasons = {r for frame in report["frames"] for r in frame["reasons"]}
        self.assertIn("start", all_reasons)
        self.assertIn("end", all_reasons)
        # Effect boundaries/midpoints should be represented in the selected samples.
        self.assertTrue(
            any(r.startswith(("flyIn.", "zooms[", "spotlights[")) for r in all_reasons),
            f"expected effect timestamps in reasons, got {all_reasons}",
        )

        for frame in report["frames"]:
            self.assertTrue(frame["decoded"])
            self.assertTrue(frame["passed"], frame)
            self.assertLessEqual(frame["mae"], MAX_MAE)
            self.assertGreaterEqual(frame["luma_psnr"], MIN_LUMA_PSNR)
            self.assertGreaterEqual(frame["ssim"], MIN_SSIM)
            self.assertEqual(frame["failure_reasons"], [])

    def test_positive_silent_movie_and_bundled_example(self) -> None:
        report = verify(self.project_silent_path, self.movie_silent, samples=5)
        self._assert_valid_json(report)
        self.assertTrue(report["passed"], report["failures"])
        self.assertFalse(report["checks"]["audio"]["expected_present"])
        self.assertFalse(report["checks"]["audio"]["actual_present"])
        self.assertTrue(report["checks"]["audio"]["passed"])

        repo_root = Path(__file__).resolve().parent.parent
        example_project = repo_root / "examples" / "settings.json"
        example_movie = repo_root / "examples" / "settings-demo.mp4"
        if example_project.exists() and example_movie.exists():
            example_report = verify(example_project, example_movie, samples=6)
            self._assert_valid_json(example_report)
            self.assertTrue(example_report["passed"], example_report["failures"])
            self.assertEqual(len(example_report["frames"]), 6)

    def test_positive_samples_edge_cases_and_effect_boundaries(self) -> None:
        one = verify(self.project_path, self.movie_av, samples=1)
        self._assert_valid_json(one)
        self.assertTrue(one["passed"], one["failures"])
        self.assertEqual(len(one["frames"]), 1)

        many = verify(self.project_path, self.movie_av, samples=10)
        self._assert_valid_json(many)
        self.assertTrue(many["passed"], many["failures"])
        self.assertEqual(len(many["frames"]), 10)
        reasons = {r for f in many["frames"] for r in f["reasons"]}
        self.assertIn("flyIn.end", reasons)
        self.assertIn("zooms[0].start", reasons)
        self.assertIn("zooms[0].end", reasons)

        # Requesting more samples than frames caps cleanly at available frames.
        over = verify(self.project_path, self.movie_av, samples=60)
        self._assert_valid_json(over)
        self.assertTrue(over["passed"], over["failures"])
        self.assertEqual(len(over["frames"]), 30)

        # Effect-free project uses uniform sampling across the timeline.
        plain_data = {
            **self.project_silent_data,
            "flyIn": None,
            "zooms": [],
            "spotlights": [],
        }
        plain_project = self.root / "edit_plain.json"
        plain_project.write_text(json.dumps(plain_data), encoding="utf-8")
        plain_movie = self.root / "out_plain.mp4"
        render(load_project(plain_project), plain_movie)
        plain_rep = verify(plain_project, plain_movie, samples=5)
        self._assert_valid_json(plain_rep)
        self.assertTrue(plain_rep["passed"], plain_rep["failures"])
        self.assertEqual([f["frame"] for f in plain_rep["frames"]], [0, 7, 14, 22, 29])
        self.assertIn("uniform", plain_rep["frames"][2]["reasons"])

    # ---- Negative controls ----

    def test_negative_project_effect_mismatch(self) -> None:
        altered = {
            **self.project_data,
            "spotlights": [],
            "zooms": [
                {"start": 0.3, "end": 0.9, "scale": 2.2, "center": [0.8, 0.2], "ease": 0.15}
            ],
        }
        altered_project = self.root / "edit_altered.json"
        altered_project.write_text(json.dumps(altered), encoding="utf-8")

        report = verify(altered_project, self.movie_av, samples=5)
        self._assert_valid_json(report)
        self.assertFalse(report["passed"])
        self.assertTrue(report["checks"]["media"]["passed"])
        self.assertTrue(report["checks"]["dimensions"]["passed"])
        self.assertTrue(report["checks"]["fps"]["passed"])
        self.assertTrue(report["checks"]["timing"]["passed"])
        self.assertTrue(report["checks"]["audio"]["passed"])
        self.assertFalse(report["checks"]["pixels"]["passed"])
        self.assertGreater(report["checks"]["pixels"]["samples_failed"], 0)
        self.assertTrue(any(f["check"] == "pixels" for f in report["failures"]))

    def test_negative_tampered_pixels(self) -> None:
        tampered = self.root / "tampered.mp4"
        _ffmpeg(
            "-i", str(self.movie_av),
            "-vf", "drawbox=x=80:y=40:w=140:h=90:color=white@1.0:t=fill",
            "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p",
            "-c:a", "copy",
            str(tampered),
        )
        report = verify(self.project_path, tampered, samples=5)
        self._assert_valid_json(report)
        self.assertFalse(report["passed"])
        self.assertTrue(report["checks"]["dimensions"]["passed"])
        self.assertTrue(report["checks"]["timing"]["passed"])
        self.assertFalse(report["checks"]["pixels"]["passed"])
        failing_frames = [f for f in report["frames"] if not f["passed"]]
        self.assertGreater(len(failing_frames), 0)
        self.assertTrue(all(f["failure_reasons"] for f in failing_frames))

    def test_negative_temporal_shift_and_color_swap(self) -> None:
        # Shifted forward by 3 frames with identical duration, fps, dimensions, and audio.
        shifted = self.root / "shifted.mp4"
        _ffmpeg(
            "-i", str(self.movie_av),
            "-vf", "trim=start_frame=3,setpts=PTS-STARTPTS,tpad=stop_mode=clone:stop=3",
            "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p",
            "-c:a", "copy",
            str(shifted),
        )
        rep_shift = verify(self.project_path, shifted, samples=5)
        self._assert_valid_json(rep_shift)
        self.assertFalse(rep_shift["passed"])
        self.assertTrue(rep_shift["checks"]["dimensions"]["passed"])
        self.assertTrue(rep_shift["checks"]["fps"]["passed"])
        self.assertTrue(rep_shift["checks"]["timing"]["passed"])
        self.assertTrue(rep_shift["checks"]["audio"]["passed"])
        self.assertFalse(rep_shift["checks"]["pixels"]["passed"])

        # Color channel swap (R <-> B) preserves structure in grayscale but fails MAE.
        swapped = self.root / "swapped.mp4"
        _ffmpeg(
            "-i", str(self.movie_av),
            "-vf", "colorchannelmixer=rr=0:rb=1:br=1:bb=0",
            "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p",
            "-c:a", "copy",
            str(swapped),
        )
        rep_swap = verify(self.project_path, swapped, samples=5)
        self._assert_valid_json(rep_swap)
        self.assertFalse(rep_swap["passed"])
        self.assertFalse(rep_swap["checks"]["pixels"]["passed"])
        self.assertGreater(rep_swap["checks"]["pixels"]["worst_mae"], MAX_MAE)

    def test_negative_wrong_dimensions(self) -> None:
        resized = self.root / "wrong_dims.mp4"
        _ffmpeg(
            "-i", str(self.movie_av),
            "-vf", "scale=640:360",
            "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p",
            "-c:a", "copy",
            str(resized),
        )
        report = verify(self.project_path, resized, samples=5)
        self._assert_valid_json(report)
        self.assertFalse(report["passed"])
        self.assertFalse(report["checks"]["dimensions"]["passed"])
        self.assertEqual(report["checks"]["dimensions"]["expected"], [320, 180])
        self.assertEqual(report["checks"]["dimensions"]["actual"], [640, 360])
        self.assertFalse(report["checks"]["pixels"]["passed"])
        self.assertTrue(any(f["check"] == "dimensions" for f in report["failures"]))

    def test_negative_wrong_fps(self) -> None:
        wrong_fps = self.root / "wrong_fps.mp4"
        _ffmpeg(
            "-i", str(self.movie_av),
            "-vf", "fps=15",
            "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p",
            "-c:a", "copy",
            str(wrong_fps),
        )
        report = verify(self.project_path, wrong_fps, samples=5)
        self._assert_valid_json(report)
        self.assertFalse(report["passed"])
        self.assertFalse(report["checks"]["fps"]["passed"])
        self.assertAlmostEqual(report["checks"]["fps"]["actual"], 15.0, delta=0.1)
        self.assertFalse(report["checks"]["timing"]["passed"])
        self.assertTrue(any(f["check"] == "fps" for f in report["failures"]))

    def test_negative_mismatched_durations(self) -> None:
        truncated = self.root / "truncated.mp4"
        _ffmpeg(
            "-i", str(self.movie_av),
            "-t", "0.5",
            "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p",
            "-c:a", "aac",
            str(truncated),
        )
        report_short = verify(self.project_path, truncated, samples=5)
        self._assert_valid_json(report_short)
        self.assertFalse(report_short["passed"])
        self.assertFalse(report_short["checks"]["timing"]["passed"])
        self.assertLess(report_short["checks"]["timing"]["duration_diff"], -0.3)
        self.assertFalse(report_short["checks"]["pixels"]["passed"])
        self.assertTrue(any(not f["decoded"] for f in report_short["frames"]))

        extended = self.root / "extended.mp4"
        _ffmpeg(
            "-i", str(self.movie_av),
            "-vf", "tpad=stop_mode=clone:stop_duration=0.6",
            "-af", "apad=pad_dur=0.6",
            "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p",
            "-c:a", "aac",
            str(extended),
        )
        report_long = verify(self.project_path, extended, samples=5)
        self._assert_valid_json(report_long)
        self.assertFalse(report_long["passed"])
        self.assertFalse(report_long["checks"]["timing"]["passed"])
        self.assertGreater(report_long["checks"]["timing"]["duration_diff"], 0.4)

    def test_negative_audio_mismatches(self) -> None:
        # 1. Missing audio when source has audio.
        stripped = self.root / "no_audio.mp4"
        _ffmpeg("-i", str(self.movie_av), "-c:v", "copy", "-an", str(stripped))
        rep_missing = verify(self.project_path, stripped, samples=5)
        self._assert_valid_json(rep_missing)
        self.assertFalse(rep_missing["passed"])
        self.assertFalse(rep_missing["checks"]["audio"]["passed"])
        self.assertTrue(rep_missing["checks"]["audio"]["expected_present"])
        self.assertFalse(rep_missing["checks"]["audio"]["actual_present"])
        self.assertTrue(rep_missing["checks"]["pixels"]["passed"])

        # 2. Unexpected audio when source is silent.
        extra_audio = self.root / "unexpected_audio.mp4"
        _ffmpeg(
            "-i", str(self.movie_silent),
            "-f", "lavfi", "-i", "sine=frequency=440:duration=1",
            "-c:v", "copy", "-c:a", "aac", "-shortest",
            str(extra_audio),
        )
        rep_extra = verify(self.project_silent_path, extra_audio, samples=5)
        self._assert_valid_json(rep_extra)
        self.assertFalse(rep_extra["passed"])
        self.assertFalse(rep_extra["checks"]["audio"]["passed"])
        self.assertFalse(rep_extra["checks"]["audio"]["expected_present"])
        self.assertTrue(rep_extra["checks"]["audio"]["actual_present"])

        # 3. Truncated audio stream relative to video duration.
        short_audio = self.root / "short_audio.mp4"
        _ffmpeg(
            "-i", str(self.movie_av),
            "-f", "lavfi", "-i", "sine=frequency=440:duration=0.35",
            "-map", "0:v:0", "-map", "1:a:0",
            "-c:v", "copy", "-c:a", "aac",
            str(short_audio),
        )
        rep_short_audio = verify(self.project_path, short_audio, samples=5)
        self._assert_valid_json(rep_short_audio)
        self.assertFalse(rep_short_audio["passed"])
        self.assertFalse(rep_short_audio["checks"]["audio"]["passed"])
        self.assertLess(rep_short_audio["checks"]["audio"]["duration_diff"], -0.4)

    def test_negative_invalid_media(self) -> None:
        # Missing file.
        missing = verify(self.project_path, self.root / "does_not_exist.mp4", samples=5)
        self._assert_valid_json(missing)
        self.assertFalse(missing["passed"])
        self.assertFalse(missing["checks"]["media"]["passed"])
        self.assertIn("does not exist", missing["checks"]["media"]["reason"])

        # Directory path.
        directory_rep = verify(self.project_path, self.root, samples=5)
        self._assert_valid_json(directory_rep)
        self.assertFalse(directory_rep["passed"])
        self.assertFalse(directory_rep["checks"]["media"]["passed"])

        # Empty file.
        empty = self.root / "empty.mp4"
        empty.write_bytes(b"")
        empty_rep = verify(self.project_path, empty, samples=5)
        self._assert_valid_json(empty_rep)
        self.assertFalse(empty_rep["passed"])
        self.assertFalse(empty_rep["checks"]["media"]["passed"])

        # Non-media garbage bytes.
        garbage = self.root / "garbage.mp4"
        garbage.write_bytes(b"not a valid mp4 container at all" * 20)
        garbage_rep = verify(self.project_path, garbage, samples=5)
        self._assert_valid_json(garbage_rep)
        self.assertFalse(garbage_rep["passed"])
        self.assertFalse(garbage_rep["checks"]["media"]["passed"])

        # Audio-only file (no video stream).
        audio_only = self.root / "audio_only.m4a"
        _ffmpeg("-f", "lavfi", "-i", "sine=frequency=440:duration=1", "-c:a", "aac", str(audio_only))
        audio_only_rep = verify(self.project_path, audio_only, samples=5)
        self._assert_valid_json(audio_only_rep)
        self.assertFalse(audio_only_rep["passed"])
        self.assertFalse(audio_only_rep["checks"]["media"]["passed"])
        self.assertIn("no video stream", audio_only_rep["checks"]["media"]["reason"])

        # Truncated/corrupt MP4 payload (valid header prefix cut mid-stream).
        raw_bytes = self.movie_av.read_bytes()
        corrupt = self.root / "corrupt.mp4"
        corrupt.write_bytes(raw_bytes[: max(512, len(raw_bytes) // 3)])
        corrupt_rep = verify(self.project_path, corrupt, samples=5)
        self._assert_valid_json(corrupt_rep)
        self.assertFalse(corrupt_rep["passed"])
        self.assertFalse(corrupt_rep["checks"]["media"]["passed"])

    def test_invalid_samples_argument_rejected(self) -> None:
        for bad in (0, -3, True, False, 2.5, "5"):
            with self.subTest(samples=bad):
                with self.assertRaises(ValueError):
                    verify(self.project_path, self.movie_av, samples=bad)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
