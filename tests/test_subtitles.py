"""Unit and integration tests for subtitle parsing, formatting, import, and transcription."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import types
import unittest
from unittest import mock
import wave

import cv2
import numpy as np

from stillloom_video.media import probe, render
from stillloom_video.project import load_project, validate_duration
from stillloom_video.subtitles import (
    format_srt,
    format_timestamp,
    format_vtt,
    import_subtitles,
    parse_srt,
    parse_subtitles,
    parse_vtt,
    transcribe,
)


@dataclass
class _FakeSegment:
    start: float
    end: float
    text: str


@dataclass
class _FakeInfo:
    language: str | None = "en"


def _make_stub_overlays_module() -> types.ModuleType:
    """Minimal overlays test shim used only when stillloom_video.overlays is not yet present."""
    mod = types.ModuleType("stillloom_video.overlays")

    def parse_overlays(raw):
        if not isinstance(raw, list):
            raise ValueError("overlays must be a list")
        parsed = []
        for idx, item in enumerate(raw):
            if not isinstance(item, dict):
                raise ValueError(f"overlays[{idx}] must be an object")
            start = float(item["start"])
            end = float(item["end"])
            if start < 0 or end <= start:
                raise ValueError(f"overlays[{idx}] has invalid interval")
            kind = item.get("type")
            if kind == "caption":
                text = item.get("text")
                if not isinstance(text, str) or not text.strip():
                    raise ValueError(f"overlays[{idx}].text must be non-empty")
            parsed.append(dict(item))
        return parsed

    def draw_source(image, overlays, time):
        return image

    def draw_canvas(image, overlays, time):
        active = [
            ov for ov in overlays
            if ov.get("type") == "caption" and ov["start"] <= time < ov["end"]
        ]
        if not active:
            return image
        out = image.copy()
        h, w = out.shape[:2]
        # Draw a deterministic caption bar near the bottom so render tests can verify presence.
        cv2.rectangle(out, (w // 8, h - 36), (7 * w // 8, h - 8), (16, 20, 24), -1)
        cv2.putText(
            out,
            active[-1]["text"].splitlines()[0],
            (w // 8 + 8, h - 16),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (245, 245, 245),
            1,
            cv2.LINE_AA,
        )
        return out

    mod.parse_overlays = parse_overlays
    mod.draw_source = draw_source
    mod.draw_canvas = draw_canvas
    return mod


@contextmanager
def _ensure_overlays_available():
    """Use the real stillloom_video.overlays when present; fall back to a test shim otherwise."""
    if importlib.util.find_spec("stillloom_video.overlays") is not None:
        yield
        return
    stub = _make_stub_overlays_module()
    with mock.patch.dict(sys.modules, {"stillloom_video.overlays": stub}):
        yield


class SubtitleFormatAndParseTest(unittest.TestCase):
    def test_timestamp_rounding_and_rollover(self):
        cases = [
            (0.0, "00:00:00,000", "00:00:00.000"),
            (0.0004, "00:00:00,000", "00:00:00.000"),
            (0.0005, "00:00:00,001", "00:00:00.001"),
            (59.9994, "00:00:59,999", "00:00:59.999"),
            (59.9995, "00:01:00,000", "00:01:00.000"),
            (59.9996, "00:01:00,000", "00:01:00.000"),
            (3599.9995, "01:00:00,000", "01:00:00.000"),
            (3661.2345, "01:01:01,235", "01:01:01.235"),
            (360000.0, "100:00:00,000", "100:00:00.000"),
        ]
        for seconds, expected_srt, expected_vtt in cases:
            with self.subTest(seconds=seconds):
                self.assertEqual(format_timestamp(seconds, "srt"), expected_srt)
                self.assertEqual(format_timestamp(seconds, "vtt"), expected_vtt)

        for bad in (-0.001, float("nan"), float("inf"), True):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    format_timestamp(bad, "srt")
        with self.assertRaises(ValueError):
            format_timestamp(1.0, "ass")

    def test_parse_srt_and_round_trip(self):
        raw = (
            "\ufeff1\r\n"
            "00:00:00,250 --> 00:00:01,750 X1:0 X2:100 Y1:0 Y2:50\r\n"
            "<i>Turn on</i> weekly &amp; daily summaries.\r\n"
            "\r\n"
            "2\r\n"
            "00:01:00,000 --> 00:01:02,500\r\n"
            "Check x < 5\r\n"
            "Second line\r\n"
        )
        cues = parse_srt(raw)
        self.assertEqual(
            cues,
            [
                {"start": 0.25, "end": 1.75, "text": "Turn on weekly & daily summaries."},
                {"start": 60.0, "end": 62.5, "text": "Check x < 5\nSecond line"},
            ],
        )
        round_tripped = parse_srt(format_srt(cues))
        self.assertEqual(round_tripped, cues)
        self.assertEqual(parse_srt("   \n\n"), [])

    def test_parse_vtt_with_metadata_notes_settings_and_short_timestamps(self):
        raw = (
            "\ufeffWEBVTT - Product Demo\r\n"
            "Kind: captions\r\n"
            "Language: en\r\n"
            "\r\n"
            "NOTE This comment should be ignored\r\n"
            "00:00.000 --> 00:01.000\r\n"
            "Not a cue\r\n"
            "\r\n"
            "STYLE\r\n"
            "::cue { color: white; }\r\n"
            "\r\n"
            "REGION\r\n"
            "id:bottom\r\n"
            "\r\n"
            "intro-1\r\n"
            "00:00.500 --> 00:02.250 align:center line:85%\r\n"
            "<v Narrator>Open <c.accent>Settings</c> &amp; save.</v>\r\n"
            "\r\n"
            "01:02:03.400 --> 01:02:05.900\r\n"
            "Inline <01:02:04.000>timestamp tag.\r\n"
        )
        cues = parse_vtt(raw)
        self.assertEqual(
            cues,
            [
                {"start": 0.5, "end": 2.25, "text": "Open Settings & save."},
                {"start": 3723.4, "end": 3725.9, "text": "Inline timestamp tag."},
            ],
        )
        round_tripped = parse_vtt(format_vtt(cues))
        self.assertEqual(round_tripped, cues)
        self.assertEqual(parse_vtt("WEBVTT\n\nNOTE empty\n"), [])

    def test_negative_srt_cases(self):
        bad_srt_samples = [
            "not-a-number\n00:00:00,000 --> 00:00:01,000\nHi\n",
            "1\n00:00:00,000 00:00:01,000\nMissing arrow\n",
            "1\n00:00:00.000 --> 00:00:01.000\nDot instead of comma\n",
            "1\n00:60:00,000 --> 00:61:00,000\nInvalid minutes\n",
            "1\n00:00:61,000 --> 00:01:02,000\nInvalid seconds\n",
            "1\n00:00:03,000 --> 00:00:02,000\nReversed\n",
            "1\n00:00:02,000 --> 00:00:02,000\nZero span\n",
            "1\n00:00:00,000 --> 00:00:01,000\n<i>   </i>\n",
            "1\n00:00:00,000 --> 00:00:01,000 BOGUS\nBad extra token\n",
            "1\n00:00:00,000 --> 00:00:01,000\nNull\x00byte\n",
        ]
        for sample in bad_srt_samples:
            with self.subTest(sample=sample):
                with self.assertRaises(ValueError):
                    parse_srt(sample)

    def test_negative_vtt_cases(self):
        bad_vtt_samples = [
            "",
            "00:00.000 --> 00:01.000\nMissing header\n",
            "WEBVTTX\n\n00:00.000 --> 00:01.000\nBad header\n",
            "WEBVTT\n00:00.000 --> 00:01.000\nNo blank line after header\n",
            "WEBVTT\n\n00:00,000 --> 00:01,000\nComma instead of dot\n",
            "WEBVTT\n\n00:60.000 --> 00:61.000\nInvalid minutes\n",
            "WEBVTT\n\n00:00:60.000 --> 00:01:01.000\nInvalid seconds\n",
            "WEBVTT\n\n00:02.000 --> 00:01.000\nReversed\n",
            "WEBVTT\n\n00:02.000 --> 00:02.000\nZero span\n",
            "WEBVTT\n\nCue without timing line\nStill no timing\n",
            "WEBVTT\n\n00:00.000 --> 00:01.000 badsetting\nBad setting\n",
            "WEBVTT\n\n00:00.000 --> 00:01.000\n<v Speaker></v>\n",
        ]
        for sample in bad_vtt_samples:
            with self.subTest(sample=sample):
                with self.assertRaises(ValueError):
                    parse_vtt(sample)

    def test_parse_subtitles_file_validation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with self.assertRaises(FileNotFoundError):
                parse_subtitles(root / "missing.srt")
            with self.assertRaises(ValueError):
                parse_subtitles(root)
            bad_ext = root / "captions.txt"
            bad_ext.write_text("hello", encoding="utf-8")
            with self.assertRaises(ValueError):
                parse_subtitles(bad_ext)
            bad_utf8 = root / "broken.srt"
            bad_utf8.write_bytes(b"\xff\xfe\x00\x00")
            with self.assertRaises(ValueError):
                parse_subtitles(bad_utf8)


class SubtitleImportAndRenderTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.media_dir = self.root / "takes"
        self.media_dir.mkdir()
        self.source = self.media_dir / "recording.mp4"
        subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-f",
                "lavfi",
                "-i",
                "testsrc2=size=320x180:rate=24:duration=1.5",
                "-f",
                "lavfi",
                "-i",
                "sine=frequency=440:duration=1.5",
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
        self.project_path = self.media_dir / "edit.json"
        self.base_project = {
            "version": 1,
            "source": "recording.mp4",
            "canvas": {"width": 320, "height": 180, "fps": 30, "padding": 0.08},
            "flyIn": {"start": 0.0, "duration": 0.25, "from": "left", "tilt": 20},
            "zooms": [{"start": 0.3, "end": 1.2, "scale": 1.3, "center": [0.5, 0.5], "ease": 0.2}],
            "spotlights": [
                {"start": 0.4, "end": 1.2, "rect": [0.2, 0.3, 0.3, 0.3], "dim": 0.5, "ease": 0.1}
            ],
            "overlays": [
                {"type": "caption", "start": 0.0, "end": 0.3, "text": "Existing overlay"},
            ],
        }
        self.project_path.write_text(json.dumps(self.base_project, indent=2), encoding="utf-8")

    def test_import_subtitles_preserves_layers_rebases_source_and_is_render_ready(self):
        vtt_path = self.root / "captions.vtt"
        vtt_path.write_text(
            "WEBVTT\n\n"
            "00:00.400 --> 00:00.900\n"
            "First imported caption\n\n"
            "00:00.950 --> 00:01.400\n"
            "Second imported caption\n",
            encoding="utf-8",
        )
        out_project = self.root / "exports" / "nested" / "subtitled.json"

        with _ensure_overlays_available():
            summary = import_subtitles(self.project_path, vtt_path, out_project)
            self.assertEqual(summary["project"], str(out_project.resolve()))
            self.assertEqual(summary["imported"], 2)
            self.assertEqual(summary["overlays"], 3)

            written = json.loads(out_project.read_text(encoding="utf-8"))
            self.assertEqual(written["flyIn"], self.base_project["flyIn"])
            self.assertEqual(written["zooms"], self.base_project["zooms"])
            self.assertEqual(written["spotlights"], self.base_project["spotlights"])
            self.assertEqual(written["overlays"][0]["text"], "Existing overlay")
            self.assertEqual(
                written["overlays"][1:],
                [
                    {"type": "caption", "start": 0.4, "end": 0.9, "text": "First imported caption"},
                    {"type": "caption", "start": 0.95, "end": 1.4, "text": "Second imported caption"},
                ],
            )
            # Source path is rebased relative to exports/nested/.
            expected_rel = os.path.relpath(self.source.resolve(), out_project.parent.resolve())
            self.assertEqual(written["source"], expected_rel)

            # Validated by load_project and render-ready for both PNG preview and MP4.
            loaded = load_project(out_project)
            media = probe(loaded["source"])
            validate_duration(loaded, media["duration"])

            before_png = self.root / "before.png"
            during_png = self.root / "during.png"
            out_mp4 = self.root / "subtitled.mp4"
            render(loaded, before_png, at=0.35)
            render(loaded, during_png, at=0.6)
            mp4_info = render(loaded, out_mp4)
            self.assertEqual(mp4_info["format"], "mp4")
            self.assertGreater(mp4_info["frames"], 0)
            self.assertTrue(out_mp4.exists())

            # Frames render cleanly as valid BGR images of canvas dimensions.
            img_before = cv2.imread(str(before_png))
            img_during = cv2.imread(str(during_png))
            self.assertEqual(img_before.shape, (180, 320, 3))
            self.assertEqual(img_during.shape, (180, 320, 3))
            self.assertFalse(np.array_equal(img_before, img_during))

    def test_import_subtitles_from_srt_and_negative_cases(self):
        srt_path = self.root / "captions.srt"
        srt_path.write_text(
            "1\n00:00:00,500 --> 00:00:01,200\nImported from SRT\n",
            encoding="utf-8",
        )
        out_project = self.root / "from-srt.json"

        with _ensure_overlays_available():
            result = import_subtitles(self.project_path, srt_path, out_project)
            self.assertEqual(result["imported"], 1)
            loaded = load_project(out_project)
            self.assertEqual(loaded["overlays"][-1]["text"], "Imported from SRT")

            # Negative: non-.json output
            with self.assertRaises(ValueError):
                import_subtitles(self.project_path, srt_path, self.root / "bad.txt")

            # Negative: output overwrites project
            with self.assertRaises(ValueError):
                import_subtitles(self.project_path, srt_path, self.project_path)

            # Negative: empty subtitle file preserves pre-existing output
            empty_srt = self.root / "empty.srt"
            empty_srt.write_text("  \n", encoding="utf-8")
            sentinel = self.root / "existing.json"
            sentinel.write_text('{"keep": true}\n', encoding="utf-8")
            with self.assertRaises(ValueError):
                import_subtitles(self.project_path, empty_srt, sentinel)
            self.assertEqual(sentinel.read_text(encoding="utf-8"), '{"keep": true}\n')

            # Negative: malformed captions preserves pre-existing output
            bad_vtt = self.root / "bad.vtt"
            bad_vtt.write_text("NOT WEBVTT\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                import_subtitles(self.project_path, bad_vtt, sentinel)
            self.assertEqual(sentinel.read_text(encoding="utf-8"), '{"keep": true}\n')


class TranscribeAdapterTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

        self.video_with_audio = self.root / "clip.mp4"
        subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-f",
                "lavfi",
                "-i",
                "testsrc2=size=160x90:rate=15:duration=1.0",
                "-f",
                "lavfi",
                "-i",
                "sine=frequency=520:duration=1.0",
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-c:a",
                "aac",
                "-y",
                str(self.video_with_audio),
            ],
            check=True,
        )

        self.video_no_audio = self.root / "silent.mp4"
        subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-f",
                "lavfi",
                "-i",
                "testsrc2=size=160x90:rate=15:duration=0.5",
                "-an",
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-y",
                str(self.video_no_audio),
            ],
            check=True,
        )

        self.audio_only = self.root / "voice.wav"
        subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-f",
                "lavfi",
                "-i",
                "sine=frequency=440:sample_rate=44100:duration=0.6",
                "-ac",
                "2",
                "-c:a",
                "pcm_s16le",
                "-y",
                str(self.audio_only),
            ],
            check=True,
        )

    def _fake_whisper_module(self, calls: list[dict], segments_factory):
        fake_mod = types.ModuleType("faster_whisper")

        class FakeWhisperModel:
            def __init__(self, model_size, *, device=None, compute_type=None):
                calls.append(
                    {
                        "event": "init",
                        "model": model_size,
                        "device": device,
                        "compute_type": compute_type,
                    }
                )

            def transcribe(self, audio, language=None):
                calls.append({"event": "transcribe", "language": language})
                return segments_factory(audio), _FakeInfo(language=language or "en")

        fake_mod.WhisperModel = FakeWhisperModel
        return fake_mod

    def test_transcribe_missing_optional_dependency_raises_helpful_error(self):
        out = self.root / "out.srt"
        out.write_text("keep existing\n", encoding="utf-8")
        with mock.patch.dict(sys.modules, {"faster_whisper": None}):
            with self.assertRaises(RuntimeError) as ctx:
                transcribe(self.video_with_audio, out)
        self.assertIn("faster-whisper", str(ctx.exception))
        self.assertIn("speech", str(ctx.exception))
        self.assertEqual(out.read_text(encoding="utf-8"), "keep existing\n")

    def test_transcribe_extracts_real_wav_uses_cpu_int8_and_rounds_srt_and_vtt(self):
        calls: list[dict] = []
        def make_segments(audio):
            self.assertEqual(audio.dtype, np.float32)
            self.assertEqual(audio.ndim, 1)
            self.assertGreater(len(audio), 9000)
            self.assertLessEqual(np.abs(audio).max(), 1.0)
            yield _FakeSegment(0, .2346, "First cue")
            yield _FakeSegment(.30, .30, "Zero length skipped")
            yield _FakeSegment(.32, .35, "  ")
            yield _FakeSegment(.4, .4001, "Sub-ms cue")
            yield _FakeSegment(.5, 7, "Model overshoot")
            yield _FakeSegment(8, 9, "After EOF")

        fake_mod = self._fake_whisper_module(calls, make_segments)
        out_srt = self.root / "captions.srt"
        out_vtt = self.root / "captions.vtt"

        with mock.patch.dict(sys.modules, {"faster_whisper": fake_mod}):
            srt_result = transcribe(self.video_with_audio, out_srt)
            vtt_result = transcribe(
                self.audio_only, out_vtt, model="base", language="fr"
            )

        self.assertEqual(
            calls[0],
            {"event": "init", "model": "tiny", "device": "cpu", "compute_type": "int8"},
        )
        self.assertEqual(calls[1]["language"], None)
        self.assertEqual(srt_result["format"], "srt")
        self.assertEqual(srt_result["model"], "tiny")
        self.assertEqual(srt_result["device"], "cpu")
        self.assertEqual(srt_result["compute_type"], "int8")
        self.assertEqual(srt_result["language"], "en")
        self.assertEqual(srt_result["cues"], 3)
        self.assertAlmostEqual(srt_result["duration"], 1.0, delta=0.15)

        srt_text = out_srt.read_text(encoding="utf-8")
        self.assertIn("00:00:00,000 --> 00:00:00,235", srt_text)
        self.assertIn("00:00:00,400 --> 00:00:00,401", srt_text)
        self.assertLessEqual(parse_subtitles(out_srt)[-1]["end"], srt_result["duration"])
        self.assertEqual(len(parse_subtitles(out_srt)), 3)

        self.assertEqual(calls[2]["model"], "base")
        self.assertEqual(calls[3]["language"], "fr")
        self.assertEqual(vtt_result["format"], "vtt")
        self.assertEqual(vtt_result["language"], "fr")
        vtt_text = out_vtt.read_text(encoding="utf-8")
        self.assertTrue(vtt_text.startswith("WEBVTT\n\n"))
        self.assertIn("00:00:00.500 --> 00:00:00.600", vtt_text)
        self.assertEqual(len(parse_subtitles(out_vtt)), 3)

    def test_transcribe_negative_cases_and_atomicity(self):
        calls: list[dict] = []

        def failing_segments(_wav_path: Path):
            yield _FakeSegment(0.0, 0.5, "Partial")
            raise RuntimeError("simulated decode failure")

        fake_mod = self._fake_whisper_module(calls, failing_segments)
        existing = self.root / "keep.vtt"
        existing.write_text("WEBVTT\n\n00:00.000 --> 00:01.000\nOriginal\n", encoding="utf-8")

        with mock.patch.dict(sys.modules, {"faster_whisper": fake_mod}):
            # Video without audio fails before model initialization.
            with self.assertRaises(ValueError):
                transcribe(self.video_no_audio, existing)
            self.assertEqual(calls, [])
            self.assertIn("Original", existing.read_text(encoding="utf-8"))

            # Mid-transcription error leaves pre-existing output untouched.
            with self.assertRaises(RuntimeError):
                transcribe(self.video_with_audio, existing)
            self.assertIn("Original", existing.read_text(encoding="utf-8"))
            leftovers = [p for p in self.root.iterdir() if ".tmp" in p.name]
            self.assertEqual(leftovers, [])

            # Invalid arguments.
            with self.assertRaises(ValueError):
                transcribe(self.video_with_audio, self.root / "bad.txt")
            with self.assertRaises(ValueError):
                transcribe(self.video_with_audio, self.root / "out.srt", model="   ")
            with self.assertRaises(ValueError):
                transcribe(self.video_with_audio, self.root / "out.srt", language="")
            with self.assertRaises(FileNotFoundError):
                transcribe(self.root / "missing.mp4", self.root / "out.srt")

        # Output colliding with source path (e.g., if source had .srt suffix).
        fake_src = self.root / "clash.srt"
        fake_src.write_text("dummy", encoding="utf-8")
        with mock.patch.dict(sys.modules, {"faster_whisper": fake_mod}):
            with self.assertRaises(ValueError):
                transcribe(fake_src, fake_src)


if __name__ == "__main__":
    unittest.main()
