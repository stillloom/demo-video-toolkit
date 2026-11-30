"""Tests for multi-scene sequence assembly (duration, audio, aspect ratio, rejects)."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest import mock

import cv2
import numpy as np

from stillloom_video.sequence import assemble, load_sequence

REPO_ROOT = Path(__file__).resolve().parent.parent


def _run_ffmpeg(*args: str) -> None:
    subprocess.run(
        ["ffmpeg", "-nostdin", "-hide_banner", "-v", "error", "-y", *args],
        stdin=subprocess.DEVNULL,
        check=True,
    )


def _ffprobe_streams(path: Path) -> list[dict]:
    out = subprocess.check_output(
        ["ffprobe", "-v", "error", "-show_streams", "-of", "json", str(path)],
        stdin=subprocess.DEVNULL,
    )
    return json.loads(out)["streams"]


def _decode_pcm(path: Path, sample_rate: int = 48000, channels: int = 2) -> np.ndarray:
    raw = subprocess.check_output(
        [
            "ffmpeg",
            "-nostdin",
            "-hide_banner",
            "-v",
            "error",
            "-i",
            str(path),
            "-vn",
            "-ac",
            str(channels),
            "-ar",
            str(sample_rate),
            "-f",
            "f32le",
            "pipe:1",
        ],
        stdin=subprocess.DEVNULL,
    )
    samples = np.frombuffer(raw, dtype=np.float32)
    return samples.reshape((-1, channels))


def _read_frame(path: Path, frame_index: int) -> np.ndarray:
    cap = cv2.VideoCapture(str(path))
    try:
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
        ok, frame = cap.read()
    finally:
        cap.release()
    if not ok:
        raise AssertionError(f"could not read frame {frame_index} from {path}")
    return frame


def _rms_window(pcm: np.ndarray, start_s: float, end_s: float, sample_rate: int = 48000) -> float:
    i0 = max(0, int(round(start_s * sample_rate)))
    i1 = min(len(pcm), int(round(end_s * sample_rate)))
    if i1 <= i0:
        return 0.0
    segment = pcm[i0:i1]
    return float(np.sqrt(np.mean(segment * segment)))


class SequenceTest(unittest.TestCase):
    def setUp(self) -> None:
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def _make_clip(
        self,
        name: str,
        *,
        size: str = "320x180",
        fps: int = 30,
        duration: float = 1.0,
        color: str | None = None,
        audio_freq: float | None = None,
        audio_sr: int = 44100,
        audio_channels: int = 1,
        audio_duration: float | None = None,
        sar: str | None = None,
    ) -> Path:
        path = self.root / name
        if color is not None:
            vsrc = f"color=c={color}:size={size}:rate={fps}:duration={duration}"
        else:
            vsrc = f"testsrc2=size={size}:rate={fps}:duration={duration}"
        cmd = ["-f", "lavfi", "-i", vsrc]
        if audio_freq is not None:
            adur = duration if audio_duration is None else audio_duration
            cmd.extend(
                [
                    "-f",
                    "lavfi",
                    "-i",
                    f"sine=frequency={audio_freq}:sample_rate={audio_sr}:duration={adur}",
                ]
            )
        if sar is not None:
            cmd.extend(["-vf", f"setsar={sar}"])
        cmd.extend(["-c:v", "libx264", "-pix_fmt", "yuv420p"])
        if audio_freq is not None:
            cmd.extend(["-c:a", "aac", "-ac", str(audio_channels)])
        else:
            cmd.append("-an")
        cmd.append(str(path))
        _run_ffmpeg(*cmd)
        return path

    def _make_audio(
        self,
        name: str,
        *,
        freq: float = 440.0,
        duration: float = 1.0,
        sample_rate: int = 22050,
    ) -> Path:
        path = self.root / name
        _run_ffmpeg(
            "-f",
            "lavfi",
            "-i",
            f"sine=frequency={freq}:sample_rate={sample_rate}:duration={duration}",
            "-c:a",
            "pcm_s16le",
            str(path),
        )
        return path

    def _write_seq(self, data: dict, name: str = "seq.json") -> Path:
        path = self.root / name
        path.write_text(json.dumps(data), encoding="utf-8")
        return path

    def test_duration_trims_speed_hold_last_and_order_with_mixed_audio(self) -> None:
        # Clip A: 24fps, 2s animated clip with 44.1kHz mono audio.
        self._make_clip(
            "clip_a.mp4",
            size="320x180",
            fps=24,
            duration=2.0,
            audio_freq=440.0,
            audio_sr=44100,
            audio_channels=1,
        )
        # Clip B: 60fps, 1.5s solid blue silent clip.
        self._make_clip(
            "clip_b.mp4",
            size="320x180",
            fps=60,
            duration=1.5,
            color="0x2040e0",
        )

        seq = self._write_seq(
            {
                "version": 1,
                "canvas": {"width": 320, "height": 180, "fps": 30},
                "audio": {"sampleRate": 48000, "channels": 2},
                "scenes": [
                    {
                        "name": "intro",
                        "file": "clip_a.mp4",
                        "trimStart": 0.5,
                        "trimEnd": 1.5,
                        "speed": 2.0,
                        "holdLast": 0.5,
                    },
                    {
                        "name": "outro",
                        "file": "clip_b.mp4",
                        "trimStart": 0.0,
                        "trimEnd": 0.5,
                        "speed": 0.5,
                    },
                ],
            }
        )
        out = self.root / "movie.mp4"
        result = assemble(seq, out)

        # Scene 1: (1.0 / 2.0) + 0.5 = 1.0s (30f); Scene 2: (0.5 / 0.5) = 1.0s (30f).
        self.assertEqual(result["width"], 320)
        self.assertEqual(result["height"], 180)
        self.assertEqual(result["fps"], 30)
        self.assertEqual(result["frames"], 60)
        self.assertAlmostEqual(result["duration"], 2.0, delta=0.05)
        self.assertTrue(result["has_audio"])
        self.assertEqual([s["name"] for s in result["scenes"]], ["intro", "outro"])
        self.assertAlmostEqual(result["scenes"][0]["start"], 0.0, delta=1e-6)
        self.assertAlmostEqual(result["scenes"][0]["end"], 1.0, delta=1e-6)
        self.assertAlmostEqual(result["scenes"][1]["start"], 1.0, delta=1e-6)
        self.assertAlmostEqual(result["scenes"][1]["end"], 2.0, delta=1e-6)

        streams = _ffprobe_streams(out)
        self.assertEqual([s["codec_type"] for s in streams], ["video", "audio"])
        self.assertEqual(int(streams[0]["nb_frames"]), 60)
        self.assertEqual(int(streams[1]["sample_rate"]), 48000)
        self.assertEqual(int(streams[1]["channels"]), 2)
        self.assertAlmostEqual(float(streams[1]["duration"]), 2.0, delta=0.08)

        # Verify holdLast freezes the last frame of scene 1 (frames 14..29 identical).
        f_early = _read_frame(out, 2)
        f_last_played = _read_frame(out, 14)
        f_hold_mid = _read_frame(out, 22)
        f_hold_end = _read_frame(out, 29)
        f_scene2 = _read_frame(out, 40)

        self.assertGreater(np.abs(f_early.astype(float) - f_last_played).mean(), 1.0)
        self.assertLess(np.abs(f_last_played.astype(float) - f_hold_mid).mean(), 1.5)
        self.assertLess(np.abs(f_last_played.astype(float) - f_hold_end).mean(), 1.5)

        # Verify scene 2 is the blue clip (B >> R in BGR).
        mean_bgr = f_scene2.mean(axis=(0, 1))
        self.assertGreater(mean_bgr[0], 180)
        self.assertLess(mean_bgr[2], 60)

        # Verify audio is audible during scene 1 playback (0..0.45s) and silent during hold + scene 2.
        pcm = _decode_pcm(out, 48000, 2)
        self.assertGreater(_rms_window(pcm, 0.05, 0.45), 0.04)
        self.assertLess(_rms_window(pcm, 0.60, 0.95), 0.003)
        self.assertLess(_rms_window(pcm, 1.10, 1.90), 0.003)

    def test_no_audio_sequence_omits_audio_stream(self) -> None:
        self._make_clip("silent1.mp4", duration=0.8, color="0x334455")
        self._make_clip("silent2.mp4", duration=0.7, color="0x554433")
        seq = self._write_seq(
            {
                "version": 1,
                "canvas": {"width": 320, "height": 180, "fps": 25},
                "scenes": [
                    {"name": "part-a", "file": "silent1.mp4", "trimEnd": 0.6},
                    {"name": "part-b", "file": "silent2.mp4", "trimEnd": 0.4},
                ],
            }
        )
        out = self.root / "silent.mp4"
        result = assemble(seq, out)

        self.assertFalse(result["has_audio"])
        self.assertIsNone(result["audio"])
        self.assertEqual(result["frames"], 25)
        self.assertAlmostEqual(result["duration"], 1.0, delta=0.05)

        streams = _ffprobe_streams(out)
        self.assertEqual([s["codec_type"] for s in streams], ["video"])

    def test_narration_and_music_overlays_with_gains_loop_and_fades(self) -> None:
        self._make_clip("s1.mp4", duration=1.0, color="0x222222")
        self._make_clip("s2.mp4", duration=1.0, color="0x444444")
        self._make_audio("narration.wav", freq=440.0, duration=1.0, sample_rate=22050)
        self._make_audio("music.wav", freq=220.0, duration=0.5, sample_rate=44100)

        seq = self._write_seq(
            {
                "version": 1,
                "canvas": {"width": 320, "height": 180, "fps": 30},
                "audio": {
                    "sampleRate": 48000,
                    "channels": 2,
                    "narration": {
                        "source": "narration.wav",
                        "gain": 0.8,
                        "start": 0.5,
                        "trimStart": 0.0,
                        "trimEnd": 1.0,
                        "fadeIn": 0.05,
                        "fadeOut": 0.05,
                    },
                    "music": {
                        "source": "music.wav",
                        "gain": 0.2,
                        "start": 0.0,
                        "loop": True,
                        "fadeIn": 0.05,
                        "fadeOut": 0.05,
                    },
                },
                "scenes": [
                    {"name": "one", "file": "s1.mp4"},
                    {"name": "two", "file": "s2.mp4"},
                ],
            }
        )
        out = self.root / "mixed.mp4"
        result = assemble(seq, out)

        self.assertTrue(result["has_audio"])
        self.assertEqual(
            result["audio"],
            {"sampleRate": 48000, "channels": 2, "narration": True, "music": True},
        )
        pcm = _decode_pcm(out, 48000, 2)
        rms_music_early = _rms_window(pcm, 0.10, 0.40)
        rms_both = _rms_window(pcm, 0.65, 1.35)
        rms_music_looped = _rms_window(pcm, 1.60, 1.85)

        # FFmpeg's sine source defaults to amplitude 0.125 (~0.0625 stereo RMS at gain 1.0).
        self.assertGreater(rms_music_early, 0.008)
        self.assertLess(rms_music_early, 0.025)
        self.assertGreater(rms_both, 0.04)
        self.assertGreater(rms_both, rms_music_early * 2.5)
        # Looped music continues after narration ends at 1.5s.
        self.assertGreater(rms_music_looped, 0.008)
        self.assertAlmostEqual(rms_music_looped, rms_music_early, delta=0.005)

        # Verify linear gain ratio explicitly on a music-only sequence.
        seq_low = self._write_seq(
            {
                "version": 1,
                "canvas": {"width": 320, "height": 180, "fps": 30},
                "audio": {"music": {"source": "music.wav", "gain": 0.2, "loop": True}},
                "scenes": [{"name": "one", "file": "s1.mp4"}],
            },
            "low.json",
        )
        seq_high = self._write_seq(
            {
                "version": 1,
                "canvas": {"width": 320, "height": 180, "fps": 30},
                "audio": {"music": {"source": "music.wav", "gain": 0.6, "loop": True}},
                "scenes": [{"name": "one", "file": "s1.mp4"}],
            },
            "high.json",
        )
        out_low = self.root / "low.mp4"
        out_high = self.root / "high.mp4"
        assemble(seq_low, out_low)
        assemble(seq_high, out_high)
        ratio = _rms_window(_decode_pcm(out_high), 0.1, 0.9) / _rms_window(
            _decode_pcm(out_low), 0.1, 0.9
        )
        self.assertAlmostEqual(ratio, 3.0, delta=0.25)

    def test_extreme_audio_speed_chaining_and_scene_mute_gain(self) -> None:
        self._make_clip("tone.mp4", duration=2.0, audio_freq=440.0, audio_sr=48000, audio_channels=2)
        seq = self._write_seq(
            {
                "version": 1,
                "canvas": {"width": 320, "height": 180, "fps": 30},
                "scenes": [
                    # 0.5s / 0.25x = 2.0s (chains atempo=0.5,atempo=0.5)
                    {"name": "slow", "file": "tone.mp4", "trimEnd": 0.5, "speed": 0.25, "gain": 0.5},
                    # 2.0s / 4.0x = 0.5s (chains atempo=2.0,atempo=2.0), muted via gain=0
                    {"name": "fast-muted", "file": "tone.mp4", "speed": 4.0, "gain": 0.0},
                ],
            }
        )
        out = self.root / "speed.mp4"
        result = assemble(seq, out)
        self.assertEqual(result["frames"], 75)
        self.assertAlmostEqual(result["duration"], 2.5, delta=0.05)
        pcm = _decode_pcm(out, 48000, 2)
        self.assertGreater(_rms_window(pcm, 0.2, 1.8), 0.02)
        self.assertLess(_rms_window(pcm, 2.05, 2.45), 0.003)

    def test_aspect_ratio_contain_cover_and_nonsquare_sar(self) -> None:
        # Portrait 9:16 green clip, ultrawide 4:1 red clip, anamorphic SAR=2/1 yellow clip.
        self._make_clip("portrait.mp4", size="180x320", duration=0.5, color="0x00dc00")
        self._make_clip("wide.mp4", size="480x120", duration=0.5, color="0xdc0000")
        self._make_clip("anamorphic.mp4", size="160x320", duration=0.5, color="0xdcdc00", sar="2/1")

        seq = self._write_seq(
            {
                "version": 1,
                "canvas": {
                    "width": 640,
                    "height": 360,
                    "fps": 20,
                    "fit": "contain",
                    "background": "#102030",
                },
                "scenes": [
                    {"name": "portrait-contain", "file": "portrait.mp4"},
                    {"name": "wide-contain", "file": "wide.mp4"},
                    {"name": "portrait-cover", "file": "portrait.mp4", "fit": "cover"},
                    {"name": "sar-contain", "file": "anamorphic.mp4"},
                ],
            }
        )
        out = self.root / "aspect.mp4"
        result = assemble(seq, out)
        self.assertEqual(result["frames"], 40)
        self.assertEqual(result["width"], 640)
        self.assertEqual(result["height"], 360)

        streams = _ffprobe_streams(out)
        self.assertEqual(streams[0].get("sample_aspect_ratio", "1:1"), "1:1")

        bg_bgr = np.array([0x30, 0x20, 0x10], dtype=float)

        # Scene 0 (frames 0..9): portrait 180x320 -> 202x360 centered (x in 219..421).
        f_port = _read_frame(out, 5)
        np.testing.assert_allclose(f_port[180, 40], bg_bgr, atol=8)
        np.testing.assert_allclose(f_port[180, 600], bg_bgr, atol=8)
        np.testing.assert_allclose(f_port[180, 210], bg_bgr, atol=10)
        self.assertGreater(float(f_port[180, 320, 1]), 190)
        self.assertGreater(float(f_port[180, 230, 1]), 190)

        # Scene 1 (frames 10..19): ultrawide 480x120 -> 640x160 centered (y in 100..260).
        f_wide = _read_frame(out, 15)
        np.testing.assert_allclose(f_wide[20, 320], bg_bgr, atol=8)
        np.testing.assert_allclose(f_wide[340, 320], bg_bgr, atol=8)
        self.assertGreater(float(f_wide[180, 320, 2]), 190)
        self.assertGreater(float(f_wide[180, 20, 2]), 190)

        # Scene 2 (frames 20..29): portrait with fit="cover" fills entire frame (no bars).
        f_cover = _read_frame(out, 25)
        self.assertGreater(float(f_cover[20, 20, 1]), 190)
        self.assertGreater(float(f_cover[340, 620, 1]), 190)

        # Scene 3 (frames 30..39): 160x320 with SAR 2:1 -> display 320x320 (1:1) -> 360x360 centered (x in 140..500).
        f_sar = _read_frame(out, 35)
        np.testing.assert_allclose(f_sar[180, 60], bg_bgr, atol=8)
        np.testing.assert_allclose(f_sar[180, 580], bg_bgr, atol=8)
        # x=170 is inside 360x360 square [140..500], whereas distorted 180x360 would only cover [230..410].
        self.assertGreater(float(f_sar[180, 170, 1]), 180)
        self.assertGreater(float(f_sar[180, 170, 2]), 180)

    def test_example_launch_sequence_combines_file_and_project(self) -> None:
        example_seq = REPO_ROOT / "examples" / "launch.sequence.json"
        self.assertTrue(example_seq.is_file())

        out = self.root / "launch.mp4"
        result = assemble(example_seq, out)

        self.assertEqual(result["width"], 1280)
        self.assertEqual(result["height"], 720)
        self.assertEqual(result["fps"], 30)
        self.assertFalse(result["has_audio"])
        # raw-overview: 2.0 / 1.25 = 1.6s (48f)
        # directed-walkthrough: 5.9 + 0.6 = 6.5s (195f) -> total 8.1s (243f)
        self.assertEqual(result["frames"], 243)
        self.assertAlmostEqual(result["duration"], 8.1, delta=0.05)
        self.assertEqual(
            [s["name"] for s in result["scenes"]],
            ["raw-overview", "directed-walkthrough"],
        )
        self.assertEqual(
            [s["sourceType"] for s in result["scenes"]],
            ["file", "project"],
        )
        self.assertEqual([s["frames"] for s in result["scenes"]], [48, 195])

        # Verify holdLast on directed-walkthrough keeps the final spotlighted frame static.
        f_before_hold = _read_frame(out, 48 + 176)
        f_during_hold = _read_frame(out, 48 + 190)
        self.assertLess(np.abs(f_before_hold.astype(float) - f_during_hold).mean(), 1.5)

    def test_reject_invalid_sequences_and_preserve_existing_output(self) -> None:
        clip = self._make_clip("valid.mp4", duration=1.0, audio_freq=440.0)
        silent = self._make_clip("silent.mp4", duration=1.0)
        audio = self._make_audio("vo.wav", duration=1.0)
        subdir = self.root / "subdir"
        subdir.mkdir()

        valid_project = self.root / "proj.json"
        valid_project.write_text(
            json.dumps({"version": 1, "source": "valid.mp4", "canvas": {"width": 320, "height": 180}}),
            encoding="utf-8",
        )
        bad_project = self.root / "bad_proj.json"
        bad_project.write_text(
            json.dumps(
                {
                    "version": 1,
                    "source": "valid.mp4",
                    "zooms": [{"start": 0.0, "end": 5.0, "scale": 2.0, "center": [0.5, 0.5]}],
                }
            ),
            encoding="utf-8",
        )

        # Schema-level rejections via load_sequence.
        schema_bad_cases: list[dict] = [
            {"version": 2, "scenes": [{"name": "a", "file": "valid.mp4"}]},
            {"version": True, "scenes": [{"name": "a", "file": "valid.mp4"}]},
            {"version": 1, "unknownKey": 1, "scenes": [{"name": "a", "file": "valid.mp4"}]},
            {"version": 1, "scenes": []},
            {"version": 1, "scenes": [{"name": "  ", "file": "valid.mp4"}]},
            {"version": 1, "scenes": [{"name": "a\nb", "file": "valid.mp4"}]},
            {
                "version": 1,
                "scenes": [
                    {"name": "dup", "file": "valid.mp4"},
                    {"name": "dup", "file": "valid.mp4"},
                ],
            },
            {"version": 1, "scenes": [{"name": "neither"}]},
            {"version": 1, "scenes": [{"name": "both", "file": "valid.mp4", "project": "proj.json"}]},
            {"version": 1, "scenes": [{"name": "missing", "file": "nope.mp4"}]},
            {"version": 1, "scenes": [{"name": "dir", "file": "subdir"}]},
            {"version": 1, "scenes": [{"name": "bad-trim", "file": "valid.mp4", "trimStart": 0.5, "trimEnd": 0.5}]},
            {"version": 1, "scenes": [{"name": "neg-trim", "file": "valid.mp4", "trimStart": -0.1}]},
            {"version": 1, "scenes": [{"name": "bad-speed", "file": "valid.mp4", "speed": 0.1}]},
            {"version": 1, "scenes": [{"name": "bool-speed", "file": "valid.mp4", "speed": True}]},
            {"version": 1, "scenes": [{"name": "bad-hold", "file": "valid.mp4", "holdLast": -1}]},
            {"version": 1, "scenes": [{"name": "bad-gain", "file": "valid.mp4", "gain": 99}]},
            {"version": 1, "scenes": [{"name": "bad-fit", "file": "valid.mp4", "fit": "stretch"}]},
            {"version": 1, "canvas": {"width": 321}, "scenes": [{"name": "a", "file": "valid.mp4"}]},
            {"version": 1, "canvas": {"fps": True}, "scenes": [{"name": "a", "file": "valid.mp4"}]},
            {"version": 1, "canvas": {"background": "black"}, "scenes": [{"name": "a", "file": "valid.mp4"}]},
            {"version": 1, "audio": {"channels": 6}, "scenes": [{"name": "a", "file": "valid.mp4"}]},
            {"version": 1, "audio": {"sampleRate": 1000}, "scenes": [{"name": "a", "file": "valid.mp4"}]},
            {
                "version": 1,
                "audio": {"narration": {"source": "vo.wav", "loop": "yes"}},
                "scenes": [{"name": "a", "file": "valid.mp4"}],
            },
        ]
        for idx, payload in enumerate(schema_bad_cases):
            with self.subTest(schema_case=idx):
                path = self._write_seq(payload, f"bad_schema_{idx}.json")
                with self.assertRaises(ValueError):
                    load_sequence(path)

        # Raw JSON edge cases: duplicate keys and non-finite numbers.
        dup_path = self.root / "dup_keys.json"
        dup_path.write_text('{"version": 1, "version": 1, "scenes": []}', encoding="utf-8")
        with self.assertRaises(ValueError):
            load_sequence(dup_path)

        nan_path = self.root / "nan.json"
        nan_path.write_text(
            '{"version": 1, "scenes": [{"name": "a", "file": "valid.mp4", "speed": NaN}]}',
            encoding="utf-8",
        )
        with self.assertRaises(ValueError):
            load_sequence(nan_path)

        # Runtime/media rejections via assemble(), verifying existing output stays untouched.
        out = self.root / "existing.mp4"
        out.write_bytes(b"existing movie bytes")

        runtime_bad_cases: list[dict] = [
            # trimEnd past clip duration
            {"version": 1, "scenes": [{"name": "a", "file": "valid.mp4", "trimEnd": 5.0}]},
            # trimStart past clip duration
            {"version": 1, "scenes": [{"name": "a", "file": "valid.mp4", "trimStart": 2.0}]},
            # segment shorter than 1 frame after speed (0.05 / 8.0 = 0.00625s < 1/30s)
            {
                "version": 1,
                "canvas": {"fps": 30},
                "scenes": [{"name": "a", "file": "valid.mp4", "trimEnd": 0.05, "speed": 8.0}],
            },
            # audio-only file used as video scene
            {"version": 1, "scenes": [{"name": "a", "file": "vo.wav"}]},
            # silent video used as audio narration overlay
            {
                "version": 1,
                "audio": {"narration": {"source": "silent.mp4"}},
                "scenes": [{"name": "a", "file": "valid.mp4"}],
            },
            # overlay start past assembled duration
            {
                "version": 1,
                "audio": {"narration": {"source": "vo.wav", "start": 2.0}},
                "scenes": [{"name": "a", "file": "valid.mp4"}],
            },
            # overlay fadeIn + fadeOut exceeds active duration
            {
                "version": 1,
                "audio": {"music": {"source": "vo.wav", "fadeIn": 0.6, "fadeOut": 0.6}},
                "scenes": [{"name": "a", "file": "valid.mp4"}],
            },
            # project whose timeline effects exceed its source duration
            {"version": 1, "scenes": [{"name": "a", "project": "bad_proj.json"}]},
        ]
        for idx, payload in enumerate(runtime_bad_cases):
            with self.subTest(runtime_case=idx):
                path = self._write_seq(payload, f"bad_runtime_{idx}.json")
                with self.assertRaises((ValueError, RuntimeError)):
                    assemble(path, out)
                self.assertEqual(out.read_bytes(), b"existing movie bytes")

        # Output safety rejections: wrong suffix, overwriting input/project/source/audio.
        good_seq = self._write_seq(
            {
                "version": 1,
                "audio": {"narration": {"source": "vo.wav"}},
                "scenes": [
                    {"name": "a", "project": "proj.json"},
                    {"name": "b", "file": "silent.mp4"},
                ],
            },
            "good.json",
        )
        for bad_out in (self.root / "out.mov", clip, silent, audio, valid_project, good_seq, subdir):
            with self.subTest(bad_out=bad_out.name):
                with self.assertRaises(ValueError):
                    assemble(good_seq, bad_out)

        # Atomic preservation when output verification fails after encoding.
        with mock.patch(
            "stillloom_video.sequence._verify_output",
            side_effect=RuntimeError("simulated corrupt output"),
        ):
            with self.assertRaises(RuntimeError):
                assemble(good_seq, out)
        self.assertEqual(out.read_bytes(), b"existing movie bytes")
        leftover_tmps = list(self.root.glob("*.tmp.mp4"))
        self.assertEqual(leftover_tmps, [])


if __name__ == "__main__":
    unittest.main()
