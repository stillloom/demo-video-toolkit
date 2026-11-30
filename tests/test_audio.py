"""Real FFmpeg and sequence integration tests for audio cleanup and silence cutting."""

from __future__ import annotations

import json
import os
from pathlib import Path
import re
import subprocess
import tempfile
import unittest

from stillloom_video.audio import _parse_silences, clean_audio, cut_silence
from stillloom_video.sequence import assemble, load_sequence


def _ffprobe(path: Path) -> dict:
    raw = subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_format",
            "-show_streams",
            "-of",
            "json",
            str(path),
        ],
        stderr=subprocess.DEVNULL,
    )
    return json.loads(raw)


def _measure_volume(path: Path, ss: float | None = None, duration: float | None = None) -> tuple[float, float]:
    cmd = ["ffmpeg", "-nostdin", "-hide_banner", "-v", "info"]
    if ss is not None:
        cmd.extend(["-ss", f"{ss:.6f}"])
    if duration is not None:
        cmd.extend(["-t", f"{duration:.6f}"])
    cmd.extend(["-i", str(path), "-af", "volumedetect", "-f", "null", "-"])
    completed = subprocess.run(cmd, capture_output=True, text=True, check=True)
    mean_match = re.search(r"mean_volume:\s*([-+]?\d+(?:\.\d+)?)\s*dB", completed.stderr)
    max_match = re.search(r"max_volume:\s*([-+]?\d+(?:\.\d+)?)\s*dB", completed.stderr)
    assert mean_match and max_match, completed.stderr
    return float(mean_match.group(1)), float(max_match.group(1))


def _make_av_clip(path: Path, audio_expr: str, duration: float, *, fps: int = 30) -> None:
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            f"testsrc2=size=320x180:rate={fps}:duration={duration}",
            "-f",
            "lavfi",
            "-i",
            audio_expr,
            "-shortest",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            str(path),
        ],
        check=True,
    )


class AudioPolishTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

    def test_clean_audio_denoises_levels_and_keeps_video_timing(self):
        src = self.root / "noisy_demo.mp4"
        subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-y",
                "-f",
                "lavfi",
                "-i",
                "testsrc2=size=320x180:rate=30:duration=4",
                "-f",
                "lavfi",
                "-i",
                "aevalsrc='(lt(t,1.2)+gt(t,2.8))*0.05*sin(2*PI*440*t)+0.04*sin(2*PI*50*t)':s=48000:d=4",
                "-f",
                "lavfi",
                "-i",
                "anoisesrc=color=white:amplitude=0.01:sample_rate=48000:duration=4",
                "-filter_complex",
                "[1:a][2:a]amix=inputs=2:duration=first:normalize=0[a]",
                "-map",
                "0:v:0",
                "-map",
                "[a]",
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-c:a",
                "aac",
                "-b:a",
                "192k",
                str(src),
            ],
            check=True,
        )

        src_tone_db, _ = _measure_volume(src, 0.1, 1.0)
        src_gap_db, _ = _measure_volume(src, 1.4, 1.2)
        src_snr = src_tone_db - src_gap_db

        out = self.root / "polished" / "clean_demo.mp4"
        result = clean_audio(src, out)
        json.dumps(result, allow_nan=False)

        self.assertEqual(result["output"], str(out.resolve()))
        self.assertEqual(result["format"], "mp4")
        self.assertTrue(result["has_video"])
        self.assertTrue(result["has_audio"])
        self.assertTrue(result["normalized"])
        self.assertIsInstance(result["input_lufs"], float)
        self.assertEqual(result["target_lufs"], -16.0)
        self.assertEqual(result["bytes"], out.stat().st_size)

        src_meta = _ffprobe(src)
        out_meta = _ffprobe(out)
        self.assertEqual([s["codec_type"] for s in out_meta["streams"]], ["video", "audio"])
        self.assertEqual(out_meta["streams"][0]["codec_name"], "h264")
        self.assertEqual(
            (out_meta["streams"][0]["width"], out_meta["streams"][0]["height"]),
            (src_meta["streams"][0]["width"], src_meta["streams"][0]["height"]),
        )
        self.assertEqual(out_meta["streams"][0]["nb_frames"], src_meta["streams"][0]["nb_frames"])
        self.assertAlmostEqual(
            float(out_meta["streams"][0]["duration"]),
            float(src_meta["streams"][0]["duration"]),
            delta=0.05,
        )
        self.assertAlmostEqual(
            float(out_meta["streams"][1]["duration"]),
            float(src_meta["streams"][0]["duration"]),
            delta=0.1,
        )

        out_tone_db, out_max_db = _measure_volume(out, 0.1, 1.0)
        out_gap_db, _ = _measure_volume(out, 1.4, 1.2)
        out_snr = out_tone_db - out_gap_db

        # Denoise improves tone-to-gap SNR and loudnorm levels the quiet tone upward.
        self.assertGreater(out_snr, src_snr + 4.0)
        self.assertGreater(out_tone_db, src_tone_db + 6.0)
        self.assertLessEqual(out_max_db, -0.5)

    def test_clean_audio_handles_loud_silent_and_audio_only_inputs(self):
        # Very loud audio is brought down cleanly.
        loud = self.root / "loud.mp4"
        _make_av_clip(loud, "aevalsrc='0.95*sin(2*PI*440*t)':s=48000:d=2", 2.0)
        loud_out = self.root / "loud_clean.mp4"
        loud_res = clean_audio(loud, loud_out)
        self.assertTrue(loud_res["normalized"])
        mean_db, max_db = _measure_volume(loud_out)
        self.assertAlmostEqual(mean_db, -15.5, delta=3.0)
        self.assertLessEqual(max_db, -1.0)

        # Pure digital silence must not trigger FFmpeg loudnorm NaN/Inf errors.
        silent = self.root / "silent_audio.mp4"
        _make_av_clip(silent, "anullsrc=r=48000:cl=stereo:d=2", 2.0)
        silent_out = self.root / "silent_clean.mp4"
        silent_res = clean_audio(silent, silent_out)
        json.dumps(silent_res, allow_nan=False)
        self.assertFalse(silent_res["normalized"])
        self.assertIsNone(silent_res["input_lufs"])
        self.assertAlmostEqual(silent_res["duration"], 2.0, delta=0.05)

        # Audio-only WAV narration stem is cleaned and leveled cleanly.
        wav_src = self.root / "narration.wav"
        subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-y",
                "-f",
                "lavfi",
                "-i",
                "aevalsrc='0.05*sin(2*PI*440*t)':s=22050:d=2",
                str(wav_src),
            ],
            check=True,
        )
        wav_out = self.root / "narration_clean.wav"
        wav_res = clean_audio(wav_src, wav_out)
        self.assertFalse(wav_res["has_video"])
        self.assertTrue(wav_res["has_audio"])
        self.assertTrue(wav_res["normalized"])
        self.assertEqual(wav_res["sample_rate"], 22050)
        self.assertAlmostEqual(wav_res["duration"], 2.0, delta=0.05)
        wav_mean, _ = _measure_volume(wav_out)
        self.assertGreater(wav_mean, -20.0)

    def test_cut_silence_tone_silence_tone_rebases_and_assembles(self):
        media_dir = self.root / "media"
        media_dir.mkdir()
        src = media_dir / "tone_silence_tone.mp4"
        _make_av_clip(
            src,
            "aevalsrc='(lt(t,1.2)+gt(t,2.8))*0.2*sin(2*PI*440*t)':s=48000:d=4",
            4.0,
        )

        seq_path = self.root / "edits" / "nested" / "cut.sequence.json"
        result = cut_silence(src, seq_path, threshold=-38, gap=0.8, padding=0.16)
        json.dumps(result, allow_nan=False)

        self.assertEqual(result["sequence"], str(seq_path.resolve()))
        self.assertEqual(result["output"], str(seq_path.resolve()))
        self.assertFalse(result["kept_full_clip"])
        self.assertEqual(result["scenes"], 2)
        self.assertEqual(len(result["silences"]), 1)
        self.assertAlmostEqual(result["silences"][0]["start"], 1.2, delta=0.08)
        self.assertAlmostEqual(result["silences"][0]["end"], 2.8, delta=0.08)

        # Verify media-relative source rebasing in generated JSON.
        raw_doc = json.loads(seq_path.read_text(encoding="utf-8"))
        expected_rel = os.path.relpath(src.resolve(), seq_path.parent.resolve())
        self.assertEqual(result["source"], expected_rel)
        self.assertFalse(Path(expected_rel).is_absolute())
        self.assertEqual([s["file"] for s in raw_doc["scenes"]], [expected_rel, expected_rel])

        seg1, seg2 = result["segments"]
        self.assertAlmostEqual(seg1["start"], 0.0, delta=0.02)
        self.assertAlmostEqual(seg1["end"], 1.36, delta=0.08)
        self.assertAlmostEqual(seg2["start"], 2.64, delta=0.08)
        self.assertAlmostEqual(seg2["end"], 4.0, delta=0.02)
        self.assertAlmostEqual(result["retained_duration"], 2.72, delta=0.15)
        self.assertAlmostEqual(result["removed_duration"], 1.28, delta=0.15)

        # Sequence validates with load_sequence and assembles cleanly to a shortened MP4.
        loaded = load_sequence(seq_path)
        self.assertEqual(len(loaded["scenes"]), 2)

        assembled_mp4 = self.root / "out" / "assembled.mp4"
        asm = assemble(seq_path, assembled_mp4)
        self.assertTrue(asm["has_audio"])
        self.assertAlmostEqual(asm["duration"], result["retained_duration"], delta=0.15)
        self.assertLess(asm["duration"], 3.1)

    def test_cut_silence_accounts_for_leading_trailing_and_audio_offsets(self):
        # 1. Leading and trailing silence in an aligned track.
        lead_trail = self.root / "lead_trail.mp4"
        _make_av_clip(
            lead_trail,
            "aevalsrc='between(t,1.5,3.0)*0.2*sin(2*PI*440*t)':s=48000:d=4.5",
            4.5,
        )
        seq_lt = self.root / "lead_trail.json"
        res_lt = cut_silence(lead_trail, seq_lt, threshold=-38, gap=0.8, padding=0.16)
        self.assertFalse(res_lt["kept_full_clip"])
        self.assertEqual(res_lt["scenes"], 1)
        self.assertAlmostEqual(res_lt["segments"][0]["start"], 1.34, delta=0.08)
        self.assertAlmostEqual(res_lt["segments"][0]["end"], 3.16, delta=0.08)

        # 2. Audio starts late (+1.4s) AND ends early (at 2.6s) on a 4.0s video.
        late_short = self.root / "late_short.mp4"
        subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-y",
                "-f",
                "lavfi",
                "-i",
                "testsrc2=size=320x180:rate=30:duration=4",
                "-itsoffset",
                "1.4",
                "-f",
                "lavfi",
                "-i",
                "aevalsrc='0.2*sin(2*PI*440*t)':s=48000:d=1.2",
                "-map",
                "0:v:0",
                "-map",
                "1:a:0",
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-c:a",
                "aac",
                "-b:a",
                "192k",
                str(late_short),
            ],
            check=True,
        )
        seq_ls = self.root / "late_short.json"
        res_ls = cut_silence(late_short, seq_ls, threshold=-38, gap=0.8, padding=0.16)
        self.assertFalse(res_ls["kept_full_clip"])
        self.assertEqual(res_ls["scenes"], 1)
        self.assertAlmostEqual(res_ls["segments"][0]["start"], 1.24, delta=0.12)
        self.assertAlmostEqual(res_ls["segments"][0]["end"], 2.76, delta=0.12)
        asm_ls = assemble(seq_ls, self.root / "late_short_cut.mp4")
        self.assertAlmostEqual(asm_ls["duration"], 1.52, delta=0.2)
        mean_db, _ = _measure_volume(self.root / "late_short_cut.mp4")
        self.assertGreater(mean_db, -25.0)

        # 3. Audio starts early (video starts at +0.5s while audio starts at 0.0s).
        # Container audio has tone in [0, 1.5] & [3.0, 3.5] => video timeline [0, 1.0] & [2.5, 3.0].
        early_audio = self.root / "early_audio.mp4"
        subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-y",
                "-itsoffset",
                "0.5",
                "-f",
                "lavfi",
                "-i",
                "testsrc2=size=320x180:rate=30:duration=3",
                "-f",
                "lavfi",
                "-i",
                "aevalsrc='(lt(t,1.5)+gt(t,3.0))*0.2*sin(2*PI*440*t)':s=48000:d=3.5",
                "-map",
                "0:v:0",
                "-map",
                "1:a:0",
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-c:a",
                "aac",
                "-b:a",
                "192k",
                str(early_audio),
            ],
            check=True,
        )
        seq_ea = self.root / "early_audio.json"
        res_ea = cut_silence(early_audio, seq_ea, threshold=-38, gap=0.8, padding=0.16)
        self.assertFalse(res_ea["kept_full_clip"])
        self.assertEqual(res_ea["scenes"], 2)
        self.assertAlmostEqual(res_ea["segments"][0]["start"], 0.0, delta=0.05)
        self.assertAlmostEqual(res_ea["segments"][0]["end"], 1.16, delta=0.12)
        self.assertAlmostEqual(res_ea["segments"][1]["start"], 2.34, delta=0.12)
        self.assertAlmostEqual(res_ea["segments"][1]["end"], 3.0, delta=0.05)

    def test_cut_silence_preserves_silent_demos_without_meaningful_speech(self):
        # 1. Video with no audio track at all.
        no_audio = self.root / "no_audio.mp4"
        subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-y",
                "-f",
                "lavfi",
                "-i",
                "testsrc2=size=320x180:rate=30:duration=2.5",
                "-an",
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                str(no_audio),
            ],
            check=True,
        )
        seq_na = self.root / "no_audio.json"
        res_na = cut_silence(no_audio, seq_na)
        self.assertTrue(res_na["kept_full_clip"])
        self.assertEqual(res_na["scenes"], 1)
        self.assertAlmostEqual(res_na["retained_duration"], 2.5, delta=0.05)
        load_sequence(seq_na)
        asm_na = assemble(seq_na, self.root / "no_audio_out.mp4")
        self.assertFalse(asm_na["has_audio"])
        self.assertAlmostEqual(asm_na["duration"], 2.5, delta=0.1)

        # 2. Video with completely silent audio stream.
        all_silent = self.root / "all_silent.mp4"
        _make_av_clip(all_silent, "anullsrc=r=48000:cl=stereo:d=3", 3.0)
        seq_as = self.root / "all_silent.json"
        res_as = cut_silence(all_silent, seq_as)
        self.assertTrue(res_as["kept_full_clip"])
        self.assertEqual(res_as["scenes"], 1)
        self.assertAlmostEqual(res_as["retained_duration"], 3.0, delta=0.05)

        # 3. Video with sub-threshold background hum only (no meaningful speech).
        quiet_hum = self.root / "quiet_hum.mp4"
        _make_av_clip(quiet_hum, "aevalsrc='0.001*sin(2*PI*220*t)':s=48000:d=3", 3.0)
        seq_qh = self.root / "quiet_hum.json"
        res_qh = cut_silence(quiet_hum, seq_qh, threshold=-38)
        self.assertTrue(res_qh["kept_full_clip"])
        self.assertEqual(res_qh["scenes"], 1)
        self.assertAlmostEqual(res_qh["retained_duration"], 3.0, delta=0.05)

        # 4. Video with only a 20ms click in an otherwise silent recording.
        tiny_click = self.root / "tiny_click.mp4"
        _make_av_clip(
            tiny_click,
            "aevalsrc='between(t,1.0,1.02)*0.25*sin(2*PI*440*t)':s=48000:d=3",
            3.0,
        )
        seq_tc = self.root / "tiny_click.json"
        res_tc = cut_silence(tiny_click, seq_tc)
        self.assertTrue(res_tc["kept_full_clip"])
        self.assertEqual(res_tc["scenes"], 1)
        self.assertAlmostEqual(res_tc["retained_duration"], 3.0, delta=0.05)

    def test_cut_silence_large_padding_merges_and_end_to_end_polish_pipeline(self):
        src = self.root / "raw_demo.mp4"
        _make_av_clip(
            src,
            "aevalsrc='(lt(t,1.2)+gt(t,2.8))*0.06*sin(2*PI*440*t)':s=48000:d=4",
            4.0,
        )

        # Padding >= half the silence gap merges the two segments back into one full clip.
        merged_seq = self.root / "merged.json"
        merged_res = cut_silence(src, merged_seq, threshold=-38, gap=0.8, padding=0.9)
        self.assertTrue(merged_res["kept_full_clip"])
        self.assertEqual(merged_res["scenes"], 1)
        self.assertAlmostEqual(merged_res["retained_duration"], 4.0, delta=0.05)

        # Full workflow: clean_audio -> cut_silence -> assemble.
        cleaned = self.root / "cleaned.mp4"
        clean_res = clean_audio(src, cleaned)
        self.assertTrue(clean_res["normalized"])

        seq = self.root / "polished.sequence.json"
        cut_res = cut_silence(cleaned, seq, threshold=-38, gap=0.8, padding=0.16)
        self.assertFalse(cut_res["kept_full_clip"])
        self.assertEqual(cut_res["scenes"], 2)

        final = self.root / "final.mp4"
        asm = assemble(seq, final)
        self.assertTrue(asm["has_audio"])
        self.assertAlmostEqual(asm["duration"], 2.72, delta=0.2)

    def test_validation_and_never_overwrite_inputs(self):
        src = self.root / "source.mp4"
        _make_av_clip(src, "aevalsrc='0.2*sin(2*PI*440*t)':s=48000:d=1.5", 1.5)
        original_bytes = src.read_bytes()

        symlink = self.root / "alias.mp4"
        symlink.symlink_to(src)
        hardlink = self.root / "hardlink.mp4"
        os.link(src, hardlink)

        for target in (src, symlink, hardlink):
            with self.assertRaisesRegex(ValueError, "overwrite"):
                clean_audio(src, target)

        json_alias = self.root / "alias.json"
        json_alias.symlink_to(src)
        with self.assertRaisesRegex(ValueError, "overwrite"):
            cut_silence(src, json_alias)

        self.assertEqual(src.read_bytes(), original_bytes)

        # Video without audio cannot be cleaned.
        silent_vid = self.root / "video_only.mp4"
        subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-y",
                "-f",
                "lavfi",
                "-i",
                "testsrc2=size=320x180:rate=24:duration=1",
                "-an",
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                str(silent_vid),
            ],
            check=True,
        )
        with self.assertRaisesRegex(ValueError, "no audio stream"):
            clean_audio(silent_vid, self.root / "cannot_clean.mp4")

        # Extension & parameter errors.
        with self.assertRaisesRegex(ValueError, "unsupported video output extension"):
            clean_audio(src, self.root / "bad.wav")
        with self.assertRaisesRegex(ValueError, "must end in .json"):
            cut_silence(src, self.root / "bad.mp4")
        with self.assertRaisesRegex(ValueError, "threshold"):
            cut_silence(src, self.root / "out.json", threshold=5)
        with self.assertRaisesRegex(ValueError, "threshold"):
            cut_silence(src, self.root / "out.json", threshold=True)
        with self.assertRaisesRegex(ValueError, "gap"):
            cut_silence(src, self.root / "out.json", gap=0)
        with self.assertRaisesRegex(ValueError, "padding"):
            cut_silence(src, self.root / "out.json", padding=-0.1)

        # Existing destination stays intact on failure and no temp files remain.
        existing_mp4 = self.root / "existing.mp4"
        existing_mp4.write_bytes(b"keep-mp4")
        existing_json = self.root / "existing.json"
        existing_json.write_text('{"keep": true}\n', encoding="utf-8")
        corrupt = self.root / "corrupt.mp4"
        corrupt.write_bytes(b"not media")

        with self.assertRaises((RuntimeError, ValueError)):
            clean_audio(corrupt, existing_mp4)
        with self.assertRaises((RuntimeError, ValueError)):
            cut_silence(corrupt, existing_json)

        self.assertEqual(existing_mp4.read_bytes(), b"keep-mp4")
        self.assertEqual(existing_json.read_text(encoding="utf-8"), '{"keep": true}\n')
        self.assertEqual(list(self.root.glob(".*.tmp.*")), [])

    def test_clean_audio_preserves_delayed_audio_offset_and_parse_silences_edges(self):
        # Delayed audio (+1.2s) must stay aligned at +1.2s after cleaning.
        delayed = self.root / "delayed.mp4"
        subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-y",
                "-f",
                "lavfi",
                "-i",
                "testsrc2=size=320x180:rate=30:duration=3",
                "-itsoffset",
                "1.2",
                "-f",
                "lavfi",
                "-i",
                "aevalsrc='0.06*sin(2*PI*440*t)':s=48000:d=1.8",
                "-map",
                "0:v:0",
                "-map",
                "1:a:0",
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-c:a",
                "aac",
                "-b:a",
                "192k",
                str(delayed),
            ],
            check=True,
        )
        cleaned = self.root / "delayed_clean.mp4"
        res = clean_audio(delayed, cleaned)
        self.assertTrue(res["normalized"])
        self.assertAlmostEqual(res["duration"], 3.0, delta=0.05)
        lead_db, _ = _measure_volume(cleaned, 0.1, 0.9)
        tone_db, _ = _measure_volume(cleaned, 1.4, 1.2)
        self.assertLess(lead_db, -55.0)
        self.assertGreater(tone_db, -20.0)

        # Scientific notation timestamps and open trailing silence_start at EOF.
        fake_stderr = (
            "[silencedetect @ 0x1] silence_start: -2.08333e-05\n"
            "[silencedetect @ 0x1] silence_end: 1.25 | silence_duration: 1.25002\n"
            "[silencedetect @ 0x1] silence_start: 2.5\n"
        )
        parsed = _parse_silences(fake_stderr, 4.0)
        self.assertEqual(parsed, [(0.0, 1.25), (2.5, 4.0)])


if __name__ == "__main__":
    unittest.main()
