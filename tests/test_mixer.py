"""Real-audio, timing, DSP, safety, and validation tests for stillloom_video.mixer."""

from __future__ import annotations

import json
import math
from pathlib import Path
import subprocess
import tempfile
import tracemalloc
import unittest
from unittest import mock
import wave

import numpy as np

from stillloom_video import mixer as mixer_mod
from stillloom_video.mixer import load_mix, mix_audio

REPO_ROOT = Path(__file__).resolve().parent.parent


def _read_wav_float(path: Path) -> tuple[np.ndarray, int, int, int]:
    """Decode a 16-bit or 24-bit PCM WAV directly into float64 [-1, 1] array (frames, ch)."""
    with wave.open(str(path), "rb") as wav:
        sr = wav.getframerate()
        ch = wav.getnchannels()
        sw = wav.getsampwidth()
        nframes = wav.getnframes()
        raw = wav.readframes(nframes)
    if sw == 2:
        data = np.frombuffer(raw, dtype="<i2").astype(np.float64) / 32767.0
    elif sw == 3:
        b = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3)
        padded = np.empty((b.shape[0], 4), dtype=np.uint8)
        padded[:, :3] = b
        padded[:, 3] = np.where((b[:, 2] & 0x80) != 0, 0xFF, 0x00)
        vals = padded.view("<i4").reshape(-1)
        data = vals.astype(np.float64) / 8388607.0
    else:
        raise AssertionError(f"unexpected sample width {sw}")
    return data.reshape((nframes, ch)), sr, ch, sw * 8


def _ffprobe_audio(path: Path) -> dict:
    out = subprocess.check_output(
        ["ffprobe", "-v", "error", "-show_streams", "-show_format", "-of", "json", str(path)],
        stdin=subprocess.DEVNULL,
    )
    return json.loads(out)


def _write_wav_pcm16(path: Path, samples: np.ndarray, sample_rate: int) -> None:
    if samples.ndim == 1:
        samples = samples[:, None]
    pcm = np.clip(np.rint(samples * 32767.0), -32768.0, 32767.0).astype("<i2")
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(samples.shape[1])
        wav.setsampwidth(2)
        wav.setframerate(sample_rate)
        wav.writeframes(pcm.tobytes())


def _rms(arr: np.ndarray, start_s: float, end_s: float, sr: int) -> float:
    i0 = max(0, int(round(start_s * sr)))
    i1 = min(len(arr), int(round(end_s * sr)))
    seg = arr[i0:i1]
    return float(np.sqrt(np.mean(seg * seg))) if seg.size else 0.0


def _dominant_freq(mono: np.ndarray, sr: int) -> float:
    win = np.hanning(len(mono))
    spec = np.abs(np.fft.rfft(mono * win))
    freqs = np.fft.rfftfreq(len(mono), d=1.0 / sr)
    return float(freqs[int(np.argmax(spec))])


class MixerTest(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def _write_project(self, payload: dict, name: str = "mix.json") -> Path:
        path = self.root / name
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return path

    def test_exact_placement_timing_and_frequency(self) -> None:
        sr = 48000
        proj = self._write_project(
            {
                "version": 1,
                "duration": 1.0,
                "sampleRate": sr,
                "channels": 2,
                "tracks": [
                    {
                        "name": "beep",
                        "type": "tone",
                        "waveform": "sine",
                        "frequency": 440,
                        "start": 0.25,
                        "duration": 0.5,
                        "volume": 0.5,
                    }
                ],
            }
        )
        out = self.root / "out.wav"
        res = mix_audio(proj, out)

        self.assertEqual(res["format"], "wav")
        self.assertEqual(res["codec"], "pcm_s16le")
        self.assertEqual(res["sampleRate"], sr)
        self.assertEqual(res["channels"], 2)
        self.assertEqual(res["bitDepth"], 16)
        self.assertEqual(res["frames"], sr)
        self.assertAlmostEqual(res["duration"], 1.0, places=6)
        self.assertAlmostEqual(res["peak"], 0.5, places=3)
        self.assertEqual(res["clippedSamples"], 0)
        json.dumps(res)

        samples, got_sr, got_ch, got_bits = _read_wav_float(out)
        self.assertEqual((got_sr, got_ch, got_bits), (sr, 2, 16))
        self.assertEqual(samples.shape, (sr, 2))

        # Exact silence before 0.25 s and from 0.75 s onward.
        self.assertEqual(float(np.max(np.abs(samples[:12000]))), 0.0)
        self.assertEqual(float(np.max(np.abs(samples[36000:]))), 0.0)
        # Active span has exact 440 Hz tone at peak 0.5 on both channels.
        active = samples[12000:36000]
        self.assertAlmostEqual(float(np.max(np.abs(active[:, 0]))), 0.5, places=3)
        self.assertAlmostEqual(float(np.max(np.abs(active[:, 1]))), 0.5, places=3)
        self.assertTrue(np.allclose(active[:, 0], active[:, 1], atol=1e-4))
        self.assertAlmostEqual(_dominant_freq(active[:, 0], sr), 440.0, delta=3.0)

    def test_waveforms_and_frequency_sweep(self) -> None:
        sr = 32000
        for wf in ("sine", "square", "triangle", "sawtooth"):
            with self.subTest(waveform=wf):
                proj = self._write_project(
                    {
                        "version": 1,
                        "duration": 0.4,
                        "sampleRate": sr,
                        "channels": 1,
                        "tracks": [
                            {
                                "name": wf,
                                "type": "tone",
                                "waveform": wf,
                                "frequency": 400,
                                "volume": 0.6,
                            }
                        ],
                    },
                    name=f"{wf}.json",
                )
                out = self.root / f"{wf}.wav"
                mix_audio(proj, out)
                samples, _, ch, _ = _read_wav_float(out)
                self.assertEqual(ch, 1)
                self.assertAlmostEqual(_dominant_freq(samples[:, 0], sr), 400.0, delta=5.0)
                if wf == "square":
                    self.assertAlmostEqual(float(np.mean(np.abs(samples[:, 0]))), 0.6, places=2)

        # Frequency chirp rises from 300 Hz to 1500 Hz.
        chirp_proj = self._write_project(
            {
                "version": 1,
                "duration": 1.0,
                "sampleRate": sr,
                "channels": 1,
                "tracks": [
                    {
                        "name": "riser",
                        "type": "tone",
                        "frequency": 300,
                        "endFrequency": 1500,
                        "volume": 0.5,
                    }
                ],
            },
            name="chirp.json",
        )
        chirp_out = self.root / "chirp.wav"
        mix_audio(chirp_proj, chirp_out)
        chirp, _, _, _ = _read_wav_float(chirp_out)
        f_early = _dominant_freq(chirp[: sr // 4, 0], sr)
        f_late = _dominant_freq(chirp[3 * sr // 4 :, 0], sr)
        self.assertLess(f_early, 650.0)
        self.assertGreater(f_late, 1100.0)

    def test_deterministic_seeded_noise_colors_and_trim(self) -> None:
        sr = 24000
        def render_noise(color: str, seed: int, name: str, trim_start: float = 0.0, dur: float = 1.0) -> Path:
            proj = self._write_project(
                {
                    "version": 1,
                    "duration": dur,
                    "sampleRate": sr,
                    "channels": 1,
                    "tracks": [
                        {
                            "name": "n",
                            "type": "noise",
                            "color": color,
                            "seed": seed,
                            "trimStart": trim_start,
                            "volume": 0.5,
                        }
                    ],
                },
                name=f"{name}.json",
            )
            out = self.root / f"{name}.wav"
            mix_audio(proj, out)
            return out

        w1 = render_noise("white", 123, "w1")
        w2 = render_noise("white", 123, "w2")
        w3 = render_noise("white", 999, "w3")
        self.assertEqual(w1.read_bytes(), w2.read_bytes())
        self.assertNotEqual(w1.read_bytes(), w3.read_bytes())

        # trimStart on seeded white noise matches exact tail of full stream.
        w_trim = render_noise("white", 123, "w_trim", trim_start=0.25, dur=0.5)
        full_arr, _, _, _ = _read_wav_float(w1)
        trim_arr, _, _, _ = _read_wav_float(w_trim)
        self.assertTrue(np.allclose(trim_arr, full_arr[6000:18000], atol=1e-4))

        # Looped trimmed noise repeats exact segment periodically.
        loop_noise_proj = self._write_project(
            {
                "version": 1,
                "duration": 0.5,
                "sampleRate": sr,
                "channels": 1,
                "tracks": [
                    {
                        "name": "loop-n",
                        "type": "noise",
                        "color": "white",
                        "seed": 123,
                        "trimStart": 0.0,
                        "trimEnd": 0.25,
                        "loop": True,
                        "volume": 0.5,
                    }
                ],
            },
            name="loop_noise.json",
        )
        loop_noise_out = self.root / "loop_noise.wav"
        mix_audio(loop_noise_proj, loop_noise_out)
        ln_arr, _, _, _ = _read_wav_float(loop_noise_out)
        self.assertTrue(np.array_equal(ln_arr[:6000], ln_arr[6000:12000]))

        # Spectral tilt: brown has higher low/high energy ratio than pink, and pink > white.
        pink = render_noise("pink", 77, "pink")
        brown = render_noise("brown", 77, "brown")

        def low_high_ratio(wav_path: Path) -> float:
            arr, rate, _, _ = _read_wav_float(wav_path)
            mag = np.abs(np.fft.rfft(arr[:, 0])) ** 2
            freqs = np.fft.rfftfreq(len(arr), d=1.0 / rate)
            low = float(np.mean(mag[(freqs >= 50) & (freqs <= 400)]))
            high = float(np.mean(mag[(freqs >= 3000) & (freqs <= 9000)]))
            return low / max(high, 1e-12)

        r_white = low_high_ratio(w1)
        r_pink = low_high_ratio(pink)
        r_brown = low_high_ratio(brown)
        self.assertGreater(r_pink, r_white * 4.0)
        self.assertGreater(r_brown, r_pink * 4.0)

    def test_silence_track_and_muted_track(self) -> None:
        proj = self._write_project(
            {
                "version": 1,
                "duration": 0.5,
                "sampleRate": 16000,
                "tracks": [
                    {"name": "quiet", "type": "silence"},
                    {"name": "muted-tone", "type": "tone", "frequency": 440, "mute": True},
                ],
            }
        )
        out = self.root / "silent.wav"
        res = mix_audio(proj, out)
        self.assertEqual(res["peak"], 0.0)
        arr, _, _, _ = _read_wav_float(out)
        self.assertEqual(float(np.max(np.abs(arr))), 0.0)

    def test_stereo_panning_and_stereo_file_preservation(self) -> None:
        sr = 32000
        # Stereo WAV with 440 Hz on L and 880 Hz on R
        t = np.arange(sr, dtype=np.float64) / sr
        stereo_src = self.root / "lr.wav"
        _write_wav_pcm16(
            stereo_src,
            np.column_stack([0.4 * np.sin(2 * math.pi * 440 * t), 0.4 * np.sin(2 * math.pi * 880 * t)]),
            sr,
        )

        # 1. Center stereo file preserves L and R channels independently.
        p_center = self._write_project(
            {
                "version": 1,
                "duration": 0.5,
                "sampleRate": sr,
                "channels": 2,
                "tracks": [{"name": "st", "type": "file", "file": "lr.wav", "pan": 0.0}],
            },
            name="center.json",
        )
        o_center = self.root / "center.wav"
        mix_audio(p_center, o_center)
        arr_c, _, _, _ = _read_wav_float(o_center)
        self.assertAlmostEqual(_dominant_freq(arr_c[:, 0], sr), 440.0, delta=3.0)
        self.assertAlmostEqual(_dominant_freq(arr_c[:, 1], sr), 880.0, delta=3.0)
        self.assertAlmostEqual(float(np.max(np.abs(arr_c[:, 0]))), 0.4, places=2)
        self.assertAlmostEqual(float(np.max(np.abs(arr_c[:, 1]))), 0.4, places=2)

        # 2. Hard-left, hard-right, and half-left pan on synthetic tones.
        p_pan = self._write_project(
            {
                "version": 1,
                "duration": 0.9,
                "sampleRate": sr,
                "channels": 2,
                "tracks": [
                    {"name": "left", "type": "tone", "frequency": 500, "start": 0.0, "duration": 0.3, "volume": 0.5, "pan": -1.0},
                    {"name": "right", "type": "tone", "frequency": 500, "start": 0.3, "duration": 0.3, "volume": 0.5, "pan": 1.0},
                    {"name": "mid-left", "type": "tone", "frequency": 500, "start": 0.6, "duration": 0.3, "volume": 0.5, "pan": -0.5},
                ],
            },
            name="pan.json",
        )
        o_pan = self.root / "pan.wav"
        mix_audio(p_pan, o_pan)
        arr_p, _, _, _ = _read_wav_float(o_pan)

        # [0.0, 0.3): left only
        self.assertAlmostEqual(float(np.max(np.abs(arr_p[:9600, 0]))), 0.5, places=3)
        self.assertEqual(float(np.max(np.abs(arr_p[:9600, 1]))), 0.0)
        # [0.3, 0.6): right only
        self.assertEqual(float(np.max(np.abs(arr_p[9600:19200, 0]))), 0.0)
        self.assertAlmostEqual(float(np.max(np.abs(arr_p[9600:19200, 1]))), 0.5, places=3)
        # [0.6, 0.9): left = 0.5, right = 0.5 * cos(pi/4)
        self.assertAlmostEqual(float(np.max(np.abs(arr_p[19200:, 0]))), 0.5, places=3)
        self.assertAlmostEqual(
            float(np.max(np.abs(arr_p[19200:, 1]))), 0.5 * math.cos(math.pi / 4), places=3
        )

        # 3. Stereo input downmixed cleanly to mono output (both 440 Hz and 880 Hz present).
        p_mono = self._write_project(
            {
                "version": 1,
                "duration": 0.5,
                "sampleRate": sr,
                "channels": 1,
                "tracks": [{"name": "downmix", "type": "file", "file": "lr.wav"}],
            },
            name="mono.json",
        )
        o_mono = self.root / "mono.wav"
        mix_audio(p_mono, o_mono)
        arr_m, _, ch_m, _ = _read_wav_float(o_mono)
        self.assertEqual(ch_m, 1)
        spec_m = np.abs(np.fft.rfft(arr_m[:, 0] * np.hanning(len(arr_m))))
        freqs_m = np.fft.rfftfreq(len(arr_m), d=1.0 / sr)
        e440 = float(np.max(spec_m[(freqs_m >= 430) & (freqs_m <= 450)]))
        e880 = float(np.max(spec_m[(freqs_m >= 870) & (freqs_m <= 890)]))
        self.assertGreater(e440, 500.0)
        self.assertGreater(e880, 500.0)

    def test_24bit_pcm_wav_and_ffprobe_verification(self) -> None:
        sr = 48000
        proj = self._write_project(
            {
                "version": 1,
                "duration": 0.25,
                "sampleRate": sr,
                "channels": 2,
                "bitDepth": 24,
                "tracks": [{"name": "hi-res", "type": "tone", "frequency": 1000, "volume": 0.75}],
            }
        )
        out = self.root / "out24.wav"
        res = mix_audio(proj, out)
        self.assertEqual(res["codec"], "pcm_s24le")
        self.assertEqual(res["bitDepth"], 24)

        arr, got_sr, got_ch, got_bits = _read_wav_float(out)
        self.assertEqual((got_sr, got_ch, got_bits), (sr, 2, 24))
        self.assertAlmostEqual(float(np.max(np.abs(arr))), 0.75, places=5)

        probe = _ffprobe_audio(out)
        stream = probe["streams"][0]
        self.assertEqual(stream["codec_name"], "pcm_s24le")
        self.assertEqual(int(stream["sample_rate"]), sr)
        self.assertEqual(int(stream["channels"]), 2)

    def test_file_trim_resample_mp4_and_looping_cached_and_streaming(self) -> None:
        # Build a 2.0 s mono 22050 Hz WAV: first 1.0 s = 300 Hz, second 1.0 s = 1200 Hz.
        src_sr = 22050
        t1 = np.arange(src_sr, dtype=np.float64) / src_sr
        sig = np.concatenate([0.5 * np.sin(2 * math.pi * 300 * t1), 0.5 * np.sin(2 * math.pi * 1200 * t1)])
        src_wav = self.root / "two_tones.wav"
        _write_wav_pcm16(src_wav, sig, src_sr)

        # Also create an MP4 container with an AAC audio stream.
        src_mp4 = self.root / "clip.mp4"
        subprocess.run(
            [
                "ffmpeg", "-nostdin", "-hide_banner", "-v", "error", "-y",
                "-f", "lavfi", "-i", "color=c=black:s=64x64:r=10:d=1",
                "-i", str(src_wav),
                "-t", "1", "-c:v", "libx264", "-c:a", "aac", str(src_mp4),
            ],
            stdin=subprocess.DEVNULL,
            check=True,
        )

        # Trim [1.0, 1.5] from two_tones.wav (should be 1200 Hz only) and loop for 1.5 s at 48 kHz.
        out_sr = 48000
        proj = self._write_project(
            {
                "version": 1,
                "duration": 2.0,
                "sampleRate": out_sr,
                "channels": 2,
                "tracks": [
                    {
                        "name": "trimmed-loop",
                        "type": "file",
                        "file": "two_tones.wav",
                        "start": 0.2,
                        "duration": 1.5,
                        "trimStart": 1.0,
                        "trimEnd": 1.5,
                        "loop": True,
                        "volume": 0.8,
                    }
                ],
            },
            name="loop.json",
        )
        out_cached = self.root / "loop_cached.wav"
        mix_audio(proj, out_cached)

        # Force streaming (uncached) loop path by shrinking cache threshold.
        out_streamed = self.root / "loop_streamed.wav"
        with mock.patch.object(mixer_mod, "_LOOP_CACHE_MAX_FRAMES", 1024):
            mix_audio(proj, out_streamed)

        arr_c, _, _, _ = _read_wav_float(out_cached)
        arr_s, _, _, _ = _read_wav_float(out_streamed)

        # Silence before 0.2 s and after 1.7 s.
        self.assertEqual(float(np.max(np.abs(arr_c[: int(0.2 * out_sr)]))), 0.0)
        self.assertEqual(float(np.max(np.abs(arr_c[int(1.7 * out_sr) :]))), 0.0)
        # All three loop iterations have 1200 Hz (not 300 Hz).
        for t0 in (0.25, 0.75, 1.25):
            seg = arr_c[int(t0 * out_sr) : int((t0 + 0.4) * out_sr), 0]
            self.assertAlmostEqual(_dominant_freq(seg, out_sr), 1200.0, delta=8.0)
        # Cached and uncached streaming loop outputs match tightly.
        self.assertTrue(np.allclose(arr_c, arr_s, atol=1e-3))

        # Verify MP4 container audio decoding works seamlessly.
        mp4_proj = self._write_project(
            {
                "version": 1,
                "duration": 0.8,
                "sampleRate": out_sr,
                "channels": 1,
                "tracks": [{"name": "vid-audio", "type": "file", "file": "clip.mp4", "duration": 0.8}],
            },
            name="mp4.json",
        )
        mp4_out = self.root / "mp4_out.wav"
        mix_audio(mp4_proj, mp4_out)
        mp4_arr, _, _, _ = _read_wav_float(mp4_out)
        self.assertAlmostEqual(_dominant_freq(mp4_arr[4000:-4000, 0], out_sr), 300.0, delta=6.0)

    def test_fades_curves_and_automation_and_multi_clip_track(self) -> None:
        sr = 24000
        # DC-like square wave? Better: 1000 Hz sine with linear fadeIn=0.25, fadeOut=0.25 over 1.0 s
        proj = self._write_project(
            {
                "version": 1,
                "duration": 1.0,
                "sampleRate": sr,
                "channels": 1,
                "tracks": [
                    {
                        "name": "faded",
                        "type": "tone",
                        "waveform": "square",
                        "frequency": 200,
                        "volume": 0.8,
                        "fadeIn": 0.25,
                        "fadeOut": 0.25,
                        "fadeCurve": "linear",
                    }
                ],
            },
            name="fade.json",
        )
        out = self.root / "fade.wav"
        mix_audio(proj, out)
        arr, _, _, _ = _read_wav_float(out)
        # Sample 0 and last sample are zero (click-free fades).
        self.assertAlmostEqual(abs(arr[0, 0]), 0.0, places=4)
        self.assertAlmostEqual(abs(arr[-1, 0]), 0.0, places=4)
        # Halfway through linear fade-in (0.125 s): amplitude ~ 0.4
        self.assertAlmostEqual(abs(arr[int(0.125 * sr), 0]), 0.4, places=2)
        # Middle plateau (0.5 s): amplitude ~ 0.8
        self.assertAlmostEqual(abs(arr[int(0.5 * sr), 0]), 0.8, places=2)
        # Halfway through linear fade-out (0.875 s): amplitude ~ 0.4
        self.assertAlmostEqual(abs(arr[int(0.875 * sr), 0]), 0.4, places=2)

        # Verify equalPower and smooth fade curves at quarter/mid fade points.
        for curve, u_test, expected_gain in (
            ("equalPower", 0.5, math.sin(math.pi / 4.0)),
            ("smooth", 0.25, 0.5 - 0.5 * math.cos(math.pi / 4.0)),
        ):
            with self.subTest(fadeCurve=curve):
                p_curve = self._write_project(
                    {
                        "version": 1,
                        "duration": 0.4,
                        "sampleRate": sr,
                        "channels": 1,
                        "tracks": [
                            {
                                "name": "c",
                                "type": "tone",
                                "waveform": "square",
                                "frequency": 200,
                                "volume": 1.0,
                                "fadeIn": 0.2,
                                "fadeCurve": curve,
                            }
                        ],
                    },
                    name=f"curve_{curve}.json",
                )
                o_curve = self.root / f"curve_{curve}.wav"
                mix_audio(p_curve, o_curve)
                c_arr, _, _, _ = _read_wav_float(o_curve)
                idx = int(round(u_test * 0.2 * sr))
                self.assertAlmostEqual(abs(c_arr[idx, 0]), expected_gain, places=2)

        # Track volume automation + clip-local automation + masterVolume + multi-clip placement.
        auto_proj = self._write_project(
            {
                "version": 1,
                "duration": 1.0,
                "sampleRate": sr,
                "channels": 2,
                "masterVolume": 0.5,
                "tracks": [
                    {
                        "name": "sfx",
                        "volume": 1.0,
                        "automation": [
                            {"at": 0.0, "volume": 0.2},
                            {"at": 0.5, "volume": 0.8},
                            {"at": 1.0, "volume": 0.2},
                        ],
                        "clips": [
                            {"type": "tone", "waveform": "square", "frequency": 250, "start": 0.0, "end": 0.5, "volume": 1.0, "pan": -1.0},
                            {
                                "type": "tone",
                                "waveform": "square",
                                "frequency": 250,
                                "start": 0.5,
                                "end": 1.0,
                                "volume": 1.0,
                                "pan": 1.0,
                                "automation": [{"at": 0.0, "volume": 0.5}, {"at": 0.5, "volume": 0.5}],
                            },
                        ],
                    }
                ],
            },
            name="auto.json",
        )
        auto_out = self.root / "auto.wav"
        mix_audio(auto_proj, auto_out)
        auto_arr, _, _, _ = _read_wav_float(auto_out)
        # At 0.0 s (clip 0, left): automation=0.2 * master=0.5 -> 0.1
        self.assertAlmostEqual(abs(auto_arr[5, 0]), 0.1, places=2)
        self.assertEqual(abs(auto_arr[5, 1]), 0.0)
        # At 0.25 s (clip 0, left): automation=0.5 * master=0.5 -> 0.25
        self.assertAlmostEqual(abs(auto_arr[int(0.25 * sr), 0]), 0.25, places=2)
        # At 0.75 s (clip 1, right): track_auto=0.5 * clip_auto=0.5 * master=0.5 -> 0.125
        self.assertEqual(abs(auto_arr[int(0.75 * sr), 0]), 0.0)
        self.assertAlmostEqual(abs(auto_arr[int(0.75 * sr), 1]), 0.125, places=2)

    def test_sidechain_ducking_out_of_order_and_muted_sidechain(self) -> None:
        sr = 32000
        # Declare bed BEFORE voiceover to verify topological evaluation order.
        # Put bed on left channel (pan=-1) and voice on right channel (pan=+1) so we can measure bed directly!
        proj = self._write_project(
            {
                "version": 1,
                "duration": 2.4,
                "sampleRate": sr,
                "channels": 2,
                "tracks": [
                    {
                        "name": "bed",
                        "type": "tone",
                        "frequency": 220,
                        "volume": 0.6,
                        "pan": -1.0,
                        "ducking": {
                            "source": "voice",
                            "amount": 0.75,
                            "threshold": 0.02,
                            "attack": 0.02,
                            "release": 0.08,
                        },
                    },
                    {
                        "name": "voice",
                        "type": "tone",
                        "frequency": 660,
                        "start": 0.6,
                        "duration": 0.8,
                        "volume": 0.5,
                        "pan": 1.0,
                    },
                ],
            },
            name="duck.json",
        )
        out = self.root / "duck.wav"
        mix_audio(proj, out)
        arr, _, _, _ = _read_wav_float(out)
        bed = arr[:, 0]

        rms_before = _rms(bed, 0.1, 0.5, sr)
        rms_during = _rms(bed, 0.85, 1.3, sr)
        rms_after = _rms(bed, 1.9, 2.3, sr)

        # Unducked bed RMS is 0.6 / sqrt(2) ~= 0.424; ducked by 0.75 -> ~0.25x (~0.106).
        self.assertAlmostEqual(rms_before, 0.6 / math.sqrt(2), places=2)
        self.assertLess(rms_during, rms_before * 0.32)
        self.assertGreater(rms_during, rms_before * 0.18)
        self.assertGreater(rms_after, rms_before * 0.92)

        # Muted sidechain must not duck the bed.
        proj_muted = self._write_project(
            {
                "version": 1,
                "duration": 1.2,
                "sampleRate": sr,
                "channels": 2,
                "tracks": [
                    {
                        "name": "bed",
                        "type": "tone",
                        "frequency": 220,
                        "volume": 0.6,
                        "pan": -1.0,
                        "ducking": {"source": "voice", "amount": 0.8},
                    },
                    {"name": "voice", "type": "tone", "frequency": 660, "mute": True, "pan": 1.0},
                ],
            },
            name="duck_muted.json",
        )
        out_m = self.root / "duck_muted.wav"
        mix_audio(proj_muted, out_m)
        arr_m, _, _, _ = _read_wav_float(out_m)
        self.assertAlmostEqual(_rms(arr_m[:, 0], 0.2, 1.0, sr), 0.6 / math.sqrt(2), places=2)

    def test_block_boundary_invariance_and_bounded_memory(self) -> None:
        sr = 24000
        t = np.arange(sr // 2, dtype=np.float64) / sr
        wav_src = self.root / "pulse.wav"
        _write_wav_pcm16(wav_src, 0.25 * np.sin(2 * math.pi * 750 * t), sr)

        # Mix combining tone, chirp, pink noise, local file, automation, fades, and ducking.
        spec = {
            "version": 1,
            "duration": 2.0,
            "sampleRate": sr,
            "channels": 2,
            "tracks": [
                {
                    "name": "bed",
                    "type": "tone",
                    "frequency": 220,
                    "endFrequency": 330,
                    "volume": 0.3,
                    "pan": -0.3,
                    "fadeIn": 0.2,
                    "fadeOut": 0.3,
                    "fadeCurve": "smooth",
                    "automation": [{"at": 0.0, "volume": 0.7}, {"at": 2.0, "volume": 1.0}],
                    "ducking": {"source": "lead", "amount": 0.5, "attack": 0.03, "release": 0.15},
                },
                {"name": "air", "type": "noise", "color": "pink", "seed": 55, "volume": 0.08},
                {"name": "lead", "type": "tone", "frequency": 520, "start": 0.5, "duration": 0.8, "volume": 0.4},
                {"name": "file-bed", "type": "file", "file": "pulse.wav", "start": 0.13, "duration": 1.4, "loop": True, "volume": 0.3},
            ],
        }
        proj = self._write_project(spec, name="blocks.json")
        out_big = self.root / "big_block.wav"
        out_small = self.root / "small_block.wav"

        with mock.patch.object(mixer_mod, "BLOCK_FRAMES", 16384):
            mix_audio(proj, out_big)
        with mock.patch.object(mixer_mod, "BLOCK_FRAMES", 1021):
            mix_audio(proj, out_small)

        a_big, _, _, _ = _read_wav_float(out_big)
        a_small, _, _, _ = _read_wav_float(out_small)
        # Tone, chirp, pink noise, fades, automation, and ducking are block-size invariant.
        self.assertLessEqual(float(np.max(np.abs(a_big - a_small))), 1.0 / 32767.0 + 1e-9)

        # Bounded memory on a longer 20 s 10-track stereo render (full mix would be ~30 MB float64).
        long_tracks = [
            {"name": f"t{i}", "type": "tone", "frequency": 110 + i * 35, "volume": 0.05, "pan": -0.8 + 0.16 * i}
            for i in range(10)
        ]
        long_proj = self._write_project(
            {"version": 1, "duration": 20.0, "sampleRate": 48000, "channels": 2, "tracks": long_tracks},
            name="long.json",
        )
        long_out = self.root / "long.wav"
        tracemalloc.start()
        try:
            res = mix_audio(long_proj, long_out)
            _, peak_bytes = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()

        self.assertEqual(res["frames"], 20 * 48000)
        # Peak Python/numpy traced heap stays well under 8 MB despite 19.2M float64 samples total.
        self.assertLess(peak_bytes, 8 * 1024 * 1024)

    def test_clipping_telemetry(self) -> None:
        proj = self._write_project(
            {
                "version": 1,
                "duration": 0.2,
                "sampleRate": 16000,
                "channels": 1,
                "tracks": [{"name": "hot", "type": "tone", "frequency": 440, "volume": 2.0}],
            }
        )
        out = self.root / "hot.wav"
        res = mix_audio(proj, out)
        self.assertGreater(res["peak"], 1.9)
        self.assertGreater(res["clippedSamples"], 100)
        arr, _, _, _ = _read_wav_float(out)
        self.assertLessEqual(float(np.max(np.abs(arr))), 1.0001)

    def test_output_cannot_overwrite_inputs_and_preserves_existing_on_error(self) -> None:
        src_wav = self.root / "input.wav"
        _write_wav_pcm16(src_wav, np.zeros(8000, dtype=np.float64), 16000)
        proj = self._write_project(
            {
                "version": 1,
                "duration": 0.5,
                "sampleRate": 16000,
                "tracks": [{"name": "src", "type": "file", "file": "input.wav", "mute": True}],
            },
            name="proj.wav",  # even if project itself ended in .wav
        )

        # Cannot overwrite input audio file (even when muted).
        with self.assertRaisesRegex(ValueError, "overwrite"):
            mix_audio(proj, src_wav)

        # Cannot overwrite via symlink to input audio file.
        link_wav = self.root / "alias.wav"
        link_wav.symlink_to(src_wav)
        with self.assertRaisesRegex(ValueError, "overwrite"):
            mix_audio(proj, link_wav)

        # Cannot overwrite project file itself.
        with self.assertRaisesRegex(ValueError, "overwrite"):
            mix_audio(proj, proj)

        # Non-.wav extension rejected.
        with self.assertRaisesRegex(ValueError, r"\.wav"):
            mix_audio(proj, self.root / "out.mp3")

        # Existing output untouched on validation error.
        existing = self.root / "existing.wav"
        existing.write_bytes(b"KEEP-ME")
        bad_proj = self._write_project(
            {
                "version": 1,
                "duration": 0.5,
                "sampleRate": 16000,
                "tracks": [{"name": "bad", "type": "file", "file": "input.wav", "trimStart": 2.0}],
            },
            name="bad.json",
        )
        with self.assertRaises(ValueError):
            mix_audio(bad_proj, existing)
        self.assertEqual(existing.read_bytes(), b"KEEP-ME")

    def test_strict_validation_rejects_invalid_projects(self) -> None:
        valid_wav = self.root / "ok.wav"
        _write_wav_pcm16(valid_wav, np.zeros(16000, dtype=np.float64), 16000)

        # Duplicate JSON key & NaN
        dup = self.root / "dup.json"
        dup.write_text('{"version": 1, "version": 1, "duration": 1, "sampleRate": 16000, "tracks": []}', encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "duplicate"):
            load_mix(dup)

        nan_p = self.root / "nan.json"
        nan_p.write_text('{"version": 1, "duration": NaN, "sampleRate": 16000, "tracks": []}', encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "non-finite"):
            load_mix(nan_p)

        bad_cases = [
            ("missing_version", {"duration": 1, "sampleRate": 16000, "tracks": [{"name": "a", "type": "silence"}]}),
            ("bad_version", {"version": 2, "duration": 1, "sampleRate": 16000, "tracks": [{"name": "a", "type": "silence"}]}),
            ("missing_duration", {"version": 1, "sampleRate": 16000, "tracks": [{"name": "a", "type": "silence"}]}),
            ("zero_duration", {"version": 1, "duration": 0, "sampleRate": 16000, "tracks": [{"name": "a", "type": "silence"}]}),
            ("bool_duration", {"version": 1, "duration": True, "sampleRate": 16000, "tracks": [{"name": "a", "type": "silence"}]}),
            ("missing_sr", {"version": 1, "duration": 1, "tracks": [{"name": "a", "type": "silence"}]}),
            ("low_sr", {"version": 1, "duration": 1, "sampleRate": 4000, "tracks": [{"name": "a", "type": "silence"}]}),
            ("bad_channels", {"version": 1, "duration": 1, "sampleRate": 16000, "channels": 6, "tracks": [{"name": "a", "type": "silence"}]}),
            ("bad_bitdepth", {"version": 1, "duration": 1, "sampleRate": 16000, "bitDepth": 32, "tracks": [{"name": "a", "type": "silence"}]}),
            ("unknown_root_key", {"version": 1, "duration": 1, "sampleRate": 16000, "extra": 1, "tracks": [{"name": "a", "type": "silence"}]}),
            ("empty_tracks", {"version": 1, "duration": 1, "sampleRate": 16000, "tracks": []}),
            ("dup_track_name", {"version": 1, "duration": 1, "sampleRate": 16000, "tracks": [{"name": "a", "type": "silence"}, {"name": "a", "type": "silence"}]}),
            ("both_type_and_clips", {"version": 1, "duration": 1, "sampleRate": 16000, "tracks": [{"name": "a", "type": "silence", "clips": [{"type": "silence"}]}]}),
            ("neither_type_nor_clips", {"version": 1, "duration": 1, "sampleRate": 16000, "tracks": [{"name": "a"}]}),
            ("freq_above_nyquist", {"version": 1, "duration": 1, "sampleRate": 16000, "tracks": [{"name": "a", "type": "tone", "frequency": 8000}]}),
            ("unknown_noise_key", {"version": 1, "duration": 1, "sampleRate": 16000, "tracks": [{"name": "a", "type": "noise", "frequency": 440}]}),
            ("negative_seed", {"version": 1, "duration": 1, "sampleRate": 16000, "tracks": [{"name": "a", "type": "noise", "seed": -1}]}),
            ("start_past_end", {"version": 1, "duration": 1, "sampleRate": 16000, "tracks": [{"name": "a", "type": "silence", "start": 1.0}]}),
            ("both_dur_and_end", {"version": 1, "duration": 1, "sampleRate": 16000, "tracks": [{"name": "a", "type": "silence", "duration": 0.5, "end": 0.5}]}),
            ("bad_trim", {"version": 1, "duration": 1, "sampleRate": 16000, "tracks": [{"name": "a", "type": "file", "file": "ok.wav", "trimStart": 0.5, "trimEnd": 0.5}]}),
            ("missing_file", {"version": 1, "duration": 1, "sampleRate": 16000, "tracks": [{"name": "a", "type": "file", "file": "nope.wav"}]}),
            ("bad_pan", {"version": 1, "duration": 1, "sampleRate": 16000, "tracks": [{"name": "a", "type": "silence", "pan": 1.5}]}),
            ("non_inc_auto", {"version": 1, "duration": 1, "sampleRate": 16000, "tracks": [{"name": "a", "type": "silence", "automation": [{"at": 0.5, "volume": 1}, {"at": 0.5, "volume": 0}]}]}),
            ("unknown_duck_src", {"version": 1, "duration": 1, "sampleRate": 16000, "tracks": [{"name": "a", "type": "silence", "ducking": {"source": "missing"}}]}),
            ("self_duck", {"version": 1, "duration": 1, "sampleRate": 16000, "tracks": [{"name": "a", "type": "silence", "ducking": {"source": "a"}}]}),
            (
                "cycle_duck",
                {
                    "version": 1,
                    "duration": 1,
                    "sampleRate": 16000,
                    "tracks": [
                        {"name": "a", "type": "silence", "ducking": {"source": "b"}},
                        {"name": "b", "type": "silence", "ducking": {"source": "a"}},
                    ],
                },
            ),
        ]
        for label, payload in bad_cases:
            with self.subTest(case=label):
                p = self._write_project(payload, name=f"bad_{label}.json")
                with self.assertRaises(ValueError):
                    load_mix(p)

        # Fade sum exceeding active duration rejected by mix_audio.
        bad_fade = self._write_project(
            {
                "version": 1,
                "duration": 1.0,
                "sampleRate": 16000,
                "tracks": [{"name": "f", "type": "tone", "frequency": 440, "duration": 0.4, "fadeIn": 0.25, "fadeOut": 0.25}],
            },
            name="bad_fade.json",
        )
        with self.assertRaisesRegex(ValueError, "fadeIn"):
            mix_audio(bad_fade, self.root / "bad_fade.wav")

        # Video-only MP4 with no audio stream rejected by mix_audio.
        silent_mp4 = self.root / "no_audio.mp4"
        subprocess.run(
            [
                "ffmpeg", "-nostdin", "-hide_banner", "-v", "error", "-y",
                "-f", "lavfi", "-i", "color=c=black:s=64x64:r=10:d=0.5",
                "-an", "-c:v", "libx264", str(silent_mp4),
            ],
            stdin=subprocess.DEVNULL,
            check=True,
        )
        no_audio_proj = self._write_project(
            {
                "version": 1,
                "duration": 0.5,
                "sampleRate": 16000,
                "tracks": [{"name": "v", "type": "file", "file": "no_audio.mp4"}],
            },
            name="no_audio.json",
        )
        with self.assertRaisesRegex(ValueError, "no audio stream"):
            mix_audio(no_audio_proj, self.root / "no_audio.wav")

    def test_example_soundtrack_is_valid_clean_and_byte_repeatable(self) -> None:
        example = REPO_ROOT / "examples" / "soundtrack.json"
        self.assertTrue(example.is_file())

        spec = load_mix(example)
        self.assertEqual(spec["sampleRate"], 48000)
        self.assertEqual(spec["channels"], 2)
        # Re-loading the normalized spec JSON is idempotent.
        roundtrip = self._write_project(spec, name="roundtrip.json")
        self.assertEqual(load_mix(roundtrip), spec)

        out1 = self.root / "soundtrack_1.wav"
        out2 = self.root / "soundtrack_2.wav"
        res1 = mix_audio(example, out1)
        res2 = mix_audio(example, out2)

        self.assertEqual(out1.read_bytes(), out2.read_bytes())
        self.assertEqual(res1["frames"], int(round(5.5 * 48000)))
        self.assertEqual(res1["clippedSamples"], 0)
        self.assertGreater(res1["peak"], 0.15)
        self.assertLessEqual(res1["peak"], 1.0)
        self.assertEqual(
            [t["name"] for t in res1["tracks"]],
            ["voiceover", "bed-root", "bed-fifth", "room-air", "ui-cues"],
        )

        # Verify audio energy across intro, narration, and outro chimes via real samples.
        arr, sr, ch, bits = _read_wav_float(out1)
        self.assertEqual((sr, ch, bits), (48000, 2, 16))
        self.assertGreater(_rms(arr, 0.15, 0.5, sr), 0.02)
        self.assertGreater(_rms(arr, 1.0, 3.5, sr), 0.05)
        self.assertGreater(_rms(arr, 4.25, 4.8, sr), 0.02)
        # Clean fade-out at end of mix.
        self.assertLess(float(np.max(np.abs(arr[-10:]))), 1e-3)

        # Confirm ffprobe recognizes lossless PCM WAV.
        probe = _ffprobe_audio(out1)
        stream = probe["streams"][0]
        self.assertEqual(stream["codec_name"], "pcm_s16le")
        self.assertEqual(int(stream["sample_rate"]), 48000)
        self.assertEqual(int(stream["channels"]), 2)
        self.assertAlmostEqual(float(stream["duration"]), 5.5, places=3)


if __name__ == "__main__":
    unittest.main()
