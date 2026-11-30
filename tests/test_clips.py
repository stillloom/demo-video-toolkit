from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest import mock

import numpy as np
from PIL import Image

from stillloom_video.clips import (
    Clip,
    VideoClip,
    concatenate,
    open_clip,
    overlay,
    solid,
    speed,
    transform,
    trim,
)
from stillloom_video.frames import render_frames
from stillloom_video.mixer import mix_audio


def _decode_raw_rgba(path: Path, width: int, height: int) -> np.ndarray:
    raw = subprocess.check_output(
        [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-i",
            str(path),
            "-pix_fmt",
            "rgba",
            "-f",
            "rawvideo",
            "pipe:1",
        ]
    )
    return np.frombuffer(raw, dtype=np.uint8).reshape((-1, height, width, 4))


def _make_indexed_video(
    path: Path,
    colors: list[tuple[int, int, int, int]],
    *,
    width: int = 64,
    height: int = 48,
    fps: int = 10,
    extra_ffmpeg_args: list[str] | None = None,
) -> Path:
    """Encode a real video whose frame i has solid RGBA color colors[i] and a unique marker bar."""
    if extra_ffmpeg_args is None:
        def _frame(i: int, _t: float) -> np.ndarray:
            arr = np.empty((height, width, 4), dtype=np.uint8)
            arr[:, :] = colors[min(i, len(colors) - 1)]
            # Distinct spatial marker per frame to verify exact frame identity.
            bar_x = min(width - 6, 4 + i * 6)
            arr[4:12, bar_x : bar_x + 4] = (255, 255, 255, colors[min(i, len(colors) - 1)][3])
            return arr

        render_frames(
            _frame,
            path,
            width=width,
            height=height,
            fps=fps,
            duration=len(colors) / fps,
        )
        return path

    # Raw pipe encoding for custom codec flags (e.g., B-frames, timestamp offsets).
    cmd = [
        "ffmpeg",
        "-nostdin",
        "-v",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgba",
        "-s",
        f"{width}x{height}",
        "-r",
        str(fps),
        "-i",
        "pipe:0",
        *extra_ffmpeg_args,
        str(path),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    assert proc.stdin is not None
    for i, col in enumerate(colors):
        arr = np.empty((height, width, 4), dtype=np.uint8)
        arr[:, :] = col
        bar_x = min(width - 6, 4 + i * 6)
        arr[4:12, bar_x : bar_x + 4] = (255, 255, 255, col[3])
        proc.stdin.write(arr.tobytes())
    proc.stdin.close()
    assert proc.wait() == 0
    return path


def _make_vfr_video(path: Path, width: int = 64, height: int = 48) -> Path:
    """Build a real VFR H.264 MP4: red [0, 0.8s), green [0.8s, 0.92s), blue [0.92s, 1.04s)."""
    parent = path.parent
    for name, rgba in (
        ("vfr_r.png", (230, 20, 20, 255)),
        ("vfr_g.png", (20, 210, 20, 255)),
        ("vfr_b.png", (20, 40, 235, 255)),
    ):
        Image.new("RGBA", (width, height), rgba).save(parent / name)

    concat_list = parent / "vfr_concat.txt"
    concat_list.write_text(
        f"file '{parent / 'vfr_r.png'}'\nduration 0.8\n"
        f"file '{parent / 'vfr_g.png'}'\nduration 0.12\n"
        f"file '{parent / 'vfr_b.png'}'\nduration 0.12\n"
        f"file '{parent / 'vfr_b.png'}'\n",
        encoding="utf-8",
    )
    subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-y",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            str(concat_list),
            "-fps_mode",
            "vfr",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            str(path),
        ],
        check=True,
    )
    return path


class ClipsUnitTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)

    def test_clip_alpha_normalization_and_independent_copies(self) -> None:
        # Straight RGBA array input — returned copy must be independent of shared buffer.
        shared = np.full((16, 20, 4), (40, 90, 180, 128), dtype=np.uint8)
        c_rgba = Clip(20, 16, 1.0, lambda _t: shared)
        f1 = c_rgba.frame_at(0.0)
        self.assertEqual(f1.shape, (16, 20, 4))
        self.assertEqual(f1.dtype, np.uint8)
        self.assertTrue(f1.flags["C_CONTIGUOUS"])
        f1[:] = 0
        f2 = c_rgba(0, 0.0)
        np.testing.assert_array_equal(f2[0, 0], [40, 90, 180, 128])

        # RGB uint8 array promotes alpha to 255.
        c_rgb = Clip(20, 16, 1.0, lambda _t: np.full((16, 20, 3), (10, 20, 30), dtype=np.uint8))
        np.testing.assert_array_equal(c_rgb.frame_at(0.2)[5, 5], [10, 20, 30, 255])

        # Pillow RGB, RGBA, and premultiplied RGBa normalize to straight RGBA uint8.
        c_pil_rgb = Clip(20, 16, 1.0, lambda _t: Image.new("RGB", (20, 16), (70, 80, 90)))
        np.testing.assert_array_equal(c_pil_rgb.frame_at(0.0)[0, 0], [70, 80, 90, 255])

        # Premultiplied RGBa pixel (100, 0, 0, 128) unpremultiplies near (200, 0, 0, 128).
        premul_pil = Image.new("RGBa", (20, 16), (100, 0, 0, 128))
        c_pil_premul = Clip(20, 16, 1.0, lambda _t: premul_pil)
        px = c_pil_premul.frame_at(0.0)[0, 0]
        self.assertEqual(int(px[3]), 128)
        self.assertGreaterEqual(int(px[0]), 198)
        self.assertLessEqual(int(px[0]), 201)

    def test_clip_validation_errors(self) -> None:
        with self.assertRaises(ValueError):
            Clip(0, 16, 1.0, lambda _t: None)
        with self.assertRaises(ValueError):
            Clip(16, 16, 0.0, lambda _t: None)
        with self.assertRaises(TypeError):
            Clip(16, 16, 1.0, "not callable")  # type: ignore[arg-type]

        bad_dtype = Clip(8, 8, 1.0, lambda _t: np.zeros((8, 8, 4), dtype=np.float32))
        with self.assertRaisesRegex(ValueError, "uint8"):
            bad_dtype.frame_at(0.0)

        bad_shape = Clip(8, 8, 1.0, lambda _t: np.zeros((8, 8, 2), dtype=np.uint8))
        with self.assertRaisesRegex(ValueError, "shape"):
            bad_shape.frame_at(0.0)

        bad_pil = Clip(8, 8, 1.0, lambda _t: Image.new("RGBA", (10, 8), (0, 0, 0, 255)))
        with self.assertRaisesRegex(ValueError, "does not match"):
            bad_pil.frame_at(0.0)

        valid = solid(8, 8, 1.0, (1, 2, 3))
        with self.assertRaises(ValueError):
            valid.frame_at(-0.1)
        with self.assertRaises(ValueError):
            valid(-1, 0.0)
        with self.assertRaises(ValueError):
            valid(True, 0.0)  # type: ignore[arg-type]

    def test_solid_colors_and_independent_copies(self) -> None:
        s1 = solid(12, 10, 2.0, (10, 20, 30))
        s2 = solid(12, 10, 2.0, "#ff804080")
        f = s1.frame_at(0.5)
        np.testing.assert_array_equal(f[0, 0], [10, 20, 30, 255])
        f[:] = 255
        np.testing.assert_array_equal(s1.frame_at(0.5)[0, 0], [10, 20, 30, 255])
        np.testing.assert_array_equal(s2.frame_at(0.0)[0, 0], [255, 128, 64, 128])

    def test_trim_speed_and_concatenate_timing(self) -> None:
        # Procedural clip encoding floor(t * 10) into red channel.
        def _ramp(t: float) -> np.ndarray:
            val = min(255, int(t * 10.0 + 1e-9))
            arr = np.zeros((8, 8, 4), dtype=np.uint8)
            arr[:, :] = (val, 0, 0, 255)
            return arr

        base = Clip(8, 8, 1.0, _ramp)
        sub = trim(base, 0.2, 0.6)
        self.assertAlmostEqual(sub.duration, 0.4)
        self.assertEqual(int(sub.frame_at(0.0)[0, 0, 0]), 2)
        self.assertEqual(int(sub.frame_at(0.3)[0, 0, 0]), 5)
        # Sampling at/past end must stay inside [0.2, 0.6), never leaking 6.
        self.assertEqual(int(sub.frame_at(0.4)[0, 0, 0]), 5)

        fast = speed(base, 2.0)
        self.assertAlmostEqual(fast.duration, 0.5)
        self.assertEqual(int(fast.frame_at(0.2)[0, 0, 0]), 4)

        slow = base.speed(0.5)
        self.assertAlmostEqual(slow.duration, 2.0)
        self.assertEqual(int(slow.frame_at(0.6)[0, 0, 0]), 3)

        # Concatenate four 0.1s clips to verify floating-point sum boundaries (0.1*3 = 0.30000000000000004).
        clips = [solid(8, 8, 0.1, (i * 50, 0, 0, 255)) for i in range(4)]
        joined = concatenate(clips)
        self.assertAlmostEqual(joined.duration, 0.4)
        for i in range(4):
            self.assertEqual(int(joined.frame_at(i * 0.1)[0, 0, 0]), i * 50)
        self.assertEqual(int(joined.frame_at(0.4)[0, 0, 0]), 150)

        with self.assertRaises(ValueError):
            concatenate([])
        with self.assertRaisesRegex(ValueError, "size"):
            concatenate([solid(8, 8, 0.5), solid(16, 8, 0.5)])
        with self.assertRaises(ValueError):
            base.trim(0.5, 0.5)
        with self.assertRaises(ValueError):
            base.trim(0.0, 1.5)
        with self.assertRaises(ValueError):
            base.speed(0.0)

    def test_transform_supports_inplace_numpy_and_pillow(self) -> None:
        base = solid(16, 12, 1.0, (20, 40, 60, 200))

        def _tint(img: np.ndarray, t: float) -> np.ndarray:
            # Safe to mutate in place because Clip guarantees an independent copy.
            img[:, :, 0] = min(255, int(round(t * 200)))
            return img

        tinted = transform(base, _tint)
        out = tinted.frame_at(0.5)
        np.testing.assert_array_equal(out[0, 0], [100, 40, 60, 200])
        # Base clip must remain untouched.
        np.testing.assert_array_equal(base.frame_at(0.5)[0, 0], [20, 40, 60, 200])

        pil_tx = base.transform(lambda img, _t: Image.fromarray(img, mode="RGBA").convert("RGB"))
        np.testing.assert_array_equal(pil_tx.frame_at(0.0)[0, 0], [20, 40, 60, 255])

    def test_overlay_preserves_alpha_window_clipping_and_moving_offset(self) -> None:
        # 1. Transparent base + semi-transparent child preserves straight RGB and alpha.
        clear = solid(32, 24, 2.0, (0, 0, 0, 0))
        badge = solid(10, 8, 1.0, (200, 100, 50, 128))
        over_clear = clear.overlay(badge, x=4, y=6, start=0.5, opacity=0.5)

        # Before start: fully transparent.
        np.testing.assert_array_equal(over_clear.frame_at(0.49)[8, 6], [0, 0, 0, 0])
        # Active: alpha = 128 * 0.5 = 64, straight RGB preserved.
        np.testing.assert_array_equal(over_clear.frame_at(0.5)[8, 6], [200, 100, 50, 64])
        # Outside child box: still transparent.
        np.testing.assert_array_equal(over_clear.frame_at(0.5)[0, 0], [0, 0, 0, 0])
        # At/after end (start + child.duration = 1.5): inactive.
        np.testing.assert_array_equal(over_clear.frame_at(1.5)[8, 6], [0, 0, 0, 0])

        # 2. Semi-transparent child over semi-transparent base follows Porter-Duff source-over.
        semi_base = solid(16, 16, 1.0, (0, 0, 255, 128))
        semi_top = solid(8, 8, 1.0, (255, 0, 0, 128))
        comp = overlay(semi_base, semi_top, x=4, y=4, opacity=1.0)
        px = comp.frame_at(0.0)[6, 6]
        np.testing.assert_allclose(px, [170, 0, 85, 192], atol=1)
        # Outside ROI matches base bit-for-bit.
        np.testing.assert_array_equal(comp.frame_at(0.0)[0, 0], [0, 0, 255, 128])

        # 3. Moving offset (integer + fractional + negative clipping) tracks local time t - start.
        bg = solid(40, 20, 2.0, (0, 0, 200, 255))
        dot = solid(6, 6, 1.0, (240, 20, 20, 255))
        moving = bg.overlay(
            dot,
            x=lambda lt: -2.0 + 20.0 * lt,
            y=lambda lt: 4.0 + 5.5 * lt,
            start=0.5,
            opacity=lambda lt: 1.0 if lt < 0.8 else 0.5,
        )
        # At t=0.5 (lt=0.0): x=-2..4, y=4..10 -> clipped at x=0..4.
        f0 = moving.frame_at(0.5)
        np.testing.assert_array_equal(f0[6, 1], [240, 20, 20, 255])
        np.testing.assert_array_equal(f0[6, 10], [0, 0, 200, 255])
        # At t=1.0 (lt=0.5): x=8..14, y=6.75..12.75 (sub-pixel vertical offset).
        f1 = moving.frame_at(1.0)
        np.testing.assert_array_equal(f1[9, 10], [240, 20, 20, 255])
        np.testing.assert_array_equal(f1[6, 1], [0, 0, 200, 255])
        # At t=1.4 (lt=0.9): opacity=0.5, x=16..22, y=8.95..14.95.
        f2 = moving.frame_at(1.4)
        np.testing.assert_allclose(f2[11, 18], [120, 10, 110, 255], atol=3)

        # Opacity 0 short-circuits without invoking child.frame_at.
        calls = 0

        def _counting_child(t: float) -> np.ndarray:
            nonlocal calls
            calls += 1
            return np.full((4, 4, 4), 255, dtype=np.uint8)

        child = Clip(4, 4, 1.0, _counting_child)
        hidden = bg.overlay(child, x=0, y=0, opacity=0.0)
        np.testing.assert_array_equal(hidden.frame_at(0.2)[0, 0], [0, 0, 200, 255])
        self.assertEqual(calls, 0)

        # Out-of-range dynamic opacity raises ValueError.
        bad_op = bg.overlay(badge, opacity=lambda _lt: 1.5)
        with self.assertRaisesRegex(ValueError, "opacity"):
            bad_op.frame_at(0.1)

    def test_clip_context_manager_on_close_and_png_preview(self) -> None:
        closed_events: list[str] = []
        with Clip(
            16,
            12,
            1.0,
            lambda t: np.full((12, 16, 4), (int(t * 200), 50, 100, 180), dtype=np.uint8),
            on_close=lambda: closed_events.append("closed"),
        ) as clip:
            png_path = self.root / "preview.png"
            report = render_frames(
                clip,
                png_path,
                width=clip.width,
                height=clip.height,
                fps=10,
                duration=clip.duration,
                at=0.5,
            )
            self.assertEqual(report["format"], "png")
            self.assertEqual(report["frame"], 5)
            preview = np.array(Image.open(png_path))
            np.testing.assert_array_equal(preview[0, 0], [100, 50, 100, 180])

        self.assertEqual(closed_events, ["closed"])
        self.assertTrue(clip.closed)
        with self.assertRaisesRegex(RuntimeError, "closed"):
            clip.frame_at(0.0)


class ClipsVideoAndEndToEndTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)

    def test_open_clip_out_of_order_seeks_alpha_and_lifetime(self) -> None:
        # 1. Lossless alpha video with 6 distinct frames.
        alpha_colors = [
            (220, 20, 20, 128),
            (20, 220, 20, 160),
            (20, 20, 220, 192),
            (220, 220, 20, 224),
            (220, 20, 220, 255),
            (20, 220, 220, 96),
        ]
        mkv_path = _make_indexed_video(self.root / "alpha.mkv", alpha_colors, fps=10)

        before_entries = set(self.root.iterdir())
        isolated_tmp = self.root / "isolated_tmp"
        isolated_tmp.mkdir()
        with mock.patch.dict(os.environ, {"TMPDIR": str(isolated_tmp)}), mock.patch.object(
            tempfile, "tempdir", str(isolated_tmp)
        ):
            with open_clip(mkv_path) as clip:
                self.assertIsInstance(clip, VideoClip)
                self.assertEqual((clip.width, clip.height), (64, 48))
                self.assertAlmostEqual(clip.duration, 0.6, places=2)
                self.assertTrue(clip.has_alpha)
                self.assertFalse(clip.closed)

                # Sequential decode reference.
                seq = [clip.frame_at(i / 10.0) for i in range(6)]
                for i, col in enumerate(alpha_colors):
                    np.testing.assert_array_equal(seq[i][30, 30], col)

                # Out-of-order & backward seeks must match bit-for-bit.
                for idx in (5, 1, 4, 0, 3, 2, 5, 0):
                    got = clip.frame_at(idx / 10.0)
                    np.testing.assert_array_equal(got, seq[idx])

                # Mutating returned frame must not poison decoder cache.
                mut = clip.frame_at(0.2)
                mut[:] = 0
                np.testing.assert_array_equal(clip.frame_at(0.2), seq[2])

                derived = clip.trim(0.1, 0.4)
                np.testing.assert_array_equal(derived.frame_at(0.0), seq[1])
                # End boundary of trim stays inside [0.1, 0.4), holding frame 3 (not frame 4).
                np.testing.assert_array_equal(derived.frame_at(0.3), seq[3])

            self.assertEqual(list(isolated_tmp.iterdir()), [])

        self.assertTrue(clip.closed)
        clip.close()  # Idempotent.
        with self.assertRaisesRegex(RuntimeError, "closed"):
            clip.frame_at(0.0)
        with self.assertRaisesRegex(RuntimeError, "closed"):
            derived.frame_at(0.0)
        # Zero temp files left behind in directory.
        self.assertEqual(set(self.root.iterdir()) - {isolated_tmp}, before_entries)

        # 2. H.264 with B-frames and non-zero start timestamp offset.
        bframe_colors = [(30 + i * 22, 180 - i * 15, 50 + i * 18, 255) for i in range(10)]
        bf_path = _make_indexed_video(
            self.root / "bframes.mp4",
            bframe_colors,
            fps=10,
            extra_ffmpeg_args=[
                "-c:v",
                "libx264",
                "-bf",
                "2",
                "-pix_fmt",
                "yuv420p",
                "-output_ts_offset",
                "1.5",
            ],
        )
        with open_clip(bf_path) as bf:
            seq_bf = [bf.frame_at(i / 10.0) for i in range(10)]
            for idx in (8, 2, 9, 0, 5, 1, 7):
                np.testing.assert_array_equal(bf.frame_at(idx / 10.0), seq_bf[idx])

    def test_open_clip_vfr_matches_native_playback_time(self) -> None:
        vfr_path = _make_vfr_video(self.root / "vfr.mp4")
        with open_clip(vfr_path) as clip:
            self.assertTrue(clip.vfr)
            # Frame 0 (red): [0.0, 0.80)
            f_early = clip.frame_at(0.10)[24, 32]
            f_late_red = clip.frame_at(0.75)[24, 32]
            # Frame 1 (green): [0.80, 0.92)
            f_green = clip.frame_at(0.85)[24, 32]
            # Frame 2 (blue): [0.92, 1.04)
            f_blue = clip.frame_at(0.96)[24, 32]

            self.assertGreater(int(f_early[0]), 200)
            self.assertLess(int(f_early[1]), 40)
            self.assertGreater(int(f_late_red[0]), 200)
            self.assertGreater(int(f_green[1]), 180)
            self.assertLess(int(f_green[0]), 40)
            self.assertGreater(int(f_blue[2]), 200)
            self.assertLess(int(f_blue[0]), 40)

    def test_open_clip_invalid_paths(self) -> None:
        with self.assertRaises(FileNotFoundError):
            open_clip(self.root / "missing.mp4")
        with self.assertRaises(ValueError):
            open_clip(self.root)
        with self.assertRaises(ValueError):
            open_clip("   ")

        wav = self.root / "audio_only.wav"
        subprocess.run(
            ["ffmpeg", "-nostdin", "-v", "error", "-f", "lavfi", "-i", "sine=d=0.1", str(wav)],
            check=True,
        )
        with self.assertRaises(ValueError):
            open_clip(wav)

    def test_end_to_end_join_transform_moving_alpha_overlay_and_audio_encode(self) -> None:
        # Two real video inputs: clip A (warm orange) and clip B (cool cyan).
        vid_a = _make_indexed_video(
            self.root / "clip_a.mkv",
            [(220, 100, 20, 255)] * 4,
            width=80,
            height=60,
            fps=10,
        )
        vid_b = _make_indexed_video(
            self.root / "clip_b.mkv",
            [(20, 180, 220, 255)] * 6,
            width=80,
            height=60,
            fps=10,
        )

        # Build a real mixed soundtrack using stillloom_video.mixer.mix_audio.
        mix_spec = self.root / "score.json"
        mix_spec.write_text(
            json.dumps(
                {
                    "version": 1,
                    "duration": 0.6,
                    "sampleRate": 48000,
                    "channels": 2,
                    "tracks": [
                        {
                            "name": "bed",
                            "type": "tone",
                            "frequency": 440,
                            "duration": 0.6,
                            "volume": 0.25,
                        }
                    ],
                }
            ),
            encoding="utf-8",
        )
        score_wav = self.root / "score.wav"
        mix_audio(mix_spec, score_wav)

        out_mkv = self.root / "composed_alpha.mkv"
        out_mp4 = self.root / "composed_with_audio.mp4"

        with open_clip(vid_a) as clip_a, open_clip(vid_b) as clip_b:
            # Trim clip A to 0.3s, speed up clip B 2x (0.6s -> 0.3s), join to 0.6s.
            joined = concatenate([clip_a.trim(0.1, 0.4), clip_b.speed(2.0)])
            self.assertAlmostEqual(joined.duration, 0.6, places=6)

            # Arbitrary pixel transform: stamp a 4px green corner tag and reduce base alpha to 200.
            def _tag_frame(img: np.ndarray, _t: float) -> np.ndarray:
                img[:, :, 3] = 200
                img[0:4, 0:4] = (0, 255, 0, 255)
                return img

            styled = joined.transform(_tag_frame)

            # Semi-transparent magenta badge moving horizontally across the frame from t=0.1s..0.5s.
            badge = solid(12, 12, 0.4, (240, 20, 240, 128))
            composed = styled.overlay(
                badge,
                x=lambda lt: 8 + int(round(lt * 100)),
                y=24,
                start=0.1,
                opacity=1.0,
            )

            # Encode lossless alpha MKV directly via render_frames(composed, ...).
            mkv_report = render_frames(
                composed,
                out_mkv,
                width=composed.width,
                height=composed.height,
                fps=10,
                duration=composed.duration,
            )
            self.assertEqual(mkv_report["frames"], 6)
            self.assertFalse(mkv_report["has_audio"])

            # Encode H.264 MP4 with attached mixed audio.
            mp4_report = render_frames(
                composed,
                out_mp4,
                width=composed.width,
                height=composed.height,
                fps=10,
                duration=composed.duration,
                audio=score_wav,
            )
            self.assertEqual(mp4_report["frames"], 6)
            self.assertTrue(mp4_report["has_audio"])

        # Inspect lossless MKV frames pixel-by-pixel.
        frames = _decode_raw_rgba(out_mkv, 80, 60)
        self.assertEqual(frames.shape, (6, 60, 80, 4))

        # Transform corner tag present on every frame with alpha=255.
        for i in range(6):
            np.testing.assert_array_equal(frames[i, 1, 1], [0, 255, 0, 255])

        # Frame 0 (t=0.0, before overlay): clip A orange with transformed alpha=200.
        np.testing.assert_array_equal(frames[0, 30, 14], [220, 100, 20, 200])

        # Frame 1 (t=0.1, overlay lt=0.0 -> x=8..20, y=24..36): semi-transparent magenta over orange.
        # Porter-Duff alpha: 128/255 + (200/255)*(1 - 128/255) ~= 0.8926 -> 228.
        self.assertEqual(int(frames[1, 30, 14, 3]), 228)
        self.assertGreater(int(frames[1, 30, 14, 2]), 100)  # Blue boosted by magenta badge.
        # Outside badge box stays pure transformed clip A.
        np.testing.assert_array_equal(frames[1, 30, 50], [220, 100, 20, 200])

        # Frame 4 (t=0.4, clip B cyan + overlay lt=0.3 -> x=38..50, y=24..36): badge moved right!
        self.assertEqual(int(frames[4, 30, 44, 3]), 228)
        self.assertGreater(int(frames[4, 30, 44, 0]), 120)  # Red boosted by magenta badge.
        # Old badge position (x=14) is now untouched transformed clip B cyan.
        np.testing.assert_array_equal(frames[4, 30, 14], [20, 180, 220, 200])

        # Frame 5 (t=0.5, overlay ended at 0.1+0.4=0.5): pure transformed clip B cyan.
        np.testing.assert_array_equal(frames[5, 30, 44], [20, 180, 220, 200])

        # Inspect encoded MP4 streams with ffprobe.
        probe = json.loads(
            subprocess.check_output(
                [
                    "ffprobe",
                    "-v",
                    "error",
                    "-show_streams",
                    "-of",
                    "json",
                    str(out_mp4),
                ]
            )
        )
        stream_types = [s["codec_type"] for s in probe["streams"]]
        self.assertEqual(stream_types, ["video", "audio"])
        vstream = probe["streams"][0]
        self.assertEqual((vstream["width"], vstream["height"]), (80, 60))
        self.assertEqual(int(vstream["nb_frames"]), 6)


if __name__ == "__main__":
    unittest.main()
