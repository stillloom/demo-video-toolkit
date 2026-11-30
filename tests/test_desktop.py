"""Unit and offline FFmpeg integration tests for desktop capture."""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from unittest import mock

import cv2

from stillloom_video import desktop
from stillloom_video.desktop import (
    CapturePlan,
    MAX_DURATION,
    MAX_FPS,
    MIN_DURATION,
    MIN_FPS,
    _error_hint,
    _list_devices_for_platform,
    _output_encode_args,
    _run_capture_with_atomic_output,
    _stop_ffmpeg,
    build_capture_plan,
    record_desktop,
)
from stillloom_video.media import probe


def _synthetic_plan_builder(
    *,
    duration: float,
    fps: int = 24,
    audio: str | None = None,
    size: str = "321x181",
    include_audio_input: bool | None = None,
    omit_t: bool = False,
    extra_bad_flag: bool = False,
):
    """Build an offline FFmpeg plan using lavfi synthetic streams (never real hardware)."""
    with_audio_stream = (audio is not None) if include_audio_input is None else include_audio_input

    def _builder(target_path: Path) -> CapturePlan:
        cmd: list[str] = [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-thread_queue_size",
            "512",
            "-f",
            "lavfi",
            "-i",
            f"testsrc2=size={size}:rate={fps}",
        ]
        if with_audio_stream:
            cmd.extend(
                [
                    "-thread_queue_size",
                    "512",
                    "-f",
                    "lavfi",
                    "-i",
                    "sine=frequency=440:sample_rate=44100",
                ]
            )
        if extra_bad_flag:
            cmd.extend(["-f", "nonexistent_format_xyz", "-i", "bad"])

        encode_args = _output_encode_args(
            fps=fps,
            duration=duration,
            has_audio=with_audio_stream,
            dual_input=with_audio_stream,
            target_path=target_path,
        )
        if omit_t:
            t_idx = encode_args.index("-t")
            del encode_args[t_idx : t_idx + 2]
        cmd.extend(encode_args)

        return CapturePlan(
            platform="linux",
            video_backend="lavfi",
            display="synthetic:testsrc2",
            audio=audio,
            audio_backend="lavfi" if audio is not None else None,
            audio_device="sine" if audio is not None else None,
            fps=fps,
            duration=duration,
            command=tuple(cmd),
        )

    return _builder


class CommandAssemblyTest(unittest.TestCase):
    def test_macos_default_video_only(self):
        plan = build_capture_plan(
            Path("/tmp/out.mp4"),
            duration=4.5,
            platform_name="darwin",
        )
        self.assertEqual(plan.platform, "darwin")
        self.assertEqual(plan.video_backend, "avfoundation")
        self.assertEqual(plan.display, "Capture screen 0")
        self.assertIsNone(plan.audio)
        self.assertIsNone(plan.audio_backend)

        cmd = list(plan.command)
        self.assertIn("-f", cmd)
        self.assertEqual(cmd[cmd.index("-f") + 1], "avfoundation")
        self.assertEqual(cmd[cmd.index("-framerate") + 1], "30")
        self.assertEqual(cmd[cmd.index("-capture_cursor") + 1], "1")
        self.assertEqual(cmd[cmd.index("-i") + 1], "Capture screen 0:none")
        self.assertEqual(cmd[cmd.index("-t") + 1], "4.5")
        self.assertIn("-an", cmd)
        self.assertNotIn("-c:a", cmd)
        self.assertEqual(cmd[-1], str(Path("/tmp/out.mp4")))

    def test_macos_explicit_display_and_audio(self):
        for raw_audio, expected_device in (
            ("0", "0"),
            ("avfoundation:1", "1"),
            ("BlackHole 2ch", "BlackHole 2ch"),
            ("avfoundation:BlackHole 2ch", "BlackHole 2ch"),
        ):
            with self.subTest(audio=raw_audio):
                plan = build_capture_plan(
                    Path("/tmp/out.mp4"),
                    duration=3,
                    display="1",
                    fps=60,
                    audio=raw_audio,
                    platform_name="darwin",
                )
                self.assertEqual(plan.audio, f"avfoundation:{expected_device}")
                self.assertEqual(plan.audio_backend, "avfoundation")
                cmd = list(plan.command)
                self.assertEqual(cmd[cmd.index("-i") + 1], f"1:{expected_device}")
                self.assertEqual(cmd[cmd.index("-framerate") + 1], "60")
                self.assertNotIn("-an", cmd)
                self.assertIn("0:a:0", cmd)
                self.assertEqual(cmd[cmd.index("-c:a") + 1], "aac")

    def test_macos_rejects_colon_in_display_and_wrong_audio_backends(self):
        with self.assertRaises(ValueError):
            build_capture_plan(Path("/tmp/out.mp4"), 2, display="1:0", platform_name="darwin")
        for bad_audio in ("pulse:default", "alsa:hw:0,0", "dshow:Mic", "none", "avfoundation:"):
            with self.subTest(audio=bad_audio):
                with self.assertRaises(ValueError):
                    build_capture_plan(
                        Path("/tmp/out.mp4"), 2, audio=bad_audio, platform_name="darwin"
                    )

    def test_linux_default_display_from_env_and_optional_audio(self):
        plan = build_capture_plan(
            Path("/tmp/out.mp4"),
            duration=2,
            fps=25,
            platform_name="linux",
            env={"DISPLAY": ":99.0"},
        )
        self.assertEqual(plan.video_backend, "x11grab")
        self.assertEqual(plan.display, ":99.0")
        self.assertIsNone(plan.audio)
        cmd = list(plan.command)
        self.assertEqual(cmd[cmd.index("-f") + 1], "x11grab")
        self.assertEqual(cmd[cmd.index("-draw_mouse") + 1], "1")
        self.assertEqual(cmd[cmd.index("-i") + 1], ":99.0")
        self.assertIn("-an", cmd)

        pulse_plan = build_capture_plan(
            Path("/tmp/out.mp4"),
            duration=2,
            display=":0.0+10,20",
            audio="pulse:alsa_output.monitor",
            platform_name="linux",
            env={},
        )
        self.assertEqual(pulse_plan.audio, "pulse:alsa_output.monitor")
        self.assertEqual(pulse_plan.audio_backend, "pulse")
        pcmd = list(pulse_plan.command)
        self.assertIn("pulse", pcmd)
        self.assertIn("alsa_output.monitor", pcmd)
        self.assertIn("1:a:0", pcmd)
        self.assertEqual(pcmd[pcmd.index("-c:a") + 1], "aac")

        bare_pulse = build_capture_plan(
            Path("/tmp/out.mp4"),
            duration=2,
            display=":0",
            audio="default",
            platform_name="linux",
            env={},
        )
        self.assertEqual(bare_pulse.audio, "pulse:default")
        self.assertEqual(bare_pulse.audio_backend, "pulse")

        alsa_plan = build_capture_plan(
            Path("/tmp/out.mp4"),
            duration=2,
            display=":0",
            audio="alsa:hw:0,0",
            platform_name="linux",
            env={},
        )
        self.assertEqual(alsa_plan.audio, "alsa:hw:0,0")
        self.assertEqual(alsa_plan.audio_backend, "alsa")
        acmd = list(alsa_plan.command)
        self.assertIn("alsa", acmd)
        self.assertIn("hw:0,0", acmd)

    def test_linux_missing_display_and_invalid_specs(self):
        with self.assertRaisesRegex(RuntimeError, "DISPLAY"):
            build_capture_plan(Path("/tmp/out.mp4"), 2, platform_name="linux", env={})

        with self.assertRaisesRegex(RuntimeError, "Wayland"):
            build_capture_plan(
                Path("/tmp/out.mp4"),
                2,
                platform_name="linux",
                env={"WAYLAND_DISPLAY": "wayland-0"},
            )

        with self.assertRaises(ValueError):
            build_capture_plan(Path("/tmp/out.mp4"), 2, display="screen0", platform_name="linux")

        for bad_audio in ("avfoundation:0", "dshow:Mic", "pipewire:default", "hw:0,0", "pulse:"):
            with self.subTest(audio=bad_audio):
                with self.assertRaises(ValueError):
                    build_capture_plan(
                        Path("/tmp/out.mp4"),
                        2,
                        display=":0",
                        audio=bad_audio,
                        platform_name="linux",
                    )

    def test_windows_gdigrab_and_dshow_audio(self):
        plan = build_capture_plan(
            Path("C:/temp/out.mp4"),
            duration=5,
            platform_name="win32",
        )
        self.assertEqual(plan.video_backend, "gdigrab")
        self.assertEqual(plan.display, "desktop")
        self.assertIsNone(plan.audio)
        cmd = list(plan.command)
        self.assertEqual(cmd[cmd.index("-f") + 1], "gdigrab")
        self.assertEqual(cmd[cmd.index("-draw_mouse") + 1], "1")
        self.assertEqual(cmd[cmd.index("-i") + 1], "desktop")
        self.assertIn("-an", cmd)

        for raw_audio in (
            "Microphone (USB Audio)",
            "audio=Microphone (USB Audio)",
            "dshow:Microphone (USB Audio)",
            "dshow:audio=Microphone (USB Audio)",
        ):
            with self.subTest(audio=raw_audio):
                wplan = build_capture_plan(
                    Path("C:/temp/out.mp4"),
                    duration=2,
                    display="title=Calculator",
                    audio=raw_audio,
                    platform_name="win32",
                )
                self.assertEqual(wplan.audio, "dshow:Microphone (USB Audio)")
                self.assertEqual(wplan.audio_device, "audio=Microphone (USB Audio)")
                wcmd = list(wplan.command)
                self.assertIn("title=Calculator", wcmd)
                self.assertIn("dshow", wcmd)
                self.assertIn("audio=Microphone (USB Audio)", wcmd)
                self.assertIn("1:a:0", wcmd)

    def test_windows_invalid_display_and_audio(self):
        for bad_display in (":0", "title=", "hwnd=", "Capture screen 0"):
            with self.subTest(display=bad_display):
                with self.assertRaises(ValueError):
                    build_capture_plan(
                        Path("out.mp4"), 2, display=bad_display, platform_name="win32"
                    )
        for bad_audio in ("pulse:default", "alsa:default", "avfoundation:0", "wasapi:default", "dshow:"):
            with self.subTest(audio=bad_audio):
                with self.assertRaises(ValueError):
                    build_capture_plan(
                        Path("out.mp4"), 2, audio=bad_audio, platform_name="win32"
                    )

    def test_unsupported_platform(self):
        with self.assertRaisesRegex(RuntimeError, "unsupported platform"):
            build_capture_plan(Path("/tmp/out.mp4"), 2, platform_name="freebsd14")


class ValidationAndHintsTest(unittest.TestCase):
    def test_duration_and_fps_bounds(self):
        for bad_duration in (
            0,
            -1,
            MIN_DURATION / 2,
            MAX_DURATION + 1,
            float("nan"),
            float("inf"),
            float("-inf"),
            10**400,
            True,
            "5",
        ):
            with self.subTest(duration=bad_duration):
                with self.assertRaises(ValueError):
                    build_capture_plan(Path("/tmp/out.mp4"), bad_duration, platform_name="darwin")

        for bad_fps in (0, -30, MIN_FPS - 1, MAX_FPS + 1, 29.97, True, "30"):
            with self.subTest(fps=bad_fps):
                with self.assertRaises(ValueError):
                    build_capture_plan(
                        Path("/tmp/out.mp4"), 1.0, fps=bad_fps, platform_name="darwin"
                    )

    def test_output_path_validation_before_side_effects(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            nested_bad = root / "never_created" / "clip.json"
            with self.assertRaisesRegex(ValueError, r"\.mp4"):
                record_desktop(nested_bad, duration=1.0)
            self.assertFalse(nested_bad.parent.exists())

            dir_output = root / "dir.mp4"
            dir_output.mkdir()
            with self.assertRaisesRegex(ValueError, "directory"):
                record_desktop(dir_output, duration=1.0)

            with self.assertRaises(ValueError):
                record_desktop(Path("   "), duration=1.0)

    def test_error_hints(self):
        self.assertIn("Screen Recording", _error_hint("darwin", "Not authorized to capture", False))
        self.assertIn("Microphone", _error_hint("darwin", "Permission denied", True))
        self.assertIn("DISPLAY", _error_hint("linux", "Cannot open display :99", False))
        self.assertIn("DirectShow", _error_hint("win32", "Could not find audio device", True))


class DeviceDiscoveryTest(unittest.TestCase):
    def test_macos_list_devices_parses_screens_cameras_and_audio(self):
        sample_stderr = (
            "[AVFoundation indev @ 0x1] AVFoundation video devices:\n"
            "[AVFoundation indev @ 0x1] [0] FaceTime HD Camera\n"
            "[AVFoundation indev @ 0x1] [1] Capture screen 0\n"
            "[AVFoundation indev @ 0x1] [2] Capture screen 1\n"
            "[AVFoundation indev @ 0x1] AVFoundation audio devices:\n"
            "[AVFoundation indev @ 0x1] [0] MacBook Pro Microphone\n"
            "[AVFoundation indev @ 0x1] [1] BlackHole 2ch\n"
            ": Input/output error\n"
        )
        fake = subprocess.CompletedProcess(args=["ffmpeg"], returncode=1, stdout="", stderr=sample_stderr)
        with mock.patch.object(desktop.subprocess, "run", return_value=fake):
            info = _list_devices_for_platform("darwin")

        self.assertEqual(info["platform"], "darwin")
        self.assertEqual(info["backend"], "avfoundation")
        self.assertEqual([d["id"] for d in info["displays"]], ["1", "2"])
        self.assertTrue(info["displays"][0]["default"])
        self.assertFalse(info["displays"][1]["default"])
        self.assertEqual(info["video_devices"][0]["kind"], "camera")
        self.assertEqual(info["audio_devices"][1]["spec"], "avfoundation:1")

    def test_windows_list_devices_parses_modern_and_legacy_dshow(self):
        modern_stderr = (
            '[dshow @ 0x1] "Integrated Camera" (video)\n'
            '[dshow @ 0x1]   Alternative name "@device_pnp_vid"\n'
            '[dshow @ 0x1] "Microphone (USB Audio)" (audio)\n'
            '[dshow @ 0x1]   Alternative name "@device_cm_aud"\n'
        )
        fake_modern = subprocess.CompletedProcess(args=["ffmpeg"], returncode=1, stdout="", stderr=modern_stderr)
        with mock.patch.object(desktop.subprocess, "run", return_value=fake_modern):
            info = _list_devices_for_platform("win32")
        self.assertEqual(info["displays"][0]["id"], "desktop")
        self.assertEqual(info["audio_devices"][0]["spec"], "dshow:Microphone (USB Audio)")
        self.assertEqual(len(info["video_devices"]), 1)

        legacy_stderr = (
            "[dshow @ 0x1] DirectShow video devices (some may be both video and audio devices)\n"
            '[dshow @ 0x1]  "Webcam"\n'
            '[dshow @ 0x1]     Alternative name "@device_pnp_vid"\n'
            "[dshow @ 0x1] DirectShow audio devices\n"
            '[dshow @ 0x1]  "Stereo Mix (Realtek)"\n'
        )
        fake_legacy = subprocess.CompletedProcess(args=["ffmpeg"], returncode=1, stdout="", stderr=legacy_stderr)
        with mock.patch.object(desktop.subprocess, "run", return_value=fake_legacy):
            legacy = _list_devices_for_platform("win32")
        self.assertEqual(legacy["audio_devices"][0]["name"], "Stereo Mix (Realtek)")

    def test_linux_list_devices_displays_and_audio(self):
        with tempfile.TemporaryDirectory() as tmp:
            sock_dir = Path(tmp)
            (sock_dir / "X0").touch()
            (sock_dir / "X99").touch()

            def fake_run(cmd, **_kwargs):
                if cmd[0] == "pactl":
                    return subprocess.CompletedProcess(
                        cmd,
                        0,
                        stdout="0\talsa_output.pci.monitor\tmodule-alsa-card.c\ts16le\tRUNNING\n",
                        stderr="",
                    )
                if cmd[0] == "arecord":
                    return subprocess.CompletedProcess(
                        cmd,
                        0,
                        stdout="card 0: PCH [HDA Intel PCH], device 0: ALC257 Analog [ALC257 Analog]\n",
                        stderr="",
                    )
                raise FileNotFoundError(cmd[0])

            with mock.patch.object(desktop.subprocess, "run", side_effect=fake_run):
                info = _list_devices_for_platform(
                    "linux",
                    env={"DISPLAY": ":0.0"},
                    x11_socket_dir=sock_dir,
                )

            self.assertEqual([d["id"] for d in info["displays"]], [":0.0", ":99"])
            self.assertTrue(info["displays"][0]["default"])
            specs = [a["spec"] for a in info["audio_devices"]]
            self.assertIn("pulse:alsa_output.pci.monitor", specs)
            self.assertIn("alsa:hw:0,0", specs)

    def test_list_devices_missing_ffmpeg_raises_runtime_error(self):
        with mock.patch.object(desktop.subprocess, "run", side_effect=FileNotFoundError("ffmpeg")):
            with self.assertRaisesRegex(RuntimeError, "ffmpeg"):
                _list_devices_for_platform("darwin")

    def test_public_list_devices_uses_current_platform(self):
        fake = subprocess.CompletedProcess(
            args=["ffmpeg"],
            returncode=1,
            stdout="",
            stderr=(
                "[AVFoundation indev @ 0x1] AVFoundation video devices:\n"
                "[AVFoundation indev @ 0x1] [0] Capture screen 0\n"
                "[AVFoundation indev @ 0x1] AVFoundation audio devices:\n"
                "[AVFoundation indev @ 0x1] [0] Built-in Mic\n"
            ),
        )
        with (
            mock.patch.object(desktop.sys, "platform", "darwin"),
            mock.patch.object(desktop.subprocess, "run", return_value=fake),
        ):
            info = desktop.list_devices()
        self.assertEqual(info["platform"], "darwin")
        self.assertEqual(info["displays"][0]["name"], "Capture screen 0")
        self.assertEqual(info["audio_devices"][0]["spec"], "avfoundation:0")

    def test_stop_ffmpeg_escalates_to_kill_when_process_ignores_signals(self):
        class StubbornProc:
            def __init__(self):
                self.stdin = mock.MagicMock()
                self.stdin.closed = False
                self.killed = False
                self.signals: list[str] = []

            def poll(self):
                return 0 if self.killed else None

            def wait(self, timeout=None):
                if not self.killed:
                    raise subprocess.TimeoutExpired(cmd=["ffmpeg"], timeout=timeout or 0)
                return -9

            def send_signal(self, sig):
                self.signals.append(f"sig:{sig}")

            def terminate(self):
                self.signals.append("terminate")

            def kill(self):
                self.signals.append("kill")
                self.killed = True

        proc = StubbornProc()
        _stop_ffmpeg(proc, grace_timeout=0.01)  # type: ignore[arg-type]
        self.assertTrue(proc.killed)
        self.assertIn("terminate", proc.signals)
        self.assertIn("kill", proc.signals)


class OfflineFfmpegPipelineTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

    def test_synthetic_video_only_normalizes_odd_dimensions_and_bounds_duration(self):
        output = self.root / "nested" / "capture.mp4"
        builder = _synthetic_plan_builder(duration=0.5, fps=20, audio=None, size="321x181")

        with mock.patch.object(desktop, "build_capture_plan", side_effect=lambda target, *a, **k: builder(target)):
            result = record_desktop(output, duration=0.5, fps=20, audio=None)

        # Result must be clean JSON matching ffprobe output.
        encoded = json.dumps(result)
        self.assertIsInstance(json.loads(encoded), dict)
        self.assertTrue(output.is_file())
        self.assertEqual(result["output"], str(output.resolve()))
        self.assertEqual(result["width"], 320)
        self.assertEqual(result["height"], 180)
        self.assertFalse(result["has_audio"])
        self.assertAlmostEqual(result["duration"], 0.5, delta=0.15)

        probed = probe(str(output))
        self.assertEqual((probed["width"], probed["height"]), (320, 180))
        self.assertFalse(probed["has_audio"])

        raw_meta = subprocess.check_output(
            ["ffprobe", "-v", "error", "-show_streams", "-of", "json", str(output)]
        )
        streams = json.loads(raw_meta)["streams"]
        self.assertEqual([s["codec_type"] for s in streams], ["video"])
        self.assertEqual(streams[0]["codec_name"], "h264")
        self.assertEqual(streams[0]["pix_fmt"], "yuv420p")

        cap = cv2.VideoCapture(str(output))
        try:
            ok, frame = cap.read()
        finally:
            cap.release()
        self.assertTrue(ok)
        self.assertEqual(frame.shape, (180, 320, 3))

        # No stray temporary files left behind.
        self.assertEqual([p.name for p in output.parent.iterdir()], ["capture.mp4"])

    def test_synthetic_video_with_explicit_audio(self):
        output = self.root / "with-audio.mp4"
        builder = _synthetic_plan_builder(
            duration=0.5, fps=20, audio="pulse:synthetic", size="320x180"
        )

        with mock.patch.object(desktop, "build_capture_plan", side_effect=lambda target, *a, **k: builder(target)):
            result = record_desktop(output, duration=0.5, fps=20, audio="pulse:synthetic")

        self.assertTrue(result["has_audio"])
        self.assertEqual(result["audio"], "pulse:synthetic")
        self.assertAlmostEqual(result["duration"], 0.5, delta=0.15)

        raw_meta = subprocess.check_output(
            ["ffprobe", "-v", "error", "-show_streams", "-of", "json", str(output)]
        )
        streams = json.loads(raw_meta)["streams"]
        self.assertEqual([s["codec_type"] for s in streams], ["video", "audio"])
        self.assertEqual(streams[0]["codec_name"], "h264")
        self.assertEqual(streams[1]["codec_name"], "aac")

    def test_missing_requested_audio_fails_atomically_preserving_existing_output(self):
        output = self.root / "existing.mp4"
        output.write_bytes(b"keep-me")
        # Request audio metadata, but omit actual audio stream from synthetic FFmpeg output.
        builder = _synthetic_plan_builder(
            duration=0.3,
            fps=20,
            audio="pulse:missing",
            size="320x180",
            include_audio_input=False,
        )

        with self.assertRaisesRegex(RuntimeError, "no audio stream"):
            _run_capture_with_atomic_output(output, builder)

        self.assertEqual(output.read_bytes(), b"keep-me")
        self.assertEqual([p.name for p in self.root.iterdir()], ["existing.mp4"])

    def test_ffmpeg_failure_preserves_existing_output_and_cleans_temp(self):
        output = self.root / "existing.mp4"
        output.write_bytes(b"previous-recording")
        builder = _synthetic_plan_builder(duration=0.5, extra_bad_flag=True)

        with self.assertRaisesRegex(RuntimeError, "desktop capture failed"):
            _run_capture_with_atomic_output(output, builder)

        self.assertEqual(output.read_bytes(), b"previous-recording")
        self.assertEqual([p.name for p in self.root.iterdir()], ["existing.mp4"])

    def test_do_not_silently_overwrite_input(self):
        source = self.root / "input.mp4"
        source.write_bytes(b"sacred-input")
        builder = _synthetic_plan_builder(duration=0.3)

        with self.assertRaisesRegex(ValueError, "must not overwrite input"):
            _run_capture_with_atomic_output(source, builder, protected_inputs=[source])

        link = self.root / "link.mp4"
        link.symlink_to(source)
        with self.assertRaisesRegex(ValueError, "must not overwrite input"):
            _run_capture_with_atomic_output(link, builder, protected_inputs=[source])

        self.assertEqual(source.read_bytes(), b"sacred-input")

    def test_missing_ffmpeg_binary_fails_cleanly_without_clobbering(self):
        output = self.root / "existing.mp4"
        output.write_bytes(b"keep-original")
        builder = _synthetic_plan_builder(duration=0.5)

        with mock.patch.object(desktop.subprocess, "Popen", side_effect=FileNotFoundError("ffmpeg")):
            with self.assertRaisesRegex(RuntimeError, "ffmpeg is not installed"):
                _run_capture_with_atomic_output(output, builder)

        self.assertEqual(output.read_bytes(), b"keep-original")
        self.assertEqual([p.name for p in self.root.iterdir()], ["existing.mp4"])

    def test_watchdog_timeout_stops_real_ffmpeg_and_cleans_temp(self):
        output = self.root / "timed-out.mp4"
        output.write_bytes(b"intact")
        # Infinite synthetic stream (no -t) to verify watchdog timeout terminates real ffmpeg.
        builder = _synthetic_plan_builder(duration=10.0, fps=15, size="160x120", omit_t=True)
        spawned: list[subprocess.Popen[bytes]] = []
        real_popen = subprocess.Popen

        def tracking_popen(*args, **kwargs):
            proc = real_popen(*args, **kwargs)
            spawned.append(proc)
            return proc

        with mock.patch.object(desktop.subprocess, "Popen", side_effect=tracking_popen):
            with self.assertRaisesRegex(RuntimeError, "timed out"):
                _run_capture_with_atomic_output(output, builder, timeout=0.4)

        self.assertEqual(len(spawned), 1)
        self.assertIsNotNone(spawned[0].poll(), "ffmpeg process must not be left running")
        self.assertEqual(output.read_bytes(), b"intact")
        self.assertEqual([p.name for p in self.root.iterdir()], ["timed-out.mp4"])

    def test_keyboard_interrupt_stops_real_ffmpeg_and_cleans_temp(self):
        output = self.root / "interrupted.mp4"
        output.write_bytes(b"intact")
        builder = _synthetic_plan_builder(duration=10.0, fps=15, size="160x120", omit_t=True)
        spawned: list[subprocess.Popen[bytes]] = []
        real_popen = subprocess.Popen

        class InterruptingPopen:
            def __init__(self, *args, **kwargs):
                self._proc = real_popen(*args, **kwargs)
                spawned.append(self._proc)
                self.stdin = self._proc.stdin
                self._raised = False

            def wait(self, timeout=None):
                if not self._raised:
                    self._raised = True
                    time.sleep(0.15)
                    raise KeyboardInterrupt()
                return self._proc.wait(timeout=timeout)

            def poll(self):
                return self._proc.poll()

            def send_signal(self, sig):
                return self._proc.send_signal(sig)

            def terminate(self):
                return self._proc.terminate()

            def kill(self):
                return self._proc.kill()

        with mock.patch.object(desktop.subprocess, "Popen", side_effect=InterruptingPopen):
            with self.assertRaises(KeyboardInterrupt):
                _run_capture_with_atomic_output(output, builder, timeout=5.0)

        self.assertEqual(len(spawned), 1)
        self.assertIsNotNone(spawned[0].poll(), "ffmpeg process must exit after KeyboardInterrupt")
        self.assertEqual(output.read_bytes(), b"intact")
        self.assertEqual([p.name for p in self.root.iterdir()], ["interrupted.mp4"])

    def test_graceful_stop_finalizes_playable_mp4(self):
        output = self.root / "graceful.mp4"
        plan = _synthetic_plan_builder(duration=10.0, fps=20, size="160x120", omit_t=True)(output)
        proc = subprocess.Popen(
            list(plan.command),
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        try:
            time.sleep(0.4)
            _stop_ffmpeg(proc)
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()

        self.assertEqual(proc.returncode, 0)
        info = probe(str(output))
        self.assertEqual((info["width"], info["height"]), (160, 120))
        self.assertGreater(info["duration"], 0.0)

    @unittest.skipUnless(
        sys.platform.startswith("linux") and shutil.which("Xvfb") is not None,
        "isolated Xvfb integration test runs on Linux when Xvfb is installed",
    )
    def test_isolated_xvfb_capture(self):
        display_num = None
        for candidate in range(95, 130):
            if not Path(f"/tmp/.X11-unix/X{candidate}").exists():
                display_num = f":{candidate}"
                break
        if display_num is None:
            self.skipTest("no free Xvfb display slot available")

        xvfb = subprocess.Popen(
            ["Xvfb", display_num, "-screen", "0", "320x180x24", "-nolisten", "tcp"],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        try:
            sock = Path(f"/tmp/.X11-unix/X{display_num[1:]}")
            deadline = time.monotonic() + 5.0
            while not sock.exists() and time.monotonic() < deadline:
                if xvfb.poll() is not None:
                    self.skipTest("Xvfb exited unexpectedly")
                time.sleep(0.05)
            if not sock.exists():
                self.skipTest("Xvfb socket did not appear in time")

            output = self.root / "xvfb-capture.mp4"
            result = record_desktop(output, duration=0.5, display=display_num, fps=15, audio=None)
            self.assertEqual(result["backend"], "x11grab")
            self.assertEqual((result["width"], result["height"]), (320, 180))
            self.assertFalse(result["has_audio"])
            self.assertGreater(result["duration"], 0.2)
        finally:
            xvfb.terminate()
            try:
                xvfb.wait(timeout=3.0)
            except subprocess.TimeoutExpired:
                xvfb.kill()
                xvfb.wait()


if __name__ == "__main__":
    unittest.main()
