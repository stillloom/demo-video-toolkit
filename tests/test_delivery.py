import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from stillloom_video.delivery import deliver
from stillloom_video.media import probe
from stillloom_video.profiles import resolve_size


class SocialDeliveryTest(unittest.TestCase):
    def test_custom_and_profile_aspects(self):
        self.assertEqual(resolve_size("youtube-horizontal", 1280), (1280, 720))
        self.assertEqual(resolve_size("youtube-shorts", height=1280), (720, 1280))
        self.assertEqual(resolve_size(None, 1440, 900), (1440, 900))
        for args in (("square", 77), ("tiktok", 7000), ("wrong",), (None, 720)):
            with self.assertRaises(ValueError):
                resolve_size(*args)

    def test_batch_exports_decodable_variants_and_portable_manifest(self):
        with tempfile.TemporaryDirectory() as root:
            root = Path(root)
            movie = root / "take.mp4"
            subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=red:s=240x120:r=10:d=0.3",
                            "-f", "lavfi", "-i", "sine=d=0.3", "-c:v", "libx264", "-c:a", "aac", str(movie)], check=True)
            output = root / "delivery"
            report = deliver(movie, output)
            manifest = json.loads((output / "manifest.json").read_text())
            self.assertEqual(len(manifest["variants"]), 5)
            self.assertEqual(report["variants"], manifest["variants"])
            self.assertNotIn(str(root), json.dumps(manifest))
            for variant in manifest["variants"]:
                media = probe(str(output / variant["file"]))
                self.assertEqual((media["width"], media["height"]), resolve_size(variant["profile"]))
                self.assertTrue(media["has_audio"])
            self.assertEqual((output / "tiktok.mp4").read_bytes(), (output / "instagram-reels.mp4").read_bytes())
            with self.assertRaises(ValueError):
                deliver(movie, output)

    def test_separate_directed_masters_can_share_a_destination_size(self):
        with tempfile.TemporaryDirectory() as root:
            base = Path(root) / "main.mp4"
            special = Path(root) / "special.mp4"
            base.write_bytes(b"first movie")
            special.write_bytes(b"different edit")
            def export(path, output, **options):
                output.write_bytes(path.read_bytes())
                return {"fps": 30, "duration": 4.0, "has_audio": False}
            out = Path(root) / "out"
            with patch("stillloom_video.delivery.export_video", side_effect=export) as encode:
                deliver(base, out, ["youtube-shorts", "tiktok", "instagram-reels"],
                        sources={"tiktok": str(special)})
            self.assertEqual(encode.call_count, 2)
            self.assertEqual((out / "tiktok.mp4").read_bytes(), special.read_bytes())
            self.assertEqual((out / "youtube-shorts.mp4").read_bytes(), base.read_bytes())

    def test_failed_batch_leaves_no_partial_directory(self):
        with tempfile.TemporaryDirectory() as root:
            movie = Path(root) / "take.mp4"
            movie.touch()
            output = Path(root) / "variants"
            with patch("stillloom_video.delivery.export_video", side_effect=RuntimeError("encoder failed")):
                with self.assertRaises(RuntimeError):
                    deliver(movie, output)
            self.assertEqual(list(Path(root).iterdir()), [movie])
