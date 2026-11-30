import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from stillloom_video.export import embed_chapters
from stillloom_video.recipe import operations
from stillloom_video.subtitles import parse_srt, parse_subtitles


EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
MOVIE = EXAMPLES / "settings.mp4"
AUDIO_MOVIE = EXAMPLES / "weekly-launch.mp4"
CAPTIONS = EXAMPLES / "weekly-captions.vtt"
CHAPTERS = EXAMPLES / "chapters.json"


def probe_json(movie: Path) -> dict:
    data = subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_format",
            "-show_streams",
            "-show_chapters",
            "-of",
            "json",
            str(movie),
        ]
    )
    return json.loads(data)


def packet_digest(movie: Path, *, include_subtitles: bool = False) -> bytes:
    cmd = ["ffmpeg", "-v", "error", "-i", str(movie), "-map", "0:v", "-map", "0:a?"]
    if include_subtitles:
        cmd.extend(["-map", "0:s?"])
    cmd.extend(["-c", "copy", "-f", "streamhash", "-"])
    return subprocess.check_output(cmd)


class EmbedChaptersTests(unittest.TestCase):
    def test_recipe_preserves_media_and_captions_and_cli_replaces_chapters(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "stillloom_video",
                    "recipe",
                    str(EXAMPLES / "chaptered-mp4.recipe.json"),
                    "-o",
                    str(root / "delivery"),
                ],
                check=True,
                capture_output=True,
            )
            chaptered = root / "delivery" / "weekly-chaptered.mp4"
            self.assertTrue(chaptered.is_file())
            self.assertEqual(packet_digest(MOVIE), packet_digest(chaptered))

            # Verify switchable captions from step 1 survived chapter muxing intact.
            extracted = subprocess.check_output(
                ["ffmpeg", "-v", "error", "-i", str(chaptered), "-map", "0:s:0", "-f", "srt", "-"],
                text=True,
            )
            self.assertEqual(parse_srt(extracted), parse_subtitles(CAPTIONS))

            info = probe_json(chaptered)
            self.assertEqual(
                [(c["start"], c["end"], c["tags"]["title"]) for c in info["chapters"]],
                [
                    (0, 1500, "Notification settings"),
                    (1500, 4200, "Enable the summary"),
                    (4200, 6066, "Check the confirmation"),
                ],
            )
            self.assertAlmostEqual(float(info["format"]["duration"]), 6.066667, places=3)
            raw = chaptered.read_bytes()
            self.assertIn(b"chap", raw)
            self.assertIn(b"chpl", raw)
            self.assertLess(raw.index(b"moov"), raw.index(b"mdat"))

            # Build a multi-stream MP4 with 2 audio tracks, mov_text captions, global tag, and prior chapters.
            multistream = root / "multistream.mp4"
            subprocess.run(
                [
                    "ffmpeg",
                    "-v",
                    "error",
                    "-i",
                    str(chaptered),
                    "-i",
                    str(AUDIO_MOVIE),
                    "-map",
                    "0:v",
                    "-map",
                    "1:a",
                    "-map",
                    "1:a",
                    "-map",
                    "0:s",
                    "-map_chapters",
                    "0",
                    "-metadata",
                    "comment=keep-tag",
                    "-metadata:s:a:0",
                    "language=eng",
                    "-metadata:s:a:1",
                    "language=fra",
                    "-c",
                    "copy",
                    str(multistream),
                ],
                check=True,
            )

            revised_chapters = root / "revised.json"
            revised_chapters.write_text(
                json.dumps(
                    [
                        {"at": 0, "title": "=Intro;Part #1\\"},
                        {"at": 2.75, "title": "Café — Résumé"},
                    ]
                ),
                encoding="utf-8",
            )
            output = root / "revised.mp4"
            completed = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "stillloom_video",
                    "embed-chapters",
                    str(multistream),
                    str(revised_chapters),
                    "-o",
                    str(output),
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            payload = json.loads(completed.stdout)
            self.assertEqual(payload["format"], "mp4")
            self.assertEqual(payload["output"], str(output.resolve()))
            self.assertEqual(
                payload["chapters"],
                [
                    {"start": 0.0, "end": 2.75, "title": "=Intro;Part #1\\"},
                    {"start": 2.75, "end": 6.066, "title": "Café — Résumé"},
                ],
            )

            # All video, audio, and subtitle streams must be packet-identical and metadata preserved.
            self.assertEqual(
                packet_digest(multistream, include_subtitles=True),
                packet_digest(output, include_subtitles=True),
            )
            revised_info = probe_json(output)
            self.assertEqual(revised_info["format"]["tags"].get("comment"), "keep-tag")
            audio_langs = [
                s["tags"]["language"]
                for s in revised_info["streams"]
                if s["codec_type"] == "audio"
            ]
            sub_tracks = [
                (s["codec_name"], s["tags"]["language"])
                for s in revised_info["streams"]
                if s["codec_type"] == "subtitle"
            ]
            data_tracks = [s for s in revised_info["streams"] if s["codec_type"] == "data"]
            self.assertEqual(audio_langs, ["eng", "fra"])
            self.assertEqual(sub_tracks, [("mov_text", "eng")])
            self.assertEqual(len(data_tracks), 1)
            self.assertEqual(
                [(c["start"], c["end"], c["tags"]["title"]) for c in revised_info["chapters"]],
                [
                    (0, 2750, "=Intro;Part #1\\"),
                    (2750, 6066, "Café — Résumé"),
                ],
            )

    def test_validation_rejects_bad_timing_and_preserves_destination(self):
        invalid_payloads = [
            "[]",
            "{}",
            "[not json",
            '[{"at": 0, "title": "First", "title": "Dup"}]',
            '[{"at": 0, "title": "A", "extra": 1}]',
            '[{"at": 0}]',
            '[{"at": 0.5, "title": "Starts late"}]',
            '[{"at": -1, "title": "Negative"}]',
            '[{"at": false, "title": "Bool"}]',
            '[{"at": 0, "title": "Intro"}, {"at": 10.0, "title": "Past end"}]',
            '[{"at": 0, "title": "Intro"}, {"at": 6.066, "title": "Zero-length tail"}]',
            '[{"at": 0, "title": "Intro"}, {"at": 2.0, "title": "A"}, {"at": 2.0, "title": "Same"}]',
            '[{"at": 0, "title": "Intro"}, {"at": 2.0, "title": "A"}, {"at": 1.5, "title": "Back"}]',
            '[{"at": 0, "title": "Intro"}, {"at": 1.0001, "title": "A"}, {"at": 1.0002, "title": "Sub-ms"}]',
            '[{"at": 0, "title": "   "}]',
            '[{"at": 0, "title": "Bad\\u0000Title"}]',
            '[{"at": NaN, "title": "NaN"}]',
        ]
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            output = root / "previous.mp4"
            output.write_bytes(b"existing")
            for idx, raw in enumerate(invalid_payloads):
                chapters = root / f"bad-{idx}.json"
                chapters.write_text(raw, encoding="utf-8")
                with self.subTest(payload=raw):
                    with self.assertRaises(ValueError):
                        embed_chapters(MOVIE, chapters, output)
                    self.assertEqual(output.read_bytes(), b"existing")
            leftovers = list(root.glob(".stillloom-export-*"))
            self.assertEqual(leftovers, [])

    def test_rejects_bad_output_extension_and_source_or_chapters_collision(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            wrong_ext = root / "out.mkv"
            with self.assertRaises(ValueError):
                embed_chapters(MOVIE, CHAPTERS, wrong_ext)
            self.assertFalse(wrong_ext.exists())

            source_copy = root / "movie.mp4"
            source_bytes = MOVIE.read_bytes()
            source_copy.write_bytes(source_bytes)
            with self.assertRaises(ValueError):
                embed_chapters(source_copy, CHAPTERS, source_copy)
            self.assertEqual(source_copy.read_bytes(), source_bytes)

            alias = root / "movie-link.mp4"
            alias.symlink_to(source_copy)
            with self.assertRaises(ValueError):
                embed_chapters(source_copy, CHAPTERS, alias)
            self.assertEqual(source_copy.read_bytes(), source_bytes)

            chapters_as_mp4 = root / "chapters.mp4"
            chapters_bytes = CHAPTERS.read_bytes()
            chapters_as_mp4.write_bytes(chapters_bytes)
            with self.assertRaises(ValueError):
                embed_chapters(MOVIE, chapters_as_mp4, chapters_as_mp4)
            self.assertEqual(chapters_as_mp4.read_bytes(), chapters_bytes)

            existing = root / "keep.mp4"
            existing.write_bytes(b"keep")
            with self.assertRaises(FileNotFoundError):
                embed_chapters(MOVIE, root / "missing.json", existing)
            self.assertEqual(existing.read_bytes(), b"keep")

    def test_operations_catalog_exposes_embed_chapters(self):
        catalog = operations()
        self.assertIn("embed-chapters", catalog)
        self.assertEqual(catalog["embed-chapters"]["schema"]["required"], ["source", "chapters"])

    def test_single_chapter_and_ffmpeg_failure_preserves_destination(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            single = root / "single.json"
            single.write_text('[{"at": 0, "title": "Whole clip"}]', encoding="utf-8")
            out = root / "single.mp4"
            result = embed_chapters(MOVIE, single, out)
            self.assertEqual(
                result["chapters"],
                [{"start": 0.0, "end": 6.066, "title": "Whole clip"}],
            )
            info = probe_json(out)
            self.assertEqual(
                [(c["start"], c["end"], c["tags"]["title"]) for c in info["chapters"]],
                [(0, 6066, "Whole clip")],
            )

            # An incompatible source codec triggers a real ffmpeg mux failure; destination must survive.
            incompatible = root / "huffyuv.mkv"
            subprocess.run(
                [
                    "ffmpeg",
                    "-v",
                    "error",
                    "-f",
                    "lavfi",
                    "-i",
                    "color=c=black:s=64x64:d=1:r=10",
                    "-c:v",
                    "huffyuv",
                    str(incompatible),
                ],
                check=True,
            )
            existing = root / "protected.mp4"
            existing.write_bytes(b"original-output")
            with self.assertRaises(RuntimeError):
                embed_chapters(incompatible, single, existing)
            self.assertEqual(existing.read_bytes(), b"original-output")
            self.assertEqual(list(root.glob(".stillloom-export-*")), [])

            # CLI reports JSON error and exits non-zero on invalid chapters.
            bad = root / "bad.json"
            bad.write_text('[{"at": 0, "title": "Intro"}, {"at": 99, "title": "Too late"}]', encoding="utf-8")
            failed = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "stillloom_video",
                    "embed-chapters",
                    str(MOVIE),
                    str(bad),
                    "-o",
                    str(existing),
                ],
                capture_output=True,
                text=True,
            )
            self.assertEqual(failed.returncode, 1)
            self.assertIn("error", json.loads(failed.stderr))
            self.assertEqual(existing.read_bytes(), b"original-output")


if __name__ == "__main__":
    unittest.main()
