import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from stillloom_video.export import embed_captions
from stillloom_video.subtitles import parse_srt, parse_subtitles


EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
MOVIE = EXAMPLES / "settings.mp4"
CAPTIONS = EXAMPLES / "weekly-captions.vtt"


def streams(movie):
    data = subprocess.check_output(["ffprobe", "-v", "error", "-show_streams", "-of", "json", movie])
    return json.loads(data)["streams"]


def packet_digest(movie):
    return subprocess.check_output(["ffmpeg", "-v", "error", "-i", movie, "-map", "0:v",
                                    "-map", "0:a?", "-c", "copy", "-f", "streamhash", "-"])


class EmbedCaptionsTests(unittest.TestCase):
    def test_recipe_preserves_media_and_cli_replaces_track(self):
        with tempfile.TemporaryDirectory() as temp:
            subprocess.run([sys.executable, "-m", "stillloom_video", "recipe",
                            str(EXAMPLES / "captioned-mp4.recipe.json"), "-o", temp + "/delivery"],
                           check=True, capture_output=True)
            english = Path(temp) / "delivery" / "weekly-captioned.mp4"
            self.assertEqual(packet_digest(MOVIE), packet_digest(english))
            extracted = subprocess.check_output(["ffmpeg", "-v", "error", "-i", english,
                                                 "-map", "0:s:0", "-f", "srt", "-"], text=True)
            self.assertEqual(parse_srt(extracted), parse_subtitles(CAPTIONS))
            # Two audio tracks and an existing subtitle exercise MP4 stream selection.
            multilingual = Path(temp) / "multilingual.mp4"
            subprocess.run(["ffmpeg", "-v", "error", "-i", english, "-i", EXAMPLES / "weekly-launch.mp4",
                            "-map", "0:v", "-map", "1:a", "-map", "1:a", "-map", "0:s", "-c", "copy",
                            multilingual], check=True)
            french = Path(temp) / "french.srt"
            french.write_text("1\n00:00:00,120 --> 00:00:01,840\nParamètres\n", encoding="utf-8")
            output = Path(temp) / "french.mp4"
            subprocess.run([sys.executable, "-m", "stillloom_video", "embed-captions", str(multilingual),
                            str(french), "--language", "fra", "-o", str(output)], check=True, capture_output=True)
            self.assertEqual(packet_digest(output), packet_digest(multilingual))
            tracks = [s for s in streams(output) if s["codec_type"] == "subtitle"]
            self.assertEqual([(s["codec_name"], s["tags"]["language"]) for s in tracks], [("mov_text", "fra")])

    def test_out_of_range_leaves_destination_intact(self):
        with tempfile.TemporaryDirectory() as temp:
            captions = Path(temp) / "late.vtt"
            captions.write_text("WEBVTT\n\n00:00:05.000 --> 00:00:30.000\nLate\n")
            output = Path(temp) / "previous.mp4"
            output.write_bytes(b"existing")
            with self.assertRaises(ValueError):
                embed_captions(MOVIE, captions, output)
            self.assertEqual(output.read_bytes(), b"existing")

    def test_rejects_overlapping_cues_and_source_as_output(self):
        with tempfile.TemporaryDirectory() as temp:
            captions = Path(temp) / "overlap.srt"
            captions.write_text("1\n00:00:00,000 --> 00:00:02,000\nFirst\n\n"
                                "2\n00:00:01,000 --> 00:00:03,000\nSecond\n")
            output = Path(temp) / "out.mp4"
            with self.assertRaises(ValueError):
                embed_captions(MOVIE, captions, output)
            self.assertFalse(output.exists())
            output.write_bytes(MOVIE.read_bytes())
            with self.assertRaises(ValueError):
                embed_captions(output, CAPTIONS, output)
            self.assertEqual(output.read_bytes(), MOVIE.read_bytes())
