"""Rebuild the mobile launch teasers from the editable product recording."""

import argparse
import json
from pathlib import Path
import tempfile

from stillloom_video.frames import compose
from stillloom_video.layout import reframe
from stillloom_video.mixer import mix_audio
from stillloom_video.profiles import resolve_size
from stillloom_video.sequence import assemble


EXAMPLES = Path(__file__).resolve().parents[2] / "examples"


def write_json(path, document):
    path.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")
    return path


def title_card(work, width, height, closing):
    left = round(width * .10)
    top = round(height * (.40 if closing else .35))
    text = "Stillloom Video" if closing else "Show the click.\nHold the result."
    subtitle = "github.com/stillloom/demo-video-toolkit" if closing else "A screen demo directed by a coding agent."
    title_size = round(width * (.085 if closing else .101))
    name = "close" if closing else "open"
    duration = 3.4 if closing else 2.6
    document = {
        "version": 1, "canvas": {"width": width, "height": height, "fps": 30,
                                 "duration": duration, "background": "#151c23"},
        "layers": [
            {"id": "rule", "type": "rectangle", "anchor": "left", "x": left, "y": top - 38,
             "width": 96, "height": 8, "fill": "#f6aa72",
             "keyframes": [{"at": 0, "scaleX": .12, "easing": [.16, 1, .3, 1]}, {"at": .34, "scaleX": 1}]},
            {"id": "title", "type": "text", "text": text, "family": "serif", "fontSize": title_size,
             "anchor": "top-left", "x": left, "y": top, "maxWidth": width * .76, "color": "#f9f2d7",
             "keyframes": [{"at": 0, "y": top + 15, "opacity": 0, "easing": [.16, 1, .3, 1]},
                           {"at": .38, "y": top, "opacity": 1}]},
            {"id": "detail", "type": "text", "text": subtitle, "family": "sans",
             "fontSize": round(width * .032), "color": "#c2d0c6", "anchor": "top-left",
             "x": left, "y": top + round(title_size * (1.55 if closing else 3.0)), "maxWidth": width * .75},
        ],
    }
    movie = work / (name + ".mp4")
    compose(write_json(work / (name + ".json"), document), movie)
    return movie


def build(output):
    output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="stillloom-teasers-") as tmp:
        work = Path(tmp)
        score = work / "score.wav"
        mix_audio(EXAMPLES / "score.soundtrack.json", score)
        for profile, filename in (("instagram-reels", "stillloom-vertical.mp4"), ("square", "stillloom-square.mp4")):
            width, height = resolve_size(profile)
            project = work / (profile + ".json")
            reframe(EXAMPLES / "weekly-launch.json", project, profile)
            opening = title_card(work, width, height, False)
            closing = title_card(work, width, height, True)
            sequence = {
                "version": 1, "canvas": {"width": width, "height": height, "fps": 30},
                "scenes": [{"name": "The brief", "file": opening.name},
                           {"name": "Enable weekly summary", "project": project.name},
                           {"name": "Get the toolkit", "file": closing.name}],
                "audio": {"music": {"source": score.name, "loop": True, "gain": .8, "fadeIn": .12, "fadeOut": .45}},
            }
            assemble(write_json(work / "edit.json", sequence), output / filename)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-o", "--output", type=Path, required=True)
    build(parser.parse_args().output)
