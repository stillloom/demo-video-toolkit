"""Build a short reel from layered graphics, Python, HTML and a recorded UI."""

import argparse
import json
from pathlib import Path
import tempfile

from stillloom_video.frames import compose, render_html, render_program
from stillloom_video.mixer import mix_audio
from stillloom_video.sequence import assemble


def make_reel(output):
    examples = Path(__file__).resolve().parent
    with tempfile.TemporaryDirectory(prefix="stillloom-reel-") as temp:
        work = Path(temp)
        compose(examples / "composition.json", work / "opening.mp4")
        render_program(examples / "wave_study.py", work / "waves.mp4")
        render_html(examples / "orbit.html", work / "orbit.mp4", 960, 540, 24, 2.5)
        mix_audio(examples / "score.soundtrack.json", work / "score.wav")
        sequence = {
            "version": 1, "canvas": {"width": 960, "height": 540, "fps": 30},
            "scenes": [
                {"name": "Layered typography", "file": "opening.mp4", "trimEnd": 4.5},
                {"name": "Procedural motion", "file": "waves.mp4", "trimStart": .4, "trimEnd": 2.6,
                 "transition": {"type": "fade", "duration": .16}},
                {"name": "Web graphics", "file": "orbit.mp4", "trimEnd": 2.5,
                 "transition": {"type": "fade", "duration": .16}},
                {"name": "Product detail", "project": str(examples / "weekly-launch.json"),
                 "trimStart": 1.7, "trimEnd": 5.7, "transition": {"type": "fade", "duration": .2}},
            ],
            "audio": {"music": {"source": "score.wav", "gain": .85, "loop": True,
                                "fadeIn": .12, "fadeOut": .4}},
        }
        path = work / "reel.json"
        path.write_text(json.dumps(sequence), "utf-8")
        return assemble(path, output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-o", "--output", type=Path, required=True)
    print(json.dumps(make_reel(parser.parse_args().output)))
