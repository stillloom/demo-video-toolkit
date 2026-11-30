"""Pack the two finished films with their editable sources, poster, gallery and listing."""

import argparse
import json
from pathlib import Path
import subprocess
import tempfile
from zipfile import ZipFile, ZIP_DEFLATED


HERE = Path(__file__).resolve().parent


def check_movie(movie, size):
    result = subprocess.check_output(
        ["ffprobe", "-v", "error", "-show_streams", "-of", "json", str(movie)]
    )
    streams = json.loads(result)["streams"]
    video = next(s for s in streams if s["codec_type"] == "video")
    audio = next(s for s in streams if s["codec_type"] == "audio")
    if (video["width"], video["height"]) != size or video["codec_name"] != "h264":
        raise ValueError(f"{movie} needs an H.264 {size[0]} by {size[1]} picture")
    if int(video["nb_frames"]) != 540 or abs(float(video["duration"]) - 18) > 0.01:
        raise ValueError(f"{movie} needs 540 frames across 18 seconds")
    if audio["channels"] != 2 or audio["codec_name"] != "aac":
        raise ValueError(f"{movie} needs a stereo AAC soundtrack")
    subprocess.run(
        ["ffmpeg", "-v", "error", "-xerror", "-i", str(movie), "-f", "null", "-"],
        check=True,
    )


def package(directory):
    movies = {
        "pull-the-thread.mp4": (1280, 720),
        "pull-the-thread-portrait.mp4": (720, 1280),
    }
    for name, size in movies.items():
        check_movie(directory / name, size)
    sources = [
        "pull_the_thread.py",
        "thread_score.py",
        "package_kit.py",
        "thread_poster.py",
        "weave.recipe.json",
        "thread.vtt",
        "loom-instrument.html",
        "loom.capture.json",
        "README.md",
        "listing.md",
        "media/loom-take.mp4",
        "media/thread-poster.jpg",
        "media/thumbnail.png",
        "media/thread-loop.gif",
    ]
    sources.extend(
        p.relative_to(HERE).as_posix() for p in sorted((HERE / "media").glob("0*.png"))
    )
    output = directory / "product-hunt-kit.zip"
    with tempfile.TemporaryDirectory(dir=directory) as temp:
        stage = Path(temp) / output.name
        with ZipFile(stage, "w", compression=ZIP_DEFLATED, compresslevel=3) as z:
            for name in movies:
                z.write(directory / name, name)
            for name in sources:
                z.write(HERE / name, name)
        with ZipFile(stage) as z:
            if z.testzip():
                raise ValueError("archive checksum verification failed")
        stage.replace(output)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "directory", type=Path, help="folder containing both finished MP4s"
    )
    print(package(parser.parse_args().directory))
