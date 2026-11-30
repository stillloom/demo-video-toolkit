"""Make a gallery cover from the scissors-shadow moment of the finished film."""

from io import BytesIO
from pathlib import Path
import argparse
import subprocess

from PIL import Image, ImageDraw

from pull_the_thread import font


def poster(movie, media):
    result = subprocess.check_output(
        [
            "ffmpeg",
            "-v",
            "error",
            "-ss",
            "7.6",
            "-i",
            str(movie),
            "-frames:v",
            "1",
            "-c:v",
            "png",
            "-f",
            "image2pipe",
            "-",
        ]
    )
    still = Image.open(BytesIO(result)).convert("RGB")
    cover = Image.new("RGB", (1270, 760), still.getpixel((0, 0)))
    cover.paste(still.resize((1270, 714), Image.Resampling.LANCZOS), (0, 18))
    draw = ImageDraw.Draw(cover)
    draw.text((45, 24), "Pull the Thread", font=font(47, True), fill="#e6dbc3")
    draw.text(
        (1225, 707),
        "A film made with Stillloom",
        font=font(22),
        anchor="ra",
        fill="#e6dbc3",
    )
    cover.save(media / "00-pull-the-thread.png", optimize=True)
    cover.save(media / "thread-poster.jpg", quality=91, optimize=True)
    # Mirror an interior orbit to produce a loop with no jump between the last
    # and first images. Keep the entire silhouette in the square thumbnail.
    graph = (
        "[0:v]fps=15,scale=240:135,pad=240:240:0:52:color=0x170f0e,split[a][b];"
        "[b]reverse[back];[a][back]concat=n=2:v=1:a=0,split[p][q];"
        "[p]palettegen=stats_mode=diff[pal];[q][pal]paletteuse=dither=bayer"
    )
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-ss",
            "6.6",
            "-t",
            "1.7",
            "-i",
            str(movie),
            "-filter_complex",
            graph,
            "-an",
            "-loop",
            "0",
            str(media / "thread-loop.gif"),
        ],
        check=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("movie", type=Path)
    args = parser.parse_args()
    poster(args.movie, Path(__file__).resolve().parent / "media")
