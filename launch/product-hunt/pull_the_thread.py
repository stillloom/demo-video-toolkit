"""Pull the Thread. A continuous 18-second edit made from the pixels of one take."""

from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory
import argparse
import math

import cv2
import numpy as np
from PIL import Image, ImageColor, ImageDraw, ImageFont

from stillloom_video import open_clip, render_frames

HERE = Path(__file__).resolve().parent
W, H = 1280, 720
TAU = 2 * math.pi


def ease(t, start, end):
    p = np.clip((t - start) / (end - start), 0, 1)
    return p * p * p * (10 + p * (-15 + 6 * p))


def mix(a, b, k):
    return a + (b - a) * k


@lru_cache
def font(size, serif=False):
    names = (
        ["/System/Library/Fonts/Supplemental/Georgia.ttf", "DejaVuSerif.ttf"]
        if serif
        else ["/System/Library/Fonts/HelveticaNeue.ttc", "DejaVuSans.ttf"]
    )
    for name in names:
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default(size=size)


def credit_plate(title, tagline, credit, portrait):
    plate = Image.new("RGB", (672, 442) if portrait else (1104, 504), (230, 219, 195))
    draw = ImageDraw.Draw(plate)
    ink = (39, 25, 21)

    def fit(text, size, width, serif=False):
        while size > 8 and font(size, serif).getlength(text) > width:
            size -= 2
        return font(size, serif)

    if portrait:
        draw.text(
            (33, 146), title, font=fit(title, 137, 604, True), anchor="lm", fill=ink
        )
        draw.line((36, 245, 636, 245), fill=ink, width=1)
        draw.text((35, 281), tagline, font=fit(tagline, 33, 601), fill=ink)
        draw.text((35, 365), credit, font=fit(credit, 25, 601), fill=ink)
        return np.asarray(plate)
    draw.text((56, 210), title, font=fit(title, 184, 978, True), fill=ink, anchor="lm")
    draw.line((65, 365, 1036, 365), fill=ink, width=1)
    draw.text((64, 397), tagline, font=fit(tagline, 30, 612), fill=ink)
    draw.text((1040, 401), credit, font=fit(credit, 25, 317), fill=ink, anchor="ra")
    return np.asarray(plate)


def make_stage(w, h):
    y, x = np.mgrid[:h, :w]
    x, y = x * (W / w), y * (H / h)
    # The same static grain stays registered to the surface like ink on paper.
    grain = np.random.default_rng(531).normal(0, 1.05, (h, w))
    pool = np.exp(-(((x - 500) / 690) ** 2) - ((y - 260) / 430) ** 2)
    return np.uint8(
        np.clip(
            np.array([18, 14, 14]) + pool[:, :, None] * [18, 11, 8] + grain[:, :, None],
            0,
            255,
        )
    )


def ribbon_geometry(u, index, count, t, portrait):
    """Centers, projected widths, surface normals and depth of a single silk strip."""
    v = (index + 0.5) / count
    group, row = divmod(index, count // 3)
    r = (row + 0.5) / (count // 3)
    lift = ease(t, 1.6 + 0.35 * (1 - v), 5.55 + 0.55 * (1 - v))
    rest = ease(t, 8.85 + 0.44 * (1 - v), 11.8 + 0.35 * group)
    end = ease(t, 13.45 + 0.25 * group, 15.8 + 0.16 * (1 - v))
    # Screen in three-quarter view. Its near corner is already lifting on frame zero.
    bend = (1 - ease(t, 1, 3)) * 15 * (u**6) * (1 - v) ** 2
    # A dog-ear curls toward the viewer before the operator pulls the loom.
    bend += 38 * (u**5) * np.exp(-(((v - 0.2) / 0.25) ** 2)) * (1 - lift)
    x0 = 167 + 944 * u + (v - 0.5) * 22
    y0 = 100 + 514 * v - 30 * (u - 0.5) - bend
    # The recording enters as a partially rolled print. Its loose corner falls
    # onto the table in time for the actual button press.
    curl = (1 - ease(t, 0.05, 1.12)) * u**2.8
    x0 -= curl * (142 + 27 * np.cos(TAU * v))
    y0 -= curl * (96 * np.sin(np.pi * v) - 65 * np.cos(TAU * u + 1.4 * v))
    # A trefoil pulled out of the flat shot. Each weft has a distinct 3D path;
    # sample the original scanline along its entire length.
    a = TAU * (u * 0.94 + 0.43) + 0.20 * np.sin(t * 0.65) + 0.48 * (v - 0.5)
    phase = (t - 5.4) * 0.42
    radius = 1.50 + 0.70 * np.cos(3 * a)
    kx = radius * np.cos(2 * a)
    ky = radius * np.sin(2 * a)
    kz = 0.95 * np.sin(3 * a)
    turn = -0.62 + 1.35 * ease(t, 4.8, 9.8)
    depth = ky * np.cos(turn) - kz * np.sin(turn)
    perspective = 1 / (1 - 0.075 * depth)
    xk = 640 + (kx * 228 + (v - 0.5) * 90) * perspective
    yk = (
        351
        + ((ky * np.sin(turn) + kz * np.cos(turn)) * 152 + (v - 0.5) * 148)
        * perspective
    )
    yk -= 47 * ease(t, 4.6, 6.0)
    # Twist the broad faces towards the light as the original image unspools.
    normal = np.cos(a * 2.5 + phase + (v - 0.5) * 1.3)
    tangent_x, tangent_y = np.gradient(xk), np.gradient(yk)
    length = np.maximum(1, np.hypot(tangent_x, tangent_y))
    half = (520 / count) * 0.57
    dxk, dyk = -tangent_y / length * half * normal, tangent_x / length * half * normal
    px, py, pw, ph = [(44, 216, 510, 287), (589, 207, 307, 307), (946, 156, 229, 407)][
        group
    ]
    xf, yf = px + pw * u, py + ph * r + 0 * u
    xend, yend = 88 + 1104 * u, 108 + 504 * v + 0 * u
    if portrait:
        x0, y0 = (x0 - 640) * 0.69 + 360, (y0 - 360) * 0.69 + 622
        xk, yk = (xk - 640) * 0.69 + 360, (yk - 351) * 1.55 + 633
        px, py, pw, ph = [
            (48, 215, 624, 351),
            (48, 625, 344, 344),
            (429, 624, 243, 432),
        ][group]
        xf, yf = px + pw * u, py + ph * r + 0 * u
        xend, yend = 24 + 672 * u, 410 + 442 * v + 0 * u
        dxk, dyk = dxk * 0.69, dyk * 1.55
    x = mix(mix(mix(x0, xk, lift), xf, rest), xend, end)
    y = mix(mix(mix(y0, yk, lift), yf, rest), yend, end)
    # One last half-turn exposes the reverse side carrying the colophon.
    fold = np.sin(np.pi * end)
    y += fold * 78 * np.sin(np.pi * u + v * 2.8)
    dx = mix(
        mix(mix((7.6 if portrait else 11) / count, dxk, lift), 0.0, rest), 0.0, end
    )
    dy = mix(
        mix(
            mix((177.33 if portrait else 257) / count, dyk, lift),
            ph / (2 * (count // 3)),
            rest,
        ),
        (221 if portrait else 252) / count,
        end,
    )
    dy *= 1 - 0.95 * fold
    shine = (
        0.58
        + 0.70 * np.abs(normal)
        + 0.28 * np.maximum(0, np.sin(1.5 * a - phase)) ** 10
    )
    shade = mix(1.0, shine, lift * (1 - rest)) * (1 - 0.34 * fold)
    return (
        np.stack((x, y), axis=1),
        np.stack((dx + u * 0, dy + u * 0), axis=1),
        shade,
        depth * lift * (1 - rest),
        normal,
        lift,
        rest,
        end,
    )


def cutting_shadow(w, h, t, portrait):
    """An impossible cast shadow closes its shears just before the three cuts separate."""
    matte = np.zeros((h // 4, w // 4), np.uint8)
    pivot = np.array([w * 0.49, h * (0.81 if portrait else 0.84)])
    scale = 0.73 if portrait else 1.0
    opening = 0.27 + 0.14 * ease(t, 7.1, 8.6) - 0.36 * ease(t, 9.1, 9.64)
    for side in (1, -1):
        angle = -0.065 + side * opening
        c, s = np.cos(angle), np.sin(angle)

        def point(x, y):
            return (
                pivot + scale * np.array([c * x - s * y, (s * x + c * y) * 0.62])
            ) / 4

        blade = np.int32(
            [
                point(-112, -7),
                point(20, -8),
                point(203, 0),
                point(37, 10),
                point(-112, 6),
            ]
        )
        cv2.fillConvexPoly(matte, blade, 255, cv2.LINE_AA)
        theta = np.linspace(0, TAU, 48)
        for rx, ry, value in ((42, 28, 255), (28, 16, 0)):
            ring = np.int32(
                [
                    point(-135 + rx * np.cos(a), side * 12 + ry * np.sin(a))
                    for a in theta
                ]
            )
            cv2.fillConvexPoly(matte, ring, value, cv2.LINE_AA)
    return cv2.GaussianBlur(matte, (0, 0), 0.7)


def crop_to(image, ratio, focus):
    h, w = image.shape[:2]
    width = min(w, max(1, round(h * ratio)))
    height = min(h, max(1, round(w / ratio)))
    x, y = round((w - width) * focus[0]), round((h - height) * focus[1])
    return image[y : y + height, x : x + width]


@contextmanager
def build(params):
    from stillloom_video.ribbons import draw_ribbon

    source = Path(params.get("source", HERE / "media" / "loom-take.mp4"))
    count = params.get("strips", 24)
    if type(count) is not int or count < 6 or count > 96 or count % 3:
        raise ValueError("strips must be a multiple of three between 6 and 96")
    foil = np.array(ImageColor.getrgb(params.get("foil", "#da5930")), dtype=np.float32)
    aspect = params.get("aspect", "wide")
    if aspect not in ("wide", "portrait"):
        raise ValueError("aspect must be wide or portrait")
    portrait = aspect == "portrait"
    w, h = (720, 1280) if portrait else (W, H)
    stage = make_stage(w, h)
    labels = Image.new("L", (w, h), 0)
    ink = ImageDraw.Draw(labels)
    anchors = (
        [(48, 573), (48, 978), (429, 1064)]
        if portrait
        else [(44, 517), (589, 526), (946, 575)]
    )
    for text, anchor in zip(("16:9", "1:1", "9:16"), anchors):
        ink.text(anchor, text, font=font(22 if portrait else 18), fill=235)
    label_mask = np.asarray(labels)
    ground_y, ground_x = np.mgrid[:h, :w]
    pool = np.exp(
        -(((ground_x - w * 0.5) / (w * 0.22)) ** 2)
        - ((ground_y - h * (0.81 if portrait else 0.84)) / (h * 0.09)) ** 2
    )
    lit_stage = np.uint8(stage + pool[:, :, None] * [70, 47, 31])
    colophon = credit_plate(
        params.get("title", "Stillloom"),
        params.get("tagline", "Video editing for your agent."),
        params.get("credit", "github.com/stillloom"),
        portrait,
    )
    u = np.linspace(0, 1, 85)
    ratios = [16 / 9, 1, 9 / 16]
    focus = np.asarray(params.get("focus", [[0.5, 0.5]] * 3), dtype=float)
    if (
        focus.shape != (3, 2)
        or not np.isfinite(focus).all()
        or np.any((focus < 0) | (focus > 1))
    ):
        raise ValueError(
            "focus must contain three normalized [x,y] pairs for wide, square and portrait"
        )
    with open_clip(source) as clip, TemporaryDirectory() as temp:
        config = {"width": w, "height": h, "duration": 18, "fps": 30}
        if params.get("sound", True):
            from thread_score import write_score

            score = Path(temp) / "score.wav"
            write_score(score)
            config["audio"] = score

        def frame(index, t):
            magic = float(ease(t, 5.7, 7.15) * (1 - ease(t, 9.75, 10.58)))
            stage_frame = (
                cv2.addWeighted(stage, 1 - magic, lit_stage, magic, 0)
                if magic
                else stage.copy()
            )
            playback = max(0.0, t - 0.77) if t < 10.4 else t - 10.4
            footage = clip.frame_at(min(playback, max(0, clip.duration - 1 / 30)))[
                :, :, :3
            ]
            plates = [
                crop_to(footage, ratio, point) for ratio, point in zip(ratios, focus)
            ]
            pieces = []
            shadow = np.zeros((h // 4, w // 4), np.uint8)
            for i in range(count):
                center, half, shade, z, normal, lift, rest, end = ribbon_geometry(
                    u, i, count, t, portrait
                )
                group, row = divmod(i, count // 3)
                face, bands, band = plates[0], count, i
                if rest > 0.49:
                    face, bands, band = plates[group], count // 3, row
                if end > 0.48:
                    face, bands, band = colophon, count, i
                y0 = face.shape[0] * band // bands
                y1 = max(y0 + 1, face.shape[0] * (band + 1) // bands)
                strip = cv2.resize(
                    face[y0:y1], (841, max(2, y1 - y0)), interpolation=cv2.INTER_LINEAR
                )
                # Backlit copper on the reverse of each turning strip. The front stays photographic.
                back = np.interp(
                    np.arange(841),
                    np.linspace(0, 840, len(u)),
                    np.clip(-normal * 3, 0, 1),
                )
                back *= lift * (1 - rest)
                if back.max() > 0.001:
                    brushed = (
                        foil[None, None, :]
                        * (np.linspace(0.64, 1.14, strip.shape[0])[:, None, None])
                    )
                    # A narrow softbox reflects across the metallic reverse as it rotates.
                    glint = (
                        np.maximum(
                            0,
                            np.cos(np.linspace(0, TAU * 2, 841) - 0.65 * t + i / count),
                        )
                        ** 22
                    )
                    brushed = (
                        brushed
                        + glint[None, :, None] * np.array([45, 49, 47])[None, None, :]
                    )
                    strip = np.uint8(
                        np.clip(
                            strip * (1 - back[None, :, None])
                            + brushed * back[None, :, None],
                            0,
                            255,
                        )
                    )
                    # A narrow bright selvedge gives each strip a recognizable material edge.
                    edge = back * (
                        0.44 + 0.48 * np.maximum(0, np.sin(t + np.arange(841) / 180))
                    )
                    strip[0] = np.uint8(
                        strip[0] * (1 - edge[:, None])
                        + np.array([255, 201, 125]) * edge[:, None]
                    )
                top, bottom = center - half, center + half
                silhouette = np.concatenate((top, bottom[::-1]))
                offset = np.array([5, 11]) + np.array([7, 19]) * lift * (1 - rest)
                cv2.fillPoly(
                    shadow, [np.int32((silhouette + offset) / 4)], 255, cv2.LINE_AA
                )
                # Depth-sort short runs of the knot so strands pass both behind and in front.
                splits = 14 if lift * (1 - rest) > 0.01 else 1
                for k in range(splits):
                    lo, hi = k * 84 // splits, (k + 1) * 84 // splits
                    pieces.append(
                        (
                            float(z[lo : hi + 1].mean()),
                            strip[:, lo * 10 : hi * 10 + 1],
                            top[lo : hi + 1],
                            bottom[lo : hi + 1],
                            shade[lo : hi + 1],
                        )
                    )
            shadow = cv2.GaussianBlur(shadow, (0, 0), 2.8)
            if magic:
                shadow = cv2.addWeighted(
                    shadow, 1 - magic, cutting_shadow(w, h, t, portrait), magic, 0
                )
            shadow = cv2.resize(shadow, (w, h))
            stage_frame = np.uint8(
                stage_frame * (1 - (0.50 + 0.31 * magic) * shadow[:, :, None] / 255)
            )
            for _, texture, top, bottom, light in sorted(
                pieces, key=lambda piece: piece[0]
            ):
                draw_ribbon(stage_frame, texture, top, bottom, shade=light)
            label_opacity = ease(t, 11.95, 12.46) * (1 - ease(t, 13.28, 13.62))
            if label_opacity:
                mask = label_mask > 0
                alpha = (label_mask[mask] / 255 * label_opacity)[:, None]
                stage_frame[mask] = (
                    stage_frame[mask] * (1 - alpha) + np.array([223, 208, 181]) * alpha
                )
            return stage_frame

        yield config, frame


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("-o", "--output", required=True, type=Path)
    parser.add_argument("--aspect", choices=("wide", "portrait"), default="wide")
    parser.add_argument("--source", type=Path, default=HERE / "media" / "loom-take.mp4")
    parser.add_argument("--at", type=float)
    parser.add_argument("--strips", type=int, default=24)
    parser.add_argument("--foil", default="#da5930")
    args = parser.parse_args()
    if args.output.resolve() == args.source.resolve() or (
        args.output.exists() and args.source.samefile(args.output)
    ):
        parser.error("output must differ from the source recording")
    with build(vars(args)) as (config, frame):
        render_frames(frame, args.output, **config, at=args.at)
