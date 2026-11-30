"""A seamless motion study generated from equations, without any input footage."""

import math

from PIL import Image, ImageDraw, ImageFont

VIDEO = {"width": 960, "height": 540, "fps": 30, "duration": 5}

W, H = VIDEO["width"], VIDEO["height"]
PAPER = (246, 243, 233)
INK = (29, 42, 51)
PALETTE = [(21, 69, 91), (47, 131, 146), (209, 137, 91), (187, 64, 53)]
FONT = ImageFont.load_default(size=42)
SMALL = ImageFont.load_default(size=18)


def frame(index, seconds):
    image = Image.new("RGB", (W, H), PAPER)
    draw = ImageDraw.Draw(image)
    phase = math.tau * seconds / VIDEO["duration"]
    for band, color in enumerate(PALETTE):
        for strand in range(15):
            points = []
            for x in range(-2, W + 4, 3):
                u = x / W
                spread = math.sin(math.pi * u) ** 2
                y = 301 + (strand - 7) * 3.5 + (band - 1.5) * 16
                y += 95 * spread * math.sin(u * 7.4 + phase + band * .93 + strand * .048)
                y += 38 * math.cos(u * 13 - phase + band * .52)
                points.append((x, round(y)))
            draw.line(points, fill=color, width=2)
    draw.text((46, 36), "Harmonic interference", fill=INK, font=FONT)
    draw.text((48, 98), "Four oscillators, one period", fill=INK, font=SMALL)
    draw.line((48, 476, W - 48, 476), fill=(161, 166, 158))
    for band, color in enumerate(PALETTE):
        x = 48 + band * 140
        draw.ellipse((x, 496, x + 9, 505), fill=color)
        draw.text((x + 18, 490), f"Phase {band + 1}", fill=INK, font=SMALL)
    return image
