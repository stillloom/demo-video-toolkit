"""Generate the static Product Hunt media kit for Stillloom Video.

Regenerates all three 1270x760 gallery cards and the 240x240 Stillloom mark
thumbnail directly from the bundled repository examples and toolkit renderers.

Usage:
    python launch/product-hunt/gallery.py
"""

from __future__ import annotations

import argparse
import json
import keyword
import math
from pathlib import Path
import re
import sys
import tempfile
from typing import Iterable

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from stillloom_video.frames import render_program  # noqa: E402
from stillloom_video.layout import reframe  # noqa: E402
from stillloom_video.media import probe, render  # noqa: E402
from stillloom_video.project import load_project, source_plate, validate_duration  # noqa: E402

CARD_SIZE = (1270, 760)
THUMB_SIZE = 240

# Editorial identity palette
INK = (21, 28, 35)           # #151c23
INK_LIGHT = (30, 40, 50)     # #1e2832
SURFACE = (28, 38, 48)       # #1c2630
SURFACE_DEEP = (17, 23, 29)  # #11171d
BORDER = (48, 63, 77)        # #303f4d
BORDER_SOFT = (37, 49, 61)   # #25313d
IVORY = (249, 242, 215)      # #f9f2d7
TANGERINE = (246, 170, 114)  # #f6aa72
TANGERINE_LIGHT = (252, 209, 170)
TANGERINE_DEEP = (222, 128, 66)
SAGE = (172, 190, 178)       # #acbeb2
MUTED = (125, 143, 152)      # #7d8f98
TEAL = (130, 183, 172)       # #82b7ac
WARM_GOLD = (229, 204, 145)  # #e5cc91

_FONT_CANDIDATES: dict[tuple[str, str], tuple[tuple[str, int], ...]] = {
    ("serif", "bold"): (
        ("/System/Library/Fonts/Supplemental/Georgia Bold.ttf", 0),
        ("/System/Library/Fonts/NewYork.ttf", 0),
        ("/usr/share/fonts/truetype/noto/NotoSerif-Bold.ttf", 0),
        ("/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf", 0),
        ("/usr/share/fonts/truetype/liberation/LiberationSerif-Bold.ttf", 0),
        ("C:/Windows/Fonts/georgiab.ttf", 0),
    ),
    ("serif", "regular"): (
        ("/System/Library/Fonts/Supplemental/Georgia.ttf", 0),
        ("/usr/share/fonts/truetype/noto/NotoSerif-Regular.ttf", 0),
        ("/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf", 0),
        ("/usr/share/fonts/truetype/liberation/LiberationSerif-Regular.ttf", 0),
        ("C:/Windows/Fonts/georgia.ttf", 0),
    ),
    ("sans", "regular"): (
        ("/System/Library/Fonts/HelveticaNeue.ttc", 0),
        ("/System/Library/Fonts/SFNS.ttf", 0),
        ("/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf", 0),
        ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 0),
        ("/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf", 0),
        ("C:/Windows/Fonts/segoeui.ttf", 0),
    ),
    ("sans", "medium"): (
        ("/System/Library/Fonts/HelveticaNeue.ttc", 10),
        ("/System/Library/Fonts/HelveticaNeue.ttc", 1),
        ("/System/Library/Fonts/SFNS.ttf", 0),
        ("/usr/share/fonts/truetype/noto/NotoSans-Medium.ttf", 0),
        ("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 0),
        ("/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf", 0),
        ("C:/Windows/Fonts/segoeuib.ttf", 0),
    ),
    ("sans", "bold"): (
        ("/System/Library/Fonts/HelveticaNeue.ttc", 1),
        ("/System/Library/Fonts/SFNS.ttf", 0),
        ("/usr/share/fonts/truetype/noto/NotoSans-Bold.ttf", 0),
        ("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 0),
        ("/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf", 0),
        ("C:/Windows/Fonts/segoeuib.ttf", 0),
    ),
    ("mono", "regular"): (
        ("/System/Library/Fonts/Menlo.ttc", 0),
        ("/System/Library/Fonts/SFNSMono.ttf", 0),
        ("/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf", 0),
        ("/usr/share/fonts/truetype/liberation/LiberationMono-Regular.ttf", 0),
        ("C:/Windows/Fonts/consola.ttf", 0),
    ),
    ("mono", "bold"): (
        ("/System/Library/Fonts/Menlo.ttc", 1),
        ("/System/Library/Fonts/SFNSMono.ttf", 0),
        ("/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf", 0),
        ("/usr/share/fonts/truetype/liberation/LiberationMono-Bold.ttf", 0),
        ("C:/Windows/Fonts/consolab.ttf", 0),
    ),
}


def load_font(family: str, weight: str, size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for path_str, index in _FONT_CANDIDATES.get((family, weight), ()):
        if Path(path_str).is_file():
            try:
                return ImageFont.truetype(path_str, size, index=index)
            except OSError:
                continue
    return ImageFont.load_default(size=size)


def text_size(draw: ImageDraw.ImageDraw, text: str, font) -> tuple[int, int]:
    box = draw.textbbox((0, 0), text, font=font)
    return box[2] - box[0], box[3] - box[1]


def draw_tracked_text(
    draw: ImageDraw.ImageDraw,
    pos: tuple[float, float],
    text: str,
    font,
    fill: tuple[int, int, int],
    tracking: float = 0.0,
) -> float:
    x, y = pos
    for ch in text:
        draw.text((x, y), ch, font=font, fill=fill)
        x += draw.textlength(ch, font=font) + tracking
    return x


def draw_capsule(
    draw: ImageDraw.ImageDraw,
    p0: tuple[float, float],
    p1: tuple[float, float],
    width: float,
    fill: tuple[int, ...],
) -> None:
    """Draw a geometrically exact rounded-cap strip from p0 to p1."""
    x0, y0 = p0
    x1, y1 = p1
    dx, dy = x1 - x0, y1 - y0
    length = math.hypot(dx, dy)
    r = width * 0.5
    if length < 1e-6:
        draw.ellipse((x0 - r, y0 - r, x0 + r, y0 + r), fill=fill)
        return
    nx, ny = -dy / length * r, dx / length * r
    poly = [
        (x0 + nx, y0 + ny),
        (x1 + nx, y1 + ny),
        (x1 - nx, y1 - ny),
        (x0 - nx, y0 - ny),
    ]
    draw.polygon(poly, fill=fill)
    draw.ellipse((x0 - r, y0 - r, x0 + r, y0 + r), fill=fill)
    draw.ellipse((x1 - r, y1 - r, x1 + r, y1 + r), fill=fill)


def lerp_pt(
    p0: tuple[float, float], p1: tuple[float, float], t: float
) -> tuple[float, float]:
    return (p0[0] + (p1[0] - p0[0]) * t, p0[1] + (p1[1] - p0[1]) * t)


def render_stillloom_mark(
    size: int,
    *,
    with_background: bool = True,
    padding_ratio: float = 0.17,
) -> Image.Image:
    """Render the original Stillloom mark: three woven orange strips forming a play chevron."""
    ss = 4
    s = size * ss
    if with_background:
        # Subtle deep-ink canvas with a gentle warm center bloom
        yy, xx = np.mgrid[0:s, 0:s].astype(np.float32)
        cx, cy = s * 0.48, s * 0.46
        dist = np.sqrt(((xx - cx) / (s * 0.72)) ** 2 + ((yy - cy) / (s * 0.72)) ** 2)
        t = np.clip(1.0 - dist, 0.0, 1.0) ** 2.0
        base = np.zeros((s, s, 4), dtype=np.uint8)
        for ch, (c0, c1) in enumerate(zip(INK, (31, 41, 51))):
            base[:, :, ch] = np.clip(np.rint(c0 + (c1 - c0) * t), 0, 255).astype(np.uint8)
        base[:, :, 3] = 255
        canvas = Image.fromarray(base, "RGBA")
    else:
        canvas = Image.new("RGBA", (s, s), (0, 0, 0, 0))

    # Three strips forming an optically centered equilateral play chevron/triangle:
    # 0: left vertical warp (v_bot -> v_top)
    # 1: top diagonal weft (v_top -> v_tip)
    # 2: bottom diagonal weft (v_tip -> v_bot)
    # Cyclic over-under weave: 1 over 0 at v_top, 2 over 1 at v_tip, 0 over 2 at v_bot.
    usable = s * (1.0 - 2.0 * padding_ratio)
    scale = usable * 0.5
    ox = s * 0.515
    oy = s * 0.500

    def to_px(pt: tuple[float, float]) -> tuple[float, float]:
        return (ox + pt[0] * scale, oy + pt[1] * scale)

    v_top = to_px((-0.48, -0.68))
    v_bot = to_px((-0.48, +0.68))
    v_tip = to_px((+0.68, 0.00))

    strip_w = usable * 0.235
    gap = usable * 0.045

    strips = [
        (v_bot, v_top, (*TANGERINE_DEEP, 255)),
        (v_top, v_tip, (*TANGERINE_LIGHT, 255)),
        (v_tip, v_bot, (*TANGERINE, 255)),
    ]

    # Render each continuous strip on its own layer, then subtract the dilated
    # silhouette of the over-passing neighbor strip so every strip remains one
    # unbroken woven ribbon with crisp uniform loom channels at all three corners.
    mark = Image.new("RGBA", (s, s), (0, 0, 0, 0))
    for i, (p0, p1, color) in enumerate(strips):
        layer = Image.new("RGBA", (s, s), (0, 0, 0, 0))
        draw_capsule(ImageDraw.Draw(layer), p0, p1, strip_w, color)

        over_p0, over_p1, _ = strips[(i + 1) % 3]
        keep = Image.new("L", (s, s), 255)
        draw_capsule(ImageDraw.Draw(keep), over_p0, over_p1, strip_w + 2.0 * gap, 0)

        r_ch, g_ch, b_ch, a_ch = layer.split()
        a_ch = Image.fromarray(np.minimum(np.asarray(a_ch), np.asarray(keep)), "L")
        layer = Image.merge("RGBA", (r_ch, g_ch, b_ch, a_ch))
        mark = Image.alpha_composite(mark, layer)

    # Subtle soft drop shadow beneath the woven mark when placed on ink background
    if with_background:
        shadow = Image.new("RGBA", (s, s), (0, 0, 0, 0))
        shadow_alpha = mark.split()[3].point(lambda v: int(v * 0.42))
        shadow.paste((7, 10, 14, 255), (0, int(round(s * 0.018))), shadow_alpha)
        shadow = shadow.filter(ImageFilter.GaussianBlur(radius=s * 0.022))
        canvas = Image.alpha_composite(canvas, shadow)

    canvas = Image.alpha_composite(canvas, mark)
    out = canvas.resize((size, size), Image.Resampling.LANCZOS)
    return out.convert("RGB") if with_background else out


def make_editorial_canvas(width: int, height: int) -> Image.Image:
    """Create the deep-ink #151c23 editorial backdrop with subtle atmospheric falloff."""
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    u = xx / float(width)
    v = yy / float(height)
    # Very gentle radial lift behind the top-left title and warm bottom-right accent
    lift_a = np.exp(-(((u - 0.18) / 0.48) ** 2 + ((v - 0.14) / 0.45) ** 2))
    lift_b = np.exp(-(((u - 0.84) / 0.52) ** 2 + ((v - 0.78) / 0.55) ** 2))
    arr = np.empty((height, width, 3), dtype=np.float32)
    arr[:, :, 0] = INK[0] + 9.0 * lift_a + 6.0 * lift_b
    arr[:, :, 1] = INK[1] + 10.0 * lift_a + 4.0 * lift_b
    arr[:, :, 2] = INK[2] + 11.0 * lift_a + 2.0 * lift_b
    return Image.fromarray(np.clip(np.rint(arr), 0, 255).astype(np.uint8), "RGB")


def rounded_mask(width: int, height: int, radius: int) -> Image.Image:
    ss = 2
    mask = Image.new("L", (width * ss, height * ss), 0)
    ImageDraw.Draw(mask).rounded_rectangle(
        (0, 0, width * ss - 1, height * ss - 1), radius=radius * ss, fill=255
    )
    return mask.resize((width, height), Image.Resampling.LANCZOS)


def paste_framed_image(
    canvas: Image.Image,
    src: Image.Image,
    box: tuple[int, int, int, int],
    *,
    radius: int = 12,
    border_color: tuple[int, int, int] = BORDER,
    shadow_alpha: float = 0.46,
    shadow_blur: int = 16,
    shadow_offset: tuple[int, int] = (0, 10),
) -> None:
    """Resize and composite a real frame with anti-aliased rounded corners and soft elevation."""
    x, y, w, h = box
    resized = src.convert("RGB").resize((w, h), Image.Resampling.LANCZOS)
    mask = rounded_mask(w, h, radius)

    # Soft shadow layer
    pad = shadow_blur * 2 + max(abs(shadow_offset[0]), abs(shadow_offset[1])) + 4
    sw, sh = w + 2 * pad, h + 2 * pad
    shadow = Image.new("RGBA", (sw, sh), (0, 0, 0, 0))
    sh_alpha = mask.point(lambda v: int(v * shadow_alpha))
    shadow.paste((6, 9, 13, 255), (pad + shadow_offset[0], pad + shadow_offset[1]), sh_alpha)
    shadow = shadow.filter(ImageFilter.GaussianBlur(radius=shadow_blur))

    base_rgba = canvas.convert("RGBA")
    base_rgba.alpha_composite(shadow, (x - pad, y - pad))
    canvas.paste(base_rgba.convert("RGB"))

    canvas.paste(resized, (x, y), mask)

    # Crisp 1px border ring
    border_layer = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    ImageDraw.Draw(border_layer).rounded_rectangle(
        (0, 0, w - 1, h - 1), radius=radius, outline=(*border_color, 210), width=1
    )
    rgba = canvas.convert("RGBA")
    rgba.alpha_composite(border_layer, (x, y))
    canvas.paste(rgba.convert("RGB"))


def draw_pill(
    canvas: Image.Image,
    pos: tuple[int, int],
    text: str,
    font,
    *,
    bg: tuple[int, int, int],
    fg: tuple[int, int, int],
    border: tuple[int, int, int] | None = None,
    pad_x: int = 14,
    pad_y: int = 6,
    align_right: bool = False,
) -> tuple[int, int, int, int]:
    draw = ImageDraw.Draw(canvas)
    box = draw.textbbox((0, 0), text, font=font)
    tw, th = box[2] - box[0], box[3] - box[1]
    pw = tw + pad_x * 2
    ph = th + pad_y * 2
    x = pos[0] - pw if align_right else pos[0]
    y = pos[1]
    radius = ph // 2
    draw.rounded_rectangle(
        (x, y, x + pw, y + ph),
        radius=radius,
        fill=bg,
        outline=border,
        width=1 if border else 0,
    )
    tx = x + (pw - tw) / 2.0 - box[0]
    ty = y + (ph - th) / 2.0 - box[1]
    draw.text((tx, ty), text, font=font, fill=fg)
    return (x, y, pw, ph)


def draw_text_vcenter(
    draw: ImageDraw.ImageDraw,
    x: float,
    cy: float,
    text: str,
    font,
    fill: tuple[int, int, int],
    *,
    align_right: bool = False,
) -> None:
    box = draw.textbbox((0, 0), text, font=font)
    tw, th = box[2] - box[0], box[3] - box[1]
    tx = (x - tw - box[0]) if align_right else (x - box[0])
    ty = cy - th / 2.0 - box[1]
    draw.text((tx, ty), text, font=font, fill=fill)


def draw_header(
    canvas: Image.Image,
    *,
    eyebrow: str,
    title: str,
    pill_text: str,
) -> None:
    draw = ImageDraw.Draw(canvas)
    mark = render_stillloom_mark(30, with_background=False, padding_ratio=0.06)
    rgba = canvas.convert("RGBA")
    rgba.alpha_composite(mark, (64, 42))
    canvas.paste(rgba.convert("RGB"))

    f_eyebrow = load_font("sans", "bold", 13)
    f_title = load_font("serif", "bold", 54)
    f_pill = load_font("mono", "regular", 14)

    draw_tracked_text(draw, (104, 50), eyebrow.upper(), f_eyebrow, TANGERINE, tracking=1.8)
    draw.text((64, 84), title, font=f_title, fill=IVORY)

    # Subtle right-aligned real CLI/file pill aligned cleanly with headline
    draw_pill(
        canvas,
        (1206, 98),
        pill_text,
        f_pill,
        bg=SURFACE,
        fg=SAGE,
        border=BORDER,
        pad_x=16,
        pad_y=9,
        align_right=True,
    )

    # Fine editorial hairline beneath header
    draw.line((64, 166, 1206, 166), fill=BORDER_SOFT, width=1)
    draw.line((64, 166, 132, 166), fill=TANGERINE, width=2)


def draw_footer(canvas: Image.Image, left_text: str, page_text: str) -> None:
    draw = ImageDraw.Draw(canvas)
    draw.line((64, 704, 1206, 704), fill=BORDER_SOFT, width=1)
    f_foot = load_font("mono", "regular", 13)
    f_page = load_font("mono", "bold", 13)
    draw.text((64, 718), left_text, font=f_foot, fill=MUTED)
    pw, _ = text_size(draw, page_text, f_page)
    draw.text((1206 - pw, 718), page_text, font=f_page, fill=TANGERINE)


def draw_right_arrow(
    canvas: Image.Image,
    x0: int,
    x1: int,
    cy: int,
    color: tuple[int, int, int] = TANGERINE,
) -> None:
    draw = ImageDraw.Draw(canvas)
    draw.line((x0, cy, x1 - 8, cy), fill=color, width=3)
    head = [(x1, cy), (x1 - 12, cy - 8), (x1 - 12, cy + 8)]
    draw.polygon(head, fill=color)


def wrap_lines(draw: ImageDraw.ImageDraw, text: str, font, max_width: int) -> list[str]:
    words = text.split()
    lines: list[str] = []
    cur = ""
    for word in words:
        cand = f"{cur} {word}".strip()
        if cur and draw.textlength(cand, font=font) > max_width:
            lines.append(cur)
            cur = word
        else:
            cur = cand
    if cur:
        lines.append(cur)
    return lines


# ---------------------------------------------------------------------------
# Card 1: Real recorded click & edited spotlight before/after
# ---------------------------------------------------------------------------

def build_card_01(raw_confirm_path: Path, edit_click_path: Path, edit_spotlight_path: Path) -> Image.Image:
    canvas = make_editorial_canvas(*CARD_SIZE)
    draw_header(
        canvas,
        eyebrow="01  ·  Stillloom Video",
        title="Raw capture to spotlight.",
        pill_text="examples/weekly-launch.json",
    )

    draw = ImageDraw.Draw(canvas)
    f_tag = load_font("sans", "bold", 12)
    f_sub = load_font("sans", "medium", 15)
    f_mono_sm = load_font("mono", "regular", 13)
    f_time = load_font("mono", "bold", 13)
    f_step = load_font("sans", "bold", 18)
    f_desc = load_font("sans", "regular", 14)

    # LEFT: BEFORE (raw unedited frame from examples/settings.mp4)
    left_x, left_w, left_h = 64, 496, 279
    left_y = 304

    px, py, pw, ph = draw_pill(
        canvas,
        (left_x, left_y - 42),
        "BEFORE",
        f_tag,
        bg=SURFACE,
        fg=SAGE,
        border=BORDER,
        pad_x=12,
        pad_y=6,
    )
    pill_cy = py + ph / 2.0
    draw_text_vcenter(draw, px + pw + 12, pill_cy, "Raw recording", f_sub, IVORY)
    draw_text_vcenter(
        draw,
        left_x + left_w,
        pill_cy,
        "settings.mp4 · 4.50 s",
        f_mono_sm,
        MUTED,
        align_right=True,
    )

    with Image.open(raw_confirm_path) as raw_img:
        paste_framed_image(
            canvas,
            raw_img,
            (left_x, left_y, left_w, left_h),
            radius=10,
            border_color=BORDER,
        )

    draw.text(
        (left_x, left_y + left_h + 18),
        "960×540 unframed take — click on the right, confirmation on the left.",
        font=f_desc,
        fill=MUTED,
    )

    # CENTER: Tangerine directional arrow
    draw_right_arrow(canvas, left_x + left_w + 18, 622, left_y + left_h // 2)

    # RIGHT: AFTER panel containing both directed moments (Click zoom + Spotlight)
    panel_x, panel_y, panel_w, panel_h = 636, 190, 570, 492
    draw.rounded_rectangle(
        (panel_x, panel_y, panel_x + panel_w, panel_y + panel_h),
        radius=16,
        fill=SURFACE,
        outline=BORDER,
        width=1,
    )
    # Subtle tangerine accent bar across top edge of AFTER panel
    draw.rounded_rectangle(
        (panel_x + 24, panel_y, panel_x + 150, panel_y + 3),
        radius=2,
        fill=TANGERINE,
    )

    apx, apy, apw, aph = draw_pill(
        canvas,
        (panel_x + 22, panel_y + 18),
        "AFTER",
        f_tag,
        bg=TANGERINE,
        fg=INK,
        pad_x=12,
        pad_y=6,
    )
    ap_cy = apy + aph / 2.0
    draw_text_vcenter(draw, apx + apw + 12, ap_cy, "Directed timeline", f_sub, IVORY)
    draw_text_vcenter(
        draw,
        panel_x + panel_w - 22,
        ap_cy,
        "1280×720 · browser frame",
        f_mono_sm,
        SAGE,
        align_right=True,
    )

    f_desc_card = load_font("sans", "regular", 15)
    rows = [
        (
            edit_click_path,
            panel_y + 62,
            "t = 2.15 s",
            "Click zoom",
            "1.65× zoom, cursor & click ripple.",
        ),
        (
            edit_spotlight_path,
            panel_y + 278,
            "t = 4.50 s",
            "Result spotlight",
            "1.40× zoom, 60% dim & caption.",
        ),
    ]
    fw, fh = 344, 194
    for img_path, ry, ts_label, heading, desc in rows:
        fx = panel_x + 22
        with Image.open(img_path) as im:
            paste_framed_image(
                canvas,
                im,
                (fx, ry, fw, fh),
                radius=10,
                border_color=(62, 82, 99),
                shadow_alpha=0.38,
                shadow_blur=10,
                shadow_offset=(0, 6),
            )
        tx = fx + fw + 20
        tw_max = panel_x + panel_w - 20 - tx
        draw.text((tx, ry + 34), ts_label, font=f_time, fill=TANGERINE)
        draw.text((tx, ry + 58), heading, font=f_step, fill=IVORY)
        ly = ry + 90
        for line in wrap_lines(draw, desc, f_desc_card, tw_max):
            draw.text((tx, ly), line, font=f_desc_card, fill=SAGE)
            ly += 22

    draw_footer(
        canvas,
        "Rendered locally with stillloom-video frame from examples/weekly-launch.json",
        "1 / 3",
    )
    return canvas


# ---------------------------------------------------------------------------
# Card 2: Original Python procedural waves + real source code
# ---------------------------------------------------------------------------

_PY_TOKEN_RE = re.compile(
    r'(#.*$)|("[^"]*"|\'[^\']*\')|\b(\d+(?:\.\d+)?|\.\d+)\b|\b([A-Za-z_][A-Za-z0-9_]*)\b'
)
_PY_KEYWORDS = set(keyword.kwlist)
_PY_BUILTINS = {"range", "enumerate", "round"}


def draw_python_line(
    draw: ImageDraw.ImageDraw,
    x: float,
    y: float,
    line: str,
    font,
) -> None:
    pos = 0
    cx = x
    for match in _PY_TOKEN_RE.finditer(line):
        start, end = match.span()
        if start > pos:
            plain = line[pos:start]
            draw.text((cx, y), plain, font=font, fill=SAGE)
            cx += draw.textlength(plain, font=font)
        tok = match.group(0)
        if match.group(1):
            color = MUTED
        elif match.group(2):
            color = TEAL
        elif match.group(3):
            color = WARM_GOLD
        else:
            if tok in _PY_KEYWORDS:
                color = TANGERINE
            elif tok in _PY_BUILTINS or tok in {"VIDEO", "PALETTE", "PAPER", "INK", "Image", "ImageDraw"}:
                color = TANGERINE_LIGHT
            else:
                color = IVORY
        draw.text((cx, y), tok, font=font, fill=color)
        cx += draw.textlength(tok, font=font)
        pos = end
    if pos < len(line):
        draw.text((cx, y), line[pos:], font=font, fill=SAGE)


def prepare_wave_code_lines(source_path: Path) -> list[tuple[int | None, str]]:
    """Read verbatim core lines from examples/wave_study.py, wrapped cleanly to column width."""
    raw_lines = source_path.read_text(encoding="utf-8").splitlines()
    selected: list[tuple[int | None, str]] = []
    for lineno in range(7, len(raw_lines) + 1):
        line = raw_lines[lineno - 1]
        # Skip font/legend setup lines so the core oscillator equations and return fit cleanly
        if lineno in (8, 10, 11, 13, 14, 15, 16, 32, 33, 34, 35, 36, 37, 38):
            if lineno == 32:
                selected.append((None, "    # ... titles & phase legend"))
            continue
        if lineno == 7:
            prefix, rest = line.split('"fps":', 1)
            selected.append((lineno, prefix.rstrip()))
            selected.append((None, '         "fps":' + rest))
        elif lineno == 12:
            prefix, rest = line.split("[(", 1)
            mid = rest.find("), (209")
            selected.append((lineno, prefix + "[(" + rest[:mid] + "),"))
            selected.append((None, " " * 11 + rest[mid + 3 :]))
        elif lineno == 27:
            prefix, rest = line.split(" + (band", 1)
            selected.append((lineno, prefix))
            selected.append((None, " " * 18 + "+ (band" + rest))
        elif lineno == 28:
            prefix, rest = line.split("math.sin(", 1)
            selected.append((lineno, prefix + "math.sin("))
            selected.append((None, " " * 18 + rest))
        elif lineno == 29:
            prefix, rest = line.split("math.cos(", 1)
            selected.append((lineno, prefix + "math.cos("))
            selected.append((None, " " * 18 + rest))
        else:
            selected.append((lineno, line))
    return selected


def build_card_02(
    wave_source_path: Path,
    main_frame_path: Path,
    strip_frames: Iterable[tuple[float, Path]],
) -> Image.Image:
    canvas = make_editorial_canvas(*CARD_SIZE)
    draw_header(
        canvas,
        eyebrow="02  ·  Python Frame Functions",
        title="Code every pixel in Python.",
        pill_text="examples/wave_study.py",
    )

    draw = ImageDraw.Draw(canvas)
    f_hdr = load_font("mono", "bold", 13)
    f_meta = load_font("mono", "regular", 12)
    f_code = load_font("mono", "regular", 11)
    f_lno = load_font("mono", "regular", 11)
    f_kicker = load_font("sans", "bold", 12)

    # LEFT: Real verbatim Python source plate
    cx, cy, cw, ch = 64, 194, 496, 486
    draw.rounded_rectangle(
        (cx, cy, cx + cw, cy + ch),
        radius=14,
        fill=SURFACE_DEEP,
        outline=BORDER,
        width=1,
    )
    # Clean editorial top bar (no fabricated OS traffic lights)
    draw.rounded_rectangle(
        (cx, cy, cx + cw, cy + 40),
        radius=14,
        fill=SURFACE,
    )
    draw.rectangle((cx, cy + 26, cx + cw, cy + 40), fill=SURFACE)
    draw.line((cx + 1, cy + 40, cx + cw - 1, cy + 40), fill=BORDER, width=1)
    draw.rounded_rectangle((cx + 16, cy + 12, cx + 19, cy + 28), radius=1, fill=TANGERINE)
    draw_text_vcenter(draw, cx + 30, cy + 20, "examples/wave_study.py", f_hdr, IVORY)
    draw_text_vcenter(draw, cx + cw - 18, cy + 20, "39 lines · Pillow", f_meta, MUTED, align_right=True)

    code_lines = prepare_wave_code_lines(wave_source_path)
    y_cursor = cy + 51
    line_h = 16
    for lineno, text in code_lines:
        if y_cursor + line_h > cy + ch - 10:
            break
        if lineno is not None:
            lno_str = f"{lineno:>2}"
            draw.text((cx + 16, y_cursor), lno_str, font=f_lno, fill=(78, 96, 108))
        draw_python_line(draw, cx + 44, y_cursor, text, f_code)
        y_cursor += line_h

    # RIGHT: Real rendered wave frame + 4 real time-stepped strip frames
    rx, rw = 588, 618
    main_h = 348  # exact 16:9 for 960x540
    main_y = 222

    draw_tracked_text(draw, (rx, 196), "RENDERED FRAME  ·  t = 1.60 s", f_kicker, TANGERINE, tracking=1.4)
    specs = "960×540 · 30 fps · lossless PNG"
    sw, _ = text_size(draw, specs, f_meta)
    draw.text((rx + rw - sw, 196), specs, font=f_meta, fill=SAGE)

    with Image.open(main_frame_path) as wave_img:
        paste_framed_image(
            canvas,
            wave_img,
            (rx, main_y, rw, main_h),
            radius=12,
            border_color=BORDER,
            shadow_alpha=0.45,
            shadow_blur=14,
            shadow_offset=(0, 8),
        )

    # 4 real frames along the 5-second seamless loop underneath
    strip_list = list(strip_frames)
    gap = 14
    tw = (rw - gap * (len(strip_list) - 1)) // len(strip_list)
    th = int(round(tw * 9 / 16))
    strip_y = main_y + main_h + 20

    for idx, (ts, path) in enumerate(strip_list):
        tx = rx + idx * (tw + gap)
        with Image.open(path) as im:
            paste_framed_image(
                canvas,
                im,
                (tx, strip_y, tw, th),
                radius=7,
                border_color=BORDER,
                shadow_alpha=0.30,
                shadow_blur=6,
                shadow_offset=(0, 4),
            )
        label = f"t = {ts:.1f} s"
        lw, _ = text_size(draw, label, f_meta)
        draw.text((tx + (tw - lw) // 2, strip_y + th + 7), label, font=f_meta, fill=MUTED)

    draw_footer(
        canvas,
        "stillloom-video program examples/wave_study.py --at 1.6 -o preview.png",
        "2 / 3",
    )
    return canvas


# ---------------------------------------------------------------------------
# Card 3: Real same-shot portrait / square / wide renders
# ---------------------------------------------------------------------------

def build_card_03(
    portrait_path: Path,
    square_path: Path,
    wide_path: Path,
) -> Image.Image:
    canvas = make_editorial_canvas(*CARD_SIZE)
    draw_header(
        canvas,
        eyebrow="03  ·  Multi-Aspect Reframe",
        title="One shot. Every aspect ratio.",
        pill_text="reframe --fit focus",
    )

    draw = ImageDraw.Draw(canvas)
    f_ratio = load_font("mono", "bold", 14)
    f_dim = load_font("mono", "regular", 13)
    f_name = load_font("sans", "bold", 17)
    f_hint = load_font("sans", "regular", 14)

    # Shared gallery shelf baseline so the three real proportions compare effortlessly
    shelf_y = 638
    gap = 44

    # Exact aspect-preserving display boxes totaling 230 + 44 + 338 + 44 + 486 = 1142 px (64..1206)
    items = [
        (portrait_path, 230, 409, "9:16", "720 × 1280", "Portrait", "Reels · Shorts · TikTok"),
        (square_path, 338, 338, "1:1", "1080 × 1080", "Square", "Feed · LinkedIn · X"),
        (wide_path, 486, 273, "16:9", "1280 × 720", "Wide", "YouTube · Docs · Launch"),
    ]

    x_cursor = 64
    for path, w, h, ratio, dims, label, usage in items:
        y = shelf_y - h
        # Top aspect-ratio tag + dimensions cleanly aligned over each print
        draw.text((x_cursor, y - 28), ratio, font=f_ratio, fill=TANGERINE)
        dw, _ = text_size(draw, dims, f_dim)
        draw.text((x_cursor + w - dw, y - 27), dims, font=f_dim, fill=MUTED)

        with Image.open(path) as im:
            paste_framed_image(
                canvas,
                im,
                (x_cursor, y, w, h),
                radius=12,
                border_color=(62, 82, 99),
                shadow_alpha=0.48,
                shadow_blur=16,
                shadow_offset=(0, 10),
            )

        # Aligned captions below the shared baseline
        draw.text((x_cursor, shelf_y + 18), label, font=f_name, fill=IVORY)
        draw.text((x_cursor, shelf_y + 42), usage, font=f_hint, fill=SAGE)
        x_cursor += w + gap

    # Subtle gallery shelf hairline connecting the three prints
    draw.line((64, shelf_y + 9, 1206, shelf_y + 9), fill=BORDER_SOFT, width=1)

    draw_footer(
        canvas,
        "Same timeline (examples/weekly-launch.json, t = 4.50 s) — spotlight target stays unclipped",
        "3 / 3",
    )
    return canvas


def generate_all(output_dir: Path) -> dict:
    examples = REPO_ROOT / "examples"
    weekly_project_path = examples / "weekly-launch.json"
    wave_program_path = examples / "wave_study.py"

    output_dir.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="stillloom-ph-media-") as tmp_dir:
        tmp = Path(tmp_dir)

        # 1. Real frames from examples/weekly-launch.json (raw + directed click + spotlight)
        project = load_project(weekly_project_path)
        media = probe(project["source"])
        validate_duration(project, media["duration"])
        raw_project = source_plate(project, media)

        raw_confirm_path = tmp / "raw_confirm.png"
        edit_click_path = tmp / "edit_click.png"
        edit_spotlight_path = tmp / "edit_spotlight.png"
        render(raw_project, raw_confirm_path, at=4.5)
        render(project, edit_click_path, at=2.15)
        render(project, edit_spotlight_path, at=4.5)

        # 2. Real procedural frames from examples/wave_study.py
        wave_main_path = tmp / "wave_main.png"
        render_program(wave_program_path, wave_main_path, at=1.6)
        strip_times = (0.0, 1.2, 2.5, 3.8)
        strip_frames: list[tuple[float, Path]] = []
        for idx, ts in enumerate(strip_times):
            p = tmp / f"wave_strip_{idx}.png"
            render_program(wave_program_path, p, at=ts)
            strip_frames.append((ts, p))

        # 3. Real same-shot portrait / square / wide reframed renders via stillloom_video.layout.reframe
        reframed_paths: dict[str, Path] = {}
        for layout_name in ("portrait", "square", "landscape"):
            variant_json = tmp / f"weekly-{layout_name}.json"
            reframe(weekly_project_path, variant_json, layout=layout_name, fit="focus")
            frame_png = tmp / f"reframe-{layout_name}.png"
            render(load_project(variant_json), frame_png, at=4.5)
            reframed_paths[layout_name] = frame_png

        # Assemble final static media kit assets
        outputs = {
            "01-before-after-spotlight.png": build_card_01(
                raw_confirm_path, edit_click_path, edit_spotlight_path
            ),
            "02-procedural-python-waves.png": build_card_02(
                wave_program_path, wave_main_path, strip_frames
            ),
            "03-reframe-aspect-ratios.png": build_card_03(
                reframed_paths["portrait"],
                reframed_paths["square"],
                reframed_paths["landscape"],
            ),
            "thumbnail.png": render_stillloom_mark(THUMB_SIZE, with_background=True),
        }

        manifest = []
        for filename, image in outputs.items():
            dest = output_dir / filename
            image.save(dest, format="PNG", optimize=True)
            manifest.append(
                {
                    "file": str(dest),
                    "width": image.width,
                    "height": image.height,
                    "bytes": dest.stat().st_size,
                }
            )
    return {"output_dir": str(output_dir.resolve()), "assets": manifest}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "-o",
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "media",
        help="Destination directory for generated PNG assets",
    )
    args = parser.parse_args(argv)
    result = generate_all(args.output_dir)
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
