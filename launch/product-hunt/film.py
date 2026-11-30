"""Build the 30-second Stillloom Video launch film locally using Stillloom itself.

Reproducible from a clean clone using only bundled assets (`examples/settings.mp4`)
and Stillloom's own pipeline (`render`, `reframe`, `deliver`, `mix_audio`,
`motion`, and `render_frames`). Pass `--recapture` if optional Playwright capture
dependencies are installed and you want to record a fresh take from
`examples/weekly-summary.capture.json`.

Usage:
    python launch/product-hunt/film.py -o stillloom-launch.mp4
    python launch/product-hunt/film.py --at 10.6 -o preview.png
"""

from __future__ import annotations

import argparse
from collections import OrderedDict
from functools import lru_cache
import json
import math
from pathlib import Path
import shutil
import tempfile
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from stillloom_video.delivery import deliver
from stillloom_video.frames import render_frames
from stillloom_video.layout import reframe
from stillloom_video.media import render as render_shot
from stillloom_video.mixer import mix_audio
from stillloom_video.motion import cubic_bezier, interpolate, spring
from stillloom_video.project import load_project

# ---------------------------------------------------------------------------
# Film clock & editorial visual identity
# ---------------------------------------------------------------------------

WIDTH = 1920
HEIGHT = 1080
FPS = 30
DURATION = 30.0

INK = (21, 28, 35)          # #151c23 deep ink ground
INK_CARD = (28, 38, 48)     # #1c2630 elevated card surface
INK_WELL = (15, 21, 27)     # #0f151b recessed code/command surface
RULE = (54, 68, 82)         # #364452 crisp 1px structural hairline
IVORY = (249, 242, 215)     # #f9f2d7 warm ivory primary ink
IVORY_SOFT = (188, 190, 178)  # #bcbeb2 secondary copy
SAGE = (130, 151, 138)      # #82978a technical metadata & secondary curve
SLATE = (98, 118, 130)      # #627682 subtle weave strand
TANGERINE = (246, 170, 114)  # #f6aa72 focal signal accent

MARGIN_X = 96
HEADER_Y = 54
HEADER_RULE_Y = 102

REPO_ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
SCORE_RECIPE = HERE / "score.soundtrack.json"
DEFAULT_OUTPUT = Path("stillloom-launch.mp4")

# Act boundaries (seconds) — synced 1:1 with score.soundtrack.json and film.vtt
T_ACT1_EXPAND = 2.20
T_ACT2_START = 5.00
T_ACT2_SPLIT = 6.80
T_ACT3_START = 13.00
T_ACT4_START = 19.50
T_ACT5_START = 25.50


# ---------------------------------------------------------------------------
# Cross-platform typography helpers
# ---------------------------------------------------------------------------

_FONT_CANDIDATES: dict[tuple[str, str], tuple[tuple[str, int], ...]] = {
    ("serif", "bold"): (
        ("/System/Library/Fonts/Supplemental/Georgia Bold.ttf", 0),
        ("/System/Library/Fonts/NewYork.ttf", 0),
        ("/System/Library/Fonts/Times.ttc", 1),
        ("/usr/share/fonts/truetype/noto/NotoSerif-Bold.ttf", 0),
        ("/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf", 0),
        ("/usr/share/fonts/truetype/liberation/LiberationSerif-Bold.ttf", 0),
    ),
    ("serif", "regular"): (
        ("/System/Library/Fonts/Supplemental/Georgia.ttf", 0),
        ("/System/Library/Fonts/NewYork.ttf", 0),
        ("/System/Library/Fonts/Times.ttc", 0),
        ("/usr/share/fonts/truetype/noto/NotoSerif-Regular.ttf", 0),
        ("/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf", 0),
    ),
    ("sans", "bold"): (
        ("/System/Library/Fonts/HelveticaNeue.ttc", 1),
        ("/System/Library/Fonts/Supplemental/Arial Bold.ttf", 0),
        ("/System/Library/Fonts/SFNS.ttf", 0),
        ("/usr/share/fonts/truetype/noto/NotoSans-Bold.ttf", 0),
        ("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 0),
        ("/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf", 0),
    ),
    ("sans", "regular"): (
        ("/System/Library/Fonts/HelveticaNeue.ttc", 0),
        ("/System/Library/Fonts/Supplemental/Arial.ttf", 0),
        ("/System/Library/Fonts/SFNS.ttf", 0),
        ("/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf", 0),
        ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 0),
        ("/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf", 0),
    ),
    ("mono", "bold"): (
        ("/System/Library/Fonts/Menlo.ttc", 1),
        ("/System/Library/Fonts/SFNSMono.ttf", 0),
        ("/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf", 0),
        ("/usr/share/fonts/truetype/liberation/LiberationMono-Bold.ttf", 0),
    ),
    ("mono", "regular"): (
        ("/System/Library/Fonts/Menlo.ttc", 0),
        ("/System/Library/Fonts/SFNSMono.ttf", 0),
        ("/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf", 0),
        ("/usr/share/fonts/truetype/liberation/LiberationMono-Regular.ttf", 0),
    ),
}


@lru_cache(maxsize=64)
def load_font(family: str, weight: str, size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for path_str, index in _FONT_CANDIDATES.get((family, weight), ()):
        if Path(path_str).is_file():
            try:
                return ImageFont.truetype(path_str, size, index=index)
            except OSError:
                continue
    return ImageFont.load_default(size=size)


def text_size(draw: ImageDraw.ImageDraw, text: str, font: Any) -> tuple[int, int]:
    box = draw.textbbox((0, 0), text, font=font)
    return box[2] - box[0], box[3] - box[1]


def draw_text_anchored(
    draw: ImageDraw.ImageDraw,
    pos: tuple[float, float],
    text: str,
    font: Any,
    fill: tuple[int, ...],
    *,
    anchor: str = "tl",
) -> tuple[int, int, int, int]:
    """Draw text with optical bounding-box alignment (`tl`, `tc`, `tr`, `cc`, `cl`, `cr`)."""
    box = draw.textbbox((0, 0), text, font=font)
    w = box[2] - box[0]
    h = box[3] - box[1]
    x, y = pos
    if anchor[1] == "c":
        x -= w / 2.0
    elif anchor[1] == "r":
        x -= w
    if anchor[0] == "c":
        y -= h / 2.0
    elif anchor[0] == "b":
        y -= h
    dx = round(x - box[0])
    dy = round(y - box[1])
    draw.text((dx, dy), text, font=font, fill=fill)
    return (round(x), round(y), round(x + w), round(y + h))


def rgba_with_alpha(rgb: tuple[int, int, int], alpha: float) -> tuple[int, int, int, int]:
    return (rgb[0], rgb[1], rgb[2], max(0, min(255, round(alpha * 255))))


# ---------------------------------------------------------------------------
# Easing, SDF geometry, and video clip reader
# ---------------------------------------------------------------------------

def ease_out_expo(u: float) -> float:
    return cubic_bezier(max(0.0, min(1.0, u)), 0.16, 1.0, 0.3, 1.0)


def ease_in_out(u: float) -> float:
    return cubic_bezier(max(0.0, min(1.0, u)), 0.42, 0.0, 0.58, 1.0)


def clamp01(value: float) -> float:
    return 0.0 if value <= 0.0 else (1.0 if value >= 1.0 else value)


def act_envelope(t: float, start: float, end: float, fade_in: float = 0.24, fade_out: float = 0.24) -> float:
    if t < start or t >= end:
        return 0.0
    env = 1.0
    if fade_in > 0.0 and t < start + fade_in:
        env = min(env, ease_in_out((t - start) / fade_in))
    if fade_out > 0.0 and t > end - fade_out:
        env = min(env, ease_in_out((end - t) / fade_out))
    return env


@lru_cache(maxsize=32)
def rounded_rect_mask(width: int, height: int, radius: int) -> np.ndarray:
    """Analytical anti-aliased rounded-rectangle alpha mask in float32 [0, 1]."""
    r = min(float(radius), 0.5 * width, 0.5 * height)
    if r <= 0.0:
        return np.ones((height, width), dtype=np.float32)
    hw = 0.5 * width
    hh = 0.5 * height
    px = np.abs((np.arange(width, dtype=np.float32) + 0.5) - hw) - (hw - r)
    py = np.abs((np.arange(height, dtype=np.float32) + 0.5) - hh) - (hh - r)
    qx = np.maximum(px, 0.0)
    qy = np.maximum(py, 0.0)
    outside = np.sqrt(qy[:, None] ** 2 + qx[None, :] ** 2)
    inside = np.minimum(np.maximum(py[:, None], px[None, :]), 0.0)
    sd = outside + inside - r
    return np.clip(0.5 - sd, 0.0, 1.0).astype(np.float32)


@lru_cache(maxsize=1)
def studio_backdrop() -> np.ndarray:
    """Subtle editorial deep-ink cyclorama backdrop (#151c23 with deterministic micro-dither)."""
    yy, xx = np.mgrid[0:HEIGHT, 0:WIDTH].astype(np.float32)
    nx = (xx / WIDTH - 0.50) * 1.45
    ny = (yy / HEIGHT - 0.44) * 1.45
    dist2 = np.clip(nx * nx + ny * ny, 0.0, 1.6)
    lift = np.exp(-dist2 * 1.65)
    rng = np.random.default_rng(20261130)
    dither = rng.uniform(-0.55, 0.55, size=(HEIGHT, WIDTH, 1)).astype(np.float32)
    base = np.empty((HEIGHT, WIDTH, 3), dtype=np.float32)
    base[:, :, 0] = INK[0] - 4.0 + 10.0 * lift
    base[:, :, 1] = INK[1] - 5.0 + 12.0 * lift
    base[:, :, 2] = INK[2] - 6.0 + 14.5 * lift
    return np.clip(np.rint(base + dither), 0, 255).astype(np.uint8)


class ClipReader:
    """Bounded-memory deterministic video frame reader for rendered Stillloom MP4s."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self.cap = cv2.VideoCapture(str(self.path))
        if not self.cap.isOpened():
            raise RuntimeError(f"could not open rendered clip: {self.path}")
        self.fps = float(self.cap.get(cv2.CAP_PROP_FPS) or 30.0)
        self.frame_count = max(1, int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT) or 1))
        self.duration = self.frame_count / self.fps
        self._pos = 0
        self._cache: OrderedDict[int, np.ndarray] = OrderedDict()

    def frame_at(self, seconds: float) -> np.ndarray:
        idx = max(0, min(self.frame_count - 1, int(math.floor(max(0.0, seconds) * self.fps + 1e-6))))
        cached = self._cache.get(idx)
        if cached is not None:
            self._cache.move_to_end(idx)
            return cached

        if idx < self._pos or idx - self._pos > 24:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            self._pos = idx

        frame_bgr = None
        while self._pos <= idx:
            ok, bgr = self.cap.read()
            if not ok:
                break
            frame_bgr = bgr
            self._pos += 1

        if frame_bgr is None:
            if self._cache:
                return next(reversed(self._cache.values()))
            raise RuntimeError(f"could not decode frame {idx} from {self.path}")

        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        self._cache[idx] = rgb
        self._cache.move_to_end(idx)
        while len(self._cache) > 12:
            self._cache.popitem(last=False)
        return rgb

    def close(self) -> None:
        self.cap.release()
        self._cache.clear()


def composite_media_card(
    canvas: np.ndarray,
    frame_rgb: np.ndarray,
    x: int,
    y: int,
    w: int,
    h: int,
    *,
    radius: int = 16,
    opacity: float = 1.0,
    border_color: tuple[int, int, int] = RULE,
    border_width: float = 1.5,
    shadow: bool = True,
) -> None:
    """Place a resized RGB video frame onto `canvas` with SDF rounded corners, shadow, and border."""
    if opacity <= 0.005 or w < 4 or h < 4:
        return
    ch, cw = canvas.shape[:2]

    if shadow:
        pad = 22
        sx0 = max(0, x - pad)
        sy0 = max(0, y - pad + 10)
        sx1 = min(cw, x + w + pad)
        sy1 = min(ch, y + h + pad + 10)
        if sx1 > sx0 and sy1 > sy0:
            # Fast analytical soft box shadow
            rx0 = x - sx0
            ry0 = y + 10 - sy0
            xs = np.arange(sx1 - sx0, dtype=np.float32)
            ys = np.arange(sy1 - sy0, dtype=np.float32)
            dx = np.maximum(0.0, np.maximum(rx0 - xs, xs - (rx0 + w - 1)))
            dy = np.maximum(0.0, np.maximum(ry0 - ys, ys - (ry0 + h - 1)))
            dist = np.sqrt(dy[:, None] ** 2 + dx[None, :] ** 2)
            sh_a = np.clip(1.0 - dist / float(pad), 0.0, 1.0) ** 2.2 * (0.42 * opacity)
            roi = canvas[sy0:sy1, sx0:sx1].astype(np.float32)
            roi *= (1.0 - sh_a[:, :, None])
            canvas[sy0:sy1, sx0:sx1] = np.clip(np.rint(roi), 0, 255).astype(np.uint8)

    sh, sw = frame_rgb.shape[:2]
    interp = cv2.INTER_AREA if (sw > w or sh > h) else cv2.INTER_LANCZOS4
    resized = cv2.resize(frame_rgb, (w, h), interpolation=interp).astype(np.float32)
    mask = rounded_rect_mask(w, h, radius) * float(opacity)

    # Clip card to canvas bounds
    dx0 = max(0, x)
    dy0 = max(0, y)
    dx1 = min(cw, x + w)
    dy1 = min(ch, y + h)
    if dx1 <= dx0 or dy1 <= dy0:
        return
    px0, py0 = dx0 - x, dy0 - y
    px1, py1 = px0 + (dx1 - dx0), py0 + (dy1 - dy0)

    a = mask[py0:py1, px0:px1, None]
    dst = canvas[dy0:dy1, dx0:dx1].astype(np.float32)
    blended = resized[py0:py1, px0:px1] * a + dst * (1.0 - a)

    if border_width > 0.0:
        inner_mask = rounded_rect_mask(
            max(1, w - round(2 * border_width)),
            max(1, h - round(2 * border_width)),
            max(0, round(radius - border_width)),
        )
        full_inner = np.zeros((h, w), dtype=np.float32)
        bw = round(border_width)
        ih, iw = inner_mask.shape
        if bw + ih <= h and bw + iw <= w:
            full_inner[bw : bw + ih, bw : bw + iw] = inner_mask
        border_a = np.clip(rounded_rect_mask(w, h, radius) - full_inner, 0.0, 1.0) * float(opacity)
        ba = border_a[py0:py1, px0:px1, None]
        bc = np.array(border_color, dtype=np.float32).reshape(1, 1, 3)
        blended = bc * ba + blended * (1.0 - ba)

    canvas[dy0:dy1, dx0:dx1] = np.clip(np.rint(blended), 0, 255).astype(np.uint8)


# ---------------------------------------------------------------------------
# Stillloom pipeline builder (real renders + reframed delivery bundle)
# ---------------------------------------------------------------------------

def build_directed_project(source_rel: str) -> dict[str, Any]:
    """Create the editorial Stillloom shot project for examples/settings.mp4."""
    return {
        "version": 1,
        "source": source_rel,
        "canvas": {
            "width": 1920,
            "height": 1080,
            "fps": FPS,
            "padding": 0.072,
            "radius": 20,
            "background": ["#151c23", "#253440"],
            "frame": "browser",
        },
        "flyIn": {"start": 0.0, "duration": 0.85, "from": "left", "tilt": 22},
        "poses": [
            {"at": 0.0, "yaw": -10, "roll": -1.5, "scale": 0.95},
            {"at": 1.05},
        ],
        "zooms": [
            {"start": 1.15, "end": 3.15, "center": [0.835, 0.355], "scale": 1.68, "ease": 0.38},
            {"start": 3.15, "end": 5.95, "center": [0.22, 0.57], "scale": 1.48, "ease": 0.42},
        ],
        "spotlights": [
            {
                "start": 3.30,
                "end": 5.88,
                "rect": [0.040, 0.525, 0.285, 0.125],
                "dim": 0.62,
                "feather": 0.014,
                "ease": 0.24,
            }
        ],
        "cursor": {
            "start": 1.00,
            "end": 3.35,
            "size": 0.044,
            "keyframes": [
                {"at": 1.00, "point": [0.54, 0.62]},
                {"at": 2.05, "point": [0.835, 0.355], "click": True},
            ],
        },
        "overlays": [
            {
                "type": "ripple",
                "space": "source",
                "start": 2.05,
                "end": 2.65,
                "at": [0.835, 0.355],
                "radius": 0.068,
                "color": "#f6aa72",
                "thickness": 0.006,
                "rings": 2,
                "opacity": 0.94,
            }
        ],
    }


def prepare_assets(work_dir: Path, *, recapture: bool = False) -> dict[str, Any]:
    """Render all real Stillloom sub-clips, multi-format delivery bundle, and audio score."""
    source_mp4 = REPO_ROOT / "examples" / "settings.mp4"
    project = build_directed_project("settings.mp4")
    if recapture:
        from stillloom_video.capture import capture

        cap_dir = work_dir / "capture"
        cap_result = capture(REPO_ROOT / "examples" / "weekly-summary.capture.json", cap_dir)
        source_mp4 = Path(cap_result["source"])
        captured = json.loads(Path(cap_result["project"]).read_text("utf-8"))
        captured.update({"source": "settings.mp4", "canvas": project["canvas"]})
        project = captured

    if not source_mp4.is_file():
        raise FileNotFoundError(f"missing source footage: {source_mp4}")

    # Copy source recording into work dir so relative project paths stay portable
    local_source = work_dir / "settings.mp4"
    shutil.copyfile(source_mp4, local_source)

    # 1. Master 16:9 directed shot rendered by Stillloom
    wide_proj_path = work_dir / "edit-wide.json"
    wide_proj_path.write_text(json.dumps(project, indent=2) + "\n", encoding="utf-8")
    wide_mp4 = work_dir / "directed-wide.mp4"
    render_shot(load_project(wide_proj_path), wide_mp4)

    # 2. Reframe the exact same project to 1:1 square and 9:16 vertical with focus fit
    square_proj_path = work_dir / "edit-square.json"
    reframe(wide_proj_path, square_proj_path, layout="square", fit="focus")
    square_mp4 = work_dir / "directed-square.mp4"
    render_shot(load_project(square_proj_path), square_mp4)

    vertical_proj_path = work_dir / "edit-vertical.json"
    reframe(wide_proj_path, vertical_proj_path, layout="instagram-reels", fit="focus")
    vertical_mp4 = work_dir / "directed-vertical.mp4"
    render_shot(load_project(vertical_proj_path), vertical_mp4)

    # 3. Run real multi-target delivery bundle using our independently directed masters
    bundle_dir = work_dir / "delivery-bundle"
    manifest = deliver(
        wide_mp4,
        bundle_dir,
        targets=["youtube-horizontal", "square", "instagram-reels"],
        fit="contain",
        background="#151c23",
        fps=FPS,
        sources={
            "youtube-horizontal": str(wide_mp4),
            "square": str(square_mp4),
            "instagram-reels": str(vertical_mp4),
        },
    )

    # 4. Mix original soundtrack via Stillloom's multitrack mixer
    score_wav = work_dir / "score.wav"
    mix_info = mix_audio(SCORE_RECIPE, score_wav)

    return {
        "raw_mp4": local_source,
        "wide_mp4": bundle_dir / "youtube-horizontal.mp4",
        "square_mp4": bundle_dir / "square.mp4",
        "vertical_mp4": bundle_dir / "instagram-reels.mp4",
        "score_wav": score_wav,
        "manifest": manifest,
        "mix": mix_info,
    }


# ---------------------------------------------------------------------------
# Shared editorial chrome (header rail & timeline progress hairline)
# ---------------------------------------------------------------------------

def draw_editorial_chrome(draw: ImageDraw.ImageDraw, t: float, chapter: str, opacity: float = 1.0) -> None:
    if opacity <= 0.01:
        return
    f_mono_b = load_font("mono", "bold", 19)
    f_mono = load_font("mono", "regular", 18)

    # Top editorial rail (optically measured spacing around separator)
    brand = "STILLLOOM VIDEO"
    bw, _ = text_size(draw, brand, f_mono_b)
    draw_text_anchored(draw, (MARGIN_X, HEADER_Y), brand, f_mono_b, rgba_with_alpha(IVORY, 0.94 * opacity), anchor="tl")
    sep_x = MARGIN_X + bw + 20
    draw.ellipse((sep_x, HEADER_Y + 6, sep_x + 5, HEADER_Y + 11), fill=rgba_with_alpha(RULE, 0.95 * opacity))
    draw_text_anchored(draw, (sep_x + 24, HEADER_Y), chapter, f_mono_b, rgba_with_alpha(TANGERINE, 0.95 * opacity), anchor="tl")

    tc = f"{t:05.2f}s  /  30.00s   ·   1920×1080  30 FPS"
    draw_text_anchored(draw, (WIDTH - MARGIN_X, HEADER_Y + 1), tc, f_mono, rgba_with_alpha(SAGE, 0.85 * opacity), anchor="tr")

    # Crisp 1px top divider
    draw.line((MARGIN_X, HEADER_RULE_Y, WIDTH - MARGIN_X, HEADER_RULE_Y), fill=rgba_with_alpha(RULE, 0.72 * opacity), width=1)

    # Subtle bottom timeline progress hairline
    bar_y = HEIGHT - 34
    bar_x0, bar_x1 = MARGIN_X, WIDTH - MARGIN_X
    draw.line((bar_x0, bar_y, bar_x1, bar_y), fill=rgba_with_alpha(RULE, 0.55), width=2)
    prog_x = bar_x0 + round((bar_x1 - bar_x0) * clamp01(t / DURATION))
    if prog_x > bar_x0:
        draw.line((bar_x0, bar_y, prog_x, bar_y), fill=rgba_with_alpha(TANGERINE, 0.92), width=3)


# ---------------------------------------------------------------------------
# Act 1 (0.0s – 5.0s): Immediate real proof of edited output + Brand Hook
# ---------------------------------------------------------------------------

def render_act1(canvas: np.ndarray, t: float, wide_clip: ClipReader) -> None:
    env = act_envelope(t, 0.0, T_ACT2_START, fade_in=0.0, fade_out=0.22)
    if env <= 0.001:
        return

    # Establish the whole window while the title is on screen. Move through
    # the click as the recording expands, then leave the confirmation on screen.
    playback = np.interp(t, [0, 1.75, 2.45, 4.2], [.55, 1.07, 2.05, 4.5])
    src_t = min(wide_clip.duration - .04, float(playback))
    video_rgb = wide_clip.frame_at(src_t)

    # Transition from split hero (0..2.2s) to centered full-stage proof (2.2..5.0s)
    expand_u = ease_in_out(clamp01((t - T_ACT1_EXPAND) / 0.68))

    # Media card geometry interpolates smoothly from right panel to hero center
    cx0 = round(824 + (256 - 824) * expand_u)
    cy0 = round(226 + (136 - 226) * expand_u)
    cw = round(1000 + (1408 - 1000) * expand_u)
    ch = round(562 + (792 - 562) * expand_u)

    # Subtle lift on initial entrance while keeping frame 0 immediately legible
    enter_u = ease_out_expo(clamp01((t + 0.18) / 0.75))
    cy0 += round((1.0 - enter_u) * 18)

    # Tangerine highlight rim blooms gently as spotlight activates (src_t >= 3.30 -> t >= 2.95)
    spot_u = ease_in_out(clamp01((src_t - 3.25) / 0.35))
    rim_color = (
        round(RULE[0] + (TANGERINE[0] - RULE[0]) * spot_u),
        round(RULE[1] + (TANGERINE[1] - RULE[1]) * spot_u),
        round(RULE[2] + (TANGERINE[2] - RULE[2]) * spot_u),
    )

    composite_media_card(
        canvas,
        video_rgb,
        cx0,
        cy0,
        cw,
        ch,
        radius=18,
        opacity=env * clamp01(0.84 + 0.16 * enter_u),
        border_color=rim_color,
        border_width=1.5 + 1.5 * spot_u,
    )

    overlay = Image.new("RGBA", (WIDTH, HEIGHT), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    draw_editorial_chrome(draw, t, "OPEN-SOURCE LOCAL VIDEO TOOLKIT", opacity=env)

    # Left editorial title block (present 0.0..2.65s, glides softly left during expansion)
    title_alpha = env * (1.0 - ease_in_out(clamp01((t - 2.15) / 0.42)))
    if title_alpha > 0.01:
        slide_x = round(-70 * ease_in_out(clamp01((t - 2.15) / 0.42)))
        lift_1 = round((1.0 - ease_out_expo(clamp01(t / 0.65))) * 34)
        lift_2 = round((1.0 - ease_out_expo(clamp01((t - 0.14) / 0.68))) * 30)
        lift_3 = round((1.0 - ease_out_expo(clamp01((t - 0.28) / 0.68))) * 22)

        f_kicker = load_font("mono", "bold", 20)
        f_title = load_font("serif", "bold", 104)
        f_sub = load_font("sans", "regular", 32)
        f_meta = load_font("mono", "regular", 18)

        tx = MARGIN_X + slide_x
        draw_text_anchored(
            draw,
            (tx, 232 + lift_1),
            "OPEN-SOURCE EDITOR",
            f_kicker,
            rgba_with_alpha(TANGERINE, 0.96 * title_alpha),
            anchor="tl",
        )
        draw_text_anchored(draw, (tx, 290 + lift_1), "Your agent", f_title, rgba_with_alpha(IVORY, title_alpha), anchor="tl")
        draw_text_anchored(draw, (tx, 404 + lift_2), "edits video.", f_title, rgba_with_alpha(IVORY, title_alpha), anchor="tl")

        # Tangerine signal bar
        rule_w = round(128 * ease_out_expo(clamp01((t - 0.18) / 0.55)))
        if rule_w > 0:
            draw.rounded_rectangle(
                (tx, 546 + lift_2, tx + rule_w, 552 + lift_2),
                radius=3,
                fill=rgba_with_alpha(TANGERINE, title_alpha),
            )

        draw_text_anchored(
            draw,
            (tx, 588 + lift_3),
            "Give Claude Code a recording.",
            f_sub,
            rgba_with_alpha(IVORY_SOFT, 0.94 * title_alpha),
            anchor="tl",
        )
        draw_text_anchored(
            draw,
            (tx, 634 + lift_3),
            "Inspect a frame. Revise the edit.",
            f_sub,
            rgba_with_alpha(IVORY_SOFT, 0.94 * title_alpha),
            anchor="tl",
        )

        # Real file pill under preview card during Beat 1A
        draw_text_anchored(
            draw,
            (cx0, cy0 + ch + 20),
            "REAL OUTPUT  ·  stillloom-video render edit.json",
            f_meta,
            rgba_with_alpha(SAGE, 0.9 * title_alpha),
            anchor="tl",
        )

    # Hero proof caption during Beat 1B (2.55..5.0s)
    cap_alpha = env * ease_out_expo(clamp01((t - 2.55) / 0.45))
    if cap_alpha > 0.01:
        f_cap = load_font("sans", "regular", 31)
        f_cap_tag = load_font("mono", "bold", 19)
        cap_y = 954 + round((1.0 - cap_alpha) * 14)

        tag_text = "REAL RENDER"
        tw, th = text_size(draw, tag_text, f_cap_tag)
        msg = "Browser frame, cursor click, camera pan, and spotlight — from one JSON timeline."
        mw, _ = text_size(draw, msg, f_cap)
        total_w = (tw + 26) + 20 + mw
        sx = (WIDTH - total_w) // 2

        draw.rounded_rectangle(
            (sx, cap_y - 17, sx + tw + 26, cap_y + 19),
            radius=8,
            fill=rgba_with_alpha(TANGERINE, 0.16 * cap_alpha),
            outline=rgba_with_alpha(TANGERINE, 0.72 * cap_alpha),
            width=1,
        )
        draw_text_anchored(draw, (sx + (tw + 26) / 2, cap_y + 1), tag_text, f_cap_tag, rgba_with_alpha(TANGERINE, cap_alpha), anchor="cc")
        draw_text_anchored(draw, (sx + tw + 46, cap_y), msg, f_cap, rgba_with_alpha(IVORY, 0.95 * cap_alpha), anchor="cl")

    alpha_composite_inplace(canvas, overlay)


# ---------------------------------------------------------------------------
# Act 2 (5.0s – 13.0s): Brief -> Real Before / After + Spotlit Confirmation
# ---------------------------------------------------------------------------

def render_act2(canvas: np.ndarray, t: float, raw_clip: ClipReader, wide_clip: ClipReader) -> None:
    env = act_envelope(t, T_ACT2_START, T_ACT3_START, fade_in=0.22, fade_out=0.22)
    if env <= 0.001:
        return

    overlay = Image.new("RGBA", (WIDTH, HEIGHT), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    # Beat 2A (5.0s – 6.8s): Clean editorial Brief + real command slate
    if t < T_ACT2_SPLIT + 0.15:
        b_env = env * act_envelope(t, T_ACT2_START, T_ACT2_SPLIT + 0.15, fade_in=0.20, fade_out=0.24)
        if b_env > 0.01:
            draw_editorial_chrome(draw, t, "01  /  DIRECT REAL FOOTAGE", opacity=b_env)
            u = ease_out_expo(clamp01((t - T_ACT2_START) / 0.55))
            lift = round((1.0 - u) * 28)

            # Editorial brief card
            bx0, by0, bx1, by1 = 188, 250 + lift, WIDTH - 188, 792 + lift
            draw.rounded_rectangle(
                (bx0, by0, bx1, by1),
                radius=22,
                fill=rgba_with_alpha(INK_CARD, 0.96 * b_env),
                outline=rgba_with_alpha(RULE, 0.9 * b_env),
                width=2,
            )
            # Crisp tangerine accent stripe on left edge
            draw.rounded_rectangle(
                (bx0 + 44, by0 + 52, bx0 + 51, by0 + 340),
                radius=3,
                fill=rgba_with_alpha(TANGERINE, b_env),
            )

            f_tag = load_font("mono", "bold", 22)
            f_quote = load_font("serif", "bold", 62)
            f_cmd = load_font("mono", "bold", 26)
            f_note = load_font("sans", "regular", 24)

            draw_text_anchored(draw, (bx0 + 84, by0 + 54), "01  ·  THE BRIEF", f_tag, rgba_with_alpha(TANGERINE, b_env), anchor="tl")
            draw_text_anchored(
                draw,
                (bx0 + 84, by0 + 114),
                "“Follow the button click, then spotlight",
                f_quote,
                rgba_with_alpha(IVORY, b_env),
                anchor="tl",
            )
            draw_text_anchored(
                draw,
                (bx0 + 84, by0 + 196),
                "the confirmation when it appears.”",
                f_quote,
                rgba_with_alpha(IVORY, b_env),
                anchor="tl",
            )
            draw_text_anchored(
                draw,
                (bx0 + 84, by0 + 296),
                "Same source recording (examples/settings.mp4) — click at x=802, result across the page at x=48.",
                f_note,
                rgba_with_alpha(IVORY_SOFT, 0.92 * b_env),
                anchor="tl",
            )

            # Real CLI command strip
            cx0, cy0, cx1, cy1 = bx0 + 84, by0 + 382, bx1 - 72, by0 + 468
            draw.rounded_rectangle(
                (cx0, cy0, cx1, cy1),
                radius=14,
                fill=rgba_with_alpha(INK_WELL, 0.98 * b_env),
                outline=rgba_with_alpha(RULE, 0.85 * b_env),
                width=1,
            )
            draw_text_anchored(draw, (cx0 + 30, (cy0 + cy1) / 2), "$", f_cmd, rgba_with_alpha(TANGERINE, b_env), anchor="cl")
            draw_text_anchored(
                draw,
                (cx0 + 62, (cy0 + cy1) / 2),
                "stillloom-video render edit.json -o launch.mp4",
                f_cmd,
                rgba_with_alpha(IVORY, b_env),
                anchor="cl",
            )

    # Beat 2B (6.8s – 13.0s): Synchronized Before / After split stage
    if t >= T_ACT2_SPLIT - 0.08:
        s_env = env * act_envelope(t, T_ACT2_SPLIT - 0.08, T_ACT3_START, fade_in=0.26, fade_out=0.22)
        if s_env > 0.01:
            draw_editorial_chrome(draw, t, "01  /  BEFORE vs. AFTER  (SYNCED TIMELINE)", opacity=s_env)

            src_t = min(raw_clip.duration - 0.04, max(0.0, t - T_ACT2_SPLIT))
            raw_rgb = raw_clip.frame_at(src_t)
            edit_rgb = wide_clip.frame_at(src_t)

            enter_u = ease_out_expo(clamp01((t - T_ACT2_SPLIT) / 0.55))
            lift = round((1.0 - enter_u) * 26)

            card_w, card_h = 824, 464
            card_y = 228 + lift
            left_x = MARGIN_X
            right_x = WIDTH - MARGIN_X - card_w

            # Subtle tangerine border emphasis when click or spotlight triggers
            click_pulse = math.exp(-((src_t - 2.05) / 0.35) ** 2)
            spot_u = ease_in_out(clamp01((src_t - 3.25) / 0.32))
            accent_u = max(click_pulse * 0.9, spot_u)
            after_border = (
                round(RULE[0] + (TANGERINE[0] - RULE[0]) * accent_u),
                round(RULE[1] + (TANGERINE[1] - RULE[1]) * accent_u),
                round(RULE[2] + (TANGERINE[2] - RULE[2]) * accent_u),
            )

            composite_media_card(
                canvas,
                raw_rgb,
                left_x,
                card_y,
                card_w,
                card_h,
                radius=16,
                opacity=s_env,
                border_color=RULE,
                border_width=1.5,
            )
            composite_media_card(
                canvas,
                edit_rgb,
                right_x,
                card_y,
                card_w,
                card_h,
                radius=16,
                opacity=s_env,
                border_color=after_border,
                border_width=1.5 + 2.0 * accent_u,
            )

            f_lbl = load_font("mono", "bold", 20)
            f_sub = load_font("mono", "regular", 18)
            f_pill = load_font("mono", "bold", 18)
            f_take = load_font("serif", "bold", 46)

            # Column headers
            lbl_y = card_y - 36
            draw.ellipse((left_x, lbl_y + 4, left_x + 12, lbl_y + 16), fill=rgba_with_alpha(SAGE, s_env))
            draw_text_anchored(draw, (left_x + 24, lbl_y), "BEFORE  ·  RAW CAPTURE", f_lbl, rgba_with_alpha(IVORY_SOFT, s_env), anchor="tl")
            draw_text_anchored(draw, (left_x + card_w, lbl_y + 2), "examples/settings.mp4  (960×540)", f_sub, rgba_with_alpha(SAGE, 0.85 * s_env), anchor="tr")

            draw.ellipse((right_x, lbl_y + 4, right_x + 12, lbl_y + 16), fill=rgba_with_alpha(TANGERINE, s_env))
            draw_text_anchored(draw, (right_x + 24, lbl_y), "AFTER  ·  STILLLOOM DIRECTED", f_lbl, rgba_with_alpha(TANGERINE, s_env), anchor="tl")
            draw_text_anchored(draw, (right_x + card_w, lbl_y + 2), "1920×1080  ·  ZOOM + SPOTLIGHT", f_sub, rgba_with_alpha(IVORY_SOFT, 0.9 * s_env), anchor="tr")

            # Center hairline & crisp vector arrow badge between Before and After
            mid_x = WIDTH // 2
            mid_y = card_y + card_h // 2
            draw.line((mid_x, card_y + 16, mid_x, mid_y - 30), fill=rgba_with_alpha(RULE, 0.8 * s_env), width=1)
            draw.line((mid_x, mid_y + 30, mid_x, card_y + card_h - 16), fill=rgba_with_alpha(RULE, 0.8 * s_env), width=1)
            draw.ellipse((mid_x - 22, mid_y - 22, mid_x + 22, mid_y + 22), fill=rgba_with_alpha(TANGERINE, s_env))
            arrow_c = rgba_with_alpha(INK, s_env)
            draw.line((mid_x - 10, mid_y, mid_x + 9, mid_y), fill=arrow_c, width=3)
            draw.line((mid_x + 2, mid_y - 7, mid_x + 10, mid_y), fill=arrow_c, width=3)
            draw.line((mid_x + 2, mid_y + 7, mid_x + 10, mid_y), fill=arrow_c, width=3)

            # Synchronized phase pills below cards
            phases = [
                ("01  FLY-IN  ·  0.00s", src_t < 1.15),
                ("02  CLICK  x=802  ·  2.05s", 1.15 <= src_t < 3.25),
                ("03  SPOTLIGHT  x=48  ·  3.30s", src_t >= 3.25),
            ]
            pill_y = 758
            gap = 20
            pill_widths = [text_size(draw, label, f_pill)[0] + 42 for label, _ in phases]
            total_pw = sum(pill_widths) + gap * (len(phases) - 1)
            px = (WIDTH - total_pw) // 2
            for (label, active), pw in zip(phases, pill_widths):
                fill_c = rgba_with_alpha(TANGERINE, 0.18 * s_env) if active else rgba_with_alpha(INK_CARD, 0.85 * s_env)
                out_c = rgba_with_alpha(TANGERINE, 0.95 * s_env) if active else rgba_with_alpha(RULE, 0.75 * s_env)
                txt_c = rgba_with_alpha(TANGERINE, s_env) if active else rgba_with_alpha(SAGE, 0.85 * s_env)
                draw.rounded_rectangle((px, pill_y - 22, px + pw, pill_y + 22), radius=10, fill=fill_c, outline=out_c, width=2 if active else 1)
                draw_text_anchored(draw, (px + pw / 2, pill_y), label, f_pill, txt_c, anchor="cc")
                px += pw + gap

            # Bold muted-legible editorial takeaway sentence
            if src_t < 3.25:
                take_line = "Zoom to the button when it’s clicked."
                sub_line = "The raw recording and the edited shot play in sync."
            else:
                take_line = "Follow the confirmation across the screen."
                sub_line = "The agent can change the spotlight without recording another take."

            draw_text_anchored(draw, (WIDTH / 2, 856), take_line, f_take, rgba_with_alpha(IVORY, s_env), anchor="cc")
            draw_text_anchored(
                draw,
                (WIDTH / 2, 922),
                sub_line,
                load_font("sans", "regular", 27),
                rgba_with_alpha(IVORY_SOFT, 0.9 * s_env),
                anchor="cc",
            )

    alpha_composite_inplace(canvas, overlay)


# ---------------------------------------------------------------------------
# Act 3 (13.0s – 19.5s): Custom Code-Authored Motion Shot ("Harmonic Loom")
# ---------------------------------------------------------------------------

def render_harmonic_loom(canvas: np.ndarray, lt: float, env: float) -> None:
    """Render 48 anti-aliased harmonic woven strands directly via OpenCV + Stillloom motion curves."""
    # Supersampled overlay buffer (half-width stride optimization not needed; direct AA float blend is crisp & fast)
    loom_layer = np.zeros((HEIGHT, WIDTH, 3), dtype=np.float32)
    loom_alpha = np.zeros((HEIGHT, WIDTH), dtype=np.float32)

    reveal = spring(max(0.0, lt - 0.05), stiffness=150.0, damping=17.0)
    phase = math.tau * (lt / 5.4)
    breathe = 0.88 + 0.14 * math.sin(lt * 1.35)

    # Architectural grid & coordinate ticks on the right half
    grid_mask = np.zeros((HEIGHT, WIDTH), dtype=np.uint8)
    for gx in range(840, WIDTH - 60, 120):
        cv2.line(grid_mask, (gx, 130), (gx, HEIGHT - 76), 255, 1, cv2.LINE_AA)
    for gy in range(180, HEIGHT - 76, 120):
        cv2.line(grid_mask, (800, gy), (WIDTH - 80, gy), 255, 1, cv2.LINE_AA)
    g_a = (grid_mask.astype(np.float32) / 255.0) * (0.13 * env)
    loom_layer += np.array(RULE, dtype=np.float32).reshape(1, 1, 3) * g_a[:, :, None]
    loom_alpha = np.clip(loom_alpha + g_a, 0.0, 1.0)

    # 4 harmonic ribbon families x 12 strands = 48 woven threads
    families = [
        (SLATE, 0.34, 1.3, 0.0, 1.00),
        (SAGE, 0.46, 1.5, 0.95, 1.15),
        (IVORY, 0.56, 1.6, 1.92, 0.92),
        (TANGERINE, 0.86, 2.2, 2.88, 1.08),
    ]

    xs = np.linspace(640.0, WIDTH + 24.0, 260, dtype=np.float64)
    u_arr = (xs - 640.0) / float(WIDTH - 640.0)
    envelope = (np.sin(np.pi * np.clip(u_arr, 0.0, 1.0)) ** 1.45) * reveal * breathe

    # Draw each family onto an anti-aliased uint8 intensity mask, then composite cleanly
    tangerine_center_pts = None
    for fam_idx, (color, base_alpha, thickness, ph_offset, freq_mul) in enumerate(families):
        fam_mask = np.zeros((HEIGHT, WIDTH), dtype=np.uint8)
        n_strands = 12
        for s in range(n_strands):
            s_norm = (s - (n_strands - 1) * 0.5) / 5.5
            cy = 552.0 + (fam_idx - 1.5) * 34.0 + s_norm * 58.0
            y = (
                cy
                + 185.0 * envelope * np.sin(u_arr * 6.2 * freq_mul + phase + ph_offset + s * 0.068)
                + 78.0 * envelope * np.cos(u_arr * 11.4 - phase * 1.25 + ph_offset * 0.7 - s * 0.042)
                + 28.0 * envelope * np.sin(u_arr * 18.0 + phase * 1.8 + s * 0.11)
            )
            pts = np.stack([np.rint(xs), np.rint(y)], axis=1).astype(np.int32).reshape((-1, 1, 2))
            val = int(round(255 * (0.45 + 0.55 * (1.0 - abs(s_norm) / 1.3))))
            cv2.polylines(fam_mask, [pts], False, val, max(1, round(thickness)), cv2.LINE_AA)
            if fam_idx == 3 and s == n_strands // 2:
                tangerine_center_pts = np.stack([xs, y], axis=1)

        # Gentle horizontal fade-in on left edge so waves emerge cleanly behind the editorial column
        fade_x = np.clip((np.arange(WIDTH, dtype=np.float32) - 650.0) / 240.0, 0.0, 1.0)
        a = (fam_mask.astype(np.float32) / 255.0) * (base_alpha * env) * fade_x[None, :]
        col = np.array(color, dtype=np.float32).reshape(1, 1, 3)
        loom_layer = col * a[:, :, None] + loom_layer * (1.0 - a[:, :, None])
        loom_alpha = a + loom_alpha * (1.0 - a)

    # Crisp nodal markers sliding along the focal tangerine center strand
    if tangerine_center_pts is not None:
        dot_mask = np.zeros((HEIGHT, WIDTH), dtype=np.uint8)
        ring_mask = np.zeros((HEIGHT, WIDTH), dtype=np.uint8)
        for k in range(5):
            idx = int(((k / 5.0 + lt * 0.11) % 0.88 + 0.08) * (len(tangerine_center_pts) - 1))
            px, py = int(round(tangerine_center_pts[idx, 0])), int(round(tangerine_center_pts[idx, 1]))
            cv2.circle(ring_mask, (px, py), 14, 255, 2, cv2.LINE_AA)
            cv2.circle(dot_mask, (px, py), 5, 255, -1, cv2.LINE_AA)
        ra = (ring_mask.astype(np.float32) / 255.0) * (0.75 * env)
        da = (dot_mask.astype(np.float32) / 255.0) * (0.98 * env)
        tang_c = np.array(TANGERINE, dtype=np.float32).reshape(1, 1, 3)
        ivory_c = np.array(IVORY, dtype=np.float32).reshape(1, 1, 3)
        loom_layer = tang_c * ra[:, :, None] + loom_layer * (1.0 - ra[:, :, None])
        loom_alpha = ra + loom_alpha * (1.0 - ra)
        loom_layer = ivory_c * da[:, :, None] + loom_layer * (1.0 - da[:, :, None])
        loom_alpha = da + loom_alpha * (1.0 - da)

    dst = canvas.astype(np.float32)
    blended = loom_layer + dst * (1.0 - loom_alpha[:, :, None])
    canvas[:] = np.clip(np.rint(blended), 0, 255).astype(np.uint8)


def render_act3(canvas: np.ndarray, t: float) -> None:
    env = act_envelope(t, T_ACT3_START, T_ACT4_START, fade_in=0.22, fade_out=0.22)
    if env <= 0.001:
        return

    lt = max(0.0, t - T_ACT3_START)
    render_harmonic_loom(canvas, lt, env)

    overlay = Image.new("RGBA", (WIDTH, HEIGHT), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    draw_editorial_chrome(draw, t, "02  /  CODE-AUTHORED MOTION", opacity=env)

    # Staggered editorial entrance using Stillloom's own cubic_bezier & spring
    e_head = ease_out_expo(clamp01(lt / 0.65))
    e_code = ease_out_expo(clamp01((lt - 0.16) / 0.65))
    e_plot = ease_out_expo(clamp01((lt - 0.30) / 0.65))

    f_title = load_font("serif", "bold", 82)
    f_sub = load_font("sans", "regular", 28)
    f_mono_b = load_font("mono", "bold", 19)
    f_mono = load_font("mono", "regular", 21)
    f_small = load_font("mono", "regular", 16)

    tx = MARGIN_X
    lift_h = round((1.0 - e_head) * 28)
    draw_text_anchored(draw, (tx, 152 + lift_h), "Draw every", f_title, rgba_with_alpha(IVORY, env * e_head), anchor="tl")
    draw_text_anchored(draw, (tx, 244 + lift_h), "frame in code.", f_title, rgba_with_alpha(IVORY, env * e_head), anchor="tl")
    draw_text_anchored(
        draw,
        (tx, 356 + lift_h),
        "This wave is drawn in Python, one frame at a time.",
        f_sub,
        rgba_with_alpha(IVORY_SOFT, 0.94 * env * e_head),
        anchor="tl",
    )

    # Concise real Python frame-function card
    cx0, cy0 = tx, 434 + round((1.0 - e_code) * 24)
    cw, ch = 668, 224
    c_a = env * e_code
    if c_a > 0.01:
        draw.rounded_rectangle(
            (cx0, cy0, cx0 + cw, cy0 + ch),
            radius=16,
            fill=rgba_with_alpha(INK_CARD, 0.94 * c_a),
            outline=rgba_with_alpha(RULE, 0.9 * c_a),
            width=1,
        )
        draw.rounded_rectangle(
            (cx0 + 24, cy0 + 20, cx0 + 130, cy0 + 24),
            radius=2,
            fill=rgba_with_alpha(TANGERINE, c_a),
        )
        draw_text_anchored(
            draw,
            (cx0 + 24, cy0 + 36),
            "stillloom_video.motion  ·  render_frames()",
            f_small,
            rgba_with_alpha(SAGE, 0.95 * c_a),
            anchor="tl",
        )
        code_lines = [
            (0, "def ", TANGERINE, "frame(index, seconds):", IVORY),
            (46, "u = ", IVORY_SOFT, "cubic_bezier(p, 0.16, 1, 0.3, 1)", SAGE),
            (46, "s = ", IVORY_SOFT, "spring(seconds, stiffness=150)", TANGERINE),
            (46, "return ", TANGERINE, "weave_loom(seconds, u, s)", IVORY),
        ]
        for idx, (indent_px, p1, c1, p2, c2) in enumerate(code_lines):
            ly = cy0 + 78 + idx * 33
            lx = cx0 + 24 + indent_px
            draw_text_anchored(draw, (lx, ly), p1, f_mono, rgba_with_alpha(c1, c_a), anchor="tl")
            w1, _ = text_size(draw, p1, f_mono)
            draw_text_anchored(draw, (lx + w1 + 10, ly), p2, f_mono, rgba_with_alpha(c2, c_a), anchor="tl")

    # Live Motion Curve Telemetry Card (actually samples stillloom_video.motion!)
    px0, py0 = tx, 694 + round((1.0 - e_plot) * 24)
    pw, ph = 668, 266
    p_a = env * e_plot
    if p_a > 0.01:
        draw.rounded_rectangle(
            (px0, py0, px0 + pw, py0 + ph),
            radius=16,
            fill=rgba_with_alpha(INK_CARD, 0.94 * p_a),
            outline=rgba_with_alpha(RULE, 0.9 * p_a),
            width=1,
        )
        draw_text_anchored(draw, (px0 + 24, py0 + 22), "LIVE MOTION CLOCK", f_mono_b, rgba_with_alpha(TANGERINE, p_a), anchor="tl")

        # Looping 2.0s normalized cycle for clear curve readout
        cycle_t = (lt % 2.2) / 2.2
        spr_val = spring(cycle_t * 1.4, stiffness=150.0, damping=14.0)
        bez_val = cubic_bezier(cycle_t, 0.16, 1.0, 0.3, 1.0)
        frame_num = int(round(t * FPS))
        readout = f"F{frame_num:04d}  ·  SPRING {spr_val:0.2f}  ·  BEZIER {bez_val:0.2f}"
        draw_text_anchored(draw, (px0 + pw - 24, py0 + 24), readout, f_small, rgba_with_alpha(IVORY, 0.92 * p_a), anchor="tr")

        # Plot box
        gx0, gy0, gx1, gy1 = px0 + 28, py0 + 68, px0 + pw - 28, py0 + ph - 38
        draw.rounded_rectangle((gx0, gy0, gx1, gy1), radius=10, fill=rgba_with_alpha(INK_WELL, 0.95 * p_a), outline=rgba_with_alpha(RULE, 0.55 * p_a), width=1)

        # Target y=1.0 reference hairline (leaving headroom for spring overshoot!)
        y_zero = gy1 - 18
        y_one = gy0 + 36
        draw.line((gx0 + 12, y_one, gx1 - 12, y_one), fill=rgba_with_alpha(RULE, 0.7 * p_a), width=1)
        draw.line((gx0 + 12, y_zero, gx1 - 12, y_zero), fill=rgba_with_alpha(RULE, 0.45 * p_a), width=1)

        bez_pts = []
        spr_pts = []
        steps = 80
        for i in range(steps + 1):
            u = i / steps
            x_pt = gx0 + 14 + u * (gx1 - gx0 - 28)
            yb = y_zero - cubic_bezier(u, 0.16, 1.0, 0.3, 1.0) * (y_zero - y_one)
            ys = y_zero - spring(u * 1.4, stiffness=150.0, damping=14.0) * (y_zero - y_one)
            bez_pts.append((x_pt, yb))
            spr_pts.append((x_pt, ys))

        draw.line(bez_pts, fill=rgba_with_alpha(SAGE, 0.85 * p_a), width=3)
        draw.line(spr_pts, fill=rgba_with_alpha(TANGERINE, 0.96 * p_a), width=3)

        # Live playhead marker on both curves
        cur_x = gx0 + 14 + cycle_t * (gx1 - gx0 - 28)
        cur_yb = y_zero - bez_val * (y_zero - y_one)
        cur_ys = y_zero - spr_val * (y_zero - y_one)
        draw.line((cur_x, gy0 + 8, cur_x, gy1 - 8), fill=rgba_with_alpha(IVORY, 0.28 * p_a), width=1)
        draw.ellipse((cur_x - 6, cur_yb - 6, cur_x + 6, cur_yb + 6), fill=rgba_with_alpha(SAGE, p_a))
        draw.ellipse((cur_x - 7, cur_ys - 7, cur_x + 7, cur_ys + 7), fill=rgba_with_alpha(IVORY, p_a), outline=rgba_with_alpha(TANGERINE, p_a), width=2)

        # Color-matched curve legend
        leg_y = py0 + ph - 20
        draw.line((gx0 + 14, leg_y, gx0 + 34, leg_y), fill=rgba_with_alpha(TANGERINE, p_a), width=3)
        draw_text_anchored(draw, (gx0 + 44, leg_y), "spring(t)", f_small, rgba_with_alpha(IVORY_SOFT, 0.9 * p_a), anchor="cl")
        draw.line((gx0 + 168, leg_y, gx0 + 188, leg_y), fill=rgba_with_alpha(SAGE, p_a), width=3)
        draw_text_anchored(draw, (gx0 + 198, leg_y), "cubic_bezier(0.16, 1, 0.3, 1)", f_small, rgba_with_alpha(IVORY_SOFT, 0.9 * p_a), anchor="cl")

    alpha_composite_inplace(canvas, overlay)


# ---------------------------------------------------------------------------
# Act 4 (19.5s – 25.5s): Simultaneous 16:9 / 1:1 / 9:16 from same project
# ---------------------------------------------------------------------------

def render_act4(
    canvas: np.ndarray,
    t: float,
    wide_clip: ClipReader,
    square_clip: ClipReader,
    vertical_clip: ClipReader,
    manifest: dict[str, Any],
) -> None:
    env = act_envelope(t, T_ACT4_START, T_ACT5_START, fade_in=0.22, fade_out=0.22)
    if env <= 0.001:
        return

    lt = max(0.0, t - T_ACT4_START)
    # Exact synchronized playback across all three real delivery variants!
    src_t = min(wide_clip.duration - 0.04, 0.35 + lt)

    spot_u = ease_in_out(clamp01((src_t - 3.25) / 0.32))
    click_pulse = math.exp(-((src_t - 2.05) / 0.32) ** 2)
    accent_u = max(spot_u, click_pulse * 0.85)
    rim_col = (
        round(RULE[0] + (TANGERINE[0] - RULE[0]) * accent_u),
        round(RULE[1] + (TANGERINE[1] - RULE[1]) * accent_u),
        round(RULE[2] + (TANGERINE[2] - RULE[2]) * accent_u),
    )

    # Architectural stepped 3-format layout sharing vertical centerline y = 576
    # Total width: 736 + 48 + 496 + 48 + 336 = 1664 -> centered x0 = 128
    cards = [
        {
            "clip": wide_clip,
            "x": 128,
            "y": 369,
            "w": 736,
            "h": 414,
            "delay": 0.15,
            "badge": "16:9  WIDE",
            "spec": "1920 × 1080  ·  youtube-horizontal",
        },
        {
            "clip": square_clip,
            "x": 912,
            "y": 328,
            "w": 496,
            "h": 496,
            "delay": 0.45,
            "badge": "1:1  SQUARE",
            "spec": "1080 × 1080  ·  square",
        },
        {
            "clip": vertical_clip,
            "x": 1456,
            "y": 277,
            "w": 336,
            "h": 598,
            "delay": 0.75,
            "badge": "9:16  VERTICAL",
            "spec": "1080 × 1920  ·  reels / shorts",
        },
    ]

    overlay = Image.new("RGBA", (WIDTH, HEIGHT), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    draw_editorial_chrome(draw, t, "03  /  ONE PROJECT  ·  EVERY FORMAT", opacity=env)

    # Top headline band
    h_u = ease_out_expo(clamp01(lt / 0.55))
    f_head = load_font("serif", "bold", 62)
    f_cmd = load_font("mono", "bold", 20)
    f_badge = load_font("mono", "bold", 17)
    f_spec = load_font("mono", "regular", 16)

    draw_text_anchored(
        draw,
        (MARGIN_X, 134 + round((1.0 - h_u) * 20)),
        "One edit in three formats.",
        f_head,
        rgba_with_alpha(IVORY, env * h_u),
        anchor="tl",
    )
    draw_text_anchored(
        draw,
        (WIDTH - MARGIN_X, 160 + round((1.0 - h_u) * 20)),
        "reframe --fit focus   ·   deliver",
        f_cmd,
        rgba_with_alpha(TANGERINE, 0.95 * env * h_u),
        anchor="tr",
    )

    for card in cards:
        local_dt = lt - card["delay"]
        if local_dt < -0.05:
            continue
        sp = spring(max(0.0, local_dt), stiffness=185.0, damping=19.0)
        c_alpha = env * clamp01((local_dt + 0.05) / 0.22)
        dy = round((1.0 - sp) * 44)
        cy = card["y"] + dy
        frame_rgb = card["clip"].frame_at(src_t)

        composite_media_card(
            canvas,
            frame_rgb,
            card["x"],
            cy,
            card["w"],
            card["h"],
            radius=16,
            opacity=c_alpha,
            border_color=rim_col,
            border_width=1.5 + 2.0 * accent_u,
        )

        # Label & real pixel dimension badge above each format card
        by = cy - 34
        bw, _ = text_size(draw, card["badge"], f_badge)
        draw.rounded_rectangle(
            (card["x"], by - 6, card["x"] + bw + 20, by + 22),
            radius=7,
            fill=rgba_with_alpha(TANGERINE, 0.16 * c_alpha),
            outline=rgba_with_alpha(TANGERINE, 0.8 * c_alpha),
            width=1,
        )
        draw_text_anchored(draw, (card["x"] + 10, by + 8), card["badge"], f_badge, rgba_with_alpha(TANGERINE, c_alpha), anchor="cl")
        if card["w"] >= 460:
            draw_text_anchored(draw, (card["x"] + card["w"], by + 8), card["spec"], f_spec, rgba_with_alpha(SAGE, 0.9 * c_alpha), anchor="cr")
        else:
            draw_text_anchored(draw, (card["x"] + card["w"], by + 8), "1080×1920", f_spec, rgba_with_alpha(SAGE, 0.9 * c_alpha), anchor="cr")

    # Bottom synchronized timeline rail & real manifest summary
    bar_y = 944
    bx0, bx1 = 128, WIDTH - 128
    draw.rounded_rectangle(
        (bx0, bar_y - 26, bx1, bar_y + 26),
        radius=12,
        fill=rgba_with_alpha(INK_CARD, 0.92 * env),
        outline=rgba_with_alpha(RULE, 0.82 * env),
        width=1,
    )
    variant_count = len(manifest.get("variants", []))
    left_status = f"SYNCED PLAYBACK  ·  t = {src_t:0.2f}s"
    right_status = f"manifest.json  ·  {variant_count} MP4 VARIANTS  ·  FOCUS-FIT FRAMING"
    draw_text_anchored(draw, (bx0 + 24, bar_y), left_status, f_badge, rgba_with_alpha(IVORY, env), anchor="cl")
    draw_text_anchored(draw, (bx1 - 24, bar_y), right_status, f_spec, rgba_with_alpha(SAGE, 0.95 * env), anchor="cr")

    # Synchronized mini scrub bar in center of bottom strip
    sx0, sx1 = 530, 1140
    draw.line((sx0, bar_y, sx1, bar_y), fill=rgba_with_alpha(RULE, 0.9 * env), width=3)
    frac = clamp01(src_t / 6.0)
    cur_sx = sx0 + round((sx1 - sx0) * frac)
    draw.line((sx0, bar_y, cur_sx, bar_y), fill=rgba_with_alpha(TANGERINE, env), width=4)
    # Mark real click (2.05s) and spotlight (3.30s) ticks
    for mark_t in (2.05, 3.30):
        mx = sx0 + round((sx1 - sx0) * (mark_t / 6.0))
        hit = src_t >= mark_t
        draw.ellipse((mx - 5, bar_y - 5, mx + 5, bar_y + 5), fill=rgba_with_alpha(TANGERINE if hit else RULE, env))

    alpha_composite_inplace(canvas, overlay)


# ---------------------------------------------------------------------------
# Act 5 (25.5s – 30.0s): Clear Final Editorial CTA Lockup
# ---------------------------------------------------------------------------

def render_cta_orbit(canvas: np.ndarray, lt: float, env: float) -> None:
    """Subtle breathing orbital geometry echoing examples/signal.json behind the final CTA."""
    # Draw crisp anti-aliased ellipses via OpenCV onto float buffer
    mask_halo = np.zeros((HEIGHT, WIDTH), dtype=np.uint8)
    mask_orbit = np.zeros((HEIGHT, WIDTH), dtype=np.uint8)
    mask_inner = np.zeros((HEIGHT, WIDTH), dtype=np.uint8)

    cx, cy = WIDTH // 2, HEIGHT // 2 - 14
    scale = 0.90 + 0.10 * ease_out_expo(clamp01(lt / 0.85))
    r_outer = round(370 * scale)
    cv2.ellipse(mask_halo, (cx, cy), (r_outer, r_outer), 0, 0, 360, 255, 2, cv2.LINE_AA)
    cv2.ellipse(mask_inner, (cx, cy), (round(256 * scale), round(256 * scale)), 0, 0, 360, 255, 1, cv2.LINE_AA)

    angle = -26.0 + lt * 14.0
    cv2.ellipse(mask_orbit, (cx, cy), (round(430 * scale), round(142 * scale)), angle, 0, 360, 255, 3, cv2.LINE_AA)

    # Soft node orbiting on the tangerine ellipse
    rad_a = math.radians(angle)
    theta = lt * 0.95 + 0.6
    ox = 430 * scale * math.cos(theta)
    oy = 142 * scale * math.sin(theta)
    nx = round(cx + ox * math.cos(rad_a) - oy * math.sin(rad_a))
    ny = round(cy + ox * math.sin(rad_a) + oy * math.cos(rad_a))
    cv2.circle(mask_orbit, (nx, ny), 8, 255, -1, cv2.LINE_AA)

    dst = canvas.astype(np.float32)
    for m, col, op in (
        (mask_halo, SAGE, 0.24 * env),
        (mask_inner, RULE, 0.34 * env),
        (mask_orbit, TANGERINE, 0.42 * env),
    ):
        a = (m.astype(np.float32) / 255.0) * op
        c = np.array(col, dtype=np.float32).reshape(1, 1, 3)
        dst = c * a[:, :, None] + dst * (1.0 - a[:, :, None])
    canvas[:] = np.clip(np.rint(dst), 0, 255).astype(np.uint8)


def render_act5(canvas: np.ndarray, t: float) -> None:
    env = act_envelope(t, T_ACT5_START, DURATION + 0.5, fade_in=0.30, fade_out=0.0)
    if env <= 0.001:
        return
    # Gentle closing fade on the final 0.35s for a clean tail
    tail_env = 1.0 - ease_in_out(clamp01((t - (DURATION - 0.35)) / 0.35)) * 0.12
    eff = env * tail_env
    lt = max(0.0, t - T_ACT5_START)

    render_cta_orbit(canvas, lt, eff)

    overlay = Image.new("RGBA", (WIDTH, HEIGHT), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    # Minimal structural outer editorial frame
    frame_a = eff * ease_out_expo(clamp01(lt / 0.5))
    draw.rounded_rectangle(
        (MARGIN_X, 64, WIDTH - MARGIN_X, HEIGHT - 64),
        radius=20,
        outline=rgba_with_alpha(RULE, 0.55 * frame_a),
        width=1,
    )

    e1 = ease_out_expo(clamp01(lt / 0.58))
    e2 = ease_out_expo(clamp01((lt - 0.14) / 0.60))
    e3 = ease_out_expo(clamp01((lt - 0.28) / 0.62))
    e4 = ease_out_expo(clamp01((lt - 0.42) / 0.60))

    f_eye = load_font("mono", "bold", 22)
    f_word = load_font("serif", "bold", 118)
    f_sub = load_font("sans", "regular", 34)
    f_cta = load_font("mono", "bold", 40)
    f_foot = load_font("mono", "regular", 19)

    cy_center = HEIGHT // 2 - 22
    draw_text_anchored(
        draw,
        (WIDTH / 2, cy_center - 196 + round((1.0 - e1) * 18)),
        "MIT-LICENSED  ·  RUNS LOCALLY",
        f_eye,
        rgba_with_alpha(TANGERINE, 0.96 * eff * e1),
        anchor="cc",
    )
    draw_text_anchored(
        draw,
        (WIDTH / 2, cy_center - 92 + round((1.0 - e1) * 26)),
        "Stillloom Video",
        f_word,
        rgba_with_alpha(IVORY, eff * e1),
        anchor="cc",
    )
    draw_text_anchored(
        draw,
        (WIDTH / 2, cy_center + 24 + round((1.0 - e2) * 20)),
        "The open-source video editing toolkit for your agent.",
        f_sub,
        rgba_with_alpha(IVORY_SOFT, 0.95 * eff * e2),
        anchor="cc",
    )

    # High-contrast warm ivory CTA plate with tangerine signal square
    cta_text = "github.com/stillloom/demo-video-toolkit"
    tw, th = text_size(draw, cta_text, f_cta)
    pill_w = tw + 116
    pill_h = 92
    pill_x0 = (WIDTH - pill_w) // 2
    pill_y0 = cy_center + 112 + round((1.0 - e3) * 24)
    a3 = eff * e3
    if a3 > 0.01:
        draw.rounded_rectangle(
            (pill_x0, pill_y0, pill_x0 + pill_w, pill_y0 + pill_h),
            radius=18,
            fill=rgba_with_alpha(IVORY, 0.98 * a3),
            outline=rgba_with_alpha(TANGERINE, 0.95 * a3),
            width=3,
        )
        # Tangerine signal marker inside left of CTA plate
        dot_y = pill_y0 + pill_h // 2
        draw.rounded_rectangle(
            (pill_x0 + 34, dot_y - 9, pill_x0 + 52, dot_y + 9),
            radius=4,
            fill=rgba_with_alpha(TANGERINE, a3),
        )
        draw_text_anchored(
            draw,
            (pill_x0 + 74, dot_y - 1),
            cta_text,
            f_cta,
            rgba_with_alpha(INK, a3),
            anchor="cl",
        )

    # Factual technical footer
    draw_text_anchored(
        draw,
        (WIDTH / 2, HEIGHT - 118 + round((1.0 - e4) * 14)),
        "PYTHON + FFMPEG   ·   LOCAL CLI & STDIO MCP   ·   MIT LICENSE",
        f_foot,
        rgba_with_alpha(SAGE, 0.92 * eff * e4),
        anchor="cc",
    )

    alpha_composite_inplace(canvas, overlay)


def alpha_composite_inplace(canvas_rgb: np.ndarray, overlay_rgba: Image.Image) -> None:
    arr = np.asarray(overlay_rgba, dtype=np.float32)
    a = arr[:, :, 3:4] * (1.0 / 255.0)
    blended = arr[:, :, :3] * a + canvas_rgb.astype(np.float32) * (1.0 - a)
    canvas_rgb[:] = np.clip(np.rint(blended), 0, 255).astype(np.uint8)


# ---------------------------------------------------------------------------
# Master film renderer
# ---------------------------------------------------------------------------

def build_film(
    output: Path,
    *,
    at: float | None = None,
    recapture: bool = False,
    keep_artifacts: Path | None = None,
) -> dict[str, Any]:
    if keep_artifacts is not None:
        keep_artifacts.mkdir(parents=True, exist_ok=True)
        temp_ctx = None
        work_dir = keep_artifacts
    else:
        temp_ctx = tempfile.TemporaryDirectory(prefix="stillloom-launch-")
        work_dir = Path(temp_ctx.name)

    try:
        assets = prepare_assets(work_dir, recapture=recapture)
        raw_clip = ClipReader(assets["raw_mp4"])
        wide_clip = ClipReader(assets["wide_mp4"])
        square_clip = ClipReader(assets["square_mp4"])
        vertical_clip = ClipReader(assets["vertical_mp4"])
        backdrop = studio_backdrop()
        manifest = assets["manifest"]

        def frame(index: int, seconds: float) -> np.ndarray:
            canvas = backdrop.copy()
            if seconds < T_ACT2_START:
                render_act1(canvas, seconds, wide_clip)
            elif seconds < T_ACT3_START:
                render_act2(canvas, seconds, raw_clip, wide_clip)
            elif seconds < T_ACT4_START:
                render_act3(canvas, seconds)
            elif seconds < T_ACT5_START:
                render_act4(canvas, seconds, wide_clip, square_clip, vertical_clip, manifest)
            else:
                render_act5(canvas, seconds)
            return canvas

        try:
            result = render_frames(
                frame,
                output,
                width=WIDTH,
                height=HEIGHT,
                fps=FPS,
                duration=DURATION,
                audio=None if at is not None else assets["score_wav"],
                at=at,
                codec="libx264",
                pixel_format="yuv420p",
                codec_options={"crf": "16", "preset": "medium"},
                matte=INK,
            )
        finally:
            raw_clip.close()
            wide_clip.close()
            square_clip.close()
            vertical_clip.close()

        return {
            **result,
            "score": {
                "recipe": str(SCORE_RECIPE),
                "peak": assets["mix"]["peak"],
                "clippedSamples": assets["mix"]["clippedSamples"],
            },
            "delivery_variants": [
                {"profile": v["profile"], "width": v["width"], "height": v["height"]}
                for v in manifest["variants"]
            ],
        }
    finally:
        if temp_ctx is not None:
            temp_ctx.cleanup()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("-o", "--output", type=Path, default=DEFAULT_OUTPUT, help="Output MP4 (or PNG with --at)")
    ap.add_argument("--at", type=float, help="Render a single preview PNG at this timestamp (seconds)")
    ap.add_argument(
        "--recapture",
        action="store_true",
        help="Re-record examples/weekly-summary.capture.json using Playwright before rendering",
    )
    ap.add_argument("--keep-artifacts", type=Path, help="Optional directory to keep intermediate clips and manifest")
    args = ap.parse_args(argv)
    summary = build_film(
        args.output,
        at=args.at,
        recapture=args.recapture,
        keep_artifacts=args.keep_artifacts,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
