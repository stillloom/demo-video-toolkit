"""Deterministic visual compositor for Stillloom demo videos.

Renders a single output frame given a validated project timeline, a BGR uint8
source video frame, and a timestamp in seconds.

Pipeline per frame (source-space effects stay glued to the video):
1. Evaluate active zoom viewport (clamped strictly inside [0, 1]^2) and sample
   the source frame into the resting card dimensions with sub-pixel accuracy.
2. Evaluate all active spotlights in normalized source coordinates mapped onto
   the card grid (supporting multiple simultaneous apertures with smooth
   outward feathering) and dim only the video card, keeping the canvas undimmed.
3. Composite the rounded, anti-aliased card with a modest two-lobe soft shadow
   onto the precomputed diagonal gradient background—either via the fast
   resting path or via 3D pinhole perspective projection during fly-in.
"""

from __future__ import annotations

import math
from typing import Any

import cv2
import numpy as np

from .pointer import SourceEffects
from .tracks import Track
from .window import Window

# Focal length as a multiple of max(canvas_w, canvas_h): ~55 mm lens feel,
# giving unmistakable perspective foreshortening while remaining strictly
# positive in depth even at the maximum 65-degree tilt.
_FOCAL_FACTOR = 1.8

# Modest two-lobe drop shadow parameters (fractions of min(canvas_w, canvas_h)).
_AMBIENT_DY = 0.018
_AMBIENT_SIGMA = 0.022
_AMBIENT_STRENGTH = 0.24

_CONTACT_DY = 0.005
_CONTACT_SIGMA = 0.007
_CONTACT_STRENGTH = 0.12

# Fly-in motion parameters.
_FLY_OFFSET_FACTOR = 0.52
_FLY_DEPTH_PULL = 0.18
_FLY_FADE_END = 0.16


def _parse_hex_bgr(color: str) -> tuple[float, float, float]:
    """Parse '#RRGGBB' or '#RGB' (with optional '#') into float BGR in 0..255."""
    raw = color.strip()
    if raw.startswith("#"):
        raw = raw[1:]
    if len(raw) == 3:
        r = int(raw[0] * 2, 16)
        g = int(raw[1] * 2, 16)
        b = int(raw[2] * 2, 16)
    elif len(raw) == 6:
        r = int(raw[0:2], 16)
        g = int(raw[2:4], 16)
        b = int(raw[4:6], 16)
    else:
        raise ValueError(f"Invalid hex color: {color!r}")
    return (float(b), float(g), float(r))


def _smoothstep(u: float) -> float:
    """C1 cubic smoothstep on [0, 1]."""
    if u <= 0.0:
        return 0.0
    if u >= 1.0:
        return 1.0
    return u * u * (3.0 - 2.0 * u)


def _smootherstep(u: float) -> float:
    """C2 quintic smootherstep on [0, 1] (zero velocity & acceleration at ends)."""
    if u <= 0.0:
        return 0.0
    if u >= 1.0:
        return 1.0
    return u * u * u * (u * (6.0 * u - 15.0) + 10.0)


def _window_envelope(time: float, start: float, end: float, ease: float) -> float:
    """Smooth [0, 1] envelope for an interval [start, end] with symmetric ease."""
    duration = end - start
    if duration <= 0.0:
        return 0.0
    eff_ease = min(max(0.0, ease), 0.5 * duration)
    if eff_ease <= 0.0:
        return 1.0 if (start <= time < end) else 0.0
    if time <= start or time >= end:
        return 0.0
    if time < start + eff_ease:
        return _smootherstep((time - start) / eff_ease)
    if time > end - eff_ease:
        return _smootherstep((end - time) / eff_ease)
    return 1.0


def _build_diagonal_gradient(
    width: int,
    height: int,
    bgr_tl: tuple[float, float, float],
    bgr_br: tuple[float, float, float],
) -> np.ndarray:
    """Build a smooth float32 (H, W, 3) diagonal gradient from top-left to bottom-right."""
    u = np.linspace(0.0, 1.0, width, dtype=np.float32) if width > 1 else np.zeros(1, dtype=np.float32)
    v = np.linspace(0.0, 1.0, height, dtype=np.float32) if height > 1 else np.zeros(1, dtype=np.float32)
    t = 0.5 * (u[None, :] + v[:, None])  # (H, W) in [0, 1]
    c0 = np.array(bgr_tl, dtype=np.float32).reshape(1, 1, 3)
    c1 = np.array(bgr_br, dtype=np.float32).reshape(1, 1, 3)
    return c0 + (c1 - c0) * t[:, :, None]


def _build_rounded_alpha(width: int, height: int, radius: float) -> np.ndarray:
    """Exact analytical anti-aliased rounded-rectangle alpha mask (float32, HxW)."""
    r = min(max(0.0, float(radius)), 0.5 * width, 0.5 * height)
    if r <= 0.0:
        return np.ones((height, width), dtype=np.float32)
    hw = 0.5 * width
    hh = 0.5 * height
    px = np.abs((np.arange(width, dtype=np.float32) + 0.5) - hw) - (hw - r)
    py = np.abs((np.arange(height, dtype=np.float32) + 0.5) - hh) - (hh - r)
    qx = np.maximum(px, 0.0)
    qy = np.maximum(py, 0.0)
    outside = np.sqrt(qy[:, None] * qy[:, None] + qx[None, :] * qx[None, :])
    inside = np.minimum(np.maximum(py[:, None], px[None, :]), 0.0)
    sd = outside + inside - r
    return np.clip(0.5 - sd, 0.0, 1.0).astype(np.float32, copy=False)


def _blur_shifted_lobe(
    alpha: np.ndarray,
    dy: float,
    sigma: float,
    downsample: int,
) -> np.ndarray:
    """Shift an HxW alpha mask downward by dy and Gaussian-blur by sigma."""
    h, w = alpha.shape
    if downsample > 1 and w >= downsample * 4 and h >= downsample * 4:
        sw = max(2, int(round(w / downsample)))
        sh = max(2, int(round(h / downsample)))
        scale_x = sw / w
        scale_y = sh / h
        small = cv2.resize(alpha, (sw, sh), interpolation=cv2.INTER_AREA)
        shift_m = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, dy * scale_y]], dtype=np.float32)
        shifted = cv2.warpAffine(
            small,
            shift_m,
            (sw, sh),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0.0,
        )
        sig_x = max(0.1, sigma * scale_x)
        sig_y = max(0.1, sigma * scale_y)
        blurred = cv2.GaussianBlur(
            shifted,
            (0, 0),
            sigmaX=sig_x,
            sigmaY=sig_y,
            borderType=cv2.BORDER_CONSTANT,
        )
        return cv2.resize(blurred, (w, h), interpolation=cv2.INTER_LINEAR)

    shift_m = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, dy]], dtype=np.float32)
    shifted = cv2.warpAffine(
        alpha,
        shift_m,
        (w, h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0.0,
    )
    if sigma <= 0.1:
        return shifted
    return cv2.GaussianBlur(
        shifted,
        (0, 0),
        sigmaX=sigma,
        sigmaY=sigma,
        borderType=cv2.BORDER_CONSTANT,
    )


def _compute_shadow_alpha(
    alpha: np.ndarray,
    min_dim: float,
    elevation_extra: float = 0.0,
    opacity_scale: float = 1.0,
) -> np.ndarray:
    """Compute a modest two-lobe (ambient + contact) soft shadow alpha mask."""
    if opacity_scale <= 0.0:
        return np.zeros_like(alpha, dtype=np.float32)

    dy_scale = 1.0 + 0.5 * elevation_extra
    sigma_scale = 1.0 + 0.25 * elevation_extra
    attenuation = (1.0 - 0.15 * elevation_extra) * opacity_scale

    amb = _blur_shifted_lobe(
        alpha,
        dy=_AMBIENT_DY * min_dim * dy_scale,
        sigma=_AMBIENT_SIGMA * min_dim * sigma_scale,
        downsample=4,
    )
    con = _blur_shifted_lobe(
        alpha,
        dy=_CONTACT_DY * min_dim * dy_scale,
        sigma=_CONTACT_SIGMA * min_dim * sigma_scale,
        downsample=2,
    )
    amb_a = amb * (_AMBIENT_STRENGTH * attenuation)
    con_a = con * (_CONTACT_STRENGTH * attenuation)
    return np.clip(amb_a + con_a * (1.0 - amb_a), 0.0, 1.0)


class Compositor:
    """Stateless, deterministic single-frame compositor for Stillloom projects."""

    def __init__(self, project: dict[str, Any], source_width: int, source_height: int) -> None:
        if source_width <= 0 or source_height <= 0:
            raise ValueError("source_width and source_height must be positive integers")

        pose_fields = ("x", "y", "pitch", "yaw", "roll", "scale", "opacity")
        poses = [{"at": key["at"], "pose": [key[f] for f in pose_fields]}
                 for key in project.get("poses", [])]
        self._poses = Track(poses, "pose") if poses else None
        self._source_effects = SourceEffects(project)
        self._overlays = project.get("overlays", [])
        self.source_width = int(source_width)
        self.source_height = int(source_height)
        self._source_min_dim = float(min(self.source_width, self.source_height))

        canvas = project["canvas"]
        self.width = int(canvas["width"])
        self.height = int(canvas["height"])
        if self.width <= 0 or self.height <= 0:
            raise ValueError("canvas width and height must be positive integers")
        self.fps = float(canvas.get("fps", 30.0))

        padding = float(canvas.get("padding", 0.0))
        self._min_canvas_dim = float(min(self.width, self.height))
        self._max_canvas_dim = float(max(self.width, self.height))
        pad_px = max(0.0, padding) * self._min_canvas_dim

        avail_w = max(1.0, self.width - 2.0 * pad_px)
        avail_h = max(1.0, self.height - 2.0 * pad_px)
        self._window = Window(canvas.get("frame", "plain"), (avail_w, avail_h),
                              (source_width, source_height), canvas.get("fit") == "cover",
                              canvas.get("windowAspect"))
        self._card_w, self._card_h = self._window.width, self._window.height
        content_w, content_h = self._window.content_width, self._window.content_height
        card_ratio = content_w / content_h
        source_ratio = self.source_width / self.source_height
        self._viewport = ((min(1.0, card_ratio / source_ratio), min(1.0, source_ratio / card_ratio))
                          if canvas.get("fit") == "cover" else (1.0, 1.0))
        self._card_x = (self.width - self._card_w) // 2
        self._card_y = (self.height - self._card_h) // 2

        radius = float(canvas.get("radius", 0.0))
        self._radius = min(max(0.0, radius), 0.5 * self._card_w, 0.5 * self._card_h)

        background = canvas["background"]
        bgr_tl = _parse_hex_bgr(background[0])
        bgr_br = _parse_hex_bgr(background[1])

        # Precompute diagonal gradient background.
        bg_f32 = _build_diagonal_gradient(self.width, self.height, bgr_tl, bgr_br)
        self._bg_u8 = np.clip(np.rint(bg_f32), 0.0, 255.0).astype(np.uint8)
        self._black_canvas_u8 = np.zeros((self.height, self.width, 3), dtype=np.uint8)
        self._black_card_u8 = np.zeros((content_h, content_w, 3), dtype=np.uint8)

        # Precompute rounded card alpha mask.
        self._card_alpha = _build_rounded_alpha(self._card_w, self._card_h, self._radius)
        self._card_inv_alpha = 1.0 - self._card_alpha

        # Precompute resting background with shadow baked in (fast path for all resting frames).
        full_rest_alpha = np.zeros((self.height, self.width), dtype=np.float32)
        full_rest_alpha[
            self._card_y : self._card_y + self._card_h,
            self._card_x : self._card_x + self._card_w,
        ] = self._card_alpha
        rest_shadow = _compute_shadow_alpha(full_rest_alpha, self._min_canvas_dim)
        resting_bg_f32 = bg_f32 * (1.0 - rest_shadow[:, :, None])
        self._resting_bg_u8 = np.clip(np.rint(resting_bg_f32), 0.0, 255.0).astype(np.uint8)
        self._resting_roi_bg_u8 = self._resting_bg_u8[
            self._card_y : self._card_y + self._card_h,
            self._card_x : self._card_x + self._card_w,
        ].copy()
        resting_roi_bg_f32 = resting_bg_f32[
            self._card_y : self._card_y + self._card_h,
            self._card_x : self._card_x + self._card_w,
        ]

        # Precompute corner patches for ultra-fast resting compositing when corners don't overlap.
        corner_sz = int(math.ceil(self._radius)) + 1 if self._radius > 0.0 else 0
        self._use_corner_blend = (
            corner_sz > 0 and 2 * corner_sz < self._card_w and 2 * corner_sz < self._card_h
        )
        self._corner_sz = corner_sz
        self._corner_slices: list[tuple[slice, slice, np.ndarray, np.ndarray]] = []
        if self._use_corner_blend:
            c = corner_sz
            cw, ch = self._card_w, self._card_h
            for ys, xs in (
                (slice(0, c), slice(0, c)),
                (slice(0, c), slice(cw - c, cw)),
                (slice(ch - c, ch), slice(0, c)),
                (slice(ch - c, ch), slice(cw - c, cw)),
            ):
                a_patch = self._card_alpha[ys, xs, None]
                bg_patch = resting_roi_bg_f32[ys, xs] * (1.0 - a_patch)
                self._corner_slices.append((ys, xs, a_patch, bg_patch))

        # Precompute perspective source corners in OpenCV pixel-center coordinates.
        self._src_quad = np.array(
            [
                [-0.5, -0.5],
                [self._card_w - 0.5, -0.5],
                [self._card_w - 0.5, self._card_h - 0.5],
                [-0.5, self._card_h - 0.5],
            ],
            dtype=np.float32,
        )
        self._focal = _FOCAL_FACTOR * self._max_canvas_dim

        # Precompute normalized 1D card pixel centers for fast spotlight evaluation.
        self._card_u_norm = (np.arange(content_w, dtype=np.float32) + 0.5) / content_w
        self._card_v_norm = (np.arange(content_h, dtype=np.float32) + 0.5) / content_h

        # Store immutable copies of timeline effects.
        fly_in = project.get("flyIn")
        if fly_in is not None:
            direction = str(fly_in.get("from", "left"))
            if direction not in ("left", "right", "bottom"):
                raise ValueError(f"Unsupported flyIn.from value: {direction!r}")
            self._fly_in: dict[str, Any] | None = {
                "start": float(fly_in.get("start", 0.0)),
                "duration": max(0.0, float(fly_in.get("duration", 0.0))),
                "from": direction,
                "tilt": max(0.0, min(65.0, float(fly_in.get("tilt", 0.0)))),
            }
        else:
            self._fly_in = None

        self._zooms: list[dict[str, Any]] = []
        for z in project.get("zooms") or ():
            center = z["center"]
            self._zooms.append(
                {
                    "start": float(z["start"]),
                    "end": float(z["end"]),
                    "scale": max(1.0, float(z["scale"])),
                    "center": Track([{"at": z["start"], "center": center},
                                     *z.get("keyframes", [])], "center"),
                    "ease": max(0.0, float(z.get("ease", 0.0))),
                }
            )

        self._spotlights: list[dict[str, Any]] = []
        for sp in project.get("spotlights") or ():
            self._spotlights.append(
                {
                    "start": float(sp["start"]),
                    "end": float(sp["end"]),
                    "rect": Track([{"at": sp["start"], "rect": sp["rect"]},
                                   *sp.get("keyframes", [])], "rect"),
                    "dim": max(0.0, min(1.0, float(sp["dim"]))),
                    "feather_px": max(0.0, float(sp.get("feather", 0.0))) * self._source_min_dim,
                    "ease": max(0.0, float(sp.get("ease", 0.0))),
                }
            )

    def _active_crop(self, time: float) -> tuple[float, float, float, float, float]:
        """Return (x0, y0, x1, y1, eff_scale) in normalized [0, 1] source coordinates."""
        base_w, base_h = self._viewport
        resting = ((1 - base_w) / 2, (1 - base_h) / 2,
                   (1 + base_w) / 2, (1 + base_h) / 2, 1.0)
        for zoom in self._zooms:
            if not zoom["start"] <= time < zoom["end"]:
                continue
            progress = _window_envelope(time, zoom["start"], zoom["end"], zoom["ease"])
            scale = zoom["scale"] ** progress
            target_scale = zoom["scale"]
            # Interpolate center and crop together, staying within the source even at the edges.
            travel = ((1 - 1 / scale) / (1 - 1 / target_scale)
                      if target_scale > 1 else progress)
            bounds = []
            for extent, center in zip((base_w, base_h), zoom["center"].sample(time)):
                half = extent / (2 * target_scale)
                target = max(half, min(1 - half, center))
                midpoint = 0.5 + (target - 0.5) * travel
                bounds.append((midpoint - extent / (2 * scale), midpoint + extent / (2 * scale)))
            return bounds[0][0], bounds[1][0], bounds[0][1], bounds[1][1], scale
        return resting

    def _sample_card(
        self,
        image: np.ndarray,
        crop: tuple[float, float, float, float, float],
    ) -> np.ndarray:
        """Sample the zoomed source region into (card_h, card_w, 3) uint8 BGR."""
        x0, y0, x1, y1, eff_scale = crop
        cw, ch = self._window.content_width, self._window.content_height
        sw, sh = self.source_width, self.source_height

        # Fast path: no zoom active.
        if self._viewport == (1.0, 1.0) and eff_scale <= 1.0 + 1e-7:
            if sw == cw and sh == ch:
                return image.copy()
            interp = cv2.INTER_AREA if (sw > cw or sh > ch) else cv2.INTER_CUBIC
            return cv2.resize(image, (cw, ch), interpolation=interp)

        # Sub-pixel continuous affine crop-and-scale (eliminates integer-slice jitter).
        crop_w_px = (x1 - x0) * sw
        crop_h_px = (y1 - y0) * sh
        src_img = image
        pyr_scale = 1.0

        # Pre-downsample via Gaussian pyramid when downscaling more than 2x to
        # prevent aliasing on high-resolution UI text.
        while crop_w_px * pyr_scale > 2.0 * cw and crop_h_px * pyr_scale > 2.0 * ch:
            if src_img.shape[1] < 4 or src_img.shape[0] < 4:
                break
            src_img = cv2.pyrDown(src_img)
            pyr_scale = src_img.shape[1] / float(sw)

        sx = (crop_w_px * (src_img.shape[1] / float(sw))) / float(cw)
        sy = (crop_h_px * (src_img.shape[0] / float(sh))) / float(ch)
        tx = x0 * src_img.shape[1] + 0.5 * sx - 0.5
        ty = y0 * src_img.shape[0] + 0.5 * sy - 0.5

        inv_m = np.array([[sx, 0.0, tx], [0.0, sy, ty]], dtype=np.float32)
        interp = cv2.INTER_CUBIC if (sx < 1.0 or sy < 1.0) else cv2.INTER_LINEAR
        return cv2.warpAffine(
            src_img,
            inv_m,
            (cw, ch),
            flags=interp | cv2.WARP_INVERSE_MAP,
            borderMode=cv2.BORDER_REPLICATE,
        )

    def _apply_spotlights(
        self,
        card: np.ndarray,
        crop: tuple[float, float, float, float, float],
        time: float,
    ) -> np.ndarray:
        """Apply all active spotlights in normalized source coordinates onto the card."""
        if not self._spotlights:
            return card

        active: list[tuple[dict[str, Any], float]] = []
        max_env = 0.0
        max_dim = 0.0
        for sp in self._spotlights:
            if sp["dim"] <= 0.0:
                continue
            env = _window_envelope(time, sp["start"], sp["end"], sp["ease"])
            if env <= 0.0:
                continue
            active.append((sp, env))
            if env > max_env:
                max_env = env
            eff_dim = sp["dim"] * env
            if eff_dim > max_dim:
                max_dim = eff_dim

        if not active or max_dim <= 0.0:
            return card

        x0, y0, x1, y1, _ = crop
        x0_px = x0 * self.source_width
        y0_px = y0 * self.source_height
        crop_w_px = (x1 - x0) * self.source_width
        crop_h_px = (y1 - y0) * self.source_height

        # Exact source-pixel coordinates for each column and row of the card.
        px = x0_px + self._card_u_norm * crop_w_px  # (card_w,)
        py = y0_px + self._card_v_norm * crop_h_px  # (card_h,)
        px_per_out = 0.5 * (crop_w_px / self._window.content_width + crop_h_px / self._window.content_height)

        openness: np.ndarray | None = None
        inv_max_env = 1.0 / max_env

        for sp, env in active:
            x, y, w, h = sp["rect"].sample(time)
            qx = np.maximum(np.maximum(x * self.source_width - px, 0.0),
                            px - (x + w) * self.source_width)
            qy = np.maximum(np.maximum(y * self.source_height - py, 0.0),
                            py - (y + h) * self.source_height)
            dist = np.sqrt(qy[:, None] * qy[:, None] + qx[None, :] * qx[None, :])

            eff_feather = max(sp["feather_px"], px_per_out)
            t = np.clip(dist * (1.0 / eff_feather), 0.0, 1.0)
            # Outward smoothstep: 1.0 everywhere inside rect, smoothly 1 -> 0 over feather.
            ap = 1.0 - t * t * (3.0 - 2.0 * t)

            hole_weight = env * inv_max_env
            if hole_weight < 1.0:
                ap *= hole_weight

            if openness is None:
                openness = ap
            else:
                np.maximum(openness, ap, out=openness)

        assert openness is not None
        dim_map = max_dim * (1.0 - openness)
        brightness = 1.0 - dim_map
        return cv2.blendLinear(card, self._black_card_u8, brightness, dim_map)

    def _composite_resting(self, card: np.ndarray) -> np.ndarray:
        """Fast composite of a resting rounded card over the precomputed shadowed canvas."""
        out = self._resting_bg_u8.copy()
        y0, x0 = self._card_y, self._card_x
        y1, x1 = y0 + self._card_h, x0 + self._card_w

        if self._radius <= 0.0:
            out[y0:y1, x0:x1] = card
            return out

        if self._use_corner_blend:
            out[y0:y1, x0:x1] = card
            roi = out[y0:y1, x0:x1]
            for ys, xs, a_patch, bg_patch in self._corner_slices:
                blended = card[ys, xs].astype(np.float32) * a_patch + bg_patch
                roi[ys, xs] = np.clip(blended + 0.5, 0.0, 255.0).astype(np.uint8)
            return out

        out[y0:y1, x0:x1] = cv2.blendLinear(
            card,
            self._resting_roi_bg_u8,
            self._card_alpha,
            self._card_inv_alpha,
        )
        return out

    def _fly_in_quad(self, rem_pos: float, rem_rot: float) -> np.ndarray:
        """Project the 4 card corners through a 3D pinhole camera for the fly-in pose."""
        assert self._fly_in is not None
        direction = self._fly_in["from"]
        angle = math.radians(self._fly_in["tilt"] * rem_rot)
        cos_a = math.cos(angle)
        sin_a = math.sin(angle)

        hw = 0.5 * self._card_w
        hh = 0.5 * self._card_h
        cx_c = self._card_x + hw
        cy_c = self._card_y + hh
        f = self._focal
        tz = _FLY_DEPTH_PULL * f * rem_pos

        if direction == "left":
            tx = -_FLY_OFFSET_FACTOR * self.width * rem_pos
            ty = 0.0
        elif direction == "right":
            tx = _FLY_OFFSET_FACTOR * self.width * rem_pos
            ty = 0.0
        else:  # 'bottom'
            tx = 0.0
            ty = _FLY_OFFSET_FACTOR * self.height * rem_pos

        corners = ((-hw, -hh), (hw, -hh), (hw, hh), (-hw, hh))
        dst = np.empty((4, 2), dtype=np.float32)
        for i, (x, y) in enumerate(corners):
            if direction == "left":
                x1 = x * cos_a + tx
                y1 = y + ty
                z1 = x * sin_a + tz
            elif direction == "right":
                x1 = x * cos_a + tx
                y1 = y + ty
                z1 = -x * sin_a + tz
            else:  # 'bottom'
                x1 = x + tx
                y1 = y * cos_a + ty
                z1 = -y * sin_a + tz

            proj = f / (f + z1)
            # Match OpenCV pixel-center coordinates (-0.5 shift relative to corner coords).
            dst[i, 0] = cx_c + x1 * proj - 0.5
            dst[i, 1] = cy_c + y1 * proj - 0.5
        return dst

    def _pose_quad(self, quad, pose):
        dx, dy, pitch, yaw, roll, scale, _ = pose
        # Rotate a flat screen in local space, project once, then place it on the canvas.
        center = np.array((self._card_x + (self._card_w - 1) / 2,
                           self._card_y + (self._card_h - 1) / 2))
        x, y = (quad - center).T
        pitch, yaw, roll = map(math.radians, (pitch, yaw, roll))
        y1, z1 = y * math.cos(pitch), y * math.sin(pitch)
        x2 = x * math.cos(yaw) + z1 * math.sin(yaw)
        z2 = -x * math.sin(yaw) + z1 * math.cos(yaw)
        project = scale * self._focal / (self._focal + z2)
        u = (math.cos(roll) * x2 - math.sin(roll) * y1) * project
        v = (math.sin(roll) * x2 + math.cos(roll) * y1) * project
        return (np.column_stack((u, v)) + center + [dx * self.width, dy * self.height]).astype(np.float32)

    def _composite_projected(self, card, dst_quad, elevation, opacity):
        homography = cv2.getPerspectiveTransform(self._src_quad, dst_quad)

        # Warp unmasked RGB with BORDER_REPLICATE so anti-aliased boundaries never
        # mix with black (zero dark fringing on rounded corners and tilted edges).
        warped_rgb = cv2.warpPerspective(
            card,
            homography,
            (self.width, self.height),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )
        warped_alpha = cv2.warpPerspective(
            self._card_alpha,
            homography,
            (self.width, self.height),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0.0,
        )
        np.clip(warped_alpha, 0.0, 1.0, out=warped_alpha)

        shadow = _compute_shadow_alpha(
            warped_alpha,
            self._min_canvas_dim,
            elevation_extra=elevation,
            opacity_scale=opacity,
        )
        canvas = cv2.blendLinear(
            self._bg_u8,
            self._black_canvas_u8,
            1.0 - shadow,
            shadow,
        )

        eff_alpha = warped_alpha * opacity if opacity < 1.0 else warped_alpha
        return cv2.blendLinear(warped_rgb, canvas, eff_alpha, 1.0 - eff_alpha)

    def frame(self, image: np.ndarray, time: float) -> np.ndarray:
        """Render a single deterministic BGR uint8 output frame at the given timestamp."""
        if not isinstance(image, np.ndarray) or image.ndim != 3 or image.shape[2] != 3:
            raise ValueError("image must be a 3-channel (H, W, 3) BGR ndarray")
        if image.shape[0] != self.source_height or image.shape[1] != self.source_width:
            raise ValueError(
                f"image shape {image.shape[:2]} does not match "
                f"({self.source_height}, {self.source_width})"
            )
        if image.dtype != np.uint8:
            image = np.clip(image, 0, 255).astype(np.uint8)

        t = float(time)
        if self._overlays:
            from .overlays import draw_canvas, draw_source

            image = draw_source(image, self._overlays, t)
            return draw_canvas(self._frame_card(self._source_effects.draw(image, t), t), self._overlays, t)
        return self._frame_card(self._source_effects.draw(image, t), t)

    def _frame_card(self, image: np.ndarray, t: float) -> np.ndarray:
        # Evaluate fly-in state first: if before flyIn.start, skip sampling entirely.
        fly_u: float | None = None
        if self._fly_in is not None:
            start = self._fly_in["start"]
            duration = self._fly_in["duration"]
            if duration <= 0.0:
                if t < start:
                    return self._bg_u8.copy()
            else:
                if t <= start:
                    return self._bg_u8.copy()
                if t < start + duration:
                    fly_u = (t - start) / duration

        crop = self._active_crop(t)
        card = self._sample_card(image, crop)
        card = self._window.surround(self._apply_spotlights(card, crop, t))

        if fly_u is None and self._poses is None:
            return self._composite_resting(card)
        elevation, opacity = 0.0, 1.0
        if fly_u is not None:
            elevation = (1.0 - fly_u) ** 2.6
            opacity = _smoothstep(fly_u / _FLY_FADE_END)
            quad = self._fly_in_quad(elevation, (1.0 - fly_u) ** 2)
        else:
            quad = self._src_quad + np.float32([self._card_x, self._card_y])
        if self._poses:
            pose = self._poses.sample(t)
            quad = self._pose_quad(quad, pose)
            opacity *= pose[-1]
        return self._composite_projected(card, quad, elevation, opacity)
