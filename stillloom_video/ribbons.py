"""Texture an open strip between two sampled curves in canvas pixels."""

import cv2
import numpy as np


def draw_ribbon(
    canvas: np.ndarray,
    texture: np.ndarray,
    top: np.ndarray,
    bottom: np.ndarray,
    *,
    shade=None,
) -> None:
    """Paint a straight RGB texture along two rails, in place, in station order.

    Each pair of stations spans an equal fraction of the texture width.
    Either rail may cross the other. Later sections paint over earlier ones.
    Optional shade is a linear brightness multiplier at each station.
    """
    for name, image in (("canvas", canvas), ("texture", texture)):
        if (
            not isinstance(image, np.ndarray)
            or image.dtype != np.uint8
            or image.ndim != 3
            or image.shape[2] != 3
            or min(image.shape[:2]) < 1
        ):
            raise ValueError(f"{name} must be a nonempty uint8 RGB image")
    if not canvas.flags.writeable:
        raise ValueError("canvas must be writable")
    rails = np.asarray((top, bottom), dtype=np.float32)
    if (
        rails.ndim != 3
        or rails.shape[2] != 2
        or rails.shape[1] < 2
        or not np.isfinite(rails).all()
        or np.max(np.abs(rails)) > 1e6
    ):
        raise ValueError(
            "top and bottom must be matching finite N by 2 arrays within +/- 1,000,000 pixels"
        )
    n = rails.shape[1]
    if shade is not None:
        light = np.asarray(shade, dtype=np.float32)
        if (
            light.shape != (n,)
            or not np.isfinite(light).all()
            or np.any((light < 0) | (light > 2))
        ):
            raise ValueError(
                "shade must have one finite multiplier in [0, 2] per station"
            )
    height, width = canvas.shape[:2]
    low = np.maximum(0, np.floor(rails.min(axis=(0, 1))).astype(int) - 1)
    high = np.minimum([width, height], np.ceil(rails.max(axis=(0, 1))).astype(int) + 2)
    rw, rh = high - low
    if min(rw, rh) <= 0:
        return
    # Work on a single clipped patch. Supersample only coverage. Bilinear
    # texture reads stay at the canvas resolution and internal joins share a mask.
    rails = rails - low.astype(np.float32)
    coverage = np.zeros((rh * 2, rw * 2), np.uint8)
    color = np.zeros((rh, rw, 3), np.uint8)
    if min(texture.shape[:2]) == 1:
        texture = cv2.resize(
            texture, (max(2, texture.shape[1]), max(2, texture.shape[0]))
        )
    th, tw = texture.shape[:2]
    if shade is not None and not np.all(light == 1):
        weights = np.interp(np.linspace(0, n - 1, tw), np.arange(n), light)
        texture = np.uint8(np.clip(texture * weights[None, :, None], 0, 255))
    stops = np.linspace(0, tw - 1, n, dtype=np.float32)
    for i in range(n - 1):
        quad = np.float32([rails[0, i], rails[0, i + 1], rails[1, i + 1], rails[1, i]])
        src = np.float32(
            [
                [stops[i], 0],
                [stops[i + 1], 0],
                [stops[i + 1], th - 1],
                [stops[i], th - 1],
            ]
        )
        convex = cv2.isContourConvex(quad)
        # Twisted or pinched quads use two affine facets. They remain
        # defined when a perspective matrix through all four corners is singular.
        facets = (slice(None),) if convex else ([0, 1, 2], [0, 2, 3])
        for indices in facets:
            poly = quad[indices]
            if abs(cv2.contourArea(poly)) < 1e-5:
                continue
            bounds = np.maximum(0, np.floor(poly.min(axis=0)).astype(int) - 1)
            end = np.minimum([rw, rh], np.ceil(poly.max(axis=0)).astype(int) + 2)
            pw, ph = end - bounds
            if min(pw, ph) <= 0:
                continue
            xy = poly - bounds.astype(np.float32)
            if convex:
                matrix = cv2.getPerspectiveTransform(src, xy)
                pixels = cv2.warpPerspective(
                    texture, matrix, (pw, ph), borderMode=cv2.BORDER_REPLICATE
                )
            else:
                matrix = cv2.getAffineTransform(src[indices], xy)
                pixels = cv2.warpAffine(
                    texture, matrix, (pw, ph), borderMode=cv2.BORDER_REPLICATE
                )
            mask = np.zeros((ph, pw), np.uint8)
            cv2.fillConvexPoly(mask, np.int32(np.rint(xy * 16)), 255, cv2.LINE_AA, 4)
            x, y = bounds
            cv2.copyTo(pixels, mask, color[y : y + ph, x : x + pw])
            cv2.fillConvexPoly(
                coverage, np.int32(np.rint((poly * 2 + 0.5) * 16)), 255, cv2.LINE_8, 4
            )
    alpha = (
        cv2.resize(coverage, (rw, rh), interpolation=cv2.INTER_AREA).astype(np.float32)[
            :, :, None
        ]
        / 255
    )
    x, y = low
    roi = canvas[y : y + rh, x : x + rw]
    roi[:] = np.rint(roi * (1 - alpha) + color * alpha).astype(np.uint8)
