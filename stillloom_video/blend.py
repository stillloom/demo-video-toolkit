"""Blend transformed premultiplied RGB (0..255) and alpha (0..1) layers."""

import numpy as np


MODES = ("normal", "multiply", "screen", "overlay", "darken", "lighten", "difference", "exclusion", "add")


def blend_over(dst, src, mode="normal"):
    src_a = src[:, :, 3:4]
    result = src + dst * (1 - src_a)
    if mode == "normal":
        return result

    # In the overlap both straight colors have weight src_alpha * dst_alpha.
    # Working with the weighted colors avoids dividing by transparent pixels.
    dst_a = dst[:, :, 3:4]
    s = src[:, :, :3] * dst_a
    d = dst[:, :, :3] * src_a
    product = src[:, :, :3] * dst[:, :, :3] / 255
    if mode == "multiply":
        overlap = product
    elif mode == "screen":
        overlap = s + d - product
    elif mode == "overlay":
        overlap = np.where(dst[:, :, :3] <= 127.5 * dst_a, 2 * product,
                           2 * (s + d - product) - 255 * src_a * dst_a)
    elif mode == "darken":
        overlap = np.minimum(s, d)
    elif mode == "lighten":
        overlap = np.maximum(s, d)
    elif mode == "difference":
        overlap = np.abs(s - d)
    elif mode == "exclusion":
        overlap = s + d - 2 * product
    elif mode == "add":
        overlap = np.minimum(s + d, 255 * src_a * dst_a)
    else:
        raise ValueError(f"unknown blend mode {mode!r}")
    result[:, :, :3] += overlap - s
    return result
