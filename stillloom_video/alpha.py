"""Recover straight-alpha pixels from two renders of a semi-transparent scene."""

import numpy as np

from .compositor import Compositor


class AlphaCompositor:
    def __init__(self, project, width, height):
        def matte(color):
            canvas = {**project["canvas"], "background": [color, color]}
            return Compositor({**project, "canvas": canvas}, width, height)
        self.black = matte("#000000")
        self.white = matte("#ffffff")

    def frame(self, source, time):
        # For source-over blending, white - black = 255 * (1 - alpha).
        # Both renders use precisely the same geometry, including the drop shadow.
        black = self.black.frame(source, time).astype(np.float32)
        white = self.white.frame(source, time)
        alpha = np.clip(255 - (white - black).mean(axis=2), 0, 255)
        color = black * (255 / np.maximum(alpha, 1))[:, :, None]
        return np.dstack((np.clip(color, 0, 255).round().astype(np.uint8),
                          alpha.round().astype(np.uint8)))
