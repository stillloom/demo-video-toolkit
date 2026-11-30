"""Original browser-window and device bezels for flat screen recordings."""

import cv2
import numpy as np


class Window:
    def __init__(self, style, available, source, cover, aspect=None):
        # Insets as fractions of the source window's shortest edge. Each frame
        # keeps its original proportions when the entire card scales or rotates.
        inset = {"plain": (0, 0, 0, 0), "browser": (.004, .072, .004, .004),
                 "device": (.027, .045, .027, .045)}[style]
        aw, ah = available
        sw, sh = source
        if cover and aspect:
            aw, ah = min(aw, ah * aspect), min(ah, aw / aspect)
        if cover:
            # Scale based on the output viewport; reserve chrome from this budget.
            unit = min(aw, ah)
            width, height = round(aw), round(ah)
        else:
            unit = min(sw, sh)
            scale = min(aw / (sw + unit * (inset[0] + inset[2])),
                        ah / (sh + unit * (inset[1] + inset[3])))
            width = round((sw + unit * (inset[0] + inset[2])) * scale)
            height = round((sh + unit * (inset[1] + inset[3])) * scale)
            unit *= scale
        self.width, self.height = max(1, width), max(1, height)
        left, top, right, bottom = (round(i * unit) for i in inset)
        self.x = min(left, self.width - 1)
        self.y = min(top, self.height - 1)
        self.content_width = max(1, self.width - self.x - right)
        self.content_height = max(1, self.height - self.y - bottom)
        self.chrome = None
        if style == "plain":
            return
        color = (229, 231, 235) if style == "browser" else (39, 37, 36)
        self.chrome = np.full((self.height, self.width, 3), color, np.uint8)
        if style == "browser" and top >= 6:
            r = max(1, round(top * .12))
            for i, dot in enumerate(((103, 105, 226), (64, 189, 230), (128, 172, 88))):
                cv2.circle(self.chrome, (top // 2 + i * r * 3, top // 2), r, dot, -1, cv2.LINE_AA)
            cv2.line(self.chrome, (0, top - 1), (self.width - 1, top - 1), (200, 202, 207))
        elif style == "device" and top >= 4:
            cv2.circle(self.chrome, (self.width // 2, top // 2), max(1, round(top * .14)),
                       (64, 62, 57), -1, cv2.LINE_AA)

    def surround(self, image):
        if self.chrome is None:
            return image
        window = self.chrome.copy()
        window[self.y:self.y + self.content_height, self.x:self.x + self.content_width] = image
        return window
