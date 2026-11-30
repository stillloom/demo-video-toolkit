"""Synthetic pointer tracks and local magnifiers in source coordinates."""

from bisect import bisect_right

import cv2
import numpy as np

from .tracks import Track


class SourceEffects:
    def __init__(self, project):
        self.cursor = project.get("cursor")
        if self.cursor:
            keys = self.cursor["keyframes"]
            self.path = Track(keys, "point")
            self.clicks = [key["at"] for key in keys if key.get("click")]
        self.loupes = project.get("loupes", [])

    def draw(self, source, time):
        cursor = self.cursor and self.cursor["start"] <= time < self.cursor["end"]
        loupes = [cue for cue in self.loupes if cue["start"] <= time < cue["end"]]
        if not (cursor or loupes):
            return source
        frame = source.copy()
        height, width = frame.shape[:2]
        for cue in loupes:
            center = (cue["center"][0] * (width - 1), cue["center"][1] * (height - 1))
            radius = max(2, round(cue["radius"] * min(height, width)))
            _draw_loupe(frame, source, center, radius, cue["scale"])
        if cursor:
            x, y = self.path.sample(time)
            point = round(x * (width - 1)), round(y * (height - 1))
            size = max(6, self.cursor["size"] * min(height, width))
            pos = bisect_right(self.clicks, time)
            if pos and time - self.clicks[pos - 1] < .4:
                phase = (time - self.clicks[pos - 1]) / .4
                x0, y0 = self.path.sample(self.clicks[pos - 1])
                origin = round(x0 * (width - 1)), round(y0 * (height - 1))
                cv2.circle(frame, origin, round(size * (.25 + .8 * phase)), (230, 185, 55),
                           max(1, round(size * .09 * (1 - phase))), cv2.LINE_AA)
            polygon = np.array([(0, 0), (.14, .95), (.37, .70), (.55, 1), (.70, .91),
                                (.51, .60), (.84, .55)]) * size + point
            polygon = np.rint(polygon).astype(np.int32)
            cv2.fillPoly(frame, [polygon], (38, 32, 30), cv2.LINE_AA)
            cv2.polylines(frame, [polygon], True, (250, 250, 250), max(1, round(size * .065)),
                          cv2.LINE_AA)
        return frame


def _draw_loupe(frame, source, center, radius, scale):
    cx, cy = center
    h, w = source.shape[:2]
    x0, y0 = max(0, int(cx) - radius - 2), max(0, int(cy) - radius - 2)
    x1, y1 = min(w, int(cx) + radius + 3), min(h, int(cy) + radius + 3)
    y, x = np.mgrid[y0:y1, x0:x1].astype(np.float32)
    patch = cv2.remap(source, cx + (x - cx) / scale, cy + (y - cy) / scale,
                      cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    alpha = np.clip(radius + .5 - np.hypot(x - cx, y - cy), 0, 1)[:, :, None]
    roi = frame[y0:y1, x0:x1]
    roi[:] = np.rint(roi * (1 - alpha) + patch * alpha).astype(np.uint8)
    cv2.circle(frame, (round(cx), round(cy)), radius, (245, 245, 245), 2, cv2.LINE_AA)
