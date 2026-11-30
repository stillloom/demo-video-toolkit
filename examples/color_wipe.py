"""An editable duotone wipe for any input clip. See examples/color-wipe.recipe.json."""

from contextlib import contextmanager
from pathlib import Path

import numpy as np
from PIL import ImageColor

from stillloom_video.clips import concatenate, open_clip, solid


@contextmanager
def build(params):
    with open_clip(Path(params["source"])) as source:
        duration = min(float(params.get("duration", 3)), source.duration)
        take = source.trim(0, duration)
        dark = np.array(ImageColor.getrgb(params.get("shadow", "#122d48")), dtype=np.float32)
        light = np.array(ImageColor.getrgb(params.get("highlight", "#ffd098")), dtype=np.float32)
        def duotone(image, time):
            brightness = image[:, :, :3] @ np.array([.2126, .7152, .0722], dtype=np.float32) / 255
            image[:, :, :3] = np.rint(dark + brightness[:, :, None] * (light - dark)).astype(np.uint8)
            return image

        graded = take.transform(duotone)
        def reveal(image, time):
            edge = round(take.width * min(1, time / (duration * .8)))
            image[:, :edge] = take.frame_at(time)[:, :edge]
            return image

        divider = solid(max(2, take.width // 240), take.height, .8 * duration, "#f6aa72")
        wipe = graded.transform(reveal).overlay(divider, x=lambda t: take.width * t / (.8 * duration))
        sequence = concatenate([graded.trim(0, min(.5, duration)), wipe])
        config = {"width": sequence.width, "height": sequence.height, "fps": params.get("fps", 30),
                  "duration": sequence.duration}
        yield config, sequence
