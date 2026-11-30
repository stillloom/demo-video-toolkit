"""Delivery canvas sizes, shared by editable shots and finished movies."""

from math import gcd


PROFILES = {
    "instagram-reels": (1080, 1920),
    "tiktok": (1080, 1920),
    "youtube-shorts": (1080, 1920),
    "youtube-horizontal": (1920, 1080),
    "square": (1080, 1080),
    "instagram-feed": (1080, 1350),
    "instagram-story": (1080, 1920),
    "youtube-4k": (3840, 2160),
    "ultrawide": (2560, 1080),
    "landscape": (1280, 720),
    "portrait": (720, 1280),
}
DEFAULT_TARGETS = ("instagram-reels", "tiktok", "youtube-shorts", "youtube-horizontal", "square")


def profiles() -> dict:
    """List delivery canvases and the targets included in a default batch."""
    items = {}
    for name, (w, h) in PROFILES.items():
        divisor = gcd(w, h)
        items[name] = {"width": w, "height": h, "aspect": f"{w // divisor}:{h // divisor}"}
    return {"profiles": items, "default_targets": list(DEFAULT_TARGETS)}


def resolve_size(profile: str | None, width: int | None = None,
                 height: int | None = None) -> tuple[int, int]:
    """Choose an even-pixel canvas, preserving profile aspect for single-axis overrides."""
    if profile is not None and profile not in PROFILES:
        raise ValueError(f"unknown delivery profile {profile!r}; use the profiles command")
    if profile is None and (width is None or height is None):
        raise ValueError("a custom canvas requires both width and height")
    for name, value in (("width", width), ("height", height)):
        if value is not None and (type(value) is not int or not 2 <= value <= 7680 or value % 2):
            raise ValueError(f"{name} must be an even integer from 2 to 7680")
    if profile is not None:
        w, h = PROFILES[profile]
        if width is None and height is None:
            return w, h
        if width is None:
            width = max(2, 2 * round(height * w / (2 * h)))
        if height is None:
            height = max(2, 2 * round(width * h / (2 * w)))
    if width > 7680 or height > 7680:
        raise ValueError("derived canvas dimensions exceed 7680 pixels")
    return width, height
