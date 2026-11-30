"""Compose, inspect and render local video from code."""

from .clips import Clip, concatenate, open_clip, solid
from .frames import render_frames

__all__ = ["Clip", "concatenate", "open_clip", "render_frames", "solid"]
