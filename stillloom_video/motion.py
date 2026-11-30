"""Motion curves for programmatic video, sampled with the project's frame clock."""

from bisect import bisect_right
import math


def cubic_bezier(progress, x1, y1, x2, y2):
    """Evaluate a CSS cubic-bezier at elapsed progress, including overshooting y controls."""
    if not all(math.isfinite(x) for x in (progress, x1, x2, y1, y2)) or not (0 <= x1 <= 1 and 0 <= x2 <= 1):
        raise ValueError("Bezier timing needs finite parameters and x controls in [0, 1]")
    if progress <= 0:
        return 0.
    if progress >= 1:
        return 1.

    def curve(t, a, b):
        return 3 * (1-t)**2 * t * a + 3 * (1-t) * t*t * b + t**3

    low, high = 0., 1.
    for _ in range(32):
        t = (low + high) * .5
        if curve(t, x1, x2) < progress:
            low = t
        else:
            high = t
    return curve((low + high) * .5, y1, y2)


def spring(seconds, *, mass=1., stiffness=150., damping=18., velocity=0.):
    """Unit step response starting at 0, approaching 1, with velocity in units/second."""
    if (not all(math.isfinite(x) for x in (seconds, mass, stiffness, damping, velocity))
            or mass <= 0 or stiffness <= 0 or damping < 0):
        raise ValueError("spring requires positive mass/stiffness and nonnegative damping")
    t = max(0., seconds)
    omega = math.sqrt(stiffness / mass)
    decay = damping / (2 * mass)
    delta = decay**2 - omega**2
    if abs(delta) <= 1e-8 * omega**2:
        return 1 - math.exp(-decay*t) * (1 + (decay - velocity)*t)
    if delta < 0:
        freq = math.sqrt(-delta)
        return 1 - math.exp(-decay*t) * (math.cos(freq*t) + (decay-velocity)/freq * math.sin(freq*t))
    root = math.sqrt(delta)
    slow, fast = -stiffness / (mass * (decay + root)), -decay - root
    weight = (-velocity - fast) / (slow - fast)
    return 1 - weight * math.exp(slow*t) - (1-weight) * math.exp(fast*t)


def interpolate(time, times, values, ease=None):
    """Interpolate scalar keys; an optional easing function maps local progress to weight."""
    if not times or len(times) != len(values) or any(a >= b for a, b in zip(times, times[1:])):
        raise ValueError("supply matching values and strictly increasing key times")
    index = bisect_right(times, time)
    if index == 0 or index == len(times):
        return values[0] if index == 0 else values[-1]
    left = index - 1
    progress = (time - times[left]) / (times[index] - times[left])
    weight = ease(progress) if ease else progress
    return values[left] + (values[index] - values[left]) * weight
