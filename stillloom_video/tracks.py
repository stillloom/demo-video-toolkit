"""Interpolate normalized camera and annotation tracks on the source clock."""

from bisect import bisect_right


class Track:
    def __init__(self, keys, field):
        self.times = [key["at"] for key in keys]
        self.values = [tuple(key[field]) for key in keys]

    def sample(self, time):
        index = bisect_right(self.times, time)
        if index == 0:
            return self.values[0]
        if index == len(self.times):
            return self.values[-1]
        start, end = self.times[index - 1:index + 1]
        u = (time - start) / (end - start)
        weight = u * u * (3 - 2 * u)
        return tuple(a + (b - a) * weight
                     for a, b in zip(self.values[index - 1], self.values[index]))
