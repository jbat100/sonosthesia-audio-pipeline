"""Minimum and maximum levels of the waveform.

Level k holds the lowest and the highest sample of each block of
`BASE * FACTOR**k` samples, over all channels. A view asks for the range it
shows and gets the coarsest level that still has a block per pixel, so
drawing costs the same whatever the zoom.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

BASE = 16
FACTOR = 4
SMALLEST = 256          # stop adding levels below this many blocks


def _blocks(lo: np.ndarray, hi: np.ndarray, size: int):
    """Minimum and maximum over blocks of `size`; the last block may be short."""
    n = len(lo)
    whole = n // size
    out_lo = lo[:whole * size].reshape(whole, size).min(axis=1)
    out_hi = hi[:whole * size].reshape(whole, size).max(axis=1)
    if whole * size < n:
        out_lo = np.append(out_lo, lo[whole * size:].min())
        out_hi = np.append(out_hi, hi[whole * size:].max())
    return out_lo.astype(np.float32), out_hi.astype(np.float32)


@dataclass
class Pyramid:
    samples: int
    sample_rate: int
    sizes: list = field(default_factory=list)       # block size of each level, in samples
    lows: list = field(default_factory=list)
    highs: list = field(default_factory=list)
    raw: np.ndarray = None                           # [samples, channels], for the closest zoom

    def level_for(self, samples_per_pixel: float) -> int:
        """Index of the coarsest level with at least one block per pixel,
        or -1 when the samples themselves are wanted."""
        chosen = -1
        for i, size in enumerate(self.sizes):
            if size <= samples_per_pixel:
                chosen = i
        return chosen

    def query(self, first: int, last: int, pixels: int):
        """(times, low, high) for samples first..last drawn on `pixels`
        pixels. Times are in seconds, at the middle of each block."""
        first = max(0, int(first))
        last = min(self.samples, int(last))
        if last <= first or self.raw is None:
            empty = np.zeros(0, dtype=np.float32)
            return empty, empty, empty
        level = self.level_for((last - first) / max(1, pixels))
        if level < 0:
            part = self.raw[first:last]
            times = np.arange(first, last) / self.sample_rate
            return times, part.min(axis=1), part.max(axis=1)
        size = self.sizes[level]
        a, z = first // size, -(-last // size)
        times = (np.arange(a, z) + 0.5) * size / self.sample_rate
        return times, self.lows[level][a:z], self.highs[level][a:z]

    def envelope(self, points: int):
        """(times, low, high) of the whole track on about `points` points."""
        return self.query(0, self.samples, points)


def build(samples: np.ndarray, sample_rate: int) -> Pyramid:
    """`samples` is [samples, channels], as the engine plays it."""
    n = samples.shape[0]
    pyramid = Pyramid(n, int(sample_rate), raw=samples)
    if n == 0:
        return pyramid
    lo, hi = samples.min(axis=1), samples.max(axis=1)
    lo, hi = _blocks(lo, hi, BASE)
    size = BASE
    while True:
        pyramid.sizes.append(size)
        pyramid.lows.append(lo)
        pyramid.highs.append(hi)
        if len(lo) // FACTOR < SMALLEST:
            break
        lo, hi = _blocks(lo, hi, FACTOR)
        size *= FACTOR
    return pyramid
