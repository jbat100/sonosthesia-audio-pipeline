"""The audible position, from the timing of the audio callback.

The sample being heard is not the one the callback last wrote: a block
reaches the loudspeaker some time after it is handed over. The callback
records, for each block, the index of its first sample and the time at
which the device says that sample will be heard. Between blocks the
position is extended with the clock of the stream.
"""
from __future__ import annotations

from typing import Callable


class Clock:
    """`now` returns the time of the stream, on the clock the callback's
    times are given in. `offset_ms` is a correction for a device that
    reports its latency wrongly: positive when the sound comes later than
    the device says, which moves the playhead back."""

    def __init__(self, sample_rate: float, now: Callable[[], float], offset_ms: float = 0.0):
        self.sample_rate = float(sample_rate)
        self.now = now
        self.offset_ms = float(offset_ms)
        self._mark = None           # (first sample of the block, its time at the device, floor)

    def mark(self, sample: float, dac_time: float, floor: float) -> None:
        """Called by the audio callback for each block it writes while
        playing. `floor` is the sample at which this run of playback began
        (the start, or the target of the last seek): nothing before it is
        heard in this run, so the position never shows less."""
        self._mark = (sample, dac_time, floor)       # one assignment: safe to read from any thread

    def reset(self) -> None:
        self._mark = None

    def audible(self, fallback: float) -> float:
        """The sample being heard now, or `fallback` when nothing has been
        played yet."""
        mark = self._mark
        if mark is None:
            return fallback
        sample, dac_time, floor = mark
        elapsed = self.now() - dac_time - self.offset_ms / 1000.0
        return max(floor, sample + elapsed * self.sample_rate)
