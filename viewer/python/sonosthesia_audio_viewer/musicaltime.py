"""Position readout in musical time, and what the reader answers "now"."""
from __future__ import annotations

from typing import Optional

import numpy as np

from .document import CONTINUOUS, SEGMENT, XasData

NOW_STREAMS = (("section", "structure.sections"), ("role", "structure.roles"),
               ("phrase", "structure.phrases"), ("key", "harmony.key"),
               ("chord", "harmony.chords"), ("bar", "bar.bars"), ("feel", "beat.feel"),
               ("pattern", "drums.patterns"), ("line", "vocals.lines"))


def clock_text(seconds: float) -> str:
    seconds = max(0.0, float(seconds))
    minutes = int(seconds // 60)
    return f"{minutes:02d}:{seconds - 60 * minutes:06.3f}"


class Metre:
    """Bar, beat and pulse at a time, from `bar.bars`, `beat.beats` and
    `pulse.pulses`; the tempo from `pulse.tempo`."""

    def __init__(self, xas: Optional[XasData]):
        self.xas = xas
        get = (lambda name: xas.get(name)) if xas is not None else (lambda name: None)
        bars, beats, pulses = get("bar.bars"), get("beat.beats"), get("pulse.pulses")
        self.bars = bars.track if bars is not None and len(bars.track) else None
        self.beats = beats.track if beats is not None and len(beats.track) else None
        self.pulses = pulses.track if pulses is not None and len(pulses.track) else None
        self.has_tempo = get("pulse.tempo") is not None

    @property
    def available(self) -> bool:
        return self.bars is not None

    @property
    def bar_times(self) -> np.ndarray:
        return self.bars.start if self.bars is not None else np.zeros(0)

    @property
    def beat_times(self) -> np.ndarray:
        return self.beats.start if self.beats is not None else np.zeros(0)

    def bar_number(self, index: int) -> int:
        numbers = self.bars.attributes.get("number")
        return int(round(float(numbers[index]))) if numbers is not None else index + 1

    def at(self, t: float):
        """(bar, beat, pulse), each from 1, or None before the first bar or
        without a metre map. Beat and pulse are None when the file does not
        have them."""
        if self.bars is None:
            return None
        eps = 1e-6
        k = int(np.searchsorted(self.bars.start, t + eps, side="right")) - 1
        if k < 0:
            return None
        bar_start = float(self.bars.start[k])
        beat = pulse = None
        since = bar_start
        if self.beats is not None:
            j = int(np.searchsorted(self.beats.start, t + eps, side="right")) - 1
            first = int(np.searchsorted(self.beats.start, bar_start - eps, side="left"))
            if j >= first:
                beat = j - first + 1
                since = float(self.beats.start[j])
        if self.pulses is not None:
            a = int(np.searchsorted(self.pulses.start, since - eps, side="left"))
            z = int(np.searchsorted(self.pulses.start, t + eps, side="right"))
            if z > a:
                pulse = z - a
        return self.bar_number(k), beat, pulse

    def text(self, t: float) -> str:
        found = self.at(t)
        if found is None:
            return ""
        return ".".join(str(part) for part in found if part is not None)

    def tempo(self, t: float) -> Optional[float]:
        if not self.has_tempo:
            return None
        return float(self.xas.reader.sample("pulse.tempo", t))


def now(xas: XasData, t: float) -> list:
    """(name, text) for the segment streams at a time, as the reader
    answers, and the layers present."""
    rows = []
    reader = xas.reader
    for title, name in NOW_STREAMS:
        signal = xas.get(name)
        if signal is None or signal.kind != SEGMENT or len(signal.track) == 0:
            continue
        try:
            record = reader.segment_at(name, t)
        except (ValueError, IndexError):
            record = None
        if record is None:
            rows.append((title, ""))
            continue
        label = record["label"] if isinstance(record["label"], str) else ""
        if name == "bar.bars" and "number" in record:
            label = f"{record['number']:.0f}  {label}".strip()
        elif name == "structure.phrases" and "index" in record:
            label = f"{record['index'] + 1:.0f}  ({record['progress']:.0%})"
        elif not label:
            label = f"{record['index'] + 1}"
        rows.append((title, label))
    gates = [name for name, signal in xas.signals.items()
             if name.endswith(".active") and signal.kind == CONTINUOUS]
    active = [name[:-len(".active")] for name in gates if float(reader.sample(name, t)) >= 0.5]
    if gates:
        rows.append(("layers", ", ".join(active) if active else "none"))
    return rows
