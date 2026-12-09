"""Arrangement: which stems are playing, and where they come in and drop out.

Two time scales. `<stem>.active` follows the sound itself: it is 1 while
the stem is audible, with only the gaps between notes or hits bridged.
Presence is the arrangement view: a stem that rests for less than a couple
of bars has not left. Layer changes and the layer count come from
presence."""
from __future__ import annotations

import numpy as np

from ..registry import Analyser
from ..tracks import Component, ContinuousTrack, EventTrack, Metadata
from .metre import get_map

LABELS = ["in", "out"]


def gate(loudness: np.ndarray, threshold: float, hysteresis: float = 6.0) -> np.ndarray:
    """True from a frame above the threshold until the level falls below
    threshold - hysteresis."""
    on = loudness > threshold
    hold = loudness > threshold - hysteresis
    # the state at each frame is that of the last frame that decided it
    decided = on | ~hold
    index = np.where(decided, np.arange(len(on)), -1)
    np.maximum.accumulate(index, out=index)
    return np.where(index >= 0, on[np.maximum(index, 0)], False)


def runs(mask: np.ndarray) -> list:
    """[(first frame, frame after the last)] of the True stretches."""
    padded = np.concatenate([[False], mask, [False]])
    edges = np.flatnonzero(padded[1:] != padded[:-1])
    return list(zip(edges[::2].tolist(), edges[1::2].tolist()))


def close_gaps(mask: np.ndarray, frames: int) -> np.ndarray:
    """Fill False stretches shorter than `frames` that lie between True ones."""
    out = mask.copy()
    found = runs(mask)
    for (_, a), (b, _) in zip(found[:-1], found[1:]):
        if b - a < frames:
            out[a:b] = True
    return out


def drop_short(mask: np.ndarray, frames: int) -> np.ndarray:
    out = mask.copy()
    for a, b in runs(mask):
        if b - a < frames:
            out[a:b] = False
    return out


def threshold_of(loudness: np.ndarray, span: float, floor: float):
    """Level above which a stem counts as sounding, or None for a stem that
    is silent throughout."""
    top = float(np.percentile(loudness, 95)) if len(loudness) else floor
    return None if top <= floor else max(top - span, floor)


class Layers(Analyser):
    name = "layers.activity"
    version = "1"
    provides = "layers"
    requires = ("features",)
    optional = ("metre",)
    uses_stems = True
    defaults = {"span": 30.0, "floor": -55.0, "bridge_pulses": 2.0, "absent_bars": 2.0,
                "present_bars": 1.0}

    def run(self, ctx):
        names = ctx.stem_names
        if not names:
            return []
        p = ctx._params
        m = get_map(ctx) if ctx.has("metre") else None
        pulse = float(np.median(np.diff(m.pulses))) if m is not None and len(m.pulses) > 1 else 0.5
        bar = float(np.median(np.diff(m.bar_times()))) if m is not None and m.bars > 0 else 2.0
        bridge = int(round(np.clip(p["bridge_pulses"] * pulse, 0.5, 2.0) / ctx.period))
        absent = int(round(np.clip(p["absent_bars"] * bar, 2.0, 8.0) / ctx.period))
        present = int(round(np.clip(p["present_bars"] * bar, 1.0, 4.0) / ctx.period))

        active, presence = [], []
        for name in names:
            _, loud = ctx.component(f"{name}.loudness")
            thr = threshold_of(loud, p["span"], p["floor"])
            if thr is None:
                a = np.zeros(ctx.frames, dtype=bool)
            else:
                a = close_gaps(gate(loud, thr), bridge)
            active.append(a)
            presence.append(drop_short(close_gaps(a, absent), present))
        count = np.sum(presence, axis=0).astype(np.float64)

        signals = [(Component(f"{n}.active", "", "uint8", interpolation="step", range=[0.0, 1.0],
                              live="latency"), a.astype(np.float64)) for n, a in zip(names, active)]
        signals.append((Component("layers.count", "stems", "uint8", interpolation="step",
                                  range=[0.0, float(len(names))], live="no"), count))
        tracks = [ContinuousTrack.from_signals("layers.activity", ctx.period, signals)]

        start, channel, label, gap, after = [], [], [], [], []
        for ci, pres in enumerate(presence):
            found = runs(pres)
            for k, (a, b) in enumerate(found):
                before = a - (found[k - 1][1] if k else 0)
                until = (found[k + 1][0] if k + 1 < len(found) else ctx.frames) - b
                if a > 0:                           # in from the first frame is not an entrance
                    start.append(a * ctx.period)
                    channel.append(ci)
                    label.append(0)
                    gap.append(before * ctx.period)
                    after.append(count[a])
                if b < ctx.frames:
                    start.append(b * ctx.period)
                    channel.append(ci)
                    label.append(1)
                    gap.append(until * ctx.period)
                    after.append(count[b])
        tracks.append(EventTrack("layers.changes", start, None, channel, label,
                                 attributes={"count": after, "gap": gap}, channels=list(names),
                                 labels=LABELS, live="no"))
        share = {n: round(float(pr.mean()), 3) for n, pr in zip(names, presence)}
        tracks.append(Metadata("layers", {"layers": {"present": share}}))
        return tracks
