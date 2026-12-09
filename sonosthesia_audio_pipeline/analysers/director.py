"""Layer 6: detections that need the whole track. Accents (onsets ranked
over the track), climaxes (the largest sustained rises in loudness) and
tension. Nothing here is a response: there is no smoothing constant and no
envelope, only facts that a live analysis could not know."""
from __future__ import annotations

import numpy as np

from .. import bake
from ..registry import Analyser
from ..tracks import Component, ContinuousTrack, EventTrack, Metadata
from .metre import get_map

# share of the onsets at each accent level, from 1 up to 4; level 5 is a count
SHARES = (0.30, 0.25, 0.10, 0.03)
BOUNDARY = 0.05         # s: an onset this close to a section or phrase start is on it


def accent_scores(strength, weight, at_section, at_phrase, at_drop) -> np.ndarray:
    """How much each onset matters: its strength, raised by its metrical
    weight and by landing on the start of a phrase, a section or a drop."""
    return (np.clip(strength, 0.0, 2.0) * (1.0 + 0.5 * np.asarray(weight))
            + 0.5 * at_phrase + 1.0 * at_section + 1.0 * at_drop)


def accent_levels(scores: np.ndarray, duration: float) -> np.ndarray:
    """Level 0 to 5 by rank. Level 5 is a handful per track (one per 30 s,
    at least 4); the levels below take fixed shares of the onsets."""
    n = len(scores)
    levels = np.zeros(n)
    if n == 0:
        return levels
    order = np.argsort(-scores, kind="stable")
    top = int(min(n, max(4, round(duration / 30.0))))
    counts = [top] + [int(round(s * n)) for s in reversed(SHARES)]
    at = 0
    for level, count in zip((5, 4, 3, 2, 1), counts):
        levels[order[at:at + count]] = level
        at += count
    return levels


def find_climaxes(bar_loud: np.ndarray, before: int = 8, after: int = 4, most: int = 3,
                  least: float = 3.0, apart: int = 8) -> list:
    """[(bar, rise in dB)], largest first: bar lines where the `after` bars
    that follow are louder than the `before` bars that precede by the most.
    A rise counts when it is at least `least` dB and is sustained."""
    n = len(bar_loud)
    power = 10.0 ** (np.asarray(bar_loud) / 10.0)

    def level(a, z):
        return 10.0 * np.log10(max(float(power[a:z].mean()), 1e-12))
    cands = []
    for b in range(2, n - after + 1):
        rise = level(b, b + after) - level(max(0, b - before), b)
        if rise >= least:
            cands.append((rise, b))
    chosen = []
    for rise, b in sorted(cands, reverse=True):
        if len(chosen) < most and all(abs(b - c) >= apart for c, _ in chosen):
            chosen.append((b, float(rise)))
    return chosen


def normalise(values: np.ndarray, silent: np.ndarray) -> np.ndarray:
    """0..1 between the 1st and 99th percentile of the sounding frames."""
    body = values[~silent]
    if body.size == 0:
        return np.zeros(len(values))
    lo, hi = np.percentile(body, [1.0, 99.0])
    out = np.clip((values - lo) / max(hi - lo, 1e-9), 0.0, 1.0)
    return np.where(silent, 0.0, out)


class Director(Analyser):
    name = "director.rank"
    version = "1"
    provides = "director"
    requires = ("features", "onsets")
    optional = ("metre", "structure", "harmony")

    def run(self, ctx):
        duration = ctx.duration
        m = get_map(ctx) if ctx.has("metre") else None
        tracks = []

        # accents
        struck = ctx.events("mix.onsets")
        full = struck.select(struck.channel == 0)
        t = full.start
        weight = bake.metrical_position(m, t)[0] if m is not None and len(t) else np.zeros(len(t))

        def near(name):
            ev = ctx.events(name)
            if ev is None or len(ev) == 0 or len(t) == 0:
                return np.zeros(len(t))
            return (np.abs(t[:, None] - ev.start[None, :]).min(axis=1) <= BOUNDARY).astype(float)
        on_section, on_phrase, on_drop = near("structure.sections"), near("structure.phrases"), \
            near("structure.drops")
        scores = accent_scores(full.attributes["strength"], weight, on_section, on_phrase, on_drop)
        tracks.append(EventTrack(
            "director.accents", t, full.duration,
            attributes={"level": accent_levels(scores, duration), "score": scores,
                        "strength": full.attributes["strength"]},
            live="no"))

        # climaxes, on the bar grid where there is one, else on two-second steps
        _, loud = ctx.component("mix.loudness")
        bars = next((x for x in ctx.tracks("structure") if x.name == "structure.bars"), None)
        if bars is not None and m is not None:
            bar_loud = np.array(bars.values["loudness"])
            first = int(bars.values["first"])
            line_t = np.clip(m.bar_times(), 0.0, duration)[first:first + len(bar_loud) + 1]
        else:
            step = max(1, int(round(2.0 / ctx.period)))
            edges = np.arange(0, ctx.frames + step, step).clip(max=ctx.frames)
            edges = edges[np.concatenate([[True], np.diff(edges) > 0])]
            bar_loud = np.array([10 * np.log10(np.mean(10 ** (loud[a:z] / 10))) for a, z in
                                 zip(edges[:-1], edges[1:])])
            line_t = edges * ctx.period
        found = find_climaxes(bar_loud)
        tracks.append(EventTrack(
            "director.climaxes", [float(line_t[b]) for b, _ in found],
            attributes={"rank": np.arange(1, len(found) + 1), "rise": [r for _, r in found]},
            live="no"))

        # tension: brightness and roughness, and harmonic tension where there is harmony
        silent = loud <= -69.0
        parts = [normalise(ctx.component("mix.brightness")[1], silent),
                 normalise(ctx.component("mix.roughness")[1], silent)]
        names = ["brightness", "roughness"]
        _, harmonic = ctx.component("harmony.tension")
        if harmonic is not None:
            track, _ = ctx.component("harmony.tension")
            from .. import ops
            parts.append(np.where(silent, 0.0, ops.sample(harmonic, track.start, track.period,
                                                           ctx.frame_times)))
            names.append("harmony")
        tracks.append(ContinuousTrack.from_signals("director.tension", ctx.period, [
            (Component("director.tension", "", "uint8", range=[0.0, 1.0], live="no"),
             np.mean(parts, axis=0))]))
        tracks.append(Metadata("director", {"director": {
            "accents": {str(k): int((accent_levels(scores, duration) == k).sum()) for k in range(6)},
            "climaxes": len(found), "tension": names}}))
        return tracks
