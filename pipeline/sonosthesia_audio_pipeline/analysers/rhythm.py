"""Layer 2: what the drums do bar by bar. Patterns, fills, density,
syncopation and feel, from drum hits laid on the metre map."""
from __future__ import annotations

import numpy as np

from ..registry import Analyser
from ..tracks import Component, ContinuousTrack, EventTrack, Metadata, SEGMENT
from . import drums
from .metre import SLOW, get_map

ROWS = 4                                   # kick, snare, hat or cymbal, tom
ROW_OF = {drums.KICK: 0, drums.SNARE: 1, drums.HAT: 2, drums.CYMBAL: 2, drums.TOM: 3}
ROW_WEIGHT = np.array([1.0, 1.0, 0.25, 1.0])
SAME = 0.8                                 # similarity at which two bars share a pattern
PRESENT = 0.25                             # velocity from which a cell counts as played
FEELS = ["normal", "half-time", "double-time", "quarter-time", "quadruple-time"]
RATIOS = {"normal": 1.0, "half-time": 0.5, "double-time": 2.0, "quarter-time": 0.25,
          "quadruple-time": 4.0}


def cells_per_pulse(m) -> int:
    period = float(np.median(np.diff(m.pulses))) if len(m.pulses) > 1 else 0.5
    return 4 if period >= 0.3 else 2


def bar_grids(m, times, classes, velocity, sub: int) -> list:
    """One array [ROWS, pulses * sub] per bar: the strongest hit of each
    kind in each cell."""
    first = int(m.bar_lines[0])
    starts = (np.asarray(m.bar_lines) - first) * sub
    grids = [np.zeros((ROWS, int(n) * sub)) for n in np.diff(m.bar_lines)]
    if len(times) == 0:
        return grids
    cell = np.rint(m.position("pulse", times) * sub).astype(np.int64)
    bar = np.searchsorted(starts, cell, side="right") - 1
    for c, b, cls, v in zip(cell, bar, classes, velocity):
        if 0 <= b < len(grids) and int(cls) in ROW_OF:
            g = grids[b]
            g[ROW_OF[int(cls)], c - starts[b]] = max(g[ROW_OF[int(cls)], c - starts[b]], v)
    return grids


def similarity(a: np.ndarray, b: np.ndarray) -> float:
    if a.shape != b.shape:
        return 0.0
    x, y = (a * ROW_WEIGHT[:, None]).ravel(), (b * ROW_WEIGHT[:, None]).ravel()
    den = float(np.linalg.norm(x) * np.linalg.norm(y))
    return float(x @ y / den) if den > 0 else 0.0


def cluster(grids: list, same: float = SAME):
    """Pattern index per bar (-1 for a bar without drums) and the mean grid
    of each pattern. Bars join the most similar pattern seen so far."""
    centroids, members, labels = [], [], []
    for g in grids:
        if g.max() < PRESENT:
            labels.append(-1)
            continue
        scores = [similarity(g, c) for c in centroids]
        k = int(np.argmax(scores)) if scores else -1
        if k < 0 or scores[k] < same:
            centroids.append(g.copy())
            members.append(1)
            k = len(centroids) - 1
        else:
            centroids[k] = (centroids[k] * members[k] + g) / (members[k] + 1)
            members[k] += 1
        labels.append(k)
    return np.array(labels, dtype=np.int64), centroids


def pattern_name(k: int) -> str:
    if k < 0:
        return "none"
    name = ""
    k += 1
    while k:
        k, r = divmod(k - 1, 26)
        name = chr(65 + r) + name
    return name


def density(g: np.ndarray) -> float:
    """Share of the cells of a bar in which a drum is struck."""
    return float((g.max(axis=0) >= PRESENT).mean()) if g.size else 0.0


def cell_ranks(grouping, sub: int) -> np.ndarray:
    """Metrical rank of each cell of a bar: 4 bar line, 3 beat, 2 pulse,
    1 half pulse, 0 below."""
    pulses = int(sum(grouping))
    rank = np.zeros(pulses * sub)
    rank[sub // 2::sub] = 1
    rank[::sub] = 2
    rank[(np.cumsum([0] + list(grouping))[:-1]) * sub] = 3
    rank[0] = 4
    return rank


def syncopation(g: np.ndarray, grouping, sub: int, next_downbeat: bool) -> float:
    """Share of the kick, snare and tom strokes of a bar (by velocity) that
    fall on a weak position with nothing on the stronger position that
    follows. `next_downbeat` says whether the next bar starts with a stroke."""
    v = g[[0, 1, 3]].max(axis=0)
    rank = cell_ranks(grouping, sub)
    total = float(v[v >= PRESENT].sum())
    if total <= 0:
        return 0.0
    off = 0.0
    for c in np.flatnonzero(v >= PRESENT):
        later = np.flatnonzero(rank[c + 1:] > rank[c])
        if len(later):
            resolved = v[c + 1 + later[0]] >= PRESENT
        else:
            resolved = next_downbeat or rank[c] >= 4
        if not resolved:
            off += v[c]
    return off / total


def bar_feel(g: np.ndarray, sub: int):
    """normal, half-time or double-time from where the snare falls in a
    bar, or None when the bar does not say."""
    cells = g.shape[1]
    snare = np.where(g[1] >= PRESENT, g[1], 0.0)
    total = float(snare.sum())
    if total <= 0 or cells % 8:
        return None
    eighth = cells // 8
    at = lambda ks: float(sum(snare[k * eighth] for k in ks))       # noqa: E731
    normal, half, double = at((2, 6)), at((4,)), at((1, 3, 5, 7))
    if double >= 0.5 * total and sum(snare[k * eighth] > 0 for k in (1, 3, 5, 7)) >= 3:
        return "double-time"
    if half >= 0.5 * total and normal < 0.3 * half:
        return "half-time"
    if normal >= 0.5 * total:
        return "normal"
    return None


def smooth_labels(labels: list, least: int = 2, default="normal") -> list:
    """Fill the gaps with what came before, and absorb runs shorter than
    `least` into the run before them."""
    out, last = [], None
    for x in labels:
        last = x if x is not None else last
        out.append(last)
    first = next((x for x in out if x is not None), default)
    out = [first if x is None else x for x in out]
    i = 0
    while i < len(out):
        j = i
        while j < len(out) and out[j] == out[i]:
            j += 1
        if j - i < least and i > 0:
            out[i:j] = [out[i - 1]] * (j - i)
        i = j
    return out


def find_fills(grids, labels, centroids, sub: int) -> list:
    """[(bar, first pulse of the fill, strength)]: bars that leave an
    established pattern for one bar with more snare and tom strokes."""
    found = []
    for b, g in enumerate(grids):
        if labels[b] < 0 or b < 2:
            continue
        before = [labels[k] for k in range(max(0, b - 4), b) if labels[k] >= 0
                  and grids[k].shape == g.shape]
        if len(before) < 2:
            continue
        usual = max(set(before), key=before.count)
        if before.count(usual) < 2 or usual == labels[b]:
            continue
        near = [labels[k] for k in range(max(0, b - 4), min(len(grids), b + 5)) if k != b]
        if labels[b] in near:
            continue                               # it comes back: a pattern, not a fill
        ref = centroids[usual]
        if ref.shape != g.shape:
            continue
        sim = similarity(g, ref)
        busy = int((g[[1, 3]] >= PRESENT).sum()) - int((ref[[1, 3]] >= PRESENT).sum())
        if sim >= SAME or busy < 2:
            continue
        differs = np.flatnonzero(np.abs(g[[0, 1, 3]] - ref[[0, 1, 3]]).max(axis=0) >= PRESENT)
        pulse = int(differs[0] // sub) if len(differs) else 0
        found.append((b, pulse, 1.0 - sim))
    return found


def pattern_runs(labels, wild=(), periods=(1, 2, 4)) -> list:
    """[(first bar, bar after the last, period in bars)]: the longest
    stretches in which the bars repeat with a period of one, two or four
    bars. Bars in `wild` (fills) match anything."""
    n = len(labels)
    wild = set(wild)

    def same(i, j):
        return labels[i] == labels[j] or i in wild or j in wild
    out, b = [], 0
    while b < n:
        best = (b + 1, 1)
        for period in periods:
            if b + period > n or b in wild:
                continue
            if period > 1 and len(set(labels[b:b + period])) == 1:
                continue                           # that is a shorter period
            e = b + period
            while e < n and same(e, e - period):
                e += 1
            if period > 1 and e - b < 2 * period:
                continue
            if e > best[0]:
                best = (e, period)
        out.append((b, best[0], best[1]))
        b = best[0]
    return out


class Rhythm(Analyser):
    name = "rhythm.patterns"
    version = "3"
    provides = "rhythm"
    requires = ("metre",)
    optional = ("drums",)

    def run(self, ctx):
        m = get_map(ctx)
        if m is None or m.bars == 0:
            return []
        hits = ctx.events("drums.hits")
        bar_t = m.bar_times()
        duration = ctx.duration
        tracks = []
        feel = [None] * m.bars
        if hits is not None and len(hits):
            sub = cells_per_pulse(m)
            grids = bar_grids(m, hits.start, hits.label, hits.attributes["velocity"], sub)
            labels, centroids = cluster(grids)
            dens = np.array([density(g) for g in grids])
            sync = np.array([syncopation(g, m.groupings[b], sub,
                                         b + 1 < m.bars and grids[b + 1][[0, 1, 3], 0].max() >= PRESENT)
                             for b, g in enumerate(grids)])
            fills = find_fills(grids, labels, centroids, sub)
            fill_bars = {b for b, _, _ in fills}
            # pattern segments: stretches of bars that repeat; a fill does not break one
            start, dur, lab, attrs = [], [], [], {"bars": [], "period": [], "density": [],
                                                  "syncopation": []}
            names = ["none"]
            for b, e, period in pattern_runs(labels.tolist(), fill_bars):
                a, z = max(bar_t[b], 0.0), min(bar_t[e], duration)
                if z - a <= 1e-3:
                    continue
                name = "".join(pattern_name(int(k)) if k >= 0 else "-" for k in labels[b:b + period])
                name = "none" if set(name) == {"-"} else name
                if name not in names:
                    names.append(name)
                start.append(a)
                dur.append(z - a)
                lab.append(names.index(name))
                attrs["bars"].append(e - b)
                attrs["period"].append(period)
                attrs["density"].append(float(dens[b:e].mean()))
                attrs["syncopation"].append(float(sync[b:e].mean()))
            tracks.append(EventTrack("drums.patterns", start, dur, None, lab, attributes=attrs,
                                     labels=names, semantics=SEGMENT, source=hits.source, live="no"))
            fs = [float(m.pulses[m.bar_lines[b] + p]) for b, p, _ in fills]
            tracks.append(EventTrack(
                "drums.fills", fs, [float(bar_t[b + 1]) - s for (b, _, _), s in zip(fills, fs)],
                attributes={"strength": [s for _, _, s in fills],
                            "bar": [float(m.bar_numbers[b]) for b, _, _ in fills]},
                semantics=SEGMENT, source=hits.source, live="no"))
            slow_t = ctx.frame_times[::SLOW]
            index = np.clip(np.searchsorted(bar_t, slow_t, side="right") - 1, 0, m.bars - 1)
            tracks.append(ContinuousTrack.from_signals("drums.rhythm", ctx.period * SLOW, [
                (Component("drums.density", "", "uint8", interpolation="step", range=[0.0, 1.0],
                           live="no"), dens[index]),
                (Component("drums.syncopation", "", "uint8", interpolation="step", range=[0.0, 1.0],
                           live="no"), sync[index])]))
            feel = [bar_feel(g, sub) for g in grids]
            tracks.append(Metadata("rhythm", {"rhythm": {
                "patterns": len(centroids), "fills": len(fills),
                "density": round(float(dens[labels >= 0].mean()), 3) if (labels >= 0).any() else 0.0}}))

        # feel: from the snare where there is one, otherwise from the level the
        # beat tracker followed against the pulse
        if any(f is not None for f in feel):
            per_bar = smooth_labels(feel)
            spans = []
            for b, name in enumerate(per_bar):
                a, z = max(bar_t[b], 0.0), min(bar_t[b + 1], duration)
                if z <= a:
                    continue
                if spans and spans[-1][2] == name:
                    spans[-1] = (spans[-1][0], z, name)
                else:
                    spans.append((a, z, name))
            if spans:
                spans[0] = (0.0, spans[0][1], spans[0][2])
                spans[-1] = (spans[-1][0], duration, spans[-1][2])
            source = "estimated"
        else:
            by_ratio = {v: k for k, v in RATIOS.items()}
            spans, at = [], 0.0
            for a, z, ratio in sorted(m.levels):
                a, z = max(a, at), min(z, duration)
                if z - a < 1.0 or ratio not in by_ratio:
                    continue
                if a > at:
                    spans.append((at, a, "normal"))
                spans.append((a, z, by_ratio[ratio]))
                at = z
            if at < duration:
                spans.append((at, duration, "normal"))
            source = m.source
        tracks.append(EventTrack(
            "beat.feel", [a for a, _, _ in spans], [z - a for a, z, _ in spans],
            label=[FEELS.index(n) for _, _, n in spans],
            attributes={"ratio": [RATIOS[n] for _, _, n in spans]}, labels=FEELS,
            semantics=SEGMENT, source=source, live="no"))
        return tracks
