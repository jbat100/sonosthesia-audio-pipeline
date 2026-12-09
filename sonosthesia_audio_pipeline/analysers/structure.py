"""Layer 4: structure. Sections with repetition labels and roles, phrases,
novelty, builds and drops, all on the bar grid of the metre map.

Each bar is described by its timbre (the 24-band spectrum), its harmony
(energy per pitch class), its loudness, how busy it is, its rhythm (where
in the bar the low, mid and high onsets fall), and the loudness of each
stem where there are stems. Distances between bars give a
self-distance matrix; a checkerboard kernel along its diagonal gives
novelty; peaks of novelty, changes of metre and tempo, and corrections give
section boundaries; sections that are close to each other share a letter."""
from __future__ import annotations

import numpy as np

from .. import metre as mm
from ..registry import Analyser
from ..tracks import Component, ContinuousTrack, EventTrack, Metadata, SEGMENT
from . import rhythm, spectral
from .metre import SLOW, get_map

BLOCKS = {"timbre": 1.0, "harmony": 0.7, "loudness": 0.7, "density": 0.4, "rhythm": 0.8,
          "stems": 1.2}
CELLS = 16              # steps across a bar for the rhythm of its onsets
KERNEL = 8              # bars on each side of a boundary that the novelty kernel sees
MIN_SECTION = 4         # bars
CONTRAST = 1.3          # across a boundary over within its sides
LONGEST = 32            # bars: a longer section is split if a bar line inside it allows
ROLES = ["intro", "main", "peak", "break", "build", "outro"]
LABEL_SETS = {
    "neutral": {},
    "song": {"main": "verse", "peak": "chorus", "break": "bridge"},
    "electronic": {"peak": "drop", "break": "breakdown"},
}


# ------------------------------------------------------------------ bar features

def bar_edges(bar_times: np.ndarray, period: float, frames: int) -> np.ndarray:
    return np.clip(np.rint(np.asarray(bar_times) / period).astype(np.int64), 0, frames)


def per_bar(values: np.ndarray, edges: np.ndarray, how: str = "mean", trim: int = 2) -> np.ndarray:
    """Mean (or maximum) of a per-frame series [frames] or [frames, d] over
    each bar. The `trim` frames next to each bar line are left out of a
    mean: the analysis window there also sees the neighbouring bar, and a
    kick on the bar line would count for the bar before it. A bar with no
    frames takes the frame at its start."""
    values = np.asarray(values, dtype=np.float64)
    out = []
    for a, z in zip(edges[:-1], edges[1:]):
        if how == "mean" and z - a > 2 * trim + 1:
            a, z = a + trim, z - trim
        seg = values[a:z] if z > a else values[min(a, len(values) - 1):min(a, len(values) - 1) + 1]
        out.append(seg.max(axis=0) if how == "max" else seg.mean(axis=0))
    return np.array(out)


def power_mean_db(db_values: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """Level of each bar: the mean of the power, in dB."""
    return 10.0 * np.log10(np.maximum(per_bar(10.0 ** (np.asarray(db_values) / 10.0), edges), 1e-12))


def onset_rhythm(onsets, bar_t: np.ndarray) -> np.ndarray:
    """[bars, 3 * CELLS]: the strength of the low, mid and high onsets of
    the mix at each sixteenth of the way through each bar."""
    bars = len(bar_t) - 1
    out = np.zeros((bars, 3, CELLS))
    for row, channel in enumerate(("low", "mid", "high")):
        if channel not in onsets.channels:
            continue
        sel = onsets.channel == onsets.channels.index(channel)
        t, v = onsets.start[sel], onsets.attributes["strength"][sel]
        b = np.searchsorted(bar_t, t, side="right") - 1
        ok = (b >= 0) & (b < bars)
        b, t, v = b[ok], t[ok], v[ok]
        cell = np.rint((t - bar_t[b]) / np.maximum(bar_t[b + 1] - bar_t[b], 1e-6) * CELLS).astype(int)
        b = np.where(cell >= CELLS, b + 1, b)             # the last half step belongs to the next bar
        cell = cell % CELLS
        ok = b < bars
        np.maximum.at(out[:, row, :], (b[ok], cell[ok]), v[ok])
    return out.reshape(bars, -1)


def pairwise(x: np.ndarray) -> np.ndarray:
    """Euclidean distances between the rows, scaled so that the median
    distance between different bars is 1."""
    x = np.atleast_2d(x)
    d = np.sqrt(np.maximum(((x[:, None, :] - x[None, :, :]) ** 2).sum(axis=2), 0.0))
    off = d[~np.eye(len(d), dtype=bool)]
    scale = float(np.median(off)) if off.size else 0.0
    return d / scale if scale > 1e-9 else np.zeros_like(d)


def distance_matrix(blocks: dict) -> np.ndarray:
    """Weighted mean of the distance matrices of the feature blocks."""
    total, weight = None, 0.0
    for name, x in blocks.items():
        w = BLOCKS[name]
        d = pairwise(x)
        total = w * d if total is None else total + w * d
        weight += w
    return total / weight


# ---------------------------------------------------------------------- novelty

def novelty(distance: np.ndarray, half: int = KERNEL) -> np.ndarray:
    """(novelty, contrast) at each bar line. Novelty is how much more the
    bars before it differ from the bars after it than each side differs
    within itself; contrast is the ratio of the two instead of the
    difference. Entry b is the line before bar b; entry 0 is 0 (contrast
    1). Gaussian-tapered checkerboard kernel of `half` bars on each side,
    truncated at the ends."""
    n = len(distance)
    out, ratio = np.zeros(n), np.ones(n)
    off = distance[~np.eye(n, dtype=bool)]
    floor = 0.1 * float(np.median(off)) if off.size else 1.0
    offsets = np.arange(half)
    taper = np.exp(-0.5 * ((offsets + 0.5) / (half / 2.0)) ** 2)
    for b in range(1, n):
        before = b - 1 - offsets[offsets < b]                 # nearest first
        after = b + offsets[offsets < n - b]
        wb, wa = taper[:len(before)], taper[:len(after)]
        cross = (wb[:, None] * wa[None, :] * distance[np.ix_(before, after)]).sum() / (wb.sum() * wa.sum())

        def within(idx, w):
            if len(idx) < 2:
                return 0.0
            ww = w[:, None] * w[None, :]
            np.fill_diagonal(ww, 0.0)
            return float((ww * distance[np.ix_(idx, idx)]).sum() / ww.sum())
        inside = 0.5 * (within(before, wb) + within(after, wa))
        out[b] = cross - inside
        ratio[b] = cross / (inside + floor) if min(len(before), len(after)) >= 2 else 1.0
    return np.maximum(out, 0.0), ratio


def boundary_threshold(curve: np.ndarray) -> float:
    """Novelty from which a bar line can start a section: twice the usual
    novelty of the track. The median is used because the first and last bar
    lines, where the music starts and stops, tower over everything else."""
    positive = curve[curve > 0]
    return 2.0 * float(np.median(positive)) if positive.size else 0.0


def pick_boundaries(curve: np.ndarray, forced=(), least: int = MIN_SECTION,
                    sensitivity: float = 1.0, contrast=None) -> list:
    """Bar indices at which sections start (always including 0): the forced
    ones, then peaks of the novelty curve from the highest down, at least
    `least` bars from each other and from the ends. A peak counts when it
    clears the threshold, or, given the `contrast` ratio of each bar line,
    when the two sides differ CONTRAST times more than each does within
    itself: a quiet change between two alike passages is a boundary too,
    next to a loud one elsewhere in the track."""
    n = len(curve)
    chosen = sorted({0, *[int(b) for b in forced if 0 < b < n]})
    inner = curve[1:]
    if len(inner) < 3:
        return chosen
    threshold = boundary_threshold(curve) / max(sensitivity, 1e-6)
    if threshold <= 0:
        return chosen
    def clear(b):
        return curve[b] >= threshold or (contrast is not None and contrast[b] >= CONTRAST
                                         and curve[b] >= 0.2 * threshold)
    peaks = [b for b in range(1, n) if clear(b)
             and curve[b] >= curve[b - 1] and (b + 1 >= n or curve[b] > curve[b + 1])]
    for b in sorted(peaks, key=lambda k: -curve[k]):
        if b < least or n - b < least:
            continue
        if all(abs(b - c) >= least for c in chosen if c):
            chosen.append(b)
    # a very long section is split at its clearest bar line, at half the threshold
    while True:
        chosen.sort()
        added = False
        for a, z in zip(chosen, chosen[1:] + [n]):
            if z - a > LONGEST and z - a >= 4 * least:
                inside = np.arange(a + 2 * least, z - 2 * least + 1)
                b = int(inside[np.argmax(curve[inside])])
                if curve[b] >= 0.5 * threshold:
                    chosen.append(b)
                    added = True
                    break
        if not added:
            return chosen


# -------------------------------------------------------------------- sections

def cluster_sections(distance: np.ndarray, starts: list, bars: int, same: float = 0.75) -> list:
    """Cluster index per section, numbered by first appearance. Two sections
    are alike when the bars of one are, on average, nearly as close to the
    bars of the other as bars within a section are to each other: the
    distance across exceeds the distance within by no more than `same`
    (in units of the median distance between bars of the track), and is no
    more than twice it."""
    spans = list(zip(starts, starts[1:] + [bars]))
    k = len(spans)
    if k == 1:
        return [0]

    def block(i, j):
        (a, b), (c, d) = spans[i], spans[j]
        sub = distance[a:b, c:d]
        if i == j:
            m = b - a
            return float(sub.sum() / (m * (m - 1))) if m > 1 else 0.0
        return float(sub.mean())
    gap = np.zeros((k, k))
    off = distance[~np.eye(len(distance), dtype=bool)]
    floor = 0.1 * float(np.median(off)) if off.size else 1.0
    for i in range(k):
        for j in range(i + 1, k):
            within = 0.5 * (block(i, i) + block(j, j))
            across = block(i, j)
            gap[i, j] = gap[j, i] = same * max(max(across - within, 0.0) / same,
                                               across / (within + floor) - 1.0)
    from scipy.cluster.hierarchy import fcluster, linkage
    from scipy.spatial.distance import squareform
    raw = fcluster(linkage(squareform(gap, checks=False), "average"), t=same, criterion="distance")
    order, out = {}, []
    for c in raw:
        order.setdefault(int(c), len(order))
        out.append(order[int(c)])
    return out


def letter(k: int) -> str:
    return rhythm.pattern_name(k)


def roles(intensity: np.ndarray, slope: np.ndarray, lengths: np.ndarray) -> list:
    """A role per section from its level (0..1 among the sections), the
    slope of loudness inside it and its place: intro, outro, break (a quiet
    passage inside), build (rising into something louder), peak (the
    loudest tier), main (the rest)."""
    k = len(intensity)
    out = []
    top = float(np.max(intensity)) if k else 0.0
    for i in range(k):
        level = float(intensity[i])
        louder_next = i + 1 < k and intensity[i + 1] - level >= 0.2
        if i == 0 and k > 1 and level <= 0.6 * top:
            out.append("intro")
        elif i == k - 1 and k > 1 and level <= 0.6 * top:
            out.append("outro")
        elif louder_next and slope[i] > 0 and lengths[i] <= 16 and level < 0.8 * top:
            out.append("build")
        elif level >= 0.8 * top:
            out.append("peak")
        elif level <= 0.45 * top:
            out.append("break")
        else:
            out.append("main")
    return out


def phrases(starts: list, bars: int) -> list:
    """[(first bar, bar after the last, index in section)]: each section in
    phrases of four bars, or of eight when it is long and divides evenly."""
    out = []
    for a, z in zip(starts, starts[1:] + [bars]):
        n = z - a
        size = 8 if n >= 16 and n % 8 == 0 else 4
        b, index = a, 0
        while b < z:
            e = min(b + size, z)
            if z - e < 2 and e < z:              # no stub of one bar at the end
                e = z
            out.append((b, e, index))
            b, index = e, index + 1
    return out


def position_series(edges_t: np.ndarray, times: np.ndarray) -> np.ndarray:
    """A count that rises by exactly 1 over each span between successive
    edge times (linear inside), extended at the slope of the end spans."""
    edges_t = np.asarray(edges_t, dtype=np.float64)
    if len(edges_t) < 2:
        return np.zeros(len(times))
    index = np.arange(len(edges_t), dtype=np.float64)
    out = np.interp(times, edges_t, index)
    lo, hi = times < edges_t[0], times > edges_t[-1]
    out[lo] = (times[lo] - edges_t[0]) / (edges_t[1] - edges_t[0])
    out[hi] = index[-1] + (times[hi] - edges_t[-1]) / (edges_t[-1] - edges_t[-2])
    return out


# ------------------------------------------------------------- builds and drops

def find_drops(low: np.ndarray, loud: np.ndarray, span: int = 2, jump: float = 6.0,
               rise: float = 2.0, apart: int = 8) -> list:
    """[(bar, strength)]: bar lines where the low end comes in. The low band
    of the `span` bars after the line is `jump` dB above that of the bars
    before, and the whole mix `rise` dB above."""
    n = len(low)
    cands = []
    for b in range(span, n - span + 1):
        d_low = float(np.mean(low[b:b + span]) - np.mean(low[b - span:b]))
        d_all = float(np.mean(loud[b:b + span]) - np.mean(loud[b - span:b]))
        if d_low >= jump and d_all >= rise:
            cands.append((d_low, b))
    chosen = []
    for d, b in sorted(cands, reverse=True):
        if all(abs(b - c) >= apart for c, _ in chosen):
            chosen.append((b, float(np.clip(d / 24.0, 0.0, 1.0))))
    return sorted(chosen)


def find_build(rising: np.ndarray, low: np.ndarray, drop: int, longest: int = 16):
    """The build that leads into a drop: the stretch of bars before it over
    which brightness and density rise the most while the low end stays
    below where it lands. (first bar, strength) or None."""
    best = None
    landed = float(np.mean(low[drop:drop + 2]))
    for n in range(2, min(longest, drop) + 1):
        seg = rising[drop - n:drop]
        if float(np.mean(low[drop - n:drop])) > landed - 3.0:
            continue
        slope = float(np.polyfit(np.arange(n), seg, 1)[0])
        total = slope * (n - 1)
        if total >= 1.0 and (best is None or total > best[1]):
            best = (drop - n, total)
    return None if best is None else (best[0], float(np.clip(best[1] / 4.0, 0.0, 1.0)))


def zscore(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    s = float(x.std())
    return (x - x.mean()) / s if s > 1e-9 else np.zeros_like(x)


# -------------------------------------------------------------------- analyser

class Structure(Analyser):
    name = "structure.novelty"
    version = "5"
    provides = "structure"
    requires = ("features", "onsets", "metre")
    optional = ("layers",)
    uses_stems = True
    defaults = {"sensitivity": 1.0, "same": 0.75, "labels": "neutral"}

    def params(self, ctx):
        merged = super().params(ctx)
        merged["corrections"] = ctx.config.corrections.get("section") or []
        return merged

    def run(self, ctx):
        m = get_map(ctx)
        if m is None or m.bars < 2:
            return []
        p = ctx._params
        duration = ctx.duration
        bar_t = np.clip(m.bar_times(), 0.0, duration)
        keep = np.diff(bar_t) > 1e-3
        first = int(np.argmax(keep))
        last = len(keep) - int(np.argmax(keep[::-1]))            # bar after the last kept
        index = np.arange(first, last)                           # map bars that hold audio
        bar_t = bar_t[first:last + 1]
        bars = len(index)
        if bars < 2:
            return []
        edges = bar_edges(bar_t, ctx.period, ctx.frames)

        # 1. what each bar is like
        _, loud = ctx.component("mix.loudness")
        spectrum = ctx.track("mix.spectrum").values
        chroma = spectral.chroma_power(ctx).T[:ctx.frames]
        bar_loud = power_mean_db(loud, edges)
        timbre = per_bar(spectrum, edges)
        timbre = timbre - timbre.mean(axis=1, keepdims=True)     # shape, not level
        harmony = per_bar(chroma, edges)
        harmony = harmony / (np.linalg.norm(harmony, axis=1, keepdims=True) + 1e-12)
        struck = ctx.events("mix.onsets")
        full = struck.start[struck.channel == 0]
        pulses_in = np.maximum(np.diff(m.bar_lines)[index], 1)
        density = np.histogram(full, bins=bar_t)[0] / pulses_in
        blocks = {"timbre": timbre, "harmony": harmony,
                  "loudness": np.maximum(bar_loud, -60.0)[:, None] / 10.0, "density": density[:, None],
                  "rhythm": onset_rhythm(struck, bar_t)}
        if ctx.stem_names:
            stems = np.stack([np.maximum(power_mean_db(ctx.component(f"{s}.loudness")[1], edges), -60.0)
                              for s in ctx.stem_names], axis=1)
            blocks["stems"] = stems / 20.0
        distance = distance_matrix(blocks)

        # 2. boundaries
        curve, contrast = novelty(distance)
        lengths = np.diff(m.bar_lines)[index]
        forced = set(np.flatnonzero(np.diff(lengths) != 0) + 1)          # the metre changes
        for r in m.regions[1:]:                                           # the tempo changes
            forced.add(int(np.searchsorted(m.bar_lines[index], r["first"])))
        forced = {b for b in forced if MIN_SECTION <= b <= bars - MIN_SECTION}
        # changes of metre that come and go within a few bars are not sections
        forced = self._thin(sorted(forced), curve)
        given = p["corrections"]
        names = None
        if given:
            numbers = m.bar_numbers[index]
            starts, names = [0], [None]
            ordered = sorted(given, key=lambda e: int(e.get("start_bar", 1)))
            for k, entry in enumerate(ordered):
                # the first section listed starts where the track starts
                b = 0 if k == 0 else int(np.searchsorted(numbers, int(entry.get("start_bar", 1))))
                if 0 < b < bars and b not in starts:
                    starts.append(b)
                    names.append(entry.get("label"))
                elif b <= 0:
                    names[0] = entry.get("label")
            source = mm.CORRECTED
        else:
            starts = pick_boundaries(curve, forced, MIN_SECTION, p["sensitivity"], contrast)
            source = "estimated"
        spans = list(zip(starts, starts[1:] + [bars]))

        # 3. what the sections are
        if names and all(n for n in names):
            seen = {}
            clusters = [seen.setdefault(n, len(seen)) for n in names]
        else:
            clusters = cluster_sections(distance, starts, bars, p["same"])
        section_loud = np.array([float(10 * np.log10(np.mean(10 ** (bar_loud[a:z] / 10)))) for a, z in spans])
        order = np.argsort(np.argsort(section_loud))
        rank = order / max(len(spans) - 1, 1)
        span_db = float(section_loud.max() - section_loud.min())
        level = (section_loud - section_loud.min()) / span_db if span_db > 1e-6 else np.ones(len(spans))
        slope = np.array([float(np.polyfit(np.arange(z - a), bar_loud[a:z], 1)[0]) if z - a > 1 else 0.0
                          for a, z in spans])
        role = roles(level, slope, np.array([z - a for a, z in spans]))
        mapping = LABEL_SETS.get(p["labels"], {})
        role = [mapping.get(r, r) for r in role]
        occurrence, counts = [], {}
        for c in clusters:
            counts[c] = counts.get(c, 0) + 1
            occurrence.append(counts[c])
        if names and all(n for n in names):
            labels = list(dict.fromkeys(names))
            label_index = [labels.index(n) for n in names]
        else:
            labels = [letter(c) for c in range(max(clusters) + 1)]
            label_index = list(clusters)
        times = [(float(bar_t[a]), float(bar_t[z])) for a, z in spans]
        times[0] = (0.0, times[0][1])
        times[-1] = (times[-1][0], duration)
        tracks = [EventTrack(
            "structure.sections", [a for a, _ in times], [z - a for a, z in times], None, label_index,
            attributes={"cluster": clusters, "occurrence": occurrence, "intensity": rank,
                        "level": level, "loudness": section_loud, "bars": [z - a for a, z in spans],
                        "bar": [float(m.bar_numbers[index[a]]) for a, _ in spans]},
            labels=labels, semantics=SEGMENT, source=source, live="no")]
        role_names = list(dict.fromkeys(mapping.get(r, r) for r in ROLES))
        merged = []
        for (a, z), r in zip(times, role):
            if merged and merged[-1][2] == r:
                merged[-1] = (merged[-1][0], z, r)
            else:
                merged.append((a, z, r))
        tracks.append(EventTrack(
            "structure.roles", [a for a, _, _ in merged], [z - a for a, z, _ in merged],
            label=[role_names.index(r) for _, _, r in merged], labels=role_names,
            semantics=SEGMENT, source="estimated", live="no"))

        # 4. phrases
        _, peak = ctx.component("mix.peak")
        bar_peak = per_bar(peak, edges, "max")
        found = phrases(starts, bars)
        ph_t = [(float(bar_t[a]), float(bar_t[z])) for a, z, _ in found]
        ph_t[0] = (0.0, ph_t[0][1])
        ph_t[-1] = (ph_t[-1][0], duration)
        tracks.append(EventTrack(
            "structure.phrases", [a for a, _ in ph_t], [z - a for a, z in ph_t],
            attributes={"index": [i for _, _, i in found], "bars": [z - a for a, z, _ in found],
                        "loudness": [float(10 * np.log10(np.mean(10 ** (bar_loud[a:z] / 10))))
                                     for a, z, _ in found],
                        "peak": [float(bar_peak[a:z].max()) for a, z, _ in found]},
            semantics=SEGMENT, source=source, live="no"))
        t = ctx.frame_times
        phrase_edges = np.array([bar_t[a] for a, _, _ in found] + [bar_t[-1]])
        section_edges = np.array([bar_t[a] for a in starts] + [bar_t[-1]])
        tracks.append(ContinuousTrack.from_signals("structure.position", ctx.period, [
            (Component("phrase.position", "phrases", "float32", monotonic=True, live="no"),
             position_series(phrase_edges, t)),
            (Component("section.position", "sections", "float32", monotonic=True, live="no"),
             position_series(section_edges, t))]))

        # 5. novelty as a signal: a value per bar line, held from half a bar before it
        slow_t = t[::SLOW]
        top = 2.0 * boundary_threshold(curve)
        centres = bar_t[:-1]
        nearest = np.clip(np.searchsorted(0.5 * (centres[:-1] + centres[1:]), slow_t), 0, bars - 1)
        tracks.append(ContinuousTrack.from_signals("structure.novelty", ctx.period * SLOW, [
            (Component("structure.novelty", "", "uint8", interpolation="step", range=[0.0, 1.0],
                       live="no"), np.clip(curve[nearest] / top, 0.0, 1.0) if top > 0 else np.zeros(len(slow_t)))]))

        # 6. builds and drops
        _, sub = ctx.component("mix.band.sub")
        _, bass = ctx.component("mix.band.bass")
        _, bright = ctx.component("mix.brightness")
        low = power_mean_db(10 * np.log10(10 ** (sub / 10) + 10 ** (bass / 10)), edges)
        rising = zscore(per_bar(bright, edges)) + zscore(density)
        drops = find_drops(low, bar_loud)
        tracks.append(EventTrack("structure.drops", [float(bar_t[b]) for b, _ in drops],
                                 attributes={"strength": [s for _, s in drops],
                                             "bar": [float(m.bar_numbers[index[b]]) for b, _ in drops]},
                                 live="no"))
        builds = [(find_build(rising, low, b), b) for b, _ in drops]
        builds = [(a, b, s) for (found_, b) in builds if found_ for a, s in [found_]]
        tracks.append(EventTrack("structure.builds", [float(bar_t[a]) for a, _, _ in builds],
                                 [float(bar_t[b] - bar_t[a]) for a, b, _ in builds],
                                 attributes={"strength": [s for _, _, s in builds],
                                             "bars": [b - a for a, b, _ in builds]},
                                 semantics=SEGMENT, live="no"))
        tracks.append(Metadata("structure", {"structure": {
            "source": source, "sections": len(spans), "form": " ".join(labels[i] for i in label_index),
            "phrases": len(found), "drops": len(drops), "builds": len(builds)}}))
        tracks.append(Metadata("structure.bars", {
            "first": int(first), "starts": [int(s) for s in starts], "loudness": bar_loud.tolist(),
            "peak": bar_peak.tolist(), "novelty": curve.tolist(), "contrast": contrast.tolist(),
            "times": bar_t.tolist()}, export=False))
        return tracks

    @staticmethod
    def _thin(forced: list, curve: np.ndarray) -> set:
        """Of forced boundaries closer than a section apart, keep the one
        with the most novelty."""
        out = []
        for b in forced:
            if out and b - out[-1] < MIN_SECTION:
                if curve[b] > curve[out[-1]]:
                    out[-1] = b
            else:
                out.append(b)
        return set(out)
