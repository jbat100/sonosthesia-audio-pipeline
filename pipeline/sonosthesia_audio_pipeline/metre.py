"""Musical time: pulses, tempo regions, bars and beats (design 4.3).

Pure functions and the MetreMap they build. Nothing here reads audio: the
inputs are tracked beats, onsets and, optionally, the counting of a score
or of a corrections file. Counting comes from those; timing always comes
from the audio."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np

ESTIMATED, SCORE_GUIDED, CORRECTED = "estimated", "score-guided", "corrected"
RIGID_RESIDUAL = 0.012        # s: a region whose pulses fit a line this well gets a rigid grid
REGION_TOLERANCE = 0.05       # relative change of pulse period that starts a new tempo region
MIN_REGION = 8                # pulses
SNAP = 0.035                  # s: how far a pulse may move to a strong onset
BAR_LENGTHS = tuple(range(2, 17))


# ------------------------------------------------------------------ pulses

def snap_to_onsets(times, onset_times, onset_strengths, tolerance):
    """Move each time to the strongest onset within its tolerance. Returns
    (times, matched mask, strength of the match)."""
    times = np.asarray(times, dtype=np.float64)
    out = times.copy()
    matched = np.zeros(len(times), dtype=bool)
    strength = np.zeros(len(times))
    onset_times = np.asarray(onset_times, dtype=np.float64)
    if len(onset_times) == 0:
        return out, matched, strength
    tolerance = np.broadcast_to(np.asarray(tolerance, dtype=np.float64), times.shape)
    lo = np.searchsorted(onset_times, times - tolerance, side="left")
    hi = np.searchsorted(onset_times, times + tolerance, side="right")
    for i in np.nonzero(hi > lo)[0]:
        seg = slice(lo[i], hi[i])
        # prefer strong onsets, and near ones among equals
        score = onset_strengths[seg] * (1.0 - 0.5 * np.abs(onset_times[seg] - times[i]) / tolerance[i])
        j = lo[i] + int(np.argmax(score))
        out[i], matched[i], strength[i] = onset_times[j], True, onset_strengths[j]
    return out, matched, strength


def local_period(times, half: int = 4) -> np.ndarray:
    """Median interval around each time."""
    times = np.asarray(times, dtype=np.float64)
    d = np.diff(times)
    if len(d) == 0:
        return np.zeros(len(times))
    out = np.zeros(len(times))
    for i in range(len(times)):
        a, b = max(0, i - half), min(len(d), i + half)
        out[i] = np.median(d[a:b]) if b > a else d[min(i, len(d) - 1)]
    return out


def _fold(d: np.ndarray, ref: float) -> np.ndarray:
    """Intervals with skipped pulses divided back to one pulse: an interval
    close to a whole multiple of `ref` counts as that many pulses."""
    k = np.maximum(np.rint(d / ref), 1.0)
    whole = np.abs(d / ref - k) < 0.2
    return np.where(whole, d / k, d)


def tempo_regions(times, tolerance: float = REGION_TOLERANCE, min_len: int = MIN_REGION) -> list:
    """Split a pulse sequence where the pulse period changes and stays
    changed. A skipped pulse is not a tempo change. Returns
    [(first, last_exclusive)] index ranges."""
    times = np.asarray(times, dtype=np.float64)
    n = len(times)
    if n < 2 * min_len:
        return [(0, n)]
    d = np.diff(times)
    cuts = []
    start = 0
    ref = float(np.median(d[:min_len]))
    i = min_len
    while i < len(d) - min_len // 2:
        ahead = float(np.median(_fold(d[i:i + min_len], ref)))
        if abs(ahead - ref) / ref > tolerance:
            # place the cut at the first interval that sides with the new period
            j = i
            while j > start + 1 and abs(d[j - 1] - ahead) < abs(d[j - 1] - ref):
                j -= 1
            while j < len(d) and abs(d[j] - ref) < abs(d[j] - ahead):
                j += 1
            if j - start >= min_len and n - j >= min_len:
                cuts.append(j)
                start = j
                ref = float(np.median(d[j:j + min_len]))
                i = j + min_len
                continue
        else:
            ref = float(np.median(_fold(d[start:i + 1][-4 * min_len:], ref)))
        i += 1
    edges = [0] + cuts + [n]
    return [(edges[a], edges[a + 1]) for a in range(len(edges) - 1)]


def fit_grid(times, weights=None):
    """Robust fit of a constant-tempo line to pulse times, tolerant of
    skipped and doubled pulses. Returns (grid times covering the same span,
    period, residual in seconds, share of pulses on the grid)."""
    times = np.asarray(times, dtype=np.float64)
    n = len(times)
    if n < 3:
        return times.copy(), float(np.diff(times).mean()) if n > 1 else 0.0, 0.0, 1.0
    w = np.ones(n) if weights is None else np.asarray(weights, dtype=np.float64) + 1e-3
    period = float(np.median(np.diff(times)))
    period = float(np.median(_fold(np.diff(times), period)))
    # index each pulse on the grid, letting a gap count for several pulses
    steps = np.maximum(np.rint(np.diff(times) / period), 0).astype(np.int64)
    k = np.concatenate([[0], np.cumsum(steps)]).astype(np.float64)
    keep = np.ones(n, dtype=bool)
    a, b = times[0], period
    for _ in range(4):
        ww = w * keep
        km, tm = np.average(k, weights=ww), np.average(times, weights=ww)
        den = np.sum(ww * (k - km) ** 2)
        if den <= 0:
            break
        b = float(np.sum(ww * (k - km) * (times - tm)) / den)
        a = float(tm - b * km)
        res = times - (a + b * k)
        k = k + np.rint(res / b)                    # re-index pulses that slipped a whole period
        res = times - (a + b * k)
        sigma = max(1.4826 * np.median(np.abs(res[keep])), 0.002)
        keep = np.abs(res) <= max(2.5 * sigma, 0.004)
    res = times - (a + b * k)
    inlier = np.abs(res) <= 0.03
    residual = float(np.sqrt(np.mean(res[inlier] ** 2))) if inlier.any() else float("inf")
    count = int(round(k[-1] - k[0])) + 1
    grid = a + b * (k[0] + np.arange(count))
    return grid, b, residual, float(inlier.mean())


def _line_cost(times, weights=None) -> float:
    """Total misfit of a constant-tempo line, each pulse counted up to 30 ms."""
    times = np.asarray(times, dtype=np.float64)
    if len(times) < 3:
        return 0.0
    grid, period, _, _ = fit_grid(times, weights)
    k = np.clip(np.rint((times - grid[0]) / period), 0, len(grid) - 1).astype(np.int64)
    res = times - grid[k]
    return float(np.sum(np.minimum(res ** 2, 0.03 ** 2)))


def is_rigid(residual: float, share: float, count: int, max_residual: float) -> bool:
    return bool(residual <= max_residual and share >= 0.8 and count >= 4)


def split_regions(times, weights, max_residual: float = RIGID_RESIDUAL,
                  min_len: int = MIN_REGION, depth: int = 6) -> list:
    """Split a pulse sequence until each part fits a constant-tempo line, or
    cannot be split further. This finds phase slips (a bar cut short, an
    edit) as well as tempo changes. Returns [(first, last_exclusive)]."""
    times = np.asarray(times, dtype=np.float64)
    weights = np.asarray(weights, dtype=np.float64)
    n = len(times)
    _, _, residual, share = fit_grid(times, weights)
    if is_rigid(residual, share, n, max_residual) or n < 2 * min_len or depth <= 0:
        return [(0, n)]
    step = max(1, n // 64)
    best, at = None, None
    for c in range(min_len, n - min_len + 1, step):
        cost = _line_cost(times[:c], weights[:c]) + _line_cost(times[c:], weights[c:])
        if best is None or cost < best:
            best, at = cost, c
    if step > 1:                                     # refine around the coarse optimum
        for c in range(max(min_len, at - step), min(n - min_len, at + step) + 1):
            cost = _line_cost(times[:c], weights[:c]) + _line_cost(times[c:], weights[c:])
            if cost < best:
                best, at = cost, c
    if at is None:
        return [(0, n)]
    whole = _line_cost(times, weights)
    if best > 0.7 * whole:
        # the misfit may sit in one part only: look for a long steady part instead
        at = None
        for c in range(2 * min_len, n - 2 * min_len + 1, step):
            for part, w in ((times[:c], weights[:c]), (times[c:], weights[c:])):
                _, _, r, sh = fit_grid(part, w)
                if is_rigid(r, sh, len(part), max_residual) and (at is None or len(part) > at[1]):
                    at = (c, len(part))
        if at is None:
            return [(0, n)]
        at = at[0]
    left = split_regions(times[:at], weights[:at], max_residual, min_len, depth - 1)
    right = split_regions(times[at:], weights[at:], max_residual, min_len, depth - 1)
    return left + [(a + at, b + at) for a, b in right]


def extend(times, t0: float, t1: float, periods_before: float, periods_after: float):
    """Continue a pulse sequence at its end tempi so that it covers [t0, t1].
    Returns (times, number of pulses added in front)."""
    times = list(np.asarray(times, dtype=np.float64))
    front = []
    t = times[0] - periods_before
    while t > t0 - periods_before:
        front.append(t)
        t -= periods_before
    back = []
    t = times[-1] + periods_after
    while t < t1 + periods_after:
        back.append(t)
        t += periods_after
    return np.array(front[::-1] + times + back), len(front)


def rescale(times, ratio: float, evidence=None):
    """Pulses at `ratio` times the rate of `times`, for simple ratios:
    2, 3, 4 subdivide each interval; 1/2, 1/3, 1/4 keep every n-th time,
    choosing the phase with the most evidence."""
    times = np.asarray(times, dtype=np.float64)
    if ratio >= 1.5:
        m = int(round(ratio))
        parts = [times[:-1] + (times[1:] - times[:-1]) * j / m for j in range(m)]
        return np.sort(np.concatenate(parts + [times[-1:]]))
    if ratio <= 0.67:
        m = int(round(1.0 / ratio))
        if evidence is None:
            return times[::m]
        scores = [float(np.sum(evidence[p::m])) for p in range(m)]
        return times[int(np.argmax(scores))::m]
    return times


SIMPLE_RATIOS = (0.25, 1 / 3, 0.5, 1.0, 2.0, 3.0, 4.0)


def simple_ratio(ratio: float, tolerance: float = 0.07) -> Optional[float]:
    for r in SIMPLE_RATIOS:
        if abs(ratio / r - 1.0) <= tolerance:
            return r
    return None


# -------------------------------------------------------------------- bars

def free_bars(evidence, lengths=BAR_LENGTHS, change_penalty: float = 0.6,
              prefer=(4, 3, 8, 6), usual: Optional[int] = None,
              unusual_cost: float = 0.15) -> np.ndarray:
    """Bar lines over a pulse sequence when nothing is known about the
    metre. evidence[i] is how much pulse i looks like a downbeat, zero for
    neutral and negative for unlikely. A change of bar length costs
    `change_penalty`, so an isolated odd bar needs evidence at both ends.
    With `usual` set, every bar of another length costs `unusual_cost`.
    Returns the pulse indices of the bar lines."""
    e = np.asarray(evidence, dtype=np.float64)
    n = len(e)
    lengths = [l for l in lengths if l < n]
    if not lengths:
        return np.array([0], dtype=np.int64)
    nl = len(lengths)
    prior = np.array([0.02 * (prefer.index(l) if l in prefer else len(prefer) + 1)
                      for l in lengths])
    if usual is not None:
        # a bar of another length costs something, more the further it is from the usual
        other = np.array(lengths) != usual
        prior = prior + other * (unusual_cost + 0.1 * np.abs(np.array(lengths) - usual) / usual)
    NEG = -1e18
    score = np.full((n, nl), NEG)        # best path with a bar line at i, reached by a bar of lengths[l]
    back = np.full((n, nl), -1, dtype=np.int64)
    first = max(lengths)
    start = np.full(n, NEG)
    start[:first] = e[:first] - 1e-3 * np.arange(min(first, n))   # the first bar line may be anywhere in the first bar
    for i in range(n):
        for li, l in enumerate(lengths):
            j = i - l
            if j < 0:
                continue
            prev = score[j] - change_penalty * (np.arange(nl) != li)
            best = int(np.argmax(prev))
            cand, src = prev[best], best
            if start[j] - prior[li] > cand:
                cand, src = start[j] - prior[li], -2
            if cand > NEG / 2:
                score[i, li] = cand + e[i] - prior[li]
                back[i, li] = src
    # the last bar line lies within one bar of the end
    tail = np.full((n, nl), NEG)
    for li, l in enumerate(lengths):
        tail[max(0, n - l):, li] = score[max(0, n - l):, li]
    if tail.max() <= NEG / 2:
        return np.array([int(np.argmax(e[:first]))], dtype=np.int64)
    i, li = np.unravel_index(int(np.argmax(tail)), tail.shape)
    lines = [int(i)]
    while True:
        src = back[i, li]
        i = i - lengths[li]
        lines.append(int(i))
        if src < 0:
            break
        li = src
    return np.array(lines[::-1], dtype=np.int64)


def guided_bars(evidence, bar_lengths, edit_penalty: Optional[float] = 1.5,
                pins: Optional[dict] = None, lead: int = 0,
                start_at: Optional[int] = None, start_cost: float = 0.05):
    """Lay a known sequence of bar lengths (in pulses) onto a pulse
    sequence. evidence[i] is how much pulse i looks like a downbeat.

    The sequence may start anywhere within the first `lead + first bar`
    pulses (later starts in the sequence cost an edit each). With
    `edit_penalty` set, a bar of the sequence may be skipped or played
    twice at that cost; with None the sequence is followed exactly.
    `pins` maps bar index to the pulse index it must start on. `start_at`
    is where the sequence is expected to begin (the first sound of the
    audio); beginning elsewhere costs `start_cost` per pulse of distance.

    Returns (pulse index of each bar line, bar index in the sequence for
    each, number of edits)."""
    e = np.asarray(evidence, dtype=np.float64)
    n = len(e)
    L = [int(x) for x in bar_lengths]
    m = len(L)
    NEG = -1e18
    pins = pins or {}
    V = np.full((m, n), NEG)
    how = np.zeros((m, n), dtype=np.int8)        # 0 start, 1 next bar, 2 after a skipped bar, 3 repeat

    def allowed(j, row):
        if j in pins:
            mask = np.full(n, NEG)
            if 0 <= pins[j] < n:
                mask[pins[j]] = row[pins[j]]
            return mask
        return row

    window = lead + max(L[0], 1)
    for j in range(m):
        row = np.full(n, NEG)
        if j == 0 or edit_penalty is not None:
            cost = 0.0 if j == 0 else edit_penalty * min(j, 4) + 0.01 * j
            w = min(window, n)
            away = np.abs(np.arange(w) - start_at) * start_cost if start_at is not None                 else 1e-3 * np.arange(w)
            row[:w] = e[:w] - cost - away
        if j >= 1 and L[j - 1] < n:
            cand = np.full(n, NEG)
            cand[L[j - 1]:] = V[j - 1, :n - L[j - 1]] + e[L[j - 1]:]
            better = cand > row
            row[better], how[j, better] = cand[better], 1
        if edit_penalty is not None and j >= 2 and L[j - 2] < n:
            cand = np.full(n, NEG)
            cand[L[j - 2]:] = V[j - 2, :n - L[j - 2]] + e[L[j - 2]:] - edit_penalty
            better = cand > row
            row[better], how[j, better] = cand[better], 2
        row = allowed(j, row)
        if edit_penalty is not None and j not in pins and L[j] < n:
            l = L[j]
            for i in range(l, n):                   # the same bar again
                c = row[i - l] + e[i] - edit_penalty
                if c > row[i]:
                    row[i], how[j, i] = c, 3
        V[j] = row
    # end: the last placed bar reaches the end of the pulses
    best, bj, bi = NEG, -1, -1
    for j in range(m):
        lo = max(0, n - L[j])
        if lo < n:
            i = lo + int(np.argmax(V[j, lo:]))
            # prefer to have followed the sequence as far as the audio goes
            if V[j, i] > best:
                best, bj, bi = V[j, i], j, i
    if bj < 0 or best <= NEG / 2:
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64), 0
    lines, bars, edits = [bi], [bj], 0
    j, i = bj, bi
    while True:
        h = how[j, i]
        if h == 0:
            edits += min(j, 4) if j else 0
            break
        if h == 1:
            i, j = i - L[j - 1], j - 1
        elif h == 2:
            i, j = i - L[j - 2], j - 2
            edits += 1
        else:
            i = i - L[j]
            edits += 1
        lines.append(i)
        bars.append(j)
    return np.array(lines[::-1], dtype=np.int64), np.array(bars[::-1], dtype=np.int64), edits


def default_grouping(numerator: int, denominator: int, unit: int) -> tuple:
    """Beat lengths in pulses for a bar of numerator/denominator when the
    pulse is 1/unit note. Bars counted in the pulse unit group in twos and
    threes; other bars have one beat per notated beat."""
    if denominator and denominator < unit:
        per = unit // denominator
        return tuple([per] * numerator)
    n = int(numerator)
    if unit >= 8 or not denominator:
        if not denominator:
            return tuple([1] * n)
        if n % 3 == 0 and n > 3:
            return tuple([3] * (n // 3))
        if n <= 3:
            return (n,)
        if n % 2 == 0:
            return tuple([2] * (n // 2))
        return tuple([2] * ((n - 3) // 2) + [3])
    return tuple([1] * n)


def parse_signature(text: str) -> tuple:
    num, den = text.strip().split("/")
    return int(num), int(den)


def parse_grouping(text) -> tuple:
    if isinstance(text, (list, tuple)):
        return tuple(int(x) for x in text)
    return tuple(int(x) for x in str(text).split("+"))


# ------------------------------------------------------------------ the map

@dataclass
class MetreMap:
    """Pulses, bar lines and beats of a track. `pulses` extends a little
    beyond both ends of the audio; `bar_lines` are indices into it, the
    first at or before time 0 and the last at or after the end."""
    pulses: np.ndarray
    bar_lines: np.ndarray
    groupings: list                          # per bar: beat lengths in pulses
    signatures: list                         # per bar: (numerator, denominator), denominator 0 if unknown
    unit: int = 0                            # the pulse is 1/unit note; 0 if unknown
    bar_confidence: Optional[np.ndarray] = None
    pulse_confidence: Optional[np.ndarray] = None
    bar_numbers: Optional[np.ndarray] = None  # number of each bar in the score or corrections, from 1
    regions: list = field(default_factory=list)   # dicts: first, last (pulse indices), period, residual, rigid
    levels: list = field(default_factory=list)    # (start, end, ratio): the tracker heard this stretch at ratio times the pulse
    source: str = ESTIMATED
    edits: int = 0

    def __post_init__(self):
        self.pulses = np.asarray(self.pulses, dtype=np.float64)
        self.bar_lines = np.asarray(self.bar_lines, dtype=np.int64)
        bars = len(self.bar_lines) - 1
        if self.bar_confidence is None:
            self.bar_confidence = np.ones(bars)
        if self.pulse_confidence is None:
            self.pulse_confidence = np.ones(len(self.pulses))
        if self.bar_numbers is None:
            self.bar_numbers = np.arange(1, bars + 1)
        starts = []
        for b in range(bars):
            at = int(self.bar_lines[b])
            for g in self.groupings[b]:
                starts.append(at)
                at += int(g)
        starts.append(int(self.bar_lines[-1]))
        self.beat_lines = np.array(starts, dtype=np.int64)

    # -- counts
    @property
    def bars(self) -> int:
        return len(self.bar_lines) - 1

    def bar_times(self) -> np.ndarray:
        return self.pulses[self.bar_lines]

    def beat_times(self) -> np.ndarray:
        return self.pulses[self.beat_lines]

    # -- positions: 0 at the first bar line, rising by one per unit
    def position(self, level: str, t) -> np.ndarray:
        t = np.asarray(t, dtype=np.float64)
        first = int(self.bar_lines[0])
        if level == "pulse":
            return np.interp(t, self.pulses, np.arange(len(self.pulses)) - first)
        lines = self.bar_lines if level == "bar" else self.beat_lines
        return np.interp(t, self.pulses[lines], np.arange(len(lines)))

    def pulse_weights(self) -> np.ndarray:
        """Metrical weight of every pulse: 1 pulse, 2 beat, 3 downbeat."""
        w = np.ones(len(self.pulses), dtype=np.int64)
        w[self.beat_lines] = 2
        w[self.bar_lines] = 3
        return w

    def pulse_in_bar(self) -> np.ndarray:
        """Index within its bar of every pulse (-1 outside the bars)."""
        out = np.full(len(self.pulses), -1, dtype=np.int64)
        for b in range(self.bars):
            a, z = int(self.bar_lines[b]), int(self.bar_lines[b + 1])
            out[a:z] = np.arange(z - a)
        return out

    def bar_of_pulse(self) -> np.ndarray:
        out = np.full(len(self.pulses), -1, dtype=np.int64)
        for b in range(self.bars):
            out[int(self.bar_lines[b]):int(self.bar_lines[b + 1])] = b
        return out

    def describe_bar(self, b: int) -> str:
        num, den = self.signatures[b]
        grouping = self.groupings[b]
        text = f"{num}/{den}" if den else str(num)
        if len(set(grouping)) > 1 or (den and den == self.unit and self.unit >= 8 and len(grouping) > 1):
            text += " " + "+".join(str(g) for g in grouping)
        return text
