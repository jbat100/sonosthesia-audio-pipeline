"""Layer 2: the metre map. Tracked beats become pulses on a refined grid,
pulses are grouped into bars and beats, and the result is written as
positions, tempo, bars, beats and pulses.

The counting (how many pulses in each bar) is estimated, or taken from a
score or the corrections file. The timing always comes from the audio."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .. import audio as audio_io
from .. import metre as mm
from .. import ops
from .. import score as score_io
from ..registry import Analyser
from ..tracks import Component, ContinuousTrack, EventTrack, Metadata, SEGMENT
from . import onsets, spectral

MARGIN = 17          # pulses kept beyond each end of the audio, so bars can start before it
SLOW = 16            # hops per frame of the slow streams


# ------------------------------------------------------------- persistence

def _to_dict(m: mm.MetreMap) -> dict:
    return {"pulses": [round(float(x), 6) for x in m.pulses],
            "bar_lines": [int(x) for x in m.bar_lines],
            "groupings": [list(map(int, g)) for g in m.groupings],
            "signatures": [list(map(int, s)) for s in m.signatures],
            "unit": int(m.unit),
            "bar_confidence": [round(float(x), 4) for x in m.bar_confidence],
            "pulse_confidence": [round(float(x), 4) for x in m.pulse_confidence],
            "bar_numbers": [int(x) for x in m.bar_numbers],
            "regions": m.regions, "levels": [list(x) for x in m.levels],
            "source": m.source, "edits": int(m.edits)}


def _from_dict(d: dict) -> mm.MetreMap:
    return mm.MetreMap(np.array(d["pulses"]), np.array(d["bar_lines"]),
                       [tuple(g) for g in d["groupings"]], [tuple(s) for s in d["signatures"]],
                       d["unit"], np.array(d["bar_confidence"]), np.array(d["pulse_confidence"]),
                       np.array(d["bar_numbers"]), d["regions"],
                       [tuple(x) for x in d.get("levels", [])], d["source"], d["edits"])


def get_map(ctx):
    """The metre map of this analysis, or None."""
    if "metre" not in ctx.memo:
        found = None
        for t in ctx.tracks("metre"):
            if isinstance(t, Metadata) and t.name == "metre.map":
                found = _from_dict(t.values)
        ctx.memo["metre"] = found
    return ctx.memo["metre"]


def get_score(ctx):
    """The score configured for this track, or None."""
    if "score" not in ctx.memo:
        path = ctx.config.score
        ctx.memo["score"] = (score_io.load(path)
                             if path and Path(path).is_file() and score_io.available() else None)
        if path and ctx.memo["score"] is None:
            ctx.log(f"  - score {path}: not used (missing file, or mido is not installed)")
    return ctx.memo["score"]


# ---------------------------------------------------------------- counting

def _signature_list(entries: list, count: int, base=None) -> tuple:
    """Signatures and groupings for bars 1..count from [[meter]] entries.
    Bars before the first entry keep `base` (or stay None)."""
    sigs = list(base[0]) if base else []
    groups = list(base[1]) if base else []
    sigs += [None] * (count - len(sigs))
    groups += [None] * (count - len(groups))
    entries = sorted(entries, key=lambda e: int(e.get("from_bar", 1)))
    for k, entry in enumerate(entries):
        first = int(entry.get("from_bar", 1))
        last = int(entries[k + 1].get("from_bar", 1)) - 1 if k + 1 < len(entries) else count
        pattern = [mm.parse_signature(s) for s in str(entry["pattern"]).split()]
        grouping = {key: mm.parse_grouping(v) for key, v in (entry.get("grouping") or {}).items()}
        for bar in range(first, last + 1):
            if 1 <= bar <= count:
                sig = pattern[(bar - first) % len(pattern)]
                sigs[bar - 1] = sig
                groups[bar - 1] = grouping.get(f"{sig[0]}/{sig[1]}")
    return sigs[:count], groups[:count]


def _counting(ctx, score, max_bars: int):
    """(signatures, groupings, unit, source) from the score and the
    corrections, or None when the metre is to be estimated. Entries may be
    None where only an estimate exists."""
    entries = ctx.config.corrections.get("meter") or []
    base, source = None, mm.ESTIMATED
    if score is not None:
        bars = score.bars()
        sigs = [(b.numerator, b.denominator) for b in bars]
        if sigs:
            sigs += [sigs[-1]] * max(0, max_bars - len(sigs))     # the audio may outlast the score
            base, source = (sigs, [None] * len(sigs)), mm.SCORE_GUIDED
    if not entries and base is None:
        return None
    count = max(max_bars, len(base[0]) if base else 0)
    sigs, groups = _signature_list(entries, count, base)
    if entries:
        source = mm.CORRECTED if base is None else source
    known = [s for s in sigs if s is not None]
    unit = max(d for _, d in known) if known else 0
    return sigs, groups, unit, source


def _bar_pulses(sig, unit: int) -> int:
    return int(round(sig[0] * unit / sig[1]))


# ------------------------------------------------------------------ pulses

def _flux(ctx) -> np.ndarray:
    mel = spectral.mel_power(ctx, "mix")[:, :ctx.frames]
    return onsets.flux_envelope(onsets.compress(mel, onsets.reference_power(mel)))


def _dp_pulses(ctx, beats: np.ndarray, ratio: float) -> np.ndarray:
    """Pulses at `ratio` times the local rate of the tracked beats, found
    on the onset envelope. For ratios that are not simple, where the
    tracked beats are not a regular multiple of the pulse (odd metres)."""
    import librosa
    env = _flux(ctx)
    period = mm.local_period(beats, half=8)
    bpm = ratio * 60.0 / np.interp(ctx.frame_times[:len(env)], beats, period)
    _, frames = librosa.beat.beat_track(onset_envelope=env, sr=ctx.sr, hop_length=ctx.hop,
                                        bpm=bpm, tightness=100, trim=False, units="frames")
    return np.asarray(frames) * ctx.period + onsets.WINDOW_LEAD * ctx.n_fft / ctx.sr


def _onset_pool(ctx):
    times, strengths = [], []
    for name, channel in (("mix.onsets", "full"), ("drums.onsets", "full")):
        ev = ctx.events(name)
        if ev is not None and len(ev):
            ev = ev.of_channel(channel)
            times.append(ev.start)
            strengths.append(ev.attributes["strength"])
    if not times:
        return np.zeros(0), np.zeros(0)
    t, s = np.concatenate(times), np.concatenate(strengths)
    order = np.argsort(t, kind="stable")
    return t[order], s[order]


def _onset_scores(pulses, onset_t, onset_s, sub: int = 4) -> np.ndarray:
    """For each onset, its strength times how well it sits on a
    subdivision of the pulse sequence (1 on a subdivision, -1 between two).
    Onsets outside the sequence score 0."""
    out = np.zeros(len(onset_t))
    if len(pulses) < 2:
        return out
    i = np.searchsorted(pulses, onset_t, side="right") - 1
    ok = (i >= 0) & (i < len(pulses) - 1)
    j = i[ok]
    phase = (onset_t[ok] - pulses[j]) / (pulses[j + 1] - pulses[j])
    out[ok] = onset_s[ok] * np.cos(2 * np.pi * sub * phase)
    return out


def _coherence(pulses, onset_t, onset_s, t0: float, t1: float):
    """How well the onsets in [t0, t1] follow a pulse sequence, -1..1, or
    None when there are too few to tell."""
    sel = (onset_t >= t0) & (onset_t <= t1)
    if sel.sum() < 4:
        return None
    return float(_onset_scores(pulses, onset_t[sel], onset_s[sel]).sum() / (onset_s[sel].sum() + 1e-9))


def _grid_through(part, t0: float, t1: float, forward: bool) -> np.ndarray:
    """The grid of a steady part continued over [t0, t1], after it or before it."""
    per = part["period"]
    if forward:
        count = int(np.floor((t1 - part["times"][-1]) / per + 0.5))
        return part["times"][-1] + per * np.arange(1, max(count, 0) + 1)
    count = int(np.floor((part["times"][0] - t0) / per + 0.5))
    return part["times"][0] - per * np.arange(max(count, 0), 0, -1)


def _merge(parts: list, rigid_residual: float) -> list:
    """Join neighbouring steady parts that are one grid: the same period,
    and in phase where they meet."""
    out = []
    for part in parts:
        prev = out[-1] if out else None
        if (prev is not None and prev["rigid"] and part["rigid"]
                and abs(prev["period"] / part["period"] - 1.0) < 0.01):
            gap = part["times"][0] - prev["times"][-1]
            steps = max(1, int(round(gap / prev["period"])))
            if abs(gap - steps * prev["period"]) < 0.02:
                fill = prev["times"][-1] + (gap / steps) * np.arange(1, steps)
                joined = np.concatenate([prev["times"], fill, part["times"]])
                grid, per, residual, share = mm.fit_grid(joined)
                if mm.is_rigid(residual, share, len(joined), rigid_residual):
                    prev.update(times=grid, period=float(per),
                                residual=max(prev["residual"], part["residual"], residual),
                                raw=np.concatenate([prev["raw"], part["raw"]]))
                    continue
        out.append(part)
    return out


def _normalise_level(parts: list, onset_t, onset_s) -> list:
    """Trackers switch between half, normal and double tempo in intros and
    breakdowns. Bring every steady part to the pulse level that most of the
    track has, and note where the tracker heard another level."""
    rigid = [p for p in parts if p["rigid"]]
    if not rigid:
        return parts
    weight = {}
    for p in rigid:
        key = next((k for k in weight if abs(k / p["period"] - 1.0) < 0.01), p["period"])
        weight[key] = weight.get(key, 0.0) + (p["times"][-1] - p["times"][0])
    main = max(weight, key=weight.get)
    for i, p in enumerate(parts):
        d = np.diff(p["raw"]) if len(p["raw"]) > 1 else np.array([p["period"]])
        ratio = mm.simple_ratio(main / float(np.median(d)), 0.04)
        p["level"] = ratio if ratio in (0.5, 2.0, 0.25, 4.0) else 1.0
        if not p["rigid"]:
            continue
        ratio = mm.simple_ratio(main / p["period"], 0.01)
        if ratio is None or ratio == 1.0:
            continue
        times = p["times"]
        if ratio > 1.0:
            # the part runs at a multiple of the main tempo: keep every n-th pulse, in the
            # phase that continues a neighbour at the main level, else the best supported
            n = int(round(ratio))
            options = [times[k::n] for k in range(n)]
            neighbour = next((q for q in (parts[i - 1] if i else None,
                                          parts[i + 1] if i + 1 < len(parts) else None)
                              if q is not None and q["rigid"]
                              and abs(q["period"] / main - 1.0) < 0.01), None)
            if neighbour is not None:
                def misfit(opt):
                    ref = neighbour["times"][-1] if neighbour["times"][0] < opt[0] else neighbour["times"][0]
                    gap = abs(opt[0] - ref) if ref < opt[0] else abs(ref - opt[-1])
                    return abs(gap / main - round(gap / main))
                times = min(options, key=misfit)
            else:
                times = max(options, key=lambda o: mm.snap_to_onsets(o, onset_t, onset_s, 0.02)[2].sum())
        else:
            times = mm.rescale(times, 1.0 / ratio)
        if len(times) >= 4:
            p["times"], p["period"] = times, p["period"] * ratio
    return parts


def _bridge(parts: list, onset_t, onset_s) -> list:
    """A stretch with no steady grid of its own, beside steady ones, is
    where a tracker loses its footing: a breakdown, an intro without drums.
    Continue the neighbouring grids through it when the onsets there follow
    them at least as well as they follow the tracked pulses."""
    order = list(range(len(parts)))
    first_rigid = next((i for i, q in enumerate(parts) if q["rigid"]), 0)
    order = order[first_rigid:] + order[:first_rigid][::-1]     # work outwards from a steady part
    for i in order:
        r = parts[i]
        if r["rigid"] or len(r["times"]) == 0:
            continue
        before = next((q for q in parts[:i][::-1] if len(q["times"])), None)
        after = next((q for q in parts[i + 1:] if len(q["times"])), None)
        before = before if before is not None and before["rigid"] else None
        after = after if after is not None and after["rigid"] else None
        if before is None and after is None:
            continue
        t0, t1 = r["times"][0], r["times"][-1]
        fwd = _grid_through(before, t0, t1, True) if before is not None else np.zeros(0)
        bwd = _grid_through(after, t0, t1, False) if after is not None else np.zeros(0)
        lo = before["times"][-1] if before is not None else t0
        hi = after["times"][0] if after is not None else t1
        sel = (onset_t > lo) & (onset_t < hi)
        ot, os_ = onset_t[sel], onset_s[sel]
        # score of each onset against each continued grid (anchored on the grid it continues)
        sa = _onset_scores(np.concatenate([before["times"][-1:], fwd, fwd[-1:] + before["period"]])
                           if len(fwd) else np.zeros(0), ot, os_)
        sb = _onset_scores(np.concatenate([bwd[:1] - after["period"], bwd, after["times"][:1]])
                           if len(bwd) else np.zeros(0), ot, os_)
        # the earlier grid up to a cut, the later grid from it
        ca = np.concatenate([[0.0], np.cumsum(sa)])
        cb = np.concatenate([[0.0], np.cumsum(sb)])
        total = ca + (cb[-1] - cb)
        if before is None:
            k = 0
        elif after is None:
            k = len(ot)
        else:
            k = int(np.argmax(total))
        cut = ot[k] if k < len(ot) else hi + 1.0
        if k == 0 and len(ot):
            cut = lo - 1.0 if before is None else ot[0]
        a_part, b_part = fwd[fwd < cut], bwd[bwd >= cut]
        if len(a_part) and len(b_part):
            b_part = b_part[b_part - a_part[-1] > 0.5 * min(before["period"], after["period"])]
        if len(ot) >= 4:
            grid_score = total[k] / (os_.sum() + 1e-9)
            tracked = _coherence(r["raw"], ot, os_, lo, hi)
            if tracked is not None and grid_score + 0.05 < tracked:
                continue
        if before is not None:
            before["times"] = np.concatenate([before["times"], a_part])
        if after is not None:
            after["times"] = np.concatenate([b_part, after["times"]])
        r["times"] = np.zeros(0)
    return [r for r in parts if len(r["times"])]


def _refine(pulses, onset_t, onset_s, rigid_residual: float):
    """Snap pulses to onsets, split them into regions of steady tempo and
    replace each steady region by its fitted grid. Returns (pulses, regions,
    levels) where levels lists (start, end, ratio) for the stretches the
    tracker heard at another metrical level."""
    period = mm.local_period(pulses)
    snapped, matched, _ = mm.snap_to_onsets(pulses, onset_t, onset_s,
                                            np.minimum(mm.SNAP, 0.25 * period))
    weights = matched.astype(float) + 0.2
    spans = []
    for a, b in mm.tempo_regions(pulses):
        spans += [(a + x, a + y) for x, y in mm.split_regions(snapped[a:b], weights[a:b],
                                                              rigid_residual)]
    parts = []
    for a, b in spans:
        part = snapped[a:b]
        grid, per, residual, share = mm.fit_grid(part, weights[a:b])
        rigid = mm.is_rigid(residual, share, len(part), rigid_residual)
        if rigid:
            times = grid
        else:
            times = part.copy()
            raw = pulses[a:b]
            for i in range(1, len(times)):              # a snap must not reorder or crowd pulses
                if times[i] - times[i - 1] < 0.5 * (raw[i] - raw[i - 1]):
                    times[i] = max(raw[i], times[i - 1] + 0.5 * (raw[i] - raw[i - 1]))
            if len(times) > 1:
                d = np.diff(times)
                per = float(np.median(mm._fold(d, float(np.median(d)))))
        parts.append({"times": times, "period": float(per), "rigid": rigid,
                      "residual": float(min(residual, 9.999)), "raw": pulses[a:b]})
    parts = _merge(parts, rigid_residual)
    parts = _normalise_level(parts, onset_t, onset_s)
    levels = [(float(p["raw"][0]), float(p["raw"][-1]), float(p.get("level", 1.0)))
              for p in parts if p.get("level", 1.0) != 1.0]
    parts = _merge(parts, rigid_residual)
    parts = _merge(_bridge(parts, onset_t, onset_s), rigid_residual)
    out, regions = [], []
    for part in parts:
        times, per = part["times"], part["period"]
        if out:
            previous = regions[-1]["period"]
            while len(times) and times[0] - out[-1] < 0.5 * min(per, previous):
                times = times[1:]                       # two regions claim the same pulse
            while len(times) and times[0] - out[-1] > 1.5 * previous:
                out.append(out[-1] + previous)          # the earlier grid runs on to the next
            regions[-1]["last"] = len(out)
        first = len(out)
        out += list(times)
        regions.append({"first": first, "last": len(out), "period": round(per, 6),
                        "residual": round(part["residual"], 5), "rigid": part["rigid"]})
    return np.array(out), regions, levels


def _accents(ctx, pulses, inside) -> np.ndarray:
    """How much each pulse looks like the start of a bar, 0..1, from two
    cues that mark bar lines in most music: a low-frequency onset (the kick
    on one) and a change of harmony. Overall onset strength is no use here:
    it is largest on the backbeat."""
    n = len(pulses)
    period = mm.local_period(pulses)
    low = np.zeros(n)
    ev = ctx.events("mix.onsets")
    if ev is not None and "low" in ev.channels:
        ev = ev.of_channel("low")
        _, hit, strength = mm.snap_to_onsets(pulses, ev.start, ev.attributes["strength"],
                                             np.minimum(0.05, 0.3 * period))
        low = np.clip(strength / max(np.percentile(strength[hit], 90) if hit.any() else 1.0, 1e-9), 0, 1)
    # harmony: chroma of the pulse that starts here against the pulse before
    chroma = spectral.chroma_power(ctx)
    cum = np.concatenate([np.zeros((12, 1)), np.cumsum(chroma, axis=1)], axis=1)
    edges = np.clip(np.rint(pulses / ctx.period).astype(np.int64), 0, chroma.shape[1])
    seg = cum[:, edges[1:]] - cum[:, edges[:-1]]                     # [12, n - 1]: pulse i to i + 1
    seg = seg / (np.linalg.norm(seg, axis=0, keepdims=True) + 1e-12)
    change = np.zeros(n)
    change[1:-1] = 1.0 - np.sum(seg[:, 1:] * seg[:, :-1], axis=0)
    change = np.clip(change / max(np.percentile(change[inside], 90) if inside.any() else 1.0, 1e-9), 0, 1)
    return np.where(inside, 0.5 * low + 0.5 * change, 0.0)


# -------------------------------------------------------------------- run

class Metre(Analyser):
    name = "metre.grid"
    version = "2"
    provides = "metre"
    requires = ("beats", "onsets")
    uses_stems = True
    defaults = {"rigid_residual": mm.RIGID_RESIDUAL, "change_penalty": 0.6, "edit_penalty": 1.5}

    def params(self, ctx):
        merged = super().params(ctx)
        corr = ctx.config.corrections
        merged["corrections"] = {k: corr.get(k) for k in ("tempo", "meter", "anchor") if corr.get(k)}
        score = ctx.config.score
        merged["score"] = audio_io.file_hash(score) if score and Path(score).is_file() else None
        return merged

    def run(self, ctx):
        p = ctx._params
        tracked = ctx.events("tracker.beats")
        beats = tracked.start
        has_downbeats = tracked.labels[:1] == ["downbeats"]
        if len(beats) < 8:
            ctx.log("    no steady pulse found: no metre map")
            return [Metadata("metre", {"metre": {"source": "none"}})]
        tempo_c = ctx.config.corrections.get("tempo") or {}
        score = get_score(ctx)
        activation = ctx.track("tracker.activation")
        down_act = activation.get("tracker.downbeat")

        def downbeat_prob(times):
            series = ops.window_series(down_act, activation.period, 0.06, "centred", "box", "maximum")
            inside = (times >= 0) & (times <= ctx.duration)
            return np.where(inside, ops.sample(series, activation.start, activation.period, times), 0.0)

        # 1. the pulse level
        tracker_period = float(np.median(np.diff(beats)))
        ratio, target = 1.0, None
        if tempo_c.get("scale"):
            ratio = float(tempo_c["scale"])
        else:
            if tempo_c.get("pulse_bpm"):
                target = 60.0 / float(tempo_c["pulse_bpm"])
            elif score is not None:
                bars = score.bars()
                if bars:
                    target = bars[0].quarter * 4.0 / score.unit()
            if target:
                ratio = tracker_period / target
        simple = mm.simple_ratio(ratio)
        if simple == 1.0:
            pulses = beats
        elif simple is not None:
            pulses = mm.rescale(beats, simple, downbeat_prob(beats) if has_downbeats else None)
        else:
            ctx.log(f"    pulse at {ratio:.2f} times the tracked beat: tracking pulses on onsets")
            pulses = _dp_pulses(ctx, beats, ratio)
        if len(pulses) < 8:
            return [Metadata("metre", {"metre": {"source": "none"}})]

        # 2-4. refine and cover the whole track
        onset_t, onset_s = _onset_pool(ctx)
        pulses, regions, levels = _refine(pulses, onset_t, onset_s, p["rigid_residual"])
        pulses, added = _extend_margin(pulses, regions, ctx.duration)
        for r in regions:
            r["first"] += added
            r["last"] += added
        regions[0]["first"], regions[-1]["last"] = 0, len(pulses)
        n = len(pulses)
        inside = (pulses >= -1e-6) & (pulses <= ctx.duration + 1e-6)
        zero = int(np.searchsorted(pulses, -0.25 * regions[0]["period"]))   # first pulse of the audio

        # 5. downbeat evidence at every pulse
        period = mm.local_period(pulses)
        _, matched, strength = mm.snap_to_onsets(pulses, onset_t, onset_s, np.minimum(mm.SNAP, 0.25 * period))
        accent = _accents(ctx, pulses, inside)
        prob = downbeat_prob(pulses)
        counting = _counting(ctx, score, max_bars=n // 2 + 2)
        # Evidence is relative to its surroundings: a stretch with no downbeats at all (a
        # fade, a breakdown) says nothing instead of arguing for long bars, and one where
        # every pulse looks like a downbeat does not argue for short ones. Accents (how
        # strong the onset on the pulse is) count for more when the counting is known,
        # since a tracker that assumed another metre has its downbeats in the wrong places.
        around = ops.window_series(prob, 1.0, 17.0, "centred", "box", "mean")
        accent_rel = accent - ops.window_series(accent, 1.0, 17.0, "centred", "box", "mean")
        if has_downbeats:
            weight = 0.15 if counting is None else 1.0
            evidence = np.where(inside, (prob - around) * (1.0 if counting is None else 0.5)
                                + weight * accent_rel, 0.0)
        else:
            evidence = np.where(inside, accent_rel, 0.0)
        if tempo_c.get("first_downbeat") is not None:
            evidence[int(np.argmin(np.abs(pulses - float(tempo_c["first_downbeat"]))))] += 10.0

        # 6. bars
        anchors = ctx.config.corrections.get("anchor") or []
        edits = 0
        if counting is None:
            lengths = mm.BAR_LENGTHS if has_downbeats else (3, 4)
            penalty = p["change_penalty"] if has_downbeats else 3.0
            lines = mm.free_bars(evidence, lengths, penalty)
            # second pass: where the evidence is weak, bars keep the length that the
            # confident part of the track has
            counts = np.diff(lines)
            sure = counts[prob[np.clip(lines[:-1], 0, n - 1)] >= 0.6]
            if len(sure) >= 4:
                values, freq = np.unique(sure, return_counts=True)
                lines = mm.free_bars(evidence, lengths, penalty, usual=int(values[np.argmax(freq)]))
            numbers = None
            sigs, groups, unit, source = None, None, 0, mm.ESTIMATED
        else:
            sigs, groups, unit, source = counting
            sound = int(np.argmax(matched & inside)) if (matched & inside).any() else zero
            lines, numbers, edits = self._guided(ctx, evidence, pulses, zero, counting, anchors, score,
                                                 has_downbeats, p, sound)
        shift = int(tempo_c.get("downbeat_shift", 0))
        if shift:
            lines = lines + shift
            source = mm.CORRECTED if source == mm.ESTIMATED else source
        lines, numbers = self._cover(lines, numbers, pulses, zero, ctx.duration)

        bars = len(lines) - 1
        signatures, groupings = [], []
        for b in range(bars):
            count = int(lines[b + 1] - lines[b])
            sig = group = None
            if sigs is not None and numbers is not None and 1 <= numbers[b] <= len(sigs):
                sig, group = sigs[numbers[b] - 1], groups[numbers[b] - 1]
            if sig is None or _bar_pulses(sig, unit) != count:
                sig, group = ((count, unit) if unit and sig is not None else (count, 0)), None
            if group is None or sum(group) != count:
                group = mm.default_grouping(sig[0], sig[1], unit)
                if sum(group) != count:
                    group = tuple([1] * count)
            signatures.append(sig)
            groupings.append(group)
        if numbers is None:
            first_full = int(np.argmax(lines >= zero)) if np.any(lines >= zero) else 0
            numbers = np.arange(bars) - first_full + 1
        line_prob = prob[np.clip(lines[:-1], 0, n - 1)]
        if not has_downbeats:
            bar_conf = np.full(bars, 0.3)
        elif source == mm.ESTIMATED:
            bar_conf = line_prob
        else:
            bar_conf = 0.5 + 0.5 * line_prob
        beat_act = ops.sample(activation.get("tracker.beat"), activation.start, activation.period, pulses)
        pulse_conf = np.where(matched, 1.0, np.clip(beat_act, 0.2, 0.9))
        pulse_conf[~inside] = 0.0

        m = mm.MetreMap(pulses, lines, groupings, signatures, unit, np.clip(bar_conf, 0, 1),
                        pulse_conf, numbers, regions, levels, source, edits)
        ctx.memo["metre"] = m
        return build_tracks(ctx, m) + [Metadata("metre.map", _to_dict(m), export=False)]

    @staticmethod
    def _guided(ctx, evidence, pulses, zero, counting, anchors, score, has_downbeats, p, sound):
        sigs, groups, unit, source = counting
        n = len(pulses)
        first_known = next((i for i, s in enumerate(sigs) if s is not None), 0)
        lengths_tail = [_bar_pulses(s, unit) for s in sigs[first_known:]]
        pins = {}
        for a in anchors:
            j = int(a["bar"]) - 1 - first_known
            if j >= 0:
                pins[j] = int(np.argmin(np.abs(pulses - float(a["time"]))))
        if first_known > 0:
            # a patch: bars before the first entry stay as estimated
            est = mm.free_bars(evidence, mm.BAR_LENGTHS if has_downbeats else (3, 4), p["change_penalty"])
            full = est[est >= zero]
            if len(full) > first_known:
                pins.setdefault(0, int(full[first_known]))
                head = est[est < full[first_known]]
            else:
                head = est[:0]
            lines, idx, edits = mm.guided_bars(evidence, lengths_tail, None, pins, lead=n)
            lines = np.concatenate([head, lines])
            numbers = np.concatenate([np.arange(len(head)) - len(head) + first_known + 1,
                                      idx + first_known + 1])
            return lines, numbers, edits
        if score is not None:
            lines, idx, edits = mm.guided_bars(evidence, lengths_tail, p["edit_penalty"], pins,
                                               lead=n, start_at=sound)
        else:
            # hand-written metre: followed exactly, starting in the first bar of the audio
            lines, idx, edits = mm.guided_bars(evidence, lengths_tail, None, pins, lead=zero)
        return lines, idx + 1, edits

    @staticmethod
    def _cover(lines, numbers, pulses, zero, duration):
        """Extend bar lines so that the first is at or before the start of
        the audio and the last at or after its end."""
        lines = [int(x) for x in lines]
        numbers = None if numbers is None else [int(x) for x in numbers]
        n = len(pulses)
        end = int(np.searchsorted(pulses, duration - 1e-6))            # first pulse at or after the end
        if len(lines) < 2:
            length = 4
            lines = [lines[0] if lines else zero, (lines[0] if lines else zero) + length]
            numbers = None
        first_len, last_len = lines[1] - lines[0], lines[-1] - lines[-2]
        while lines[0] > zero and lines[0] - first_len >= 0:
            lines.insert(0, lines[0] - first_len)
            if numbers is not None:
                numbers.insert(0, numbers[0] - 1)
        while lines[-1] < end and lines[-1] + last_len < n:
            lines.append(lines[-1] + last_len)
            if numbers is not None:
                numbers.append(numbers[-1] + 1)
        # one line at or before the start of the audio, one at or after its end, none beyond
        keep = [i for i, x in enumerate(lines) if 0 <= x < n]
        first = max([i for i in keep if lines[i] <= zero] or keep[:1])
        last = min([i for i in keep if lines[i] >= end] or keep[-1:])
        keep = [i for i in keep if first <= i <= last]
        lines = [lines[i] for i in keep]
        if numbers is not None:
            numbers = [numbers[i] for i in keep if i < len(numbers)][:len(lines) - 1]
            if len(numbers) < len(lines) - 1:
                numbers += list(range(numbers[-1] + 1, numbers[-1] + len(lines) - len(numbers)))
        return np.array(lines, dtype=np.int64), (None if numbers is None else np.array(numbers))


def _extend_margin(pulses, regions, duration):
    first, last = regions[0]["period"], regions[-1]["period"]
    return mm.extend(pulses, -MARGIN * first, duration + MARGIN * last, first, last)


def build_tracks(ctx, m: mm.MetreMap) -> list:
    """The exported tracks of a metre map."""
    duration = ctx.duration
    times = ctx.frame_times
    pos = [(Component(f"{level}.position", f"{level}s", "float32", monotonic=True, live="latency"),
            m.position(level, times)) for level in ("pulse", "beat", "bar")]
    tracks = [ContinuousTrack.from_signals("metre.position", ctx.period, pos)]

    # tempo and confidence, slowly varying
    slow_t = times[::SLOW]
    pulse_mid = 0.5 * (m.pulses[:-1] + m.pulses[1:])
    pulse_tempo = 60.0 / np.diff(m.pulses)
    bar_t = m.bar_times()
    beats_in_bar = np.array([len(g) for g in m.groupings], dtype=np.float64)
    beat_tempo = 60.0 * beats_in_bar / np.maximum(np.diff(bar_t), 1e-6)
    bar_index = np.clip(np.searchsorted(bar_t, slow_t, side="right") - 1, 0, m.bars - 1)
    beat_conf = m.pulse_confidence[m.beat_lines]
    slow = [(Component("pulse.tempo", "per minute", live="latency"), np.interp(slow_t, pulse_mid, pulse_tempo)),
            (Component("beat.tempo", "per minute", interpolation="step", live="latency"), beat_tempo[bar_index]),
            (Component("pulse.confidence", range=[0.0, 1.0], live="no"),
             _smooth_conf(m.pulses, m.pulse_confidence, slow_t)),
            (Component("beat.confidence", range=[0.0, 1.0], live="no"),
             _smooth_conf(m.pulses[m.beat_lines], beat_conf, slow_t)),
            (Component("bar.confidence", range=[0.0, 1.0], interpolation="step", live="no"),
             m.bar_confidence[bar_index])]
    tracks.append(ContinuousTrack.from_signals("metre.tempo", ctx.period * SLOW, slow))

    # bars
    labels, label_index = [], []
    for b in range(m.bars):
        text = m.describe_bar(b)
        if text not in labels:
            labels.append(text)
        label_index.append(labels.index(text))
    start = np.maximum(bar_t[:-1], 0.0)
    end = np.minimum(bar_t[1:], duration)
    keep = end - start > 0.25 * float(np.median(np.diff(m.pulses)))    # no sliver of a bar at either end
    bar_pulses = np.diff(m.bar_lines).astype(np.float64)
    full_len = np.diff(bar_t)
    tracks.append(EventTrack(
        "bar.bars", start[keep], (end - start)[keep], None, np.array(label_index)[keep],
        {"number": m.bar_numbers[keep], "pulses": bar_pulses[keep],
         "beats": beats_in_bar[keep], "unit": np.full(int(keep.sum()), m.unit),
         "numerator": np.array([s[0] for s in m.signatures])[keep],
         "denominator": np.array([s[1] for s in m.signatures])[keep],
         "tempo": (60.0 * bar_pulses / np.maximum(full_len, 1e-6))[keep],
         "length": full_len[keep], "confidence": m.bar_confidence[keep]},
        labels=labels, semantics=SEGMENT, source=m.source, live="no"))

    # beats
    bt = m.beat_times()
    inside = (bt[:-1] >= -1e-6) & (bt[:-1] < duration)
    bar_of = m.bar_of_pulse()
    in_bar = np.concatenate([np.arange(len(g)) for g in m.groupings]) if m.bars else np.zeros(0)
    lengths = np.concatenate([np.array(g) for g in m.groupings]) if m.bars else np.zeros(0)
    tracks.append(EventTrack(
        "beat.beats", np.maximum(bt[:-1][inside], 0.0), np.diff(bt)[inside],
        attributes={"index": in_bar[inside], "pulses": lengths[inside],
                    "bar": m.bar_numbers[bar_of[m.beat_lines[:-1]]][inside],
                    "weight": np.where(in_bar[inside] == 0, 3.0, 2.0),
                    "confidence": beat_conf[:-1][inside]},
        source=m.source, live="latency"))

    # pulses
    pin = (m.pulses >= -1e-6) & (m.pulses < duration) & (bar_of >= 0)
    tracks.append(EventTrack(
        "pulse.pulses", np.maximum(m.pulses[pin], 0.0),
        np.diff(np.append(m.pulses, m.pulses[-1]))[pin],
        attributes={"index": m.pulse_in_bar()[pin], "weight": m.pulse_weights()[pin],
                    "confidence": m.pulse_confidence[pin]},
        source=m.source, live="latency"))

    # tempo regions
    rs, rd, attrs = [], [], {"tempo": [], "residual": [], "rigid": []}
    for r in m.regions:
        a = max(float(m.pulses[r["first"]]), 0.0)
        z = min(float(m.pulses[min(r["last"], len(m.pulses) - 1)]), duration)
        if r is m.regions[-1]:
            z = duration
        if r is m.regions[0]:
            a = 0.0
        if z > a:
            rs.append(a)
            rd.append(z - a)
            attrs["tempo"].append(60.0 / r["period"])
            attrs["residual"].append(r["residual"])
            attrs["rigid"].append(1.0 if r["rigid"] else 0.0)
    tracks.append(EventTrack("tempo.regions", rs, rd, attributes=attrs, semantics=SEGMENT,
                             source=m.source, live="no"))

    # feel: where the tracker heard half or double time against the pulse
    names = {0.25: "quarter-time", 0.5: "half-time", 1.0: "normal", 2.0: "double-time",
             4.0: "quadruple-time"}
    spans, at = [], 0.0
    for a, z, ratio in sorted(m.levels):
        a, z = max(a, at), min(z, duration)
        if z - a < 1.0 or ratio not in names:
            continue
        if a > at:
            spans.append((at, a, 1.0))
        spans.append((a, z, float(ratio)))
        at = z
    if at < duration:
        spans.append((at, duration, 1.0))
    feel_labels = ["normal", "half-time", "double-time", "quarter-time", "quadruple-time"]
    tracks.append(EventTrack(
        "beat.feel", [a for a, _, _ in spans], [z - a for a, z, _ in spans],
        label=[feel_labels.index(names[r]) for _, _, r in spans],
        attributes={"ratio": [r for _, _, r in spans]}, labels=feel_labels, semantics=SEGMENT,
        source=m.source, live="no"))

    # whole-track facts
    inside_bars = [b for b in range(m.bars) if bar_t[b] < duration and bar_t[b + 1] > 0]
    counts = {}
    for b in inside_bars:
        counts[m.describe_bar(b)] = counts.get(m.describe_bar(b), 0) + 1
    main = max(counts, key=counts.get) if counts else ""
    in_audio = (m.pulses >= 0) & (m.pulses <= duration)
    tempo = 60.0 / float(np.median(np.diff(m.pulses[in_audio]))) if in_audio.sum() > 1 else 0.0
    tracks.append(Metadata("metre", {"metre": {
        "source": m.source, "tempo": round(tempo, 3), "main": main, "metres": counts,
        "bars": len(inside_bars), "unit": int(m.unit), "scoreEdits": int(m.edits),
        "rigid": bool(all(r["rigid"] for r in m.regions)), "regions": len(m.regions)}}))
    return tracks


def _smooth_conf(times, values, at):
    """Local mean of a per-event confidence, sampled at `at`."""
    if len(times) == 0:
        return np.zeros(len(at))
    k = np.ones(9) / 9.0
    padded = np.pad(values, 4, mode="edge")
    return np.interp(at, times, np.convolve(padded, k, mode="valid"))
