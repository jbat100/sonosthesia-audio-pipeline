"""Tight alignment of a score to the audio (design 5.5), for content that
needs exact timing: notes, drum hits, markers, lyrics.

Levels are tried in order and each is accepted only if the score's note
onsets then land on audio onsets throughout: an offset; an offset and a
tempo factor; a bar-by-bar map through the score-guided metre map; and a
warp by dynamic time warping. The metre map does not depend on any of
this: it uses the score's counting only."""
from __future__ import annotations

import numpy as np

from .. import score as score_io
from ..registry import Analyser
from ..tracks import Component, ContinuousTrack, EventTrack, Metadata
from . import spectral
from .metre import get_map, get_score

TOLERANCE = 0.03          # s: a score onset this close to an audio onset is matched
ACCEPT_SHARE = 0.6        # share of score onsets that must match
ACCEPT_RESIDUAL = 0.015   # s: median distance of the matched ones
DTW_HOP = 0.1             # s
WEAK = 0.5                # local share of matched onsets below which the alignment does not hold


def _nearest(sorted_times: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Signed distance from each t to the nearest of sorted_times."""
    if len(sorted_times) == 0:
        return np.full(len(t), np.inf)
    i = np.clip(np.searchsorted(sorted_times, t), 1, len(sorted_times) - 1) if len(sorted_times) > 1 \
        else np.zeros(len(t), dtype=np.int64)
    if len(sorted_times) == 1:
        return sorted_times[0] - t
    a, b = sorted_times[i - 1] - t, sorted_times[i] - t
    return np.where(np.abs(a) <= np.abs(b), a, b)


def quality(mapped: np.ndarray, audio_onsets: np.ndarray, duration: float):
    """(share matched, median residual) of mapped score onsets that fall
    inside the audio."""
    inside = (mapped >= 0) & (mapped <= duration)
    if inside.sum() < 4:
        return 0.0, np.inf
    d = np.abs(_nearest(audio_onsets, mapped[inside]))
    hit = d <= TOLERANCE
    return float(hit.mean()), float(np.median(d[hit])) if hit.any() else np.inf


def best_offset(score_onsets, audio_onsets, scale: float = 1.0, limit: float = 60.0,
                step: float = 0.005, score_weights=None, audio_weights=None):
    """The offset at which the scaled score onsets best meet the audio
    onsets: the peak of the histogram of pairwise time differences, each
    pair weighted by how strong both onsets are. The weights matter: on a
    steady pattern every shift by one pulse matches as many onsets, and only
    the accents tell the shifts apart. Returns (offset, votes)."""
    s = np.asarray(score_onsets) * scale
    ws = np.ones(len(s)) if score_weights is None else np.asarray(score_weights, dtype=np.float64)
    wa = np.ones(len(audio_onsets)) if audio_weights is None else np.asarray(audio_weights, dtype=np.float64)
    edges = np.arange(-limit, limit + step, step)
    hist = np.zeros(len(edges) - 1)
    for part in np.array_split(np.arange(len(s)), max(1, len(s) // 512)):
        diff = (audio_onsets[None, :] - s[part, None]).ravel()
        weight = (wa[None, :] * ws[part, None]).ravel()
        hist += np.histogram(diff, bins=edges, weights=weight)[0]
    smooth = np.convolve(hist, [0.25, 0.5, 1.0, 0.5, 0.25], mode="same")
    k = int(np.argmax(smooth))
    return float(edges[k] + step / 2), float(smooth[k])


def refine_linear(score_onsets, audio_onsets, scale: float, offset: float):
    """Least-squares offset and scale over the matched pairs."""
    for _ in range(3):
        mapped = score_onsets * scale + offset
        d = _nearest(audio_onsets, mapped)
        hit = np.abs(d) <= TOLERANCE
        if hit.sum() < 8:
            break
        x, y = score_onsets[hit], (mapped + d)[hit]
        if np.ptp(x) < 5.0:                       # too short a span to fit a tempo factor
            offset += float(np.median(d[hit]))
            break
        scale, offset = (float(v) for v in np.polyfit(x, y, 1))
    return scale, offset


def _score_features(score, hop: float, frames: int) -> np.ndarray:
    """[13, frames]: chroma of the sounding notes and an onset row."""
    out = np.zeros((13, frames))
    for track in score.tracks:
        a = np.clip((track.start / hop).astype(int), 0, frames - 1)
        np.add.at(out[12], a, track.velocity / 127.0)
        if track.drums:
            continue
        z = np.clip(np.ceil((track.start + track.duration) / hop).astype(int), a + 1, frames)
        for i in range(len(a)):
            out[int(track.pitch[i]) % 12, a[i]:z[i]] += track.velocity[i] / 127.0
    return out


def _audio_features(ctx, hop: float, onset_t, onset_s) -> np.ndarray:
    chroma = spectral.chroma_power(ctx)
    per = max(1, int(round(hop / ctx.period)))
    frames = chroma.shape[1] // per
    pooled = chroma[:, :frames * per].reshape(12, frames, per).mean(axis=2)
    out = np.zeros((13, frames))
    out[:12] = np.sqrt(pooled)
    np.add.at(out[12], np.clip((onset_t / hop).astype(int), 0, frames - 1), onset_s)
    return out


def _normalise(f: np.ndarray) -> np.ndarray:
    f = f.copy()
    f[:12] /= np.linalg.norm(f[:12], axis=0, keepdims=True) + 1e-9
    f[12] = np.minimum(f[12] / (np.percentile(f[12][f[12] > 0], 90) if np.any(f[12] > 0) else 1.0), 1.0)
    return np.concatenate([f, np.full((1, f.shape[1]), 0.1)])     # no frame is all zero


def warp(ctx, score, onset_t, onset_s):
    """Anchor points (score time, audio time) from DTW of chroma and onsets."""
    import librosa
    hop = DTW_HOP
    sf = _normalise(_score_features(score, hop, int(np.ceil(score.duration / hop)) + 1))
    af = _normalise(_audio_features(ctx, hop, onset_t, onset_s))
    if sf.shape[1] < 8 or af.shape[1] < 8:
        return None
    # a score clearly shorter than the audio is laid inside it (extra audio at either
    # end is allowed); otherwise the two are matched end to end
    inside = sf.shape[1] < 0.9 * af.shape[1]
    _, path = librosa.sequence.dtw(X=sf, Y=af, metric="cosine", subseq=inside)
    path = path[::-1]
    s_idx, a_idx = path[:, 0], path[:, 1]
    # one audio frame per score frame (the median of those it was matched with)
    frames = np.unique(s_idx)
    audio = np.array([np.median(a_idx[s_idx == f]) for f in frames])
    audio = np.maximum.accumulate(audio)
    step = max(1, int(round(1.0 / hop)))            # an anchor per second of score
    xs, ys = frames[::step] * hop, audio[::step] * hop
    return (xs, ys) if len(xs) >= 2 else None


def refine_anchors(anchors, score_onsets, audio_onsets, score_weights, audio_weights,
                   window: float = 3.0, reach: float = 0.5):
    """Correct a warp locally. Around each anchor, the score onsets mapped
    by the warp are shifted to where they best meet the audio onsets
    (weighted, so that accents decide between shifts of one pulse); then a
    last step removes the median distance that is left."""
    xs, ys = anchors
    out = ys.copy()
    mapped = np.interp(score_onsets, xs, ys)
    for i, x in enumerate(xs):
        sel = np.abs(score_onsets - x) <= window
        near = np.abs(audio_onsets - ys[i]) <= window + reach
        if sel.sum() >= 6 and near.sum() >= 6:
            shift, _ = best_offset(mapped[sel], audio_onsets[near], limit=reach,
                                   score_weights=score_weights[sel], audio_weights=audio_weights[near])
            out[i] += shift
    out = np.maximum.accumulate(out)
    mapped = np.interp(score_onsets, xs, out)
    d = _nearest(audio_onsets, mapped)
    close = np.abs(d) <= 2 * TOLERANCE
    for i, x in enumerate(xs):
        sel = close & (np.abs(score_onsets - x) <= 1.0)
        if sel.sum() >= 4:
            out[i] += float(np.median(d[sel]))
    return xs, np.maximum.accumulate(out)


class ScoreAlignment(Analyser):
    name = "score.align"
    provides = "score"
    requires = ("onsets",)
    optional = ("metre",)
    uses_stems = True

    def params(self, ctx):
        from .. import audio as audio_io
        from pathlib import Path
        merged = super().params(ctx)
        path = ctx.config.score
        merged["score"] = audio_io.file_hash(path) if path and Path(path).is_file() else None
        return merged

    def run(self, ctx):
        score = get_score(ctx)
        if score is None:
            return []
        if not score.has_notes:
            return [Metadata("alignment", {"alignment": {
                "level": "none", "reason": "the score has no notes; its counting is still used"}})]
        mix = ctx.events("mix.onsets").of_channel("full")
        audio_t, audio_s = mix.start, mix.attributes["strength"]
        drums = ctx.events("drums.onsets")
        score_t, score_v = score.all_onsets()
        drum_t, drum_v = score.all_onsets(drums_only=True)
        # drums against the drum stem give the cleanest timing, when both exist
        if len(drum_t) >= 16 and drums is not None and len(drums) >= 16:
            fit_score, fit_w = drum_t, drum_v
            fit_audio, fit_aw = drums.start, drums.attributes["strength"]
        else:
            fit_score, fit_w = score_t, score_v
            fit_audio, fit_aw = audio_t, audio_s
        # notes struck together count once, with their velocities added
        fit_score, inverse = np.unique(np.round(fit_score, 4), return_inverse=True)
        fit_w = np.bincount(inverse, weights=fit_w / 127.0)
        fit_aw = fit_aw.astype(np.float64)
        slow = ctx.frame_times[::16]

        def map_times(t, anchors):
            xs, ys = anchors
            t = np.asarray(t, dtype=np.float64)
            out = np.interp(t, xs, ys)
            # beyond the anchors, continue at the end slopes
            lo = (ys[1] - ys[0]) / max(xs[1] - xs[0], 1e-9)
            hi = (ys[-1] - ys[-2]) / max(xs[-1] - xs[-2], 1e-9)
            out = np.where(t < xs[0], ys[0] + (t - xs[0]) * lo, out)
            return np.where(t > xs[-1], ys[-1] + (t - xs[-1]) * hi, out)

        def assess(anchors):
            """Share matched, residual, confidence over time and the share of
            the aligned span where the alignment is weak."""
            mapped = map_times(fit_score, anchors)
            share, residual = quality(mapped, fit_audio, ctx.duration)
            d = np.abs(_nearest(fit_audio, mapped))
            order = np.argsort(mapped)
            ms, hs = mapped[order], (d[order] <= TOLERANCE).astype(np.float64)
            cum = np.concatenate([[0.0], np.cumsum(hs)])
            lo = np.searchsorted(ms, slow - 2.0)
            hi = np.searchsorted(ms, slow + 2.0)
            some = hi - lo >= 3
            conf = np.zeros(len(slow))
            conf[some] = (cum[hi] - cum[lo])[some] / (hi - lo)[some]
            weak = some & (conf < WEAK)
            return share, residual, conf, weak, float(weak.sum() / max(some.sum(), 1))

        candidates = []        # (level, anchors, detail)

        # 1. offset
        offset, _ = best_offset(fit_score, fit_audio, score_weights=fit_w, audio_weights=fit_aw)
        d = _nearest(fit_audio, fit_score + offset)
        hit = np.abs(d) <= TOLERANCE
        if hit.any():
            offset += float(np.median(d[hit]))
        candidates.append(("offset", (np.array([0.0, score.duration]),
                                      np.array([offset, offset + score.duration])),
                           {"offset": round(offset, 4), "scale": 1.0}))

        def good(result):
            share, residual, _, _, weak_share = result
            return share >= ACCEPT_SHARE and residual <= ACCEPT_RESIDUAL and weak_share <= 0.2

        results = [assess(candidates[0][1])]
        # 2. offset and scale
        if not good(results[-1]):
            best = (0.0, 1.0, 0.0)
            scales = list(np.arange(0.92, 1.0801, 0.002))
            m = get_map(ctx) if ctx.has("metre") else None
            bars = score.bars()
            if m is not None and bars and m.unit:
                # the metre map knows the tempo of the audio: search around the ratio
                # of its pulse to the nominal pulse of the score as well
                inside = m.pulses[(m.pulses >= 0) & (m.pulses <= ctx.duration)]
                ratio = float(np.median(np.diff(inside))) / (bars[0].quarter * 4.0 / m.unit)
                if not 0.92 <= ratio <= 1.08:
                    scales += list(ratio * np.arange(0.97, 1.0301, 0.002))
            strongest = np.sort(np.argsort(fit_w)[-600:])           # enough to vote with
            for scale in scales:
                off, votes = best_offset(fit_score[strongest], fit_audio, scale, step=0.01,
                                         score_weights=fit_w[strongest], audio_weights=fit_aw)
                if votes > best[0]:
                    best = (votes, float(scale), off)
            scale, offset = refine_linear(fit_score, fit_audio, best[1], best[2])
            candidates.append(("scale", (np.array([0.0, score.duration]),
                                         np.array([offset, offset + scale * score.duration])),
                               {"offset": round(offset, 4), "scale": round(scale, 5)}))
            results.append(assess(candidates[-1][1]))
        # 3. bar by bar, through the score-guided metre map: the score's bar lines are
        # already laid on the audio by counting, which survives tempo differences
        if not good(results[-1]):
            m = get_map(ctx) if ctx.has("metre") else None
            bars = score.bars()
            if m is not None and m.source == "score-guided" and len(bars) >= 2:
                lines = m.bar_times()[:-1]
                xs, ys, seen = [], [], set()
                for line, number in zip(lines, m.bar_numbers):
                    if 1 <= number <= len(bars) and number not in seen:
                        seen.add(int(number))
                        xs.append(bars[int(number) - 1].time)
                        ys.append(float(line))
                order = np.argsort(xs)
                xs, ys = np.array(xs)[order], np.maximum.accumulate(np.array(ys)[order])
                if len(xs) >= 2:
                    candidates.append(("bars", (xs, ys), {}))
                    results.append(assess(candidates[-1][1]))
        # 4. warp by dynamic time warping, when nothing simpler holds
        if not good(results[-1]):
            found = warp(ctx, score, audio_t, audio_s)
            if found is not None:
                found = refine_anchors(found, fit_score, fit_audio, fit_w, fit_aw)
                candidates.append(("warp", found, {}))
                results.append(assess(found))

        report = {"level": "none", "tried": [
            {"level": c[0], "matched": round(r[0], 3),
             "residual": None if not np.isfinite(r[1]) else round(r[1], 4), "weak": round(r[4], 3)}
            for c, r in zip(candidates, results)]}
        chosen = next((i for i, r in enumerate(results) if good(r)), None)
        if chosen is None:
            # nothing holds throughout: keep the level that holds over most of the track
            usable_levels = [i for i, r in enumerate(results) if r[0] >= 0.4 and r[1] <= 2 * ACCEPT_RESIDUAL]
            chosen = min(usable_levels, key=lambda i: results[i][4]) if usable_levels else None
        if chosen is None:
            ctx.log("    score: no alignment tight enough to transfer notes ("
                    + ", ".join(f"{c[0]} {r[0]:.0%}" for c, r in zip(candidates, results)) + ")")
            return [Metadata("alignment", {"alignment": report})]
        level, anchors, detail = candidates[chosen]
        share, residual, conf, weak, _ = results[chosen]
        spans, begin = [], None
        for i, flag in enumerate(np.append(weak, False)):
            if flag and begin is None:
                begin = slow[i]
            if not flag and begin is not None:
                last = slow[min(i, len(slow) - 1)]
                if last - begin >= 4.0:
                    spans.append([round(float(begin), 2), round(float(last), 2)])
                begin = None
        report.update(level=level, matched=round(share, 3), residual=round(residual, 4),
                      unaligned=spans, **detail)
        if spans:
            ctx.log(f"    score: aligned by {level}, except {len(spans)} span(s) left to estimation")

        def to_audio(t):
            return map_times(t, anchors)

        def usable(t):
            ok = (t >= 0) & (t < ctx.duration)
            for a, z in spans:
                ok &= ~((t >= a) & (t < z))
            return ok

        tracks = [Metadata("alignment", {"alignment": report}),
                  ContinuousTrack.from_signals("alignment", ctx.period * 16, [
                      (Component("alignment.confidence", range=[0.0, 1.0], live="no"), conf)])]
        notes = [t for t in score.tracks if not t.drums and len(t.start)]
        if notes:
            start = np.concatenate([to_audio(t.start) for t in notes])
            end = np.concatenate([to_audio(t.start + t.duration) for t in notes])
            keep = usable(start)
            tracks.append(EventTrack(
                "score.notes", start[keep], np.maximum(end - start, 0.0)[keep],
                np.concatenate([np.full(len(t.start), i) for i, t in enumerate(notes)])[keep],
                attributes={"pitch": np.concatenate([t.pitch for t in notes])[keep],
                            "velocity": np.concatenate([t.velocity for t in notes])[keep] / 127.0},
                channels=[t.name for t in notes], source="score-aligned", live="no"))
        hits = [t for t in score.tracks if t.drums and len(t.start)]
        if hits:
            classes = sorted(set(score_io.GM_DRUMS.values())) + ["other"]
            start = np.concatenate([to_audio(t.start) for t in hits])
            pitch = np.concatenate([t.pitch for t in hits])
            keep = usable(start)
            label = np.array([classes.index(score_io.GM_DRUMS.get(int(p), "other")) for p in pitch])
            tracks.append(EventTrack(
                "score.hits", start[keep], np.zeros(int(keep.sum())), None, label[keep],
                attributes={"velocity": np.concatenate([t.velocity for t in hits])[keep] / 127.0,
                            "pitch": pitch[keep]},
                labels=classes, source="score-aligned", live="no"))
        for name, items in (("score.markers", score.markers), ("score.lyrics", score.lyrics)):
            if items:
                texts = sorted({text for _, text in items})
                at = to_audio(np.array([t for t, _ in items]))
                keep = (at >= 0) & (at < ctx.duration)
                tracks.append(EventTrack(
                    name, at[keep], None, None,
                    np.array([texts.index(text) for _, text in items])[keep],
                    labels=texts, source="score-aligned", live="no"))
        return tracks
