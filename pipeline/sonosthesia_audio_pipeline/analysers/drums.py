"""Layer 1: drum hits by frequency band, kick and snare rate, blast beats.

Hits are found on the drum stem as spectral rises in four bands, and
classed by which bands rise together:

- kick: the sub and bass band;
- snare: body (150-400 Hz) together with noise (1.5-6 kHz) that lasts;
- hat: above 7 kHz alone; a cymbal when it rings;
- tom: body without noise or sub.

Thresholds are relative to the strongest rises of each band in the track,
so they follow the kit and the mix. Without a drum stem there are no hits:
on a full mix the bass and the other instruments rise in the same bands,
and against hits from the drum stem of the same tracks fewer than half of
the kicks found that way were kicks. A transcription model can replace
this analyser under the same capability."""
from __future__ import annotations

import numpy as np

from ..registry import Analyser
from ..tracks import Component, ContinuousTrack, EventTrack, Metadata, SEGMENT
from . import onsets, separation, spectral

CLASSES = ["kick", "snare", "hat", "tom", "cymbal"]
KICK, SNARE, HAT, TOM, CYMBAL = range(5)
BANDS = {"sub": (0.0, 110.0), "body": (150.0, 400.0), "noise": (1500.0, 6000.0), "high": (7000.0, 1e9)}
MERGE = 0.03            # s: rises this close together are one stroke
RING = 0.3              # s: a high hit that takes longer than this to fall 20 dB is a cymbal
SCORE_CLASSES = {"kick": KICK, "snare": SNARE, "clap": SNARE, "hat": HAT, "hat_open": HAT,
                 "tom": TOM, "crash": CYMBAL, "ride": CYMBAL}
BLAST_RATE = 5.0        # hits per second of both kick and snare
BLAST_MIN = 1.0         # s
RATE_GAP = 2.0          # s: a longer interval between hits has no rate
# dB below the loud strokes of a band at which a stroke still counts for its class
LEVEL_SPAN = {"sub": 15.0, "body": 15.0, "noise": 18.0, "high": 25.0}
VELOCITY_SPAN = 30.0    # dB below the loud strokes at which velocity reaches 0


def band_envelopes(mel: np.ndarray, centres: np.ndarray, ref: float) -> dict:
    """{band: (flux envelope, scale, level in dB)} of a mel power spectrogram."""
    out = {}
    for name, (lo, hi) in BANDS.items():
        mask = (centres >= lo) & (centres < hi)
        env = onsets.flux_envelope(onsets.compress(mel[mask], ref))
        level = 10 * np.log10(mel[mask].sum(axis=0) + ref)
        out[name] = (env, max(onsets.flux_scale(env), 1e-9), level)
    return out


def _decay(level: np.ndarray, frame: int, period: float, limit: float = 1.0) -> float:
    """Seconds for a band level to fall 20 dB from its peak after a frame."""
    end = min(len(level), frame + int(limit / period))
    seg = level[frame:end]
    if len(seg) < 2:
        return 0.0
    k = int(np.argmax(seg[:6]))
    below = np.nonzero(seg[k:] < seg[k] - 20.0)[0]
    return float((below[0] if len(below) else len(seg) - k) * period)


def classify(mel: np.ndarray, centres: np.ndarray, period: float, window: float, ref: float,
             sensitivity: float = 0.2):
    """Drum hits of a mel power spectrogram of drums: (time, class,
    velocity) arrays, in time order."""
    env = band_envelopes(mel, centres, ref)
    n = mel.shape[1]
    floor = onsets.MIN_FLUX
    # candidate strokes: peaks of any band, merged when close
    cand = []
    for name, (e, scale, _) in env.items():
        for f in onsets.pick_peaks(e, max(sensitivity * scale, floor)):
            cand.append(int(f))
    if not cand:
        z = np.zeros(0)
        return z, z.astype(np.int64), z
    cand = np.sort(np.array(cand))
    gap = max(1, int(round(MERGE / period)))
    groups, start = [], 0
    for i in range(1, len(cand) + 1):
        if i == len(cand) or cand[i] - cand[i - 1] > gap:
            groups.append(cand[start:i])
            start = i
    def strength(name, lo, hi):
        e, scale, _ = env[name]
        seg = e[lo:hi + 1]
        k = int(np.argmax(seg))
        return float(seg[k] / scale), lo + k

    # what each stroke does in each band: rise (relative to the strongest
    # rises of the band), frame of the rise, level reached
    strokes = []
    for g in groups:
        lo, hi = max(int(g[0]) - 1, 0), min(int(g[-1]) + 1, n - 1)
        rise = {name: strength(name, lo, hi) for name in env}
        level = {name: float(env[name][2][f:f + 5].max()) for name, (_, f) in rise.items()}
        strokes.append((rise, level))
    # A rise in dB says that something started, not how loud it is: the
    # noise of a snare also rises in the sub band, from nothing to very
    # little. So a class also needs the level its band reaches in this track.
    top = {}
    for name in env:
        levels = [level[name] for rise, level in strokes if rise[name][0] >= sensitivity]
        top[name] = float(np.percentile(levels, 90)) if levels else np.inf

    times, classes, velocity = [], [], []
    for rise, level in strokes:
        sub, body, noise, high = (rise[k][0] for k in ("sub", "body", "noise", "high"))
        loud = {k: level[k] >= top[k] - LEVEL_SPAN[k] for k in env}
        found = []
        is_kick = sub >= sensitivity and loud["sub"]
        if is_kick:
            found.append((KICK, "sub"))
        # a snare is noise that lasts, over a body; the click of a kick is noise that does not
        noise_len = _decay(env["noise"][2], rise["noise"][1], period, 0.5)
        is_snare = noise >= max(sensitivity, 0.25) and body >= 0.15 and noise_len >= 0.045             and loud["noise"] and (not is_kick or noise >= 0.6)
        if is_snare:
            found.append((SNARE, "noise"))
        elif high >= sensitivity and noise < 0.6 and loud["high"]:
            ring = _decay(env["high"][2], rise["high"][1], period)
            found.append((CYMBAL if ring >= RING else HAT, "high"))
        if not is_snare and not is_kick and body >= max(2 * sensitivity, 0.4) and noise < 0.25                 and loud["body"]:
            found.append((TOM, "body"))
        if not found:
            continue
        # one stroke, one time: the earliest band to rise (the sub band of a kick lags its click)
        risen = [onsets.refine(env[k][0], np.array([rise[k][1]]))[0] for k in env
                 if rise[k][0] >= sensitivity]
        at = min(risen) * period + onsets.WINDOW_LEAD * window
        for cls, band in found:
            times.append(max(float(at), 0.0))
            classes.append(cls)
            velocity.append(float(np.clip(1.0 + (level[band] - top[band]) / VELOCITY_SPAN, 0.05, 1.0)))
    order = np.argsort(times, kind="stable")
    return (np.array(times)[order], np.array(classes, dtype=np.int64)[order],
            np.array(velocity)[order])


def stem_hits(ctx, sensitivity: float = 0.2):
    """(times, classes, velocity) of the hits on the drum stems, or None
    without a drum stem. Memoised for the run."""
    key = ("drum_hits", sensitivity)
    if key not in ctx.memo:
        stems = separation.with_role(ctx, "drums")
        if not stems:
            ctx.memo[key] = None
        else:
            ref = onsets.reference_power(spectral.mel_power(ctx, "mix")[:, :ctx.frames])
            mel = sum(spectral.mel_power(ctx, s)[:, :ctx.frames] for s in stems)
            ctx.memo[key] = classify(mel, spectral.mel_centres(ctx), ctx.period,
                                     ctx.n_fft / ctx.sr, ref, sensitivity)
    return ctx.memo[key]


def interval_rate(hits: np.ndarray, times: np.ndarray, gap: float = RATE_GAP) -> np.ndarray:
    """Hits per second at each time: the inverse of the interval between
    the neighbouring hits, with no window. 0 outside the hits and across
    intervals longer than `gap`."""
    hits = np.asarray(hits, dtype=np.float64)
    out = np.zeros(len(times))
    if len(hits) < 2:
        return out
    i = np.searchsorted(hits, times, side="right") - 1
    ok = (i >= 0) & (i < len(hits) - 1)
    interval = np.diff(hits)[np.clip(i, 0, len(hits) - 2)]
    ok &= interval <= gap
    out[ok] = 1.0 / np.maximum(interval[ok], 1e-3)
    return out


def blasts(kicks: np.ndarray, snares: np.ndarray, rate: float = BLAST_RATE,
           least: float = BLAST_MIN) -> list:
    """[(start, end, hits per second)] of passages where kick and snare both
    run faster than `rate`."""
    def runs(hits):
        out, start = [], None
        for i in range(1, len(hits)):
            fast = hits[i] - hits[i - 1] <= 1.0 / rate
            if fast and start is None:
                start = i - 1
            if not fast and start is not None:
                out.append((hits[start], hits[i - 1]))
                start = None
        if start is not None:
            out.append((hits[start], hits[-1]))
        return out
    found = []
    for a, z in runs(np.asarray(snares)):
        for c, d in runs(np.asarray(kicks)):
            lo, hi = max(a, c), min(z, d)
            if hi - lo >= least:
                count = int(((kicks >= lo) & (kicks <= hi)).sum() + ((snares >= lo) & (snares <= hi)).sum())
                found.append((float(lo), float(hi), count / (hi - lo)))
    return found


class DrumHits(Analyser):
    name = "drums.bands"
    version = "2"
    provides = "drums"
    requires = ("onsets",)
    optional = ("score",)
    uses_stems = True
    defaults = {"sensitivity": 0.2}

    def run(self, ctx):
        scored = ctx.events("score.hits")
        if scored is not None and len(scored):
            keep = np.array([scored.labels[int(i)] in SCORE_CLASSES for i in scored.label])
            times = scored.start[keep]
            classes = np.array([SCORE_CLASSES[scored.labels[int(i)]] for i in scored.label[keep]],
                               dtype=np.int64)
            velocity = scored.attributes["velocity"][keep]
            source = "score-aligned"
        else:
            found = stem_hits(ctx, ctx._params["sensitivity"])
            if found is None:
                return []
            times, classes, velocity = found
            source = "estimated"
        tracks = [EventTrack("drums.hits", times, np.zeros(len(times)), None, classes,
                             attributes={"velocity": velocity}, labels=CLASSES,
                             source=source, live="partly")]
        t = ctx.frame_times
        kicks, snares = times[classes == KICK], times[classes == SNARE]
        tracks.append(ContinuousTrack.from_signals("drums.rates", ctx.period, [
            (Component("drums.kick.rate", "per second", "uint16", interpolation="step", live="latency"),
             interval_rate(kicks, t)),
            (Component("drums.snare.rate", "per second", "uint16", interpolation="step", live="latency"),
             interval_rate(snares, t))]))
        found = blasts(kicks, snares)
        tracks.append(EventTrack("drums.blast", [b[0] for b in found], [b[1] - b[0] for b in found],
                                 attributes={"rate": [b[2] for b in found]}, semantics=SEGMENT,
                                 source=source, live="no"))
        counts = {CLASSES[c]: int((classes == c).sum()) for c in range(len(CLASSES))}
        tracks.append(Metadata("drums", {"drums": {"source": source, "hits": counts}}))
        return tracks
