"""Layer 1: pitch and notes of the monophonic stems (bass, and a vocal or
melody stem), with probabilistic YIN on a decimated signal."""
from __future__ import annotations

import numpy as np

from ..registry import Analyser
from ..tracks import Component, ContinuousTrack, EventTrack, Metadata
from . import layers, separation

# role -> (lowest Hz, highest Hz, decimation, analysis frame in decimated samples)
RANGES = {"bass": (30.0, 400.0, 8, 512), "melody": (80.0, 1600.0, 4, 1024)}
MIN_NOTE = 0.055        # s
SETTLE = 4              # frames a new pitch must last to start a note
REARTICULATE = 0.3      # onset strength that splits a held pitch into two notes


def midi(f):
    return 69.0 + 12.0 * np.log2(np.maximum(f, 1e-6) / 440.0)


def track_pitch(y: np.ndarray, sr: int, hop: int, frames: int, role: str, resolution: float):
    """(MIDI pitch, voiced, probability) per analysis frame."""
    import librosa
    from scipy import signal as sps
    fmin, fmax, decimate, frame = RANGES[role]
    while hop % decimate:
        decimate //= 2
    yd = sps.resample_poly(y, 1, decimate).astype(np.float32) if decimate > 1 else y
    f0, voiced, prob = librosa.pyin(yd, fmin=fmin, fmax=fmax, sr=sr / decimate, frame_length=frame,
                                    hop_length=hop // decimate, resolution=resolution,
                                    fill_na=None, center=True)

    def fit(x, fill):
        x = np.asarray(x)[:frames]
        return np.concatenate([x, np.full(frames - len(x), fill, dtype=x.dtype)])
    return midi(fit(f0, fmin)), fit(voiced, False).astype(bool), fit(prob, 0.0)


def hold(values: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Values where valid, the last valid value elsewhere (the first one
    before it); zeros when nothing is valid."""
    if not valid.any():
        return np.zeros(len(values))
    index = np.where(valid, np.arange(len(values)), -1)
    np.maximum.accumulate(index, out=index)
    index[index < 0] = int(np.argmax(valid))
    return values[index]


def notes(pitch: np.ndarray, voiced: np.ndarray, prob: np.ndarray, period: float,
          onsets_at=None):
    """Note segments of a pitch track: (start frame, end frame, pitch). A
    note ends where the voice stops, where the pitch settles on another
    semitone, or where the stem is struck again."""
    from scipy.ndimage import median_filter
    semis = np.rint(median_filter(pitch, size=5, mode="nearest")).astype(np.int64)
    strikes = set(int(round(t / period)) for t in (onsets_at if onsets_at is not None else []))
    least = max(2, int(round(MIN_NOTE / period)))
    out = []
    for a, b in layers.runs(voiced):
        start, current = a, semis[a]
        i = a + 1
        while i <= b:
            change = (i + SETTLE <= b and semis[i] != current
                      and bool(np.all(semis[i:i + SETTLE] == semis[i])))
            strike = i < b and i in strikes and i - start >= least
            if i == b or change or strike:
                if i - start >= least:
                    out.append((start, i, float(np.median(pitch[start:i]))))
                if i < b:
                    start, current = i, semis[i]
            i += 1
    return out


class StemPitch(Analyser):
    name = "pitch.pyin"
    version = "2"
    provides = "pitch"
    requires = ("features", "onsets")
    uses_stems = True
    defaults = {"resolution": 0.2, "span": 30.0, "floor": -55.0}

    def run(self, ctx):
        p = ctx._params
        tracks, summary = [], {}
        for role in ("bass", "melody"):
            for name in separation.with_role(ctx, role):
                _, loud = ctx.component(f"{name}.loudness")
                thr = layers.threshold_of(loud, p["span"], p["floor"])
                if thr is None:
                    continue
                pitch, voiced, prob = track_pitch(ctx.stems[name], ctx.sr, ctx.hop, ctx.frames, role,
                                                  p["resolution"])
                voiced &= loud > thr
                lo, hi = (float(midi(RANGES[role][k])) for k in (0, 1))
                tracks.append(ContinuousTrack.from_signals(f"{name}.pitch", ctx.period, [
                    (Component(f"{name}.pitch", "MIDI note", "uint16", range=[lo, hi], live="latency"),
                     hold(pitch, voiced)),
                    (Component(f"{name}.voicing", "", "uint8", range=[0.0, 1.0], live="latency"),
                     np.where(voiced, prob, 0.0))]))
                struck = ctx.events(f"{name}.onsets")
                at = struck.start[struck.attributes["strength"] >= REARTICULATE] \
                    if struck is not None and len(struck) else None
                found = notes(pitch, voiced, prob, ctx.period, at)
                span = max(float(np.percentile(loud, 95)) - thr, 1.0)
                tracks.append(EventTrack(
                    f"{name}.notes", [a * ctx.period for a, _, _ in found],
                    [(b - a) * ctx.period for a, b, _ in found],
                    attributes={"pitch": [round(q) for _, _, q in found],
                                "velocity": [float(np.clip((loud[a:b].max() - thr) / span, 0.0, 1.0))
                                             for a, b, _ in found],
                                "confidence": [float(prob[a:b].mean()) for a, b, _ in found]},
                    live="no"))
                summary[name] = {"notes": len(found), "voiced": round(float(voiced.mean()), 3)}
        if tracks:
            tracks.append(Metadata("pitch", {"pitch": summary}))
        return tracks
