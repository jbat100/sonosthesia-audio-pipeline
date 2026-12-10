"""Layer 3: harmony. Chroma, key (global and local), chords, position on
the circle of fifths, majorness, clarity and harmonic tension.

Chroma comes from a long-window spectrum of the decimated signal (about
2.7 Hz per bin, so that semitones separate down to the bass), tuned to the
track, and without the drum stem where there are stems. Keys are found by
correlation with the Krumhansl key profiles, chords by triad templates,
both smoothed with a Viterbi pass. Clarity says how well any of it fits:
on distorted or atonal material it is low, and chords and keys there mean
little."""
from __future__ import annotations

import numpy as np

from ..registry import Analyser, AnalysisError
from ..tracks import Component, ContinuousTrack, EventTrack, Metadata, SEGMENT
from . import separation
from .metre import get_map
from .pitch import hold

NOTES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
MAJOR = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
MINOR = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])
MAJOR_SCALE = (0, 2, 4, 5, 7, 9, 11)
MINOR_SCALE = (0, 2, 3, 5, 7, 8, 10, 11)        # natural minor and its raised seventh
N_FFT = 4096
BAND = (55.0, 2000.0)
BASS_BAND = (40.0, 260.0)
NO_CHORD = 24
FLOOR = 41              # bins over which the local level of the spectrum is taken
PEAK = 1.5              # how far above that level a peak of the spectrum must stand
EMISSION = 10.0         # scale of similarities and correlations in the Viterbi passes
CHORD_STAY = 2.5        # cost of changing chord, in units of the emission scale
KEY_STAY = 12.0
KEY_SPAN = 8            # bars on each side that a local key looks at
DIATONIC = 0.04         # similarity a chord gains by lying in the local key
HOME = 0.05             # correlation the key of the whole track gains as a local key
UNCLEAR = 0.1           # how much better no chord must fit than the best triad to be chosen


# ---------------------------------------------------------------------- chroma

def decimation(sr: int, hop: int) -> int:
    decimate = 4
    while decimate > 1 and (hop % decimate or sr / decimate < 8000):
        decimate //= 2
    return decimate


def class_weights(freqs: np.ndarray, tuning: float, band: tuple) -> np.ndarray:
    """[12, bins]: how much of the energy of each spectrum bin goes to each
    pitch class. A bin counts for the class it is nearest to, less the
    further it is from the pitch, and nothing half way between two; the
    middle octaves count more than the low and the high ones."""
    out = np.zeros((12, len(freqs)))
    inside = np.flatnonzero((freqs >= band[0]) & (freqs <= band[1]))
    semis = 69.0 + 12.0 * np.log2(freqs[inside] / 440.0) - tuning
    nearest = np.rint(semis)
    octave = np.exp(-0.5 * (np.log2(freqs[inside] / 880.0) / 2.0) ** 2)
    out[nearest.astype(np.int64) % 12, inside] = np.cos(np.pi * (semis - nearest)) ** 2 * octave
    return out


def chromagram(y: np.ndarray, sr: int, hop: int, frames: int):
    """(chroma [12, frames], bass chroma [12, frames], tuning in fractions
    of a semitone). Row 0 is C. Magnitude-like (the square root of the
    energy per pitch class); the bass chroma covers the lowest octaves only.
    Only the peaks of the spectrum that stand above its local level count:
    partials, and neither noise nor the skirts of loud partials."""
    import librosa
    from scipy import ndimage, signal as sps
    decimate = decimation(sr, hop)
    yd = sps.resample_poly(y, 1, decimate).astype(np.float32) if decimate > 1 else y
    srd = sr / decimate
    if len(yd) < N_FFT:
        yd = np.concatenate([yd, np.zeros(N_FFT - len(yd), dtype=np.float32)])
    spec = np.abs(librosa.stft(yd, n_fft=N_FFT, hop_length=hop // decimate, center=True,
                               pad_mode="reflect"))
    try:
        some = spec[:, ::max(1, spec.shape[1] // 2000)]
        tuning = float(librosa.estimate_tuning(S=some, sr=srd, n_fft=N_FFT, fmin=100.0, fmax=BAND[1]))
    except Exception:
        tuning = 0.0
    if not np.isfinite(tuning):
        tuning = 0.0
    freqs = np.fft.rfftfreq(N_FFT, 1.0 / srd)
    spec = spec[:int(np.searchsorted(freqs, BAND[1])) + FLOOR]
    freqs = freqs[:len(spec)]
    level = ndimage.uniform_filter1d(spec, size=FLOOR, axis=0, mode="nearest")
    peak = (spec > PEAK * level) & (spec >= np.roll(spec, 1, axis=0)) & (spec > np.roll(spec, -1, axis=0))
    power = np.where(peak, spec, 0.0) ** 2

    def fold(band):
        chroma = np.sqrt(class_weights(freqs, tuning, band) @ power)
        if chroma.shape[1] < frames:
            chroma = np.pad(chroma, ((0, 0), (0, frames - chroma.shape[1])))
        return chroma[:, :frames]
    return fold(BAND), fold(BASS_BAND), tuning


def unit_chroma(chroma: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """[units, 12]: mean chroma between successive frame edges, each of
    unit length (zeros for a silent unit)."""
    out = np.zeros((len(edges) - 1, 12))
    for k, (a, z) in enumerate(zip(edges[:-1], edges[1:])):
        seg = chroma[:, a:max(z, a + 1)].mean(axis=1)
        norm = float(np.linalg.norm(seg))
        out[k] = seg / norm if norm > 1e-9 else 0.0
    return out


# ------------------------------------------------------------------------ keys

def key_scores(chroma: np.ndarray) -> np.ndarray:
    """Correlation of chroma vectors [n, 12] with the 24 key profiles:
    [n, 24], major keys on C..B then minor keys on C..B."""
    chroma = np.atleast_2d(chroma)
    profiles = np.array([np.roll(p, k) for p in (MAJOR, MINOR) for k in range(12)])
    a = chroma - chroma.mean(axis=1, keepdims=True)
    b = profiles - profiles.mean(axis=1, keepdims=True)
    den = np.linalg.norm(a, axis=1)[:, None] * np.linalg.norm(b, axis=1)[None, :]
    return np.where(den > 1e-9, (a @ b.T) / np.maximum(den, 1e-9), 0.0)


def key_name(index: int) -> str:
    return f"{NOTES[index % 12]} {'major' if index < 12 else 'minor'}"


def parse_key(text: str) -> int:
    """Index of a key written like "D minor", "F# major", "Bb minor" or "Am"."""
    words = str(text).strip().replace("-", " ").split()
    note, mode = (words[0], words[1].lower()) if len(words) == 2 else (words[0] if words else "", "")
    if not mode and note.endswith("m") and len(note) > 1:
        note, mode = note[:-1], "minor"
    note = note[:1].upper() + note[1:]
    flats = {"Db": "C#", "Eb": "D#", "Gb": "F#", "Ab": "G#", "Bb": "A#"}
    note = flats.get(note, note)
    if note not in NOTES or mode not in ("", "major", "minor", "maj", "min") or len(words) > 2:
        raise AnalysisError(f"cannot read the key {text!r}: write it like \"D minor\" or \"F# major\"")
    return NOTES.index(note) + (12 if mode in ("minor", "min") else 0)


def viterbi(scores: np.ndarray, stay: float) -> np.ndarray:
    """Best state per step for emission scores [steps, states] when each
    change of state costs `stay`."""
    n, k = scores.shape
    if n == 0:
        return np.zeros(0, dtype=np.int64)
    total = scores[0].copy()
    back = np.zeros((n, k), dtype=np.int64)
    for i in range(1, n):
        best = int(np.argmax(total))
        switch = total[best] - stay
        keep = total >= switch
        back[i] = np.where(keep, np.arange(k), best)
        total = np.where(keep, total, switch) + scores[i]
    path = np.zeros(n, dtype=np.int64)
    path[-1] = int(np.argmax(total))
    for i in range(n - 1, 0, -1):
        path[i - 1] = back[i, path[i]]
    return path


# ---------------------------------------------------------------------- chords

def chord_templates() -> np.ndarray:
    """[25, 12]: major triads on C..B, minor triads on C..B, and a flat
    template for no chord, each of unit length."""
    out = np.zeros((25, 12))
    for root in range(12):
        out[root, [root, (root + 4) % 12, (root + 7) % 12]] = 1.0
        out[12 + root, [root, (root + 3) % 12, (root + 7) % 12]] = 1.0
    out[NO_CHORD] = 1.0
    return out / np.linalg.norm(out, axis=1, keepdims=True)


def chord_name(index: int) -> str:
    if index == NO_CHORD:
        return "N"
    return NOTES[index % 12] + ("" if index < 12 else "m")


def fifths_of(root: int, minor: bool) -> float:
    """Place on the circle of fifths in turns (C = 0, G = 1/12, ...). A
    minor chord or key sits with its relative major."""
    return ((root + (3 if minor else 0)) * 7 % 12) / 12.0


def fifths_angle(chroma: np.ndarray):
    """(angle in turns 0..1, strength 0..1) of the centre of chroma
    [n, 12] on the circle of fifths."""
    place = 2 * np.pi * (np.arange(12) * 7 % 12) / 12.0
    energy = chroma ** 2
    total = energy.sum(axis=1)
    x, y = energy @ np.cos(place), energy @ np.sin(place)
    angle = (np.arctan2(y, x) / (2 * np.pi)) % 1.0
    return angle, np.where(total > 1e-12, np.hypot(x, y) / np.maximum(total, 1e-12), 0.0)


def chord_similarity(chroma: np.ndarray) -> np.ndarray:
    """[n, 25]: cosine similarity of the energy of chroma vectors [n, 12]
    with the chord templates."""
    energy = chroma ** 2
    norm = np.linalg.norm(energy, axis=1, keepdims=True)
    return np.where(norm > 1e-12, energy / np.maximum(norm, 1e-12), 0.0) @ chord_templates().T


def diatonic(key: int) -> np.ndarray:
    """[24] bool: the triads made of notes of the scale of a key (the
    natural minor for a minor key, and its major dominant)."""
    scale = MAJOR_SCALE if key < 12 else MINOR_SCALE[:7]
    inside = np.zeros(12, dtype=bool)
    inside[[(key % 12 + s) % 12 for s in scale]] = True
    out = np.array([bool(np.all(inside[t > 0])) for t in chord_templates()[:NO_CHORD]])
    if key >= 12:
        out[(key % 12 + 7) % 12] = True
    return out


def clarity_of(similarity: np.ndarray) -> np.ndarray:
    """0..1 from chord similarities [n, 25]: how much better the best triad
    fits than no pitch structure at all."""
    best, flat = similarity[:, :NO_CHORD].max(axis=1), similarity[:, NO_CHORD]
    return np.clip((best - flat) / np.maximum(1.0 - flat, 1e-9), 0.0, 1.0)


def out_of_key(chroma: np.ndarray, key: np.ndarray) -> np.ndarray:
    """Share of the chroma energy of each unit that lies outside the scale
    of its key."""
    energy = chroma ** 2
    out = np.zeros(len(chroma))
    for i, k in enumerate(key):
        scale = MAJOR_SCALE if k < 12 else MINOR_SCALE
        inside = [(int(k) % 12 + s) % 12 for s in scale]
        total = float(energy[i].sum())
        out[i] = 1.0 - float(energy[i, inside].sum()) / total if total > 1e-12 else 0.0
    return out


def fifths_distance(a: float, b: float) -> float:
    """Distance between two places on the circle of fifths: 0 to 1 (opposite)."""
    d = abs(a - b) % 1.0
    return 2.0 * min(d, 1.0 - d)


def bass_classes(pitch: np.ndarray, voiced: np.ndarray, frames: list, fallback: np.ndarray) -> list:
    """Pitch class of the bass over each (first, after last) span of frames:
    the commonest one of a bass pitch track where it is voiced, else the
    strongest of the low chroma [frames, 12], else -1."""
    out = []
    for a, z in frames:
        if pitch is not None and voiced[a:z].sum() >= 3:
            classes = np.rint(pitch[a:z][voiced[a:z]]).astype(np.int64) % 12
            out.append(int(np.argmax(np.bincount(classes, minlength=12))))
        elif pitch is None and fallback[a:z].any():
            out.append(int(np.argmax(fallback[a:z].sum(axis=0))))
        else:
            out.append(-1)
    return out


def merge(labels: np.ndarray) -> list:
    """[(first, after last, label)] of the runs of equal labels."""
    out, a = [], 0
    for i in range(1, len(labels) + 1):
        if i == len(labels) or labels[i] != labels[a]:
            out.append((a, i, int(labels[a])))
            a = i
    return out


# -------------------------------------------------------------------- analyser

class Harmony(Analyser):
    name = "harmony.templates"
    version = "8"
    provides = "harmony"
    requires = ("features",)
    optional = ("metre", "pitch")
    uses_stems = True

    def params(self, ctx):
        merged = super().params(ctx)
        merged["corrections"] = ctx.config.corrections.get("harmony") or {}
        return merged

    def run(self, ctx):
        duration, period, frames = ctx.duration, ctx.period, ctx.frames
        given = ctx._params["corrections"].get("key")
        drums = set(separation.with_role(ctx, "drums"))
        pitched = [s for s in ctx.stem_names if s not in drums]
        signal = sum(ctx.stems[s] for s in pitched) if drums and pitched else ctx.mono
        chroma, low, tuning = chromagram(np.asarray(signal, dtype=np.float32), ctx.sr, ctx.hop, frames)
        _, loud = ctx.component("mix.loudness")
        sounding = loud > -60.0

        # units: the beats and bars of the metre map; half seconds and bars of two seconds without one
        m = get_map(ctx) if ctx.has("metre") else None
        if m is not None and m.bars > 0:
            beat_t = np.unique(np.clip(m.beat_times(), 0.0, duration))
            bar_t = np.unique(np.clip(m.bar_times(), 0.0, duration))
        else:
            beat_t = np.arange(0.0, duration, 0.5)
            bar_t = beat_t[::4]
        beat_t = np.unique(np.concatenate([[0.0], beat_t, [duration]]))
        bar_t = np.unique(np.concatenate([[0.0], bar_t, [duration]]))
        beat_f = np.clip(np.rint(beat_t / period).astype(np.int64), 0, frames)
        bar_f = np.clip(np.rint(bar_t / period).astype(np.int64), 0, frames)
        beats = unit_chroma(chroma, beat_f)
        bars = unit_chroma(chroma, bar_f)
        heard = np.array([sounding[a:max(z, a + 1)].mean() > 0.5 for a, z in zip(beat_f[:-1], beat_f[1:])])

        # keys
        weights = np.diff(bar_t)[:, None]
        whole = (bars * weights).sum(axis=0)
        overall = key_scores(whole)[0]
        order = np.argsort(-overall)
        key = int(order[0])
        windowed = np.array([bars[max(0, b - KEY_SPAN):b + KEY_SPAN + 1].sum(axis=0) for b in range(len(bars))])
        local_scores = key_scores(windowed)
        home = np.zeros(24)
        home[key] = HOME
        local = viterbi(EMISSION * (local_scores + home), KEY_STAY)
        if given:                               # the key is known: one key, the whole way
            key = parse_key(given)
            local = np.full(len(bars), key, dtype=np.int64)
        key_runs = merge(local)
        tracks = [EventTrack(
            "harmony.key", [float(bar_t[a]) for a, _, _ in key_runs],
            [float(bar_t[z] - bar_t[a]) for a, z, _ in key_runs],
            label=[k for _, _, k in key_runs],
            attributes={"tonic": [k % 12 for _, _, k in key_runs],
                        "major": [1.0 if k < 12 else 0.0 for _, _, k in key_runs],
                        "fifths": [fifths_of(k % 12, k >= 12) for _, _, k in key_runs],
                        "confidence": [float(np.clip(local_scores[a:z, k].mean(), 0.0, 1.0))
                                       for a, z, k in key_runs]},
            labels=[key_name(k) for k in range(24)], semantics=SEGMENT, live="no",
            source="corrected" if given else "estimated")]

        # chords
        beat_bar = np.clip(np.searchsorted(bar_t, beat_t[:-1], side="right") - 1, 0, len(bars) - 1)
        beat_key = local[beat_bar]
        similarity = chord_similarity(beats)
        similarity[~heard] = 0.0
        similarity[~heard, NO_CHORD] = 1.0
        clarity = np.where(heard, clarity_of(similarity), 0.0)
        in_key = np.array([diatonic(k) for k in range(24)])[beat_key]
        emission = similarity.copy()
        emission[:, :NO_CHORD] += DIATONIC * in_key
        emission[heard, NO_CHORD] -= UNCLEAR
        path = viterbi(EMISSION * emission, CHORD_STAY)
        runs = merge(path)
        bass_pitch = bass_voiced = None
        for stem in separation.with_role(ctx, "bass"):
            _, held = ctx.component(f"{stem}.pitch")
            _, voicing = ctx.component(f"{stem}.voicing")
            if held is not None and voicing is not None:
                bass_pitch, bass_voiced = held, voicing > 0.0
                break
        bass = bass_classes(bass_pitch, bass_voiced, [(int(beat_f[a]), int(beat_f[z])) for a, z, _ in runs],
                            low.T)
        bass = [b if c != NO_CHORD else -1 for b, (_, _, c) in zip(bass, runs)]
        tracks.append(EventTrack(
            "harmony.chords", [float(beat_t[a]) for a, _, _ in runs],
            [float(beat_t[z] - beat_t[a]) for a, z, _ in runs], label=[c for _, _, c in runs],
            attributes={"root": [c % 12 if c != NO_CHORD else -1 for _, _, c in runs],
                        "major": [(1.0 if c < 12 else 0.0) if c != NO_CHORD else -1 for _, _, c in runs],
                        "bass": bass,
                        "fifths": [fifths_of(c % 12, c >= 12) if c != NO_CHORD else 0.0 for _, _, c in runs],
                        "confidence": [float(clarity[a:z].mean()) for a, z, _ in runs]},
            labels=[chord_name(c) for c in range(25)], semantics=SEGMENT, live="no"))

        # per-beat values: majorness, tension
        around = np.array([beats[max(0, k - 2):k + 3].sum(axis=0) for k in range(len(beats))])
        scores = key_scores(around)
        majorness = np.where(heard, np.tanh(3.0 * (scores[:, :12].max(axis=1) - scores[:, 12:].max(axis=1))), 0.0)
        outside = out_of_key(beats, beat_key)
        away = np.array([fifths_distance(fifths_of(c % 12, c >= 12), fifths_of(k % 12, k >= 12))
                         if c != NO_CHORD else 0.0 for c, k in zip(path, beat_key)])
        tension = np.where(heard, np.clip(0.6 * np.minimum(outside / 0.4, 1.0) + 0.4 * away, 0.0, 1.0), 0.0)

        t = ctx.frame_times
        at_beat = np.clip(np.searchsorted(beat_t, t, side="right") - 1, 0, len(beats) - 1)
        top = chroma.max(axis=0)
        shown = np.where((top > 1e-9) & sounding, chroma / np.maximum(top, 1e-9), 0.0).T
        angle, strength = fifths_angle(chroma.T)
        valid = sounding & (strength > 0.05)
        window = N_FFT * decimation(ctx.sr, ctx.hop) / ctx.sr
        changes = np.zeros(len(bars))
        for a, _, c in runs[1:]:
            changes[beat_bar[a]] += 1.0
        at_bar = np.clip(np.searchsorted(bar_t, t, side="right") - 1, 0, len(bars) - 1)
        tracks.append(ContinuousTrack(
            "harmony.chroma", period,
            [Component("harmony.chroma", "", "uint8", range=[0.0, 1.0], dimension=12, live="yes",
                       window=window, alignment="centred")], shown))
        step = dict(codec="uint8", interpolation="step", live="no")
        tracks.append(ContinuousTrack.from_signals("harmony.state", period, [
            (Component("harmony.fifths", "turns", "uint8", interpolation="wrap", range=[0.0, 1.0],
                       period=1.0, live="yes", window=window, alignment="centred"),
             hold(angle, valid)),
            (Component("harmony.clarity", "", range=[0.0, 1.0], **step), clarity[at_beat]),
            (Component("harmony.majorness", "", range=[-1.0, 1.0], **step), majorness[at_beat]),
            (Component("harmony.tension", "", range=[0.0, 1.0], **step), tension[at_beat]),
            (Component("harmony.rate", "changes/bar", range=[0.0, 8.0], **step), changes[at_bar])]))
        second = int(order[1]) if int(order[0]) == key else int(order[0])
        tracks.append(Metadata("harmony", {"harmony": {
            "source": "corrected" if given else "estimated",
            "key": key_name(key), "tonic": key % 12, "mode": "major" if key < 12 else "minor",
            "keyConfidence": 1.0 if given else round(float(overall[key] - overall[second]), 3),
            "alternative": key_name(second), "tuning": round(tuning, 3),
            "clarity": round(float(clarity[heard].mean()) if heard.any() else 0.0, 3),
            "keys": len(key_runs), "chords": len(runs)}}))
        return tracks
