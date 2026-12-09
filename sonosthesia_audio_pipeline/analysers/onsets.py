"""Layer 1: onsets per stem, and per frequency band for the mix.

Detection is spectral flux on a log-mel spectrogram with a maximum filter
across frequency (the SuperFlux idea), from the shared STFT. Event times
are refined below one frame and corrected for the analysis window."""
from __future__ import annotations

import numpy as np

from ..registry import Analyser
from ..tracks import EventTrack
from . import spectral

# band edges in Hz for the mix; stems use the full band only
BANDS = (("full", 0.0, 1e9), ("low", 0.0, 200.0), ("mid", 200.0, 4000.0), ("high", 4000.0, 1e9))
DECAY_DB = 20.0
DYNAMIC_DB = 60.0
MIN_FLUX = 0.3          # dB, mean rise over the bands: the least that counts as an onset
# Flux on a log spectrum responds as soon as a transient enters the edge of
# the analysis window, about a quarter of a window before the frame centred on
# it. Measured with synthetic clicks (tests/test_analysis.py).
WINDOW_LEAD = 0.235


def reference_power(mix_mel: np.ndarray) -> float:
    """Soft floor of the log spectrum: DYNAMIC_DB below the loudest content
    of the mix. A plain log spectrum is blind to level, so the flutter of a
    quiet noise floor would count as onsets; below this floor it does not.
    Stems use the floor of their mix."""
    top = float(np.percentile(mix_mel, 99.9)) if mix_mel.size else 0.0
    return max(top * 10 ** (-DYNAMIC_DB / 10), 1e-10)


def compress(mel: np.ndarray, ref: float) -> np.ndarray:
    return 10.0 * np.log10(mel + ref)


def flux_envelope(logmel: np.ndarray) -> np.ndarray:
    """Half-wave rectified frame difference against a frequency-smoothed
    previous frame, averaged over bands. The first frame has no flux: a file
    that starts with sound does not start with an onset."""
    if logmel.shape[0] >= 3:
        ref = np.maximum(np.maximum(logmel[:-2], logmel[1:-1]), logmel[2:])
        ref = np.concatenate([logmel[:1], ref, logmel[-1:]], axis=0)
    else:
        ref = logmel
    diff = np.maximum(logmel[:, 1:] - ref[:, :-1], 0.0)
    return np.concatenate([[0.0], diff.mean(axis=0)])


def flux_scale(env: np.ndarray) -> float:
    """Typical flux of the strongest onsets: the mean of the highest local
    maxima (more of them in longer material)."""
    body = env
    if len(body) < 3:
        return float(body.max()) if len(body) else 0.0
    peaks = body[1:-1][(body[1:-1] > body[:-2]) & (body[1:-1] >= body[2:])]
    if len(peaks) == 0:
        return float(body.max())
    k = int(np.clip(len(peaks) // 50, 1, 20))
    return float(np.sort(peaks)[-k:].mean())


def pick_peaks(env: np.ndarray, delta: float, wait: int = 3) -> np.ndarray:
    import librosa
    if env.max() <= delta:
        return np.zeros(0, dtype=np.int64)
    return librosa.util.peak_pick(env, pre_max=3, post_max=3, pre_avg=10, post_avg=10,
                                  delta=delta, wait=wait).astype(np.int64)


def refine(env: np.ndarray, frames: np.ndarray) -> np.ndarray:
    """Sub-frame peak position by parabolic interpolation."""
    i = np.clip(frames, 1, len(env) - 2)
    a, b, c = env[i - 1], env[i], env[i + 1]
    den = a - 2 * b + c
    shift = np.where(np.abs(den) > 1e-12, 0.5 * (a - c) / den, 0.0)
    return frames + np.where(frames == i, np.clip(shift, -0.5, 0.5), 0.0)


def detect(mel: np.ndarray, centres: np.ndarray, period: float, window: float,
           ref: float, sensitivity: float = 0.1):
    """Onsets of one band-limited mel power spectrogram [bands, frames]."""
    logmel = compress(mel, ref)
    env = flux_envelope(logmel)
    scale = max(flux_scale(env), 1e-9)
    frames = pick_peaks(env, max(sensitivity * scale, MIN_FLUX))
    if len(frames) == 0:
        z = np.zeros(0)
        return {"start": z, "duration": z, "strength": z, "level": z, "attack": z, "brightness": z}
    import librosa
    back = librosa.onset.onset_backtrack(frames, env)
    total = mel.sum(axis=0)
    level_env = 10 * np.log10(np.maximum(total, 1e-10))
    n = len(env)
    nxt = np.append(frames[1:], n - 1)
    duration, level, bright = np.zeros(len(frames)), np.zeros(len(frames)), np.zeros(len(frames))
    for j, (f0, f1) in enumerate(zip(frames, nxt)):
        seg = level_env[f0:max(f1, f0 + 1) + 1]
        k = int(np.argmax(seg[:6]))
        level[j] = seg[k]
        below = np.nonzero(seg[k:] < seg[k] - DECAY_DB)[0]
        end = k + (below[0] if len(below) else len(seg) - 1 - k)
        duration[j] = max(end, 1) * period
        col = mel[:, min(f0 + k, n - 1)]
        bright[j] = float((centres * col).sum() / (col.sum() + 1e-12))
    start = np.maximum(refine(env, frames) * period + WINDOW_LEAD * window, 0.0)
    return {"start": start, "duration": duration,
            "strength": np.clip(env[frames] / scale, 0.0, 2.0),
            "level": level, "attack": (frames - back) * period, "brightness": bright}


class Onsets(Analyser):
    name = "onsets.flux"
    version = "3"
    provides = "onsets"
    uses_stems = True
    defaults = {"sensitivity": 0.1}

    def run(self, ctx):
        centres = spectral.mel_centres(ctx)
        window = ctx.n_fft / ctx.sr
        ref = reference_power(spectral.mel_power(ctx, "mix")[:, :ctx.frames])
        tracks = []
        for name in ["mix"] + ctx.stem_names:
            mel = spectral.mel_power(ctx, name)[:, :ctx.frames]
            bands = BANDS if name == "mix" else BANDS[:1]
            parts, channel = [], []
            for ci, (_, lo, hi) in enumerate(bands):
                mask = (centres >= lo) & (centres < hi)
                found = detect(mel[mask], centres[mask], ctx.period, window, ref,
                               ctx._params["sensitivity"])
                parts.append(found)
                channel.append(np.full(len(found["start"]), ci))
            merged = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
            tracks.append(EventTrack(
                f"{name}.onsets", merged["start"], merged["duration"], np.concatenate(channel),
                attributes={"strength": merged["strength"], "level": merged["level"],
                            "attack": merged["attack"], "brightness": merged["brightness"]},
                channels=[b[0] for b in bands], live="yes"))
        return tracks
