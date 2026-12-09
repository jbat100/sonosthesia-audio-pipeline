"""Layer 5: affect proxies and the timbre trajectory, without a model.

Arousal and valence are weighted sums of signals the earlier layers
measured, taken over a window of some seconds. They are proxies: arousal
follows loudness, onset density, brightness and tempo, and is credible;
valence follows mode, consonance, brightness and tempo, and is a guess.
The parts and weights are written to the descriptor so that an author can
build another mix from the same signals.

The timbre trajectory places every moment in a 3-D space made from the
shape of the spectrum, so that passages that sound alike sit together."""
from __future__ import annotations

import numpy as np

from .. import ops
from ..registry import Analyser
from ..tracks import Component, ContinuousTrack, Metadata
from .metre import SLOW
from .pitch import hold

WINDOW = 8.0            # seconds over which the affect proxies look, centred
TIMBRE_WINDOW = 4.0     # seconds over which the timbre position looks, centred
AROUSAL = {"loudness": 0.4, "density": 0.25, "brightness": 0.15, "tempo": 0.2}
VALENCE = {"majorness": 0.45, "consonance": 0.25, "brightness": 0.15, "tempo": 0.15}
LOUD_SPAN = 24.0        # dB below the loud passages at which the loudness part is 0
DENSITY_FULL = 8.0      # onsets per second at which the density part is 1
BRIGHT = (500.0, 4000.0)    # Hz of the spectral centroid for the brightness part 0 and 1
TEMPO = (60.0, 180.0)   # beats per minute for the tempo part 0 and 1
SILENT = -60.0          # LUFS under which a frame does not count
DEPTH = 50.0            # dB below the strongest band of a frame that its spectrum is followed
STRETCH = 4.0           # most that a timbre axis is stretched, relative to the first


def smooth(values: np.ndarray, period: float, width: float, weight=None) -> np.ndarray:
    """Gaussian centred mean of values over `width` seconds; with `weight`,
    the weighted mean (0 where nothing has weight)."""
    def mean(x):
        return ops.window_series(x, period, width, alignment="centred", shape="gaussian")
    if weight is None:
        return mean(values)
    total = mean(weight)
    return np.where(total > 1e-6, mean(values * weight) / np.maximum(total, 1e-6), 0.0)


def unit(values, low: float, high: float, log: bool = False) -> np.ndarray:
    """0 at `low`, 1 at `high`, clipped; on a logarithmic scale if asked."""
    values = np.asarray(values, dtype=np.float64)
    if log:
        values, low, high = np.log(np.maximum(values, 1e-9)), np.log(low), np.log(high)
    return np.clip((values - low) / (high - low), 0.0, 1.0)


def mix_parts(parts: dict, weights: dict) -> np.ndarray:
    """-1..1 from parts in 0..1: twice their weighted mean, less one. Parts
    that are missing are left out and the other weights keep their ratios."""
    used = [k for k in weights if k in parts]
    total = sum(weights[k] for k in used)
    return 2.0 * sum(weights[k] * np.asarray(parts[k]) for k in used) / total - 1.0


def principal_axes(points: np.ndarray, count: int = 3):
    """(axes [count, dims], share of the variance on each) of points
    [n, dims]. Each axis points the way of its largest loading, so that the
    same material always gives the same axes."""
    centred = points - points.mean(axis=0)
    _, s, vt = np.linalg.svd(centred, full_matrices=False)
    axes = np.zeros((count, points.shape[1]))
    share = np.zeros(count)
    n = min(count, len(s))
    axes[:n] = vt[:n]
    for k in range(n):
        if axes[k, int(np.argmax(np.abs(axes[k])))] < 0:
            axes[k] = -axes[k]
    power = s ** 2
    if power.sum() > 1e-12:
        share[:n] = power[:n] / power.sum()
    return axes, share


def timbre_positions(spectrum: np.ndarray, sounding: np.ndarray):
    """(positions [frames, 3] in the unit cube, share of the variance on
    each axis, reach of each axis in dB) from a spectrum [frames, bands] in
    dB. The level of a frame is taken out, so only the shape of its
    spectrum counts, down to DEPTH below its strongest band. Each axis is
    scaled to fill 0..1 (the middle is the mean of the track), but an axis
    is stretched no more than STRETCH times as much as the first, so that
    one with nothing on it stays still. (position - 0.5) * 2 * reach gives
    back distances in dB."""
    if sounding.sum() < 4:
        return np.full((len(spectrum), 3), 0.5), np.zeros(3), np.zeros(3)
    shape = np.maximum(spectrum, spectrum.max(axis=1, keepdims=True) - DEPTH)
    shape = shape - shape.mean(axis=1, keepdims=True)
    body = shape[sounding]
    axes, share = principal_axes(body)
    projected = (shape - body.mean(axis=0)) @ axes.T
    reach = np.percentile(np.abs(projected[sounding]), 99.0, axis=0)
    reach = np.maximum(reach, reach[0] / STRETCH)
    positions = np.clip(0.5 + projected / np.maximum(2.0 * reach, 1e-9), 0.0, 1.0)
    for k in range(3):
        positions[:, k] = hold(positions[:, k], sounding)
    return positions, share, reach


class Mood(Analyser):
    name = "mood.proxy"
    version = "4"
    provides = "mood"
    requires = ("features", "onsets")
    optional = ("metre", "harmony")

    def run(self, ctx):
        period, frames = ctx.period, ctx.frames
        slow = np.arange(0, frames, SLOW)
        _, loud = ctx.component("mix.loudness")
        _, centroid = ctx.component("mix.brightness")
        sounding = loud > SILENT
        heard = smooth(sounding.astype(np.float64), period, WINDOW)

        # parts, each 0..1
        level = smooth(np.maximum(loud, SILENT), period, WINDOW)
        top = float(np.percentile(level[sounding], 95.0)) if sounding.any() else SILENT
        parts = {"loudness": unit(level, top - LOUD_SPAN, top)}
        onsets = ctx.events("mix.onsets")
        struck = onsets.of_channel("full").start if onsets is not None and "full" in onsets.channels \
            else np.zeros(0)
        parts["density"] = unit(ops.rate_series(ctx.frame_times, struck, WINDOW, "centred"),
                                0.0, DENSITY_FULL)
        bright = smooth(centroid, period, WINDOW, weight=sounding.astype(np.float64))
        parts["brightness"] = np.where(bright > 0.0, unit(bright, *BRIGHT, log=True), 0.0)
        track, tempo = ctx.component("beat.tempo")
        if tempo is not None:
            at = ops.sample(tempo, track.start, track.period, ctx.frame_times, "step")
            parts["tempo"] = unit(at, *TEMPO)
        _, majorness = ctx.component("harmony.majorness")
        if majorness is not None:
            _, clarity = ctx.component("harmony.clarity")
            _, tension = ctx.component("harmony.tension")
            # mode counts as far as the harmony is clear; unclear passages pull towards neutral
            mode = smooth(majorness * clarity, period, WINDOW) / (smooth(clarity, period, WINDOW) + 0.1)
            parts["majorness"] = np.clip(0.5 + 0.5 * mode, 0.0, 1.0)
            parts["consonance"] = np.clip(1.0 - smooth(tension, period, WINDOW,
                                                       weight=sounding.astype(np.float64)), 0.0, 1.0)

        silent = heard < 0.05
        signals = [(Component("mood.arousal", "", range=[-1.0, 1.0], live="no", window=WINDOW,
                              alignment="centred"),
                    np.where(silent, -1.0, mix_parts(parts, AROUSAL))[slow])]
        used = {"arousal": {k: AROUSAL[k] for k in AROUSAL if k in parts}}
        if "majorness" in parts:
            signals.append((Component("mood.valence", "", range=[-1.0, 1.0], live="no", window=WINDOW,
                                      alignment="centred"),
                            np.where(silent, 0.0, mix_parts(parts, VALENCE))[slow]))
            used["valence"] = {k: VALENCE[k] for k in VALENCE if k in parts}
        tracks = [ContinuousTrack.from_signals("mood.affect", period * SLOW, signals)]

        # timbre trajectory
        _, spectrum = ctx.component("mix.spectrum")
        smoothed = np.stack([smooth(spectrum[:, b], period, TIMBRE_WINDOW) for b in range(spectrum.shape[1])],
                            axis=1)[slow]
        positions, share, reach = timbre_positions(smoothed, heard[slow] >= 0.05)
        tracks.append(ContinuousTrack(
            "timbre.position", period * SLOW,
            [Component("timbre.position", "", "uint16", range=[0.0, 1.0], dimension=3, live="no",
                       window=TIMBRE_WINDOW, alignment="centred")], positions))

        body = ~silent[slow]
        summary = {"window": WINDOW, "parts": used}
        for c, values in signals:
            summary[c.name.split(".")[1]] = round(float(values[body].mean()) if body.any() else 0.0, 3)
        tracks.append(Metadata("mood", {"mood": summary, "timbre": {
            "window": TIMBRE_WINDOW, "explained": [round(float(x), 3) for x in share],
            "reach": [round(float(x), 2) for x in reach]}}))
        return tracks
