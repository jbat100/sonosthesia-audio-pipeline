"""Reference definitions of the reader operations (schemas/xas2.md, section 6).

The bake stage evaluates response recipes with these functions and a full
reader must compute the same values from the facts. Everything here is a
pure function of arrays and query times.
"""
from __future__ import annotations

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

ALIGNMENTS = ("trailing", "centred", "leading")
SHAPES = ("box", "triangular", "gaussian")
STATISTICS = ("mean", "maximum", "minimum", "slope")
CURVES = ("linear", "ease_in", "ease_out", "ease_in_out", "exponential")


# ---------------------------------------------------------------- sampling

def sample(values, start, period, t, interpolation="linear", wrap_period=None):
    """Value of a regularly sampled signal at times t. Times outside the
    signal clamp to its first or last frame."""
    values = np.asarray(values)
    t = np.asarray(t, dtype=np.float64)
    n = len(values)
    if n == 0:
        return np.zeros(t.shape + values.shape[1:], dtype=np.float32)
    p = np.clip((t - start) / period, 0.0, n - 1)
    i0 = np.floor(p).astype(np.int64)
    i1 = np.minimum(i0 + 1, n - 1)
    f = (p - i0)
    if values.ndim == 2:
        f = f[..., None]
    v0, v1 = values[i0], values[i1]
    if interpolation == "step":
        return v0
    if interpolation == "wrap":
        w = float(wrap_period or 1.0)
        d = (v1 - v0 + 0.5 * w) % w - 0.5 * w
        return (v0 + d * f) % w
    return v0 + (v1 - v0) * f


# --------------------------------------------------------------- positions

def position_time(position, start, period, target):
    """Time at which a monotonic position signal reaches `target`, clamped
    to the span of the signal."""
    position = np.asarray(position, dtype=np.float64)
    times = start + np.arange(len(position)) * period
    return np.interp(np.asarray(target, dtype=np.float64), position, times)


def span_seconds(position, start, period, t, amount, direction="back"):
    """Seconds taken by `amount` units of a monotonic position signal
    (pulses, beats or bars) before each time t (`back`), after it
    (`forward`) or around it (`centre`). This is how a duration in musical
    time becomes seconds: it follows the tempo and metre where it is asked."""
    t = np.asarray(t, dtype=np.float64)
    pos = sample(np.asarray(position, dtype=np.float64), start, period, t)
    if direction == "back":
        return t - position_time(position, start, period, pos - amount)
    if direction == "forward":
        return position_time(position, start, period, pos + amount) - t
    if direction == "centre":
        return (position_time(position, start, period, pos + amount / 2.0)
                - position_time(position, start, period, pos - amount / 2.0))
    raise ValueError(f"unknown direction {direction!r}")


# ----------------------------------------------------------------- windows

def window_frames(width, period, alignment):
    """Frame offsets (relative to the query frame) covered by a window."""
    n = max(1, int(round(float(width) / period)))
    if alignment == "centred":
        h = n // 2
        return np.arange(-h, h + 1)
    if alignment == "leading":
        return np.arange(0, n)
    if alignment == "trailing":
        return np.arange(-(n - 1), 1)
    raise ValueError(f"unknown alignment {alignment!r}")


def window_weights(offsets, alignment, shape):
    """Weight of each covered frame. One-sided windows weight the query
    frame most; centred windows weight the middle most."""
    k = np.abs(offsets).astype(np.float64)
    span = float(k.max()) + 1.0
    if shape == "box":
        return np.ones(len(offsets))
    if shape == "triangular":
        return 1.0 - k / span
    if shape == "gaussian":
        sigma = max(span / 3.0, 0.5)
        return np.exp(-0.5 * (k / sigma) ** 2)
    raise ValueError(f"unknown shape {shape!r}")


def _correlate(x, offsets, weights):
    """out[i] = sum_k weights[k] * x[i + offsets[k]], frames outside x dropped."""
    lo, hi = int(offsets[0]), int(offsets[-1])
    padded = np.concatenate([np.zeros(max(0, -lo)), x, np.zeros(max(0, hi))])
    out = np.correlate(padded, weights, mode="valid")
    shift = lo + max(0, -lo)          # index in padded of offset lo for i = 0
    return out[shift:shift + len(x)]


def _window_const(values, period, width, alignment, shape, statistic):
    values = np.asarray(values, dtype=np.float64)
    n = len(values)
    offsets = window_frames(width, period, alignment)
    if statistic in ("maximum", "minimum"):
        lo, hi = int(offsets[0]), int(offsets[-1])
        pad_val = -np.inf if statistic == "maximum" else np.inf
        padded = np.concatenate([np.full(max(0, -lo), pad_val), values,
                                 np.full(max(0, hi), pad_val)])
        view = sliding_window_view(padded, len(offsets))     # view[i] covers frame i's window
        res = view.max(axis=1) if statistic == "maximum" else view.min(axis=1)
        return res[:n]
    w = window_weights(offsets, alignment, shape)
    ones = np.ones(n)
    sw = _correlate(ones, offsets, w)
    swv = _correlate(values, offsets, w)
    if statistic == "mean":
        return swv / sw
    if statistic == "slope":
        k = offsets.astype(np.float64) * period
        swk = _correlate(ones, offsets, w * k)
        swkk = _correlate(ones, offsets, w * k * k)
        swkv = _correlate(values, offsets, w * k)
        den = sw * swkk - swk * swk
        with np.errstate(divide="ignore", invalid="ignore"):
            slope = (sw * swkv - swk * swv) / den
        return np.where(np.abs(den) > 1e-12, slope, 0.0)
    raise ValueError(f"unknown statistic {statistic!r}")


def window_series(values, period, width, alignment="trailing", shape="box",
                  statistic="mean", offset=0.0):
    """Windowed statistic at every frame. `width` is seconds, a scalar or one
    value per frame. `offset` (seconds) reads the result later (positive) or
    earlier (negative), rounded to whole frames."""
    values = np.asarray(values, dtype=np.float64)
    n = len(values)
    width = np.asarray(width, dtype=np.float64)
    if width.ndim == 0:
        out = _window_const(values, period, float(width), alignment, shape, statistic)
    else:
        counts = np.maximum(1, np.rint(width / period).astype(np.int64))
        out = np.zeros(n)
        for c in np.unique(counts):
            sel = counts == c
            out[sel] = _window_const(values, period, c * period, alignment, shape, statistic)[sel]
    shift = int(round(float(offset) / period))
    if shift:
        idx = np.clip(np.arange(n) + shift, 0, n - 1)
        out = out[idx]
    return out


# --------------------------------------------------------------- proximity

def since_previous(starts, t, absent):
    """Time since the latest event at or before t; `absent` when there is none."""
    starts = np.asarray(starts, dtype=np.float64)
    t = np.asarray(t, dtype=np.float64)
    k = np.searchsorted(starts, t, side="right") - 1
    out = np.full(t.shape, float(absent))
    ok = k >= 0
    out[ok] = t[ok] - starts[k[ok]]
    return out


def until_next(starts, t, absent):
    """Time until the first event strictly after t; `absent` when there is none."""
    starts = np.asarray(starts, dtype=np.float64)
    t = np.asarray(t, dtype=np.float64)
    k = np.searchsorted(starts, t, side="right")
    out = np.full(t.shape, float(absent))
    ok = k < len(starts)
    out[ok] = starts[k[ok]] - t[ok]
    return out


def segment_index(starts, ends, t):
    """Index of the segment active at t (start <= t < end), or -1."""
    starts = np.asarray(starts, dtype=np.float64)
    ends = np.asarray(ends, dtype=np.float64)
    t = np.asarray(t, dtype=np.float64)
    k = np.searchsorted(starts, t, side="right") - 1
    ok = (k >= 0) & (t < ends[np.clip(k, 0, max(len(ends) - 1, 0))]) if len(starts) else np.zeros(t.shape, bool)
    return np.where(ok, k, -1)


def progress(starts, ends, t):
    """Position 0..1 within the active segment, 0 outside any segment."""
    starts = np.asarray(starts, dtype=np.float64)
    ends = np.asarray(ends, dtype=np.float64)
    t = np.asarray(t, dtype=np.float64)
    k = segment_index(starts, ends, t)
    out = np.zeros(t.shape)
    ok = k >= 0
    dur = np.maximum(ends[k[ok]] - starts[k[ok]], 1e-9)
    out[ok] = np.clip((t[ok] - starts[k[ok]]) / dur, 0.0, 1.0)
    return out


# --------------------------------------------------------------- envelopes

def curve_rise(u, curve):
    """0..1 rising shape for u in 0..1."""
    u = np.clip(u, 0.0, 1.0)
    if curve == "linear":
        return u
    if curve == "ease_in":
        return u * u
    if curve == "ease_out":
        return 1.0 - (1.0 - u) ** 2
    if curve == "ease_in_out":
        return u * u * (3.0 - 2.0 * u)
    if curve == "exponential":
        return np.expm1(4.0 * u) / np.expm1(4.0)
    raise ValueError(f"unknown curve {curve!r}")


def curve_fall(u, curve):
    """1..0 falling shape for u in 0..1."""
    u = np.clip(u, 0.0, 1.0)
    if curve == "exponential":
        return (np.exp(-5.0 * u) - np.exp(-5.0)) / (1.0 - np.exp(-5.0))
    return 1.0 - curve_rise(u, curve)


def envelope_series(times, event_times, strengths, attack, hold, decay, lead,
                    attack_curve="linear", decay_curve="linear", combine="maximum"):
    """Sum or maximum of one envelope per event, evaluated at `times`
    (sorted). attack, hold, decay and lead are seconds, scalars or one value
    per event. The envelope of an event at te starts at te - lead, rises over
    `attack`, holds for `hold`, then falls over `decay`."""
    times = np.asarray(times, dtype=np.float64)
    event_times = np.asarray(event_times, dtype=np.float64)
    m = len(event_times)
    strengths = np.broadcast_to(np.asarray(strengths, dtype=np.float64), (m,))
    attack, hold, decay, lead = (np.broadcast_to(np.asarray(x, dtype=np.float64), (m,))
                                 for x in (attack, hold, decay, lead))
    out = np.zeros(len(times))
    for j in range(m):
        t0 = event_times[j] - lead[j]
        t1 = t0 + attack[j]
        t2 = t1 + hold[j]
        t3 = t2 + decay[j]
        a = np.searchsorted(times, t0, side="left")
        b = np.searchsorted(times, t3, side="right")
        if b <= a:
            continue
        t = times[a:b]
        env = np.ones(len(t))
        if attack[j] > 0:
            rising = t < t1
            env[rising] = curve_rise((t[rising] - t0) / attack[j], attack_curve)
        if decay[j] > 0:
            falling = t > t2
            env[falling] = curve_fall((t[falling] - t2) / decay[j], decay_curve)
        else:
            env[t > t2] = 0.0
        env *= strengths[j]
        if combine == "sum":
            out[a:b] += env
        else:
            np.maximum(out[a:b], env, out=out[a:b])
    return out


def rate_series(times, event_times, width, alignment="trailing"):
    """Events per second counted in a window around each time."""
    times = np.asarray(times, dtype=np.float64)
    event_times = np.asarray(event_times, dtype=np.float64)
    width = np.maximum(np.asarray(width, dtype=np.float64), 1e-9)
    if alignment == "trailing":
        lo, hi = times - width, times
    elif alignment == "centred":
        lo, hi = times - width / 2, times + width / 2
    else:
        lo, hi = times, times + width
    count = (np.searchsorted(event_times, hi, side="right")
             - np.searchsorted(event_times, lo, side="right"))
    return count / width
