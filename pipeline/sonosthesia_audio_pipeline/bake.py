"""The bake stage: turn analyser results into the tracks and descriptor of
an XAS file. Fast and deterministic; reruns from cached artifacts."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from . import __version__, recipes as recipes_mod
from .analysers import separation
from .registry import Context
from .tracks import ContinuousTrack, EventTrack
from .xas import write_xas


def _compute_ranges(tracks: list) -> None:
    """Normalisation range per component: robust percentiles of the track,
    or the range of another component (`range_from`), or what the analyser
    fixed."""
    found = {}
    pending = []
    for t in tracks:
        if not isinstance(t, ContinuousTrack):
            continue
        for c in t.components:
            if c.range is None and c.range_from is None:
                data = t.get(c.name)
                data = data[np.isfinite(data)]
                if data.size == 0:
                    c.range = [0.0, 1.0]
                elif c.monotonic:
                    c.range = [float(data.min()), float(data.max())]
                else:
                    lo, hi = np.percentile(data, [1.0, 99.0])
                    if hi - lo < 1e-9:
                        hi = lo + 1.0
                    c.range = [round(float(lo), 4), round(float(hi), 4)]
            if c.range is not None:
                found[c.name] = c.range
            else:
                pending.append(c)
    for c in pending:
        c.range = list(found.get(c.range_from, [0.0, 1.0]))


def metre_of(ctx: Context):
    """The metre map of this analysis, or None."""
    from .analysers.metre import get_map
    return get_map(ctx)


def assemble(ctx: Context):
    """Returns (tracks, descriptor) ready for writing."""
    tracks = [t for t in ctx.all_tracks()
              if isinstance(t, (ContinuousTrack, EventTrack)) and t.export]
    for hook in _HOOKS:
        tracks = hook(ctx, tracks)
    _compute_ranges(tracks)

    signals = recipes_mod.Signals(tracks, ctx.period, ctx.frames, ctx.duration)
    baked = recipes_mod.bake(ctx.config.recipes, signals, ctx.log)
    _compute_ranges(baked)
    tracks = tracks + baked

    descriptor = {
        "tool": {"name": "sonosthesia_audio_pipeline", "version": __version__},
        "source": {"file": ctx.path.name, "sha256": ctx.audio_hash,
                   "start": ctx.config.start, "duration": ctx.config.duration},
        "analysisHop": ctx.hop,
        "profile": ctx.config.profile,
        "licenceMode": ctx.config.licence,
        "stems": separation.describe(ctx),
        "analysers": ctx.provenance,
        "metadata": ctx.metadata(),
        "baked": [t.name for t in baked],
    }
    return tracks, descriptor


_HOOKS: list = []       # functions (ctx, tracks) -> tracks, added by later stages
ON_PULSE = 0.035        # s: an event this close to a pulse is on it (less at fast tempi)


def assemble_hook(fn):
    _HOOKS.append(fn)
    return fn


def write(ctx: Context, out_path) -> dict:
    tracks, descriptor = assemble(ctx)
    return write_xas(Path(out_path), ctx.sr, ctx.duration, tracks, descriptor)


def metrical_position(m, times):
    """(weight, pulse in bar) of event times against a metre map. Weight is
    0 off the grid, 1 on a pulse, 2 on a beat, 3 on a downbeat. The pulse in
    bar is fractional: 2.5 lies half-way between the third and fourth pulse."""
    times = np.asarray(times, dtype=np.float64)
    i = np.clip(np.searchsorted(m.pulses, times), 1, len(m.pulses) - 1)
    i = np.where(np.abs(m.pulses[i - 1] - times) <= np.abs(m.pulses[i] - times), i - 1, i)
    period = np.diff(m.pulses)[np.clip(i, 0, len(m.pulses) - 2)]
    on = np.abs(m.pulses[i] - times) <= np.minimum(ON_PULSE, 0.2 * period)
    weight = np.where(on, m.pulse_weights()[i], 0)
    bar_start = m.bar_lines[np.clip(np.searchsorted(m.bar_lines, i, side="right") - 1, 0, m.bars)]
    first = int(m.bar_lines[0])
    in_bar = m.position("pulse", times) - (bar_start - first)
    in_bar = np.where(on, np.rint(in_bar), in_bar)
    return weight.astype(np.float32), np.maximum(in_bar, 0.0).astype(np.float32)


@assemble_hook
def _bar_statistics(ctx, tracks):
    """Loudness and peak of each bar, as attributes of the bar records. The
    window is the bar itself, not a chosen time constant."""
    bars = next((t for t in tracks if t.name == "bar.bars"), None)
    features = next((t for t in tracks if t.name == "mix.features"), None)
    if bars is None or features is None or len(bars) == 0:
        return tracks
    power = 10.0 ** (features.get("mix.loudness").astype(np.float64) / 10.0)
    peak = features.get("mix.peak").astype(np.float64)
    a = np.clip(np.rint(bars.start / features.period).astype(int), 0, len(power) - 1)
    z = np.clip(np.rint((bars.start + bars.duration) / features.period).astype(int), a + 1, len(power))
    loud = [10.0 * np.log10(max(float(power[i:j].mean()), 1e-12)) for i, j in zip(a, z)]
    high = [float(peak[i:j].max()) for i, j in zip(a, z)]
    new = EventTrack(bars.name, bars.start, bars.duration, bars.channel, bars.label,
                     {**bars.attributes, "loudness": loud, "peak": high}, bars.channels, bars.labels,
                     bars.semantics, bars.source, bars.analyser, bars.export, bars.live)
    return [new if t is bars else t for t in tracks]


@assemble_hook
def _cues(ctx, tracks):
    """Author-defined events from the corrections file: `[[cue]]` with a
    `name` and a `time` in seconds or a `bar` number."""
    given = ctx.config.corrections.get("cue") or []
    if not given:
        return tracks
    m = metre_of(ctx)
    times, names = [], []
    for entry in given:
        if "time" in entry:
            at = float(entry["time"])
        elif "bar" in entry and m is not None and int(entry["bar"]) in m.bar_numbers:
            at = float(m.bar_times()[int(np.argmax(m.bar_numbers == int(entry["bar"])))])
        else:
            ctx.log(f"  - cue {entry.get('name', '?')}: no time, or a bar that is not in the metre map")
            continue
        times.append(min(max(at, 0.0), ctx.duration))
        names.append(str(entry.get("name", "cue")))
    labels = list(dict.fromkeys(names))
    return tracks + [EventTrack("cues", times, None, None, [labels.index(n) for n in names],
                                labels=labels, source="corrected", live="no")]


@assemble_hook
def _annotate_events(ctx, tracks):
    """Give onsets (and later drum hits and notes) their metrical position."""
    m = metre_of(ctx)
    if m is None:
        return tracks
    out = []
    for t in tracks:
        if isinstance(t, EventTrack) and t.semantics == "point" and \
                t.name.rsplit(".", 1)[-1] in ("onsets", "hits", "notes", "accents") and len(t):
            weight, in_bar = metrical_position(m, t.start)
            t = EventTrack(t.name, t.start, t.duration, t.channel, t.label,
                           {**t.attributes, "weight": weight, "pulse": in_bar}, t.channels,
                           t.labels, t.semantics, t.source, t.analyser, t.export, t.live)
        out.append(t)
    return out
