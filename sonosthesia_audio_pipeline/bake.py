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
    """The metre map of this analysis, or None (set by the metre analyser)."""
    return ctx.memo.get("metre")


def assemble(ctx: Context):
    """Returns (tracks, descriptor) ready for writing."""
    tracks = [t for t in ctx.all_tracks()
              if isinstance(t, (ContinuousTrack, EventTrack)) and t.export]
    for hook in _HOOKS:
        tracks = hook(ctx, tracks)
    _compute_ranges(tracks)

    signals = recipes_mod.Signals(tracks, ctx.period, ctx.frames, ctx.duration, metre_of(ctx))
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


def assemble_hook(fn):
    _HOOKS.append(fn)
    return fn


def write(ctx: Context, out_path) -> dict:
    tracks, descriptor = assemble(ctx)
    return write_xas(Path(out_path), ctx.sr, ctx.duration, tracks, descriptor)
