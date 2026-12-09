"""Response recipes: opt-in signals baked from the facts (design 5.6).

A recipe is a dict with `name`, `op` and parameters. Recipes are evaluated
with the reference functions in ops.py, so a baked signal equals what a
full reader computes from the facts with the same parameters."""
from __future__ import annotations

import re
from fractions import Fraction
from typing import Optional

import numpy as np

from . import ops
from .tracks import Component, ContinuousTrack, EventTrack

SECONDS = {"s": 1.0, "sec": 1.0, "second": 1.0, "seconds": 1.0, "ms": 0.001}
MUSICAL = {"pulse": "pulse", "pulses": "pulse", "beat": "beat", "beats": "beat",
           "bar": "bar", "bars": "bar", "phrase": "phrase", "phrases": "phrase",
           "section": "section", "sections": "section"}
_OPS = {}


class RecipeError(ValueError):
    pass


def parse_duration(value):
    """'8 s', '120 ms', '1/2 beat', '2 bars' or a number of seconds ->
    (amount, unit) with unit 'seconds', 'pulse', 'beat', 'bar', 'phrase'
    or 'section'."""
    if isinstance(value, (int, float)):
        return float(value), "seconds"
    m = re.fullmatch(r"\s*([0-9.]+(?:\s*/\s*[0-9.]+)?)\s*([a-zA-Z]+)\s*", str(value))
    if not m:
        raise RecipeError(f"cannot read duration {value!r}")
    amount = float(Fraction(m.group(1).replace(" ", "")))
    unit = m.group(2).lower()
    if unit in SECONDS:
        return amount * SECONDS[unit], "seconds"
    if unit in MUSICAL:
        return amount, MUSICAL[unit]
    raise RecipeError(f"unknown duration unit in {value!r}")


class Signals:
    """Lookup of facts (and earlier baked signals) for recipe evaluation."""

    def __init__(self, tracks: list, period: float, frames: int, duration: float):
        self.period, self.frames, self.duration = period, frames, duration
        self.times = np.arange(frames) * period
        self._continuous, self._events = {}, {}
        for t in tracks:
            self.add(t)

    def add(self, track) -> None:
        if isinstance(track, ContinuousTrack):
            for c in track.components:
                if c.dimension == 1:
                    self._continuous[c.name] = (track, c)
        elif isinstance(track, EventTrack):
            self._events[track.name] = track

    def has(self, name: str) -> bool:
        return name in self._continuous or name in self._events

    def continuous(self, name: str):
        """(values, start, period, component)"""
        if name not in self._continuous:
            raise RecipeError(f"no continuous signal named {name!r}")
        track, comp = self._continuous[name]
        return track.get(name).astype(np.float64), track.start, track.period, comp

    def events(self, name: str) -> EventTrack:
        if name not in self._events:
            raise RecipeError(f"no event or segment stream named {name!r}")
        return self._events[name]

    def on_grid(self, name: str) -> np.ndarray:
        values, start, period, comp = self.continuous(name)
        return ops.sample(values, start, period, self.times, comp.interpolation, comp.period)

    def seconds(self, spec, at_times, direction: str = "back") -> np.ndarray:
        """Length in seconds of a duration at each of `at_times`. A musical
        duration is measured on the position signal of its unit, before
        (`back`), after (`forward`) or around (`centre`) each time."""
        amount, unit = parse_duration(spec)
        at_times = np.asarray(at_times, dtype=np.float64)
        if unit == "seconds":
            return np.full(at_times.shape, amount)
        name = f"{unit}.position"
        if name not in self._continuous:
            raise RecipeError(f"duration {spec!r} needs {name}, which this analysis lacks")
        values, start, period, _ = self.continuous(name)
        return ops.span_seconds(values, start, period, at_times, amount, direction)

    def position(self, unit: str, at_times) -> np.ndarray:
        name = f"{unit}.position"
        if name not in self._continuous:
            raise RecipeError(f"unit {unit!r} needs {name}, which this analysis lacks")
        values, start, period, _ = self.continuous(name)
        return ops.sample(values, start, period, at_times)


def operation(name):
    def wrap(fn):
        _OPS[name] = fn
        return fn
    return wrap


def _filter_events(track: EventTrack, recipe: dict) -> EventTrack:
    mask = np.ones(len(track), dtype=bool)
    if "channel" in recipe:
        wanted = recipe["channel"] if isinstance(recipe["channel"], list) else [recipe["channel"]]
        idx = [track.channels.index(c) for c in wanted if c in track.channels]
        mask &= np.isin(track.channel, idx)
    if "label" in recipe:
        wanted = recipe["label"] if isinstance(recipe["label"], list) else [recipe["label"]]
        idx = [i for i, l in enumerate(track.labels) if l in wanted]
        mask &= np.isin(track.label, idx)
    if "min_weight" in recipe and "weight" in track.attributes:
        mask &= track.attributes["weight"] >= float(recipe["min_weight"])
    if "min_level" in recipe and "level" in track.attributes:
        mask &= track.attributes["level"] >= float(recipe["min_level"])
    return track.select(mask)


def _resolve(source, signals: Signals):
    """A source is a signal name or an inline recipe. Returns values on the
    base grid."""
    if isinstance(source, dict):
        values, start, period = _evaluate(source, signals)
        return ops.sample(values, start, period, signals.times)
    return signals.on_grid(source)


def _align_direction(alignment: str) -> str:
    return {"trailing": "back", "centred": "centre", "leading": "forward"}[alignment]


@operation("window")
def _window(recipe, signals: Signals):
    alignment = recipe.get("alignment", "trailing")
    shape = recipe.get("shape", "box")
    statistic = recipe.get("statistic", "mean")
    if alignment not in ops.ALIGNMENTS or shape not in ops.SHAPES or statistic not in ops.STATISTICS:
        raise RecipeError(f"{recipe.get('name')}: bad alignment, shape or statistic")
    src = recipe["source"]
    if isinstance(src, dict):
        values, start, period = _evaluate(src, signals)
    else:
        values, start, period, _ = signals.continuous(src)
    times = start + np.arange(len(values)) * period
    width = signals.seconds(recipe.get("width", 1.0), times, _align_direction(alignment))
    offset_amount, offset_unit = parse_duration(recipe.get("offset", 0.0))
    if offset_unit != "seconds":
        raise RecipeError("window offset must be in seconds")
    constant = bool(np.all(width == width[0])) if len(width) else True
    out = ops.window_series(values, period, float(width[0]) if constant and len(width) else width,
                            alignment, shape, statistic, offset_amount)
    # a signal smoothed over many frames does not need the full frame rate
    step = 1
    if statistic == "mean" and len(width) and recipe.get("decimate", True):
        while step < 64 and float(np.min(width)) / (period * step * 2) >= 8:
            step *= 2
    return out[::step], start, period * step


@operation("rate")
def _rate(recipe, signals: Signals):
    track = _filter_events(signals.events(recipe["source"]), recipe)
    alignment = recipe.get("alignment", "trailing")
    width = signals.seconds(recipe.get("width", 1.0), signals.times, _align_direction(alignment))
    return ops.rate_series(signals.times, track.start, width, alignment), 0.0, signals.period


@operation("difference")
def _difference(recipe, signals: Signals):
    return _resolve(recipe["a"], signals) - _resolve(recipe["b"], signals), 0.0, signals.period


@operation("ratio")
def _ratio(recipe, signals: Signals):
    b = _resolve(recipe["b"], signals)
    a = _resolve(recipe["a"], signals)
    return np.where(np.abs(b) > 1e-9, a / np.where(np.abs(b) > 1e-9, b, 1.0), 0.0), 0.0, signals.period


def _strengths(track: EventTrack, recipe: dict) -> np.ndarray:
    """Per-event scale: 1, or an attribute mapped to 0..1 through
    `scale_range` (default 0 to 1)."""
    name = recipe.get("scale_by")
    if not name:
        return np.ones(len(track))
    if name not in track.attributes:
        raise RecipeError(f"{track.name} has no attribute {name!r}")
    lo, hi = recipe.get("scale_range", [0.0, 1.0])
    return np.clip((track.attributes[name].astype(np.float64) - lo) / max(hi - lo, 1e-12), 0.0, 1.0)


def _combine(recipe: dict) -> str:
    combine = {"max": "maximum"}.get(recipe.get("combine", "maximum"), recipe.get("combine", "maximum"))
    if combine not in ("maximum", "sum"):
        raise RecipeError(f"{recipe.get('name')}: combine must be maximum or sum")
    return combine


def _curve(recipe: dict, key: str = "curve") -> str:
    curve = recipe.get(key, recipe.get("curve", "linear"))
    if curve not in ops.CURVES:
        raise RecipeError(f"{recipe.get('name')}: unknown curve {curve!r}")
    return curve


@operation("envelope")
def _envelope(recipe, signals: Signals):
    """One attack-hold-decay envelope per event."""
    track = _filter_events(signals.events(recipe["source"]), recipe)
    at = track.start
    attack = signals.seconds(recipe.get("attack", 0.0), at, "back")
    hold = signals.seconds(recipe.get("hold", 0.0), at, "forward")
    decay = signals.seconds(recipe.get("decay", "200 ms"), at, "forward")
    lead = recipe.get("lead", 0.0)
    lead = attack if lead == "attack" else signals.seconds(lead, at, "back")
    values = ops.envelope_series(signals.times, at, _strengths(track, recipe), attack, hold, decay,
                                 lead, _curve(recipe, "attack_curve"), _curve(recipe, "decay_curve"),
                                 _combine(recipe))
    return values, 0.0, signals.period


@operation("approach")
def _approach(recipe, signals: Signals):
    """A ramp from 0 to 1 over `length` before each event, then an
    optional `release` back to 0 after it."""
    track = _filter_events(signals.events(recipe["source"]), recipe)
    at = track.start
    length = signals.seconds(recipe.get("length", "1 bar"), at, "back")
    release = signals.seconds(recipe.get("release", 0.0), at, "forward")
    values = ops.envelope_series(signals.times, at, np.ones(len(at)), length, 0.0, release, length,
                                 _curve(recipe), _curve(recipe, "release_curve"), "maximum")
    return values, 0.0, signals.period


@operation("proximity")
def _proximity(recipe, signals: Signals):
    """since_previous, until_next or progress of an event or segment
    stream, in seconds or in pulses, beats or bars."""
    track = _filter_events(signals.events(recipe["source"]), recipe)
    measure = recipe.get("measure", "until_next")
    unit = recipe.get("unit", "seconds")
    t = signals.times
    if measure == "progress":
        return ops.progress(track.start, track.end, t), 0.0, signals.period
    if measure not in ("since_previous", "until_next"):
        raise RecipeError(f"{recipe.get('name')}: unknown measure {measure!r}")
    fn = ops.since_previous if measure == "since_previous" else ops.until_next
    d = fn(track.start, t, np.inf)
    absent = ~np.isfinite(d)
    if unit in ("seconds", "second", "s"):
        out = np.where(absent, signals.duration, d)
    elif unit in MUSICAL:
        level = MUSICAL[unit]
        other = t - np.where(absent, 0.0, d) if measure == "since_previous" else t + np.where(absent, 0.0, d)
        span = np.abs(signals.position(level, other) - signals.position(level, t))
        whole = float(signals.position(level, np.array([signals.duration]))[0]
                      - signals.position(level, np.array([0.0]))[0])
        out = np.where(absent, whole, span)
    else:
        raise RecipeError(f"{recipe.get('name')}: unknown unit {unit!r}")
    if recipe.get("clamp") is not None:
        out = np.minimum(out, parse_duration(recipe["clamp"])[0])
    return out, 0.0, signals.period


def _evaluate(recipe: dict, signals: Signals):
    op = recipe.get("op")
    if op not in _OPS:
        raise RecipeError(f"unknown recipe operation {op!r}")
    values, start, period = _OPS[op](recipe, signals)
    return np.asarray(values, dtype=np.float64), float(start), float(period)


def _sources(recipe: dict) -> list:
    found = []
    for key in ("source", "a", "b"):
        src = recipe.get(key)
        if isinstance(src, dict):
            found += _sources(src)
        elif isinstance(src, str):
            found.append(src)
    return found


def evaluate(recipe: dict, signals: Signals) -> ContinuousTrack:
    """Evaluate one recipe to a baked continuous track."""
    name = recipe.get("name")
    if not name:
        raise RecipeError("a recipe needs a name")
    values, start, period = _evaluate(recipe, signals)
    fixed = [0.0, 1.0] if recipe.get("op") in ("envelope", "approach") or \
        recipe.get("measure") == "progress" else None
    if recipe.get("range") is not None:
        fixed = [float(recipe["range"][0]), float(recipe["range"][1])]
    comp = Component(name, recipe.get("unit_label", ""), recipe.get("codec", "uint16"),
                     range=fixed, baked=True, recipe={k: v for k, v in recipe.items()},
                     range_from=None if fixed else recipe.get("range_from"))
    return ContinuousTrack(name, period, [comp], values, start, source="baked", analyser="recipes")


def bake(recipes: list, signals: Signals, log=None) -> list:
    """Evaluate recipes in order. A recipe whose source is absent from this
    analysis is skipped with a note, so one recipe list serves every track."""
    out = []
    for recipe in recipes:
        missing = [s for s in _sources(recipe) if not signals.has(s)]
        if missing:
            if log:
                log(f"  - recipe {recipe.get('name')}: skipped, no signal {missing[0]}")
            continue
        try:
            track = evaluate(recipe, signals)
        except RecipeError as exc:
            if log:
                log(f"  - recipe {recipe.get('name')}: skipped, {exc}")
            continue
        signals.add(track)
        out.append(track)
    return out


# ------------------------------------------------------------------ presets

def preset(name: str, stems: Optional[list] = None) -> list:
    if name != "standard":
        raise RecipeError(f"unknown preset {name!r}")
    recipes = []
    for stem in ["mix"] + list(stems or []):
        for label, width in (("fast", "30 ms"), ("medium", "250 ms"), ("slow", "4 s")):
            recipe = {"name": f"baked.{stem}.loudness.{label}", "op": "window",
                      "source": f"{stem}.loudness", "width": width,
                      "alignment": "centred", "shape": "gaussian"}
            if stem != "mix":       # stems share the mix scale, so they compare
                recipe["range_from"] = f"baked.mix.loudness.{label}"
            recipes.append(recipe)
    recipes += [
        {"name": "baked.energy", "op": "window", "source": "mix.loudness", "width": "15 s",
         "alignment": "centred", "shape": "gaussian"},
        {"name": "baked.mix.onset_density", "op": "rate", "source": "mix.onsets",
         "channel": "full", "width": "1 s", "alignment": "centred"},
        {"name": "baked.mix.crest", "op": "difference",
         "a": {"op": "window", "source": "mix.peak", "width": "250 ms", "alignment": "centred",
               "statistic": "maximum"},
         "b": {"op": "window", "source": "mix.loudness", "width": "250 ms",
               "alignment": "centred"}},
    ]
    recipes += _musical_preset()
    recipes += _structure_preset()
    for kind, decay in (("kick", "150 ms"), ("snare", "200 ms")):
        recipes.append({"name": f"baked.drums.{kind}", "op": "envelope", "source": "drums.hits",
                        "label": kind, "decay": decay, "decay_curve": "exponential",
                        "scale_by": "velocity"})
    return recipes


def _musical_preset() -> list:
    """Responses that need the metre map. Skipped for a file without one."""
    recipes = []
    for level, source in (("beat", "beat.beats"), ("bar", "bar.bars")):
        recipes += [
            {"name": f"baked.{level}.since_previous", "op": "proximity", "source": source,
             "measure": "since_previous", "unit": "seconds", "unit_label": "s"},
            {"name": f"baked.{level}.until_next", "op": "proximity", "source": source,
             "measure": "until_next", "unit": "seconds", "unit_label": "s"},
            {"name": f"baked.{level}.approach", "op": "approach", "source": source,
             "length": f"1 {level}", "curve": "ease_in"},
        ]
    recipes.append({"name": "baked.bar.arrive", "op": "envelope", "source": "bar.bars",
                    "attack": "1 beat", "lead": "attack", "decay": "1 beat",
                    "curve": "ease_in_out"})
    return recipes


def _structure_preset() -> list:
    """Responses to sections, phrases and accents. Skipped without them."""
    return [
        {"name": "baked.section.progress", "op": "proximity", "source": "structure.sections",
         "measure": "progress"},
        {"name": "baked.section.until_next", "op": "proximity", "source": "structure.sections",
         "measure": "until_next", "unit": "seconds", "unit_label": "s"},
        {"name": "baked.section.approach", "op": "approach", "source": "structure.sections",
         "length": "2 bars", "curve": "ease_in"},
        {"name": "baked.section.arrive", "op": "envelope", "source": "structure.sections",
         "attack": "1 bar", "lead": "attack", "decay": "1 bar", "curve": "ease_in_out"},
        {"name": "baked.phrase.progress", "op": "proximity", "source": "structure.phrases",
         "measure": "progress"},
        {"name": "baked.accent", "op": "envelope", "source": "director.accents", "min_level": 4,
         "decay": "1 beat", "decay_curve": "exponential"},
    ]


def to_toml(recipes: list) -> str:
    def fmt(v):
        if isinstance(v, bool):
            return "true" if v else "false"
        if isinstance(v, (int, float)):
            return repr(v)
        if isinstance(v, list):
            return "[" + ", ".join(fmt(x) for x in v) + "]"
        if isinstance(v, dict):
            return "{ " + ", ".join(f"{k} = {fmt(x)}" for k, x in v.items()) + " }"
        return '"' + str(v).replace('"', '\\"') + '"'
    lines = []
    for r in recipes:
        lines.append("[[bake.signal]]")
        lines += [f"{k} = {fmt(v)}" for k, v in r.items()]
        lines.append("")
    return "\n".join(lines)
