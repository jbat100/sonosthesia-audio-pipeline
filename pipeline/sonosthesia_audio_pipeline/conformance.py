"""Conformance fixture for readers of XAS version 2.

Writes two files:

- `conformance.xas`: a small synthetic file that holds every codec and
  interpolation, components of several dimensions, a stream that does not
  start at tick 0, a change of metre and tempo, point and segment streams
  with channels, labels and attributes, and baked responses of every recipe
  operation.
- `conformance.expected.json`: the results of the reference reader
  (`XasFile`) for a list of queries on that file.

A reader in another language passes when it gives the same results for the
queries, and when the responses it computes from the recipes of the baked
streams equal the stored streams up to their quantisation.

Nothing here analyses audio. The tracks are made from arithmetic and a
seeded generator, so the two files are the same on every run. Every event
lies on a whole tick, so the times in the file are the times the recipes
were baked from.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from . import __version__, recipes as recipes_mod
from .reader import XasFile
from .tracks import Component, ContinuousTrack, EventTrack, POINT, SEGMENT
from .xas import write_xas

FORMAT_VERSION = 1
SR = 48000
HOP = 512
PERIOD = HOP / SR
SEED = 7

LEAD_IN = 24000                     # ticks before the first bar line
TAIL = 48000                        # ticks after the last bar line
# (pulses, beats, ticks) of each kind of bar
BAR_44 = (8, 4, 96000)              # 4/4 at 120 beats per minute, pulses are quavers
BAR_34 = (3, 3, 57600)              # 3/4 at 156.25 beats per minute
BARS = [BAR_44] * 8 + [BAR_34] * 10 + [BAR_44] * 6
# (letter, role, first bar, bars)
SECTIONS = [("A", "intro", 0, 4), ("B", "peak", 4, 4), ("C", "break", 8, 10),
            ("B", "peak", 18, 4), ("A", "outro", 22, 2)]
SECTION_LEVEL = {"A": -30.0, "B": -9.0, "C": -18.0}


def _seconds(ticks):
    return np.asarray(ticks, dtype=np.float64) / SR


def _layout():
    """Tick positions of the bar lines, beats, pulses, sections and phrases."""
    bar_lines = [LEAD_IN]
    beats, pulses = [], []          # (tick, length, index in bar, bar)
    for number, (n_pulses, n_beats, ticks) in enumerate(BARS):
        start = bar_lines[-1]
        for i in range(n_beats):
            beats.append((start + i * ticks // n_beats, ticks // n_beats, i, number))
        for i in range(n_pulses):
            pulses.append((start + i * ticks // n_pulses, ticks // n_pulses, i, number))
        bar_lines.append(start + ticks)
    duration = bar_lines[-1] + TAIL
    sections, phrases = [], []      # sections: (tick, length, letter, role, first bar, bars)
    for index, (letter, role, first, count) in enumerate(SECTIONS):
        start = 0 if index == 0 else bar_lines[first]
        end = duration if index == len(SECTIONS) - 1 else bar_lines[first + count]
        sections.append((start, end - start, letter, role, first, count))
        for k, bar in enumerate(range(first, first + count, 4)):
            p_start = start if k == 0 else bar_lines[bar]
            last = bar + 4 >= first + count
            p_end = end if last else bar_lines[bar + 4]
            phrases.append((p_start, p_end - p_start, k, min(4, first + count - bar)))
    return {"bar_lines": bar_lines, "beats": beats, "pulses": pulses, "sections": sections,
            "phrases": phrases, "duration": duration}


def _position(times, marks, extrapolate: bool):
    """A position that rises by 1 between consecutive marks (seconds). With
    `extrapolate` it continues at the first and last rate outside the marks;
    otherwise it is held."""
    marks = np.asarray(marks, dtype=np.float64)
    index = np.arange(len(marks), dtype=np.float64)
    out = np.interp(times, marks, index)
    if extrapolate:
        before = times < marks[0]
        after = times > marks[-1]
        out[before] = (times[before] - marks[0]) / (marks[1] - marks[0])
        out[after] = index[-1] + (times[after] - marks[-1]) / (marks[-1] - marks[-2])
    return out


def _smooth_noise(rng, frames: int, every: int) -> np.ndarray:
    """Noise in -1..1 that changes slowly: random knots joined by lines."""
    knots = rng.uniform(-1.0, 1.0, size=frames // every + 2)
    return np.interp(np.arange(frames) / every, np.arange(len(knots)), knots)


def build_tracks():
    """The facts of the fixture: (tracks, duration in seconds, frames)."""
    rng = np.random.default_rng(SEED)
    lay = _layout()
    duration_ticks = lay["duration"]
    duration = duration_ticks / SR
    frames = int(np.ceil(duration_ticks / HOP))
    times = np.arange(frames) * PERIOD
    bar_times = _seconds(lay["bar_lines"])

    # ---- events
    bar_ticks = np.array(lay["bar_lines"][:-1])
    bar_len = np.diff(np.array(lay["bar_lines"]))
    kinds = ["4/4", "3/4"]
    bars = EventTrack(
        "bar.bars", _seconds(bar_ticks), _seconds(bar_len), None,
        [0 if b is BAR_44 else 1 for b in BARS],
        {"number": np.arange(len(BARS)) + 1, "pulses": [b[0] for b in BARS],
         "beats": [b[1] for b in BARS], "length": _seconds(bar_len)},
        labels=kinds, semantics=SEGMENT, source="score", analyser="conformance.synth")
    beat = np.array(lay["beats"])
    beats = EventTrack(
        "beat.beats", _seconds(beat[:, 0]), _seconds(beat[:, 1]), None, None,
        {"index": beat[:, 2], "bar": beat[:, 3] + 1, "weight": np.where(beat[:, 2] == 0, 3, 2)},
        source="score", analyser="conformance.synth")
    pulse = np.array(lay["pulses"])
    pulses = EventTrack(
        "pulse.pulses", _seconds(pulse[:, 0]), _seconds(pulse[:, 1]), None, None,
        {"index": pulse[:, 2], "weight": np.where(pulse[:, 2] == 0, 3, 1)},
        source="score", analyser="conformance.synth")

    section_of_bar = {}
    for index, (_, _, _, _, first, count) in enumerate(lay["sections"]):
        for bar in range(first, first + count):
            section_of_bar[bar] = index
    hit_ticks, hit_label, hit_velocity, hit_weight = [], [], [], []
    for tick, _, index, bar in lay["beats"]:
        four = BARS[bar] is BAR_44
        letter = lay["sections"][section_of_bar[bar]][2]
        if index == 0 or (four and index == 2):
            kind = 0
        elif letter != "A":
            kind = 1
        else:
            continue
        hit_ticks.append(tick)
        hit_label.append(kind)
        hit_velocity.append(float(rng.uniform(0.35, 1.0)))
        hit_weight.append(3.0 if index == 0 else 2.0)
    for tick, _, index, bar in lay["pulses"]:
        if lay["sections"][section_of_bar[bar]][2] == "B":
            hit_ticks.append(tick)
            hit_label.append(2)
            hit_velocity.append(float(rng.uniform(0.1, 0.6)))
            hit_weight.append(1.0)
    hits = EventTrack(
        "drums.hits", _seconds(hit_ticks), None, None, hit_label,
        {"velocity": hit_velocity, "weight": hit_weight},
        labels=["kick", "snare", "hat"], analyser="conformance.synth")

    n_onsets = 320
    onset_ticks = np.sort(rng.integers(0, duration_ticks - 9600, size=n_onsets))
    onsets = EventTrack(
        "mix.onsets", _seconds(onset_ticks), _seconds(rng.integers(0, 9600, size=n_onsets)),
        rng.integers(0, 4, size=n_onsets), None,
        {"strength": rng.uniform(0.0, 1.0, size=n_onsets),
         "level": rng.uniform(-60.0, 0.0, size=n_onsets)},
        channels=["full", "low", "mid", "high"], analyser="conformance.synth")

    n_notes = 90
    note_ticks = np.sort(rng.integers(LEAD_IN, duration_ticks - TAIL, size=n_notes))
    notes = EventTrack(
        "bass.notes", _seconds(note_ticks), _seconds(rng.integers(4800, 72000, size=n_notes)),
        None, None,
        {"pitch": rng.integers(28, 52, size=n_notes), "velocity": rng.uniform(0.2, 1.0, size=n_notes)},
        analyser="conformance.synth")

    accents = EventTrack(
        "director.accents", hits.start, None, None, None,
        {"level": np.clip(np.rint(hits.attributes["velocity"] * 5.0), 1, 5),
         "strength": hits.attributes["velocity"]},
        analyser="conformance.synth")

    letters = ["A", "B", "C"]
    order = np.argsort([SECTION_LEVEL[s[2]] for s in lay["sections"]], kind="stable")
    intensity = np.zeros(len(order))
    intensity[order] = np.arange(len(order)) / (len(order) - 1)
    seen, occurrence = {}, []
    for s in lay["sections"]:
        seen[s[2]] = seen.get(s[2], 0) + 1
        occurrence.append(seen[s[2]])
    sections = EventTrack(
        "structure.sections", _seconds([s[0] for s in lay["sections"]]),
        _seconds([s[1] for s in lay["sections"]]), None,
        [letters.index(s[2]) for s in lay["sections"]],
        {"cluster": [letters.index(s[2]) for s in lay["sections"]], "occurrence": occurrence,
         "intensity": intensity, "bars": [s[5] for s in lay["sections"]],
         "bar": [s[4] + 1 for s in lay["sections"]]},
        labels=letters, semantics=SEGMENT, analyser="conformance.synth")
    role_names = ["intro", "peak", "break", "outro"]
    roles = EventTrack(
        "structure.roles", sections.start, sections.duration, None,
        [role_names.index(s[3]) for s in lay["sections"]],
        labels=role_names, semantics=SEGMENT, analyser="conformance.synth")
    phrases = EventTrack(
        "structure.phrases", _seconds([p[0] for p in lay["phrases"]]),
        _seconds([p[1] for p in lay["phrases"]]), None, None,
        {"index": [p[2] for p in lay["phrases"]], "bars": [p[3] for p in lay["phrases"]]},
        semantics=SEGMENT, analyser="conformance.synth")
    drop_bars = [s[4] for s in lay["sections"] if s[3] == "peak"]
    drops = EventTrack(
        "structure.drops", bar_times[drop_bars], None, None, None,
        {"strength": [0.8, 1.0], "bar": [b + 1 for b in drop_bars]},
        analyser="conformance.synth")

    chord_names = ["C", "Am", "F", "G"]
    chord_root = [0, 9, 5, 7]
    chord_major = [1, 0, 1, 1]
    chord_index = [i % 4 for i in range(len(BARS))]
    chords = EventTrack(
        "harmony.chords", _seconds(bar_ticks), _seconds(bar_len), None, chord_index,
        {"root": [chord_root[i] for i in chord_index],
         "major": [chord_major[i] for i in chord_index]},
        labels=chord_names, semantics=SEGMENT, analyser="conformance.synth")

    # Two channels whose segments overlap each other, with gaps on each.
    layer_spans = [(0, 2, 12), (1, 6, 10), (0, 16, 6), (1, 18, 5)]     # channel, first bar, bars
    layer_spans.sort(key=lambda s: s[1])
    lines = lay["bar_lines"]
    layers = EventTrack(
        "layers.active",
        _seconds([lines[s[1]] for s in layer_spans]),
        _seconds([lines[min(s[1] + s[2], len(BARS))] - lines[s[1]] for s in layer_spans]),
        [s[0] for s in layer_spans], None,
        {"level": [0.6, 0.9, 0.4, 1.0]},
        channels=["drums", "bass"], semantics=SEGMENT, analyser="conformance.synth")

    # ---- continuous
    level = np.zeros(frames)
    for start, length, letter, *_ in lay["sections"]:
        a, z = int(np.ceil(start / HOP)), int(np.ceil((start + length) / HOP))
        level[a:z] = SECTION_LEVEL[letter]
    loudness = level + 2.5 * _smooth_noise(rng, frames, 23)
    for t, velocity, label in zip(hits.start, hits.attributes["velocity"], hits.label):
        if label == 0:
            after = times - t
            near = (after >= 0) & (after < 0.25)
            loudness[near] += 6.0 * velocity * np.exp(-after[near] / 0.06)
    peak = loudness + 9.0 + 3.0 * _smooth_noise(rng, frames, 7)
    centroid = 2500.0 + 1800.0 * _smooth_noise(rng, frames, 31)
    tension = 0.5 + 0.5 * np.sin(2 * np.pi * times / 11.0) * _smooth_noise(rng, frames, 61)
    bar_position = _position(times, bar_times, True)
    spectrum = -40.0 + 30.0 * np.stack(
        [_smooth_noise(rng, frames, 9 + 4 * band) for band in range(8)], axis=1)
    key = np.floor(np.clip(bar_position, 0, None) / 6.0) * 5.0 % 12.0
    features = ContinuousTrack.from_signals("mix.features", PERIOD, [
        (Component("mix.loudness", "LUFS", range=[-34.0, -4.0], live="yes"), loudness),
        (Component("mix.peak", "dB", "uint16", range=[-26.0, 6.0]), peak),
        (Component("mix.centroid", "Hz", "uint8", range=[700.0, 4300.0]), centroid),
        (Component("director.tension", "", range=[0.0, 1.0], live="no"), tension),
        (Component("mix.flatness", "", range=[0.3, 0.9]), 0.6 + 0.3 * _smooth_noise(rng, frames, 13)),
        (Component("bar.phase", "", "uint16", "wrap", [0.0, 1.0], period=1.0), bar_position % 1.0),
        (Component("mix.spectrum", "dB", "uint8", range=[-70.0, -10.0], dimension=8), spectrum),
        (Component("harmony.key", "", "uint8", "step", [0.0, 11.0]), key),
    ], analyser="conformance.synth")

    beat_times = np.append(beats.start, bar_times[-1])
    pulse_times = np.append(pulses.start, bar_times[-1])
    metre = ContinuousTrack.from_signals("metre.position", PERIOD, [
        (Component("bar.position", "bars", monotonic=True, live="latency"), bar_position),
        (Component("beat.position", "beats", monotonic=True, live="latency"),
         _position(times, beat_times, True)),
        (Component("pulse.position", "pulses", monotonic=True, live="latency"),
         _position(times, pulse_times, True)),
    ], source="score", analyser="conformance.synth")

    slow = times[::16]
    bar_at = np.clip(np.searchsorted(bar_times, slow, side="right") - 1, 0, len(BARS) - 1)
    tempo = ContinuousTrack.from_signals("metre.tempo", PERIOD * 16, [
        (Component("pulse.tempo", "per minute", interpolation="step"),
         [60.0 * BARS[b][0] / (BARS[b][2] / SR) for b in bar_at]),
        (Component("beat.tempo", "per minute", interpolation="step"),
         [60.0 * BARS[b][1] / (BARS[b][2] / SR) for b in bar_at]),
    ], source="score", analyser="conformance.synth")

    section_marks = np.append(sections.start, duration)
    phrase_marks = np.append(phrases.start, duration)
    structure = ContinuousTrack.from_signals("structure.position", PERIOD, [
        (Component("phrase.position", "phrases", monotonic=True), _position(times, phrase_marks, False)),
        (Component("section.position", "sections", monotonic=True), _position(times, section_marks, False)),
    ], analyser="conformance.synth")

    # A slower stream that starts after tick 0, with vector components.
    wide_start = 4 * HOP
    wide_period = PERIOD * 8
    wide_frames = (duration_ticks - wide_start) // (HOP * 8)
    wide_times = wide_start / SR + np.arange(wide_frames) * wide_period
    angle = (wide_times * 47.0) % 360.0
    wide = ContinuousTrack.from_signals("timbre.position", wide_period, [
        (Component("timbre.position", "", range=[0.0, 1.0], dimension=3),
         0.5 + 0.5 * np.stack([_smooth_noise(rng, wide_frames, 5 + 3 * k) for k in range(3)], axis=1)),
        (Component("test.colour", "", "uint8", range=[0.0, 1.0], dimension=4),
         0.5 + 0.5 * np.stack([_smooth_noise(rng, wide_frames, 4 + 2 * k) for k in range(4)], axis=1)),
        (Component("test.vector", "", "uint16", range=[-1.0, 1.0], dimension=2),
         np.stack([_smooth_noise(rng, wide_frames, 6), _smooth_noise(rng, wide_frames, 10)], axis=1)),
        (Component("test.angle", "degrees", interpolation="wrap", range=[0.0, 360.0], period=360.0), angle),
    ], start=wide_start / SR, analyser="conformance.synth")

    tracks = [features, metre, tempo, structure, wide, bars, beats, pulses, hits, onsets, notes,
              accents, sections, roles, phrases, drops, chords, layers]
    return tracks, duration, frames


def response_recipes() -> list:
    """At least one baked response per recipe operation. Inline recipes do
    not decimate, so they have a value at every frame."""
    return [
        # window
        {"name": "baked.loudness.trailing", "op": "window", "source": "mix.loudness",
         "width": "250 ms"},
        {"name": "baked.loudness.centred", "op": "window", "source": "mix.loudness",
         "width": "400 ms", "alignment": "centred", "shape": "gaussian"},
        {"name": "baked.peak.maximum", "op": "window", "source": "mix.peak", "width": "300 ms",
         "alignment": "leading", "statistic": "maximum"},
        {"name": "baked.peak.minimum", "op": "window", "source": "mix.peak", "width": "1 beat",
         "statistic": "minimum"},
        {"name": "baked.loudness.slope", "op": "window", "source": "mix.loudness",
         "width": "500 ms", "shape": "triangular", "statistic": "slope", "codec": "float32"},
        {"name": "baked.loudness.bars", "op": "window", "source": "mix.loudness",
         "width": "2 bars", "alignment": "centred"},
        {"name": "baked.tension.ahead", "op": "window", "source": "director.tension",
         "width": "200 ms", "alignment": "centred", "shape": "triangular", "offset": 0.5},
        {"name": "baked.loudness.coarse", "op": "window", "source": "mix.loudness",
         "width": "1 s", "alignment": "leading", "codec": "uint8"},
        # rate
        {"name": "baked.onset.density", "op": "rate", "source": "mix.onsets", "channel": "full",
         "width": "1 s", "alignment": "centred"},
        {"name": "baked.kick.rate", "op": "rate", "source": "drums.hits", "label": "kick",
         "width": "1 bar"},
        {"name": "baked.accent.rate", "op": "rate", "source": "director.accents", "min_level": 4,
         "width": "2 s", "alignment": "leading"},
        # envelope
        {"name": "baked.drums.kick", "op": "envelope", "source": "drums.hits", "label": "kick",
         "decay": "150 ms", "decay_curve": "exponential", "scale_by": "velocity"},
        {"name": "baked.bar.arrive", "op": "envelope", "source": "bar.bars", "attack": "1 beat",
         "lead": "attack", "decay": "1 beat", "curve": "ease_in_out"},
        {"name": "baked.snare.sum", "op": "envelope", "source": "drums.hits", "label": "snare",
         "attack": "20 ms", "hold": "50 ms", "decay": "400 ms", "attack_curve": "ease_out",
         "decay_curve": "ease_in", "scale_by": "velocity", "scale_range": [0.2, 0.9],
         "combine": "sum"},
        {"name": "baked.accent", "op": "envelope", "source": "director.accents", "min_level": 4,
         "decay": "1 beat", "decay_curve": "exponential"},
        {"name": "baked.hits.early", "op": "envelope", "source": "drums.hits",
         "label": ["kick", "snare"], "attack": "60 ms", "lead": "30 ms", "decay": "100 ms"},
        {"name": "baked.weight.pulse", "op": "envelope", "source": "drums.hits", "min_weight": 2,
         "hold": "1/2 pulse", "decay": "1/4 beat", "curve": "exponential"},
        # approach
        {"name": "baked.bar.approach", "op": "approach", "source": "bar.bars", "length": "1 bar",
         "curve": "ease_in"},
        {"name": "baked.section.approach", "op": "approach", "source": "structure.sections",
         "length": "2 bars", "curve": "ease_in", "release": "1 beat", "release_curve": "ease_out"},
        {"name": "baked.drop.approach", "op": "approach", "source": "structure.drops",
         "length": "3 s", "curve": "exponential"},
        # proximity
        {"name": "baked.beat.since", "op": "proximity", "source": "beat.beats",
         "measure": "since_previous", "unit": "seconds"},
        {"name": "baked.bar.until", "op": "proximity", "source": "bar.bars",
         "measure": "until_next", "unit": "beat"},
        {"name": "baked.section.progress", "op": "proximity", "source": "structure.sections",
         "measure": "progress"},
        {"name": "baked.kick.until", "op": "proximity", "source": "drums.hits", "label": "kick",
         "measure": "until_next", "unit": "seconds", "clamp": 0.5},
        {"name": "baked.drop.until", "op": "proximity", "source": "structure.drops",
         "measure": "until_next", "unit": "bar"},
        {"name": "baked.phrase.since", "op": "proximity", "source": "structure.phrases",
         "measure": "since_previous", "unit": "pulse"},
        # difference, ratio
        {"name": "baked.crest", "op": "difference",
         "a": {"op": "window", "source": "mix.peak", "width": "250 ms", "alignment": "centred",
               "statistic": "maximum", "decimate": False},
         "b": {"op": "window", "source": "mix.loudness", "width": "250 ms",
               "alignment": "centred", "decimate": False}},
        {"name": "baked.tension.ratio", "op": "ratio", "a": "director.tension",
         "b": {"op": "window", "source": "mix.flatness", "width": "100 ms",
               "alignment": "centred", "decimate": False}},
    ]


def _ranges(tracks: list) -> None:
    """A normalisation range for the components that have none: the lowest
    and highest value. The analysis uses percentiles; a fixture wants exact
    numbers."""
    for track in tracks:
        for c in track.components:
            if c.range is None:
                data = track.get(c.name)
                lo, hi = float(np.min(data)), float(np.max(data))
                c.range = [lo, hi if hi > lo else lo + 1.0]


def write_fixture(path, commit: str = "unknown") -> dict:
    """Write the fixture file. Returns what `write_xas` returns."""
    tracks, duration, frames = build_tracks()
    signals = recipes_mod.Signals(tracks, PERIOD, frames, duration)
    notes = []
    baked = recipes_mod.bake(response_recipes(), signals, notes.append)
    if len(baked) != len(response_recipes()):
        raise RuntimeError("a conformance recipe was skipped:\n" + "\n".join(notes))
    _ranges(baked)
    descriptor = {
        "tool": {"name": "sonosthesia_audio_pipeline", "version": __version__},
        "source": {"file": "conformance", "sha256": "", "start": 0.0, "duration": None},
        "analysisHop": HOP,
        "profile": "conformance",
        "licenceMode": "commercial",
        "stems": {"mode": "none", "names": []},
        "analysers": [{"capability": "conformance", "name": "conformance.synth", "version": "1",
                       "licence": "permissive", "model": None,
                       "params": {"seed": SEED, "bars": len(BARS),
                                  "nested": {"list": [1, 2.5, {"deep": None}], "flag": True}}}],
        "metadata": {
            "conformance": {"version": FORMAT_VERSION, "pipelineCommit": commit},
            "integratedLoudness": -14.25,
            "metre": {"tempo": 240.0, "source": "score", "signatures": ["4/4", "3/4"]},
            "structure": {"form": "ABCBA", "sections": len(SECTIONS), "drops": 2},
            "title": "Café ♪ \"quoted\" \\ slash",
            "empty": {},
            "flags": [True, False, None],
        },
        "baked": [t.name for t in baked],
    }
    return write_xas(Path(path), SR, duration, tracks + baked, descriptor, chunk_payload=8192)


# ------------------------------------------------------------ expected values

def _floats(values) -> list:
    return [float(v) for v in np.asarray(values, dtype=np.float64).ravel()]


def _times(rng, duration: float, count: int = 48) -> np.ndarray:
    """Query times: across the file, and a little outside both ends."""
    return np.sort(rng.uniform(-0.75, duration + 0.75, size=count))


def expected_values(path) -> dict:
    """Run the reference reader over the fixture."""
    xas = XasFile(path)
    rng = np.random.default_rng(SEED + 1)
    duration = xas.duration
    sr = xas.sample_rate
    cases = []

    def add(op: str, expected, t=None, ticks=None, **args):
        case = {"op": op, **{k: v for k, v in args.items() if v is not None}}
        if ticks is not None:
            case["ticks"] = [int(v) for v in ticks]
        elif t is not None:
            case["t"] = _floats(t)
        case["expected"] = expected
        cases.append(case)

    def at(ticks):
        return np.asarray(ticks, dtype=np.float64) / sr

    # ---- basic: sample and normalise, every codec, interpolation and dimension
    for name in ("mix.loudness", "mix.peak", "mix.centroid", "director.tension", "bar.phase",
                 "harmony.key", "bar.position", "pulse.tempo", "section.position", "test.angle"):
        t = _times(rng, duration)
        add("sample", _floats(xas.sample(name, t)), t, name=name)
        add("normalised", _floats(xas.normalised(name, t)), t, name=name)
        track = xas.track(name)
        frame_ticks = [int(round((track.start + i * track.period) * sr))
                       for i in (0, 1, 7, track.frames - 2, track.frames - 1)]
        add("sample", _floats(xas.sample(name, at(frame_ticks))), ticks=frame_ticks, name=name)
    for name in ("mix.spectrum", "timbre.position", "test.colour", "test.vector"):
        t = _times(rng, duration, 24)
        values = xas.sample(name, t)
        normalised = xas.normalised(name, t)
        for element in range(values.shape[1]):
            add("sample", _floats(values[:, element]), t, name=name, element=element)
            add("normalised", _floats(normalised[:, element]), t, name=name, element=element)

    # ---- basic: events in a range, segment at a time
    streams = [("mix.onsets", None), ("mix.onsets", "low"), ("bass.notes", None),
               ("drums.hits", None), ("structure.sections", None), ("layers.active", "bass")]
    for name, channel in streams:
        track = xas.events(name, channel)
        for _ in range(6):
            t0 = float(rng.uniform(-1.0, duration))
            t1 = t0 + float(rng.uniform(0.0, 3.0))
            found = [r["index"] for r in xas.events_in(name, t0, t1, channel)]
            add("events_in", found, name=name, channel=channel, t0=t0, t1=t1)
        if len(track):
            edge = int(round(track.start[len(track) // 2] * sr))
            found = [r["index"] for r in xas.events_in(name, edge / sr, edge / sr, channel)]
            add("events_in", found, name=name, channel=channel, tick0=edge, tick1=edge)
    for name, channel in (("structure.sections", None), ("bar.bars", None),
                          ("harmony.chords", None), ("layers.active", "drums"),
                          ("layers.active", "bass"), ("layers.active", None)):
        track = xas.events(name, channel)
        t = _times(rng, duration, 32)
        ticks = [int(round(v * sr)) for v in list(track.start[:4]) + list(track.end[:4])]
        for key, when in (("t", t), ("ticks", at(ticks))):
            found = [xas.segment_at(name, float(v), channel) for v in when]
            add("segment_at", [-1 if r is None else r["index"] for r in found],
                channel=channel, name=name, progress=_floats(xas.progress(name, when, channel)),
                **({"t": when} if key == "t" else {"ticks": ticks}))

    # ---- full: proximity in every unit
    for name, channel, label in (("drums.hits", None, "kick"), ("drums.hits", None, None),
                                 ("mix.onsets", "high", None), ("structure.drops", None, None),
                                 ("structure.sections", None, "B"), ("bar.bars", None, None)):
        track = xas.events(name, channel, label)
        ticks = [int(round(v * sr)) for v in track.start[:6]]
        for unit in ("seconds", "pulse", "beat", "bar", "phrase", "section"):
            t = _times(rng, duration, 24)
            for op, fn in (("since_previous", xas.since_previous), ("until_next", xas.until_next)):
                add(op, _floats(fn(name, t, unit, channel, label)), t, name=name, unit=unit,
                    channel=channel, label=label)
                add(op, _floats(fn(name, at(ticks), unit, channel, label)), ticks=ticks,
                    name=name, unit=unit, channel=channel, label=label)

    # ---- full: windows over alignment, shape and statistic
    for alignment in ("trailing", "centred", "leading"):
        for shape in ("box", "triangular", "gaussian"):
            for statistic in ("mean", "maximum", "minimum", "slope"):
                if shape != "box" and statistic in ("maximum", "minimum"):
                    continue
                t = _times(rng, duration, 16)
                for name, width, offset in (("mix.loudness", "300 ms", 0.0),
                                            ("director.tension", "45 ms", -0.2)):
                    add("window", _floats(xas.window(name, t, width, alignment, shape, statistic,
                                                     offset)),
                        t, name=name, width=width, alignment=alignment, shape=shape,
                        statistic=statistic, offset=offset)
    for name, width, alignment, statistic in (
            ("mix.loudness", "2 bars", "centred", "mean"), ("mix.peak", "1 beat", "trailing", "maximum"),
            ("mix.loudness", "3 pulses", "leading", "slope"), ("mix.centroid", "1 phrase", "trailing", "mean"),
            ("mix.loudness", "1/2 section", "centred", "minimum"),
            ("mix.loudness", "5 ms", "trailing", "mean")):
        t = _times(rng, duration, 24)
        add("window", _floats(xas.window(name, t, width, alignment, "gaussian", statistic, 0.25)),
            t, name=name, width=width, alignment=alignment, shape="gaussian", statistic=statistic,
            offset=0.25)

    # ---- full: musical durations
    for unit in ("pulse", "beat", "bar", "phrase", "section"):
        for amount in (0.5, 1.0, 3.0):
            for direction in ("back", "forward", "centre"):
                t = _times(rng, duration, 16)
                add("span", _floats(xas.span(unit, t, amount, direction)), t, unit=unit,
                    amount=amount, direction=direction)

    # ---- full: responses
    envelopes = [
        {"name": "drums.hits", "label": "kick", "decay": "150 ms", "decay_curve": "exponential",
         "scale_by": "velocity"},
        {"name": "drums.hits", "label": "snare", "attack": "40 ms", "lead": "attack",
         "hold": "30 ms", "decay": "1/2 beat", "attack_curve": "ease_in", "decay_curve": "ease_out"},
        {"name": "drums.hits", "attack": "1/4 beat", "lead": "1/8 beat", "decay": "2 beats",
         "attack_curve": "exponential", "decay_curve": "ease_in_out", "combine": "sum",
         "scale_by": "velocity", "scale_range": [0.3, 0.8]},
        {"name": "mix.onsets", "channel": "low", "minimum": {"level": -30.0}, "attack": "10 ms",
         "decay": "250 ms", "attack_curve": "linear", "decay_curve": "linear"},
        {"name": "structure.sections", "attack": "1 bar", "lead": "attack", "decay": "1 bar",
         "attack_curve": "ease_in_out", "decay_curve": "ease_in_out"},
        {"name": "structure.drops", "attack": "0 s", "hold": "1 bar", "decay": "0 s"},
        {"name": "bar.bars", "attack": "1/2 phrase", "lead": "1/4 section", "decay": "1 phrase"},
    ]
    for spec in envelopes:
        kwargs = {k: v for k, v in spec.items() if k != "name"}
        track = xas._filtered(spec["name"], spec.get("channel"), spec.get("label"), spec.get("minimum"))
        ticks = [int(round(v * sr)) for v in track.start[:8]]
        t = _times(rng, duration, 64)
        add("envelope", _floats(xas.envelope(spec["name"], t, **kwargs)), t, **spec)
        add("envelope", _floats(xas.envelope(spec["name"], at(ticks), **kwargs)), ticks=ticks, **spec)
    approaches = [
        {"name": "bar.bars", "length": "1 bar", "curve": "ease_in"},
        {"name": "structure.sections", "length": "2 bars", "curve": "ease_in", "release": "1 beat",
         "release_curve": "ease_out"},
        {"name": "structure.drops", "length": "3 s", "curve": "exponential"},
        {"name": "drums.hits", "label": "kick", "length": "200 ms", "curve": "linear",
         "release": "100 ms"},
    ]
    for spec in approaches:
        kwargs = {k: v for k, v in spec.items() if k != "name"}
        track = xas._filtered(spec["name"], None, spec.get("label"))
        ticks = [int(round(v * sr)) for v in track.start[:8]]
        t = _times(rng, duration, 64)
        add("approach", _floats(xas.approach(spec["name"], t, **kwargs)), t, **spec)
        add("approach", _floats(xas.approach(spec["name"], at(ticks), **kwargs)), ticks=ticks, **spec)
    rates = [
        {"name": "mix.onsets", "channel": "full", "width": "1 s", "alignment": "centred"},
        {"name": "drums.hits", "label": "kick", "width": "1 bar", "alignment": "trailing"},
        {"name": "director.accents", "minimum": {"level": 4.0}, "width": "2 s", "alignment": "leading"},
        {"name": "drums.hits", "width": "2 beats", "alignment": "centred"},
    ]
    for spec in rates:
        kwargs = {k: v for k, v in spec.items() if k != "name"}
        t = _times(rng, duration, 48)
        add("rate", _floats(xas.rate(spec["name"], t, **kwargs)), t, **spec)

    return {
        "format": "sonosthesia-xas-conformance",
        "version": FORMAT_VERSION,
        "file": Path(path).name,
        "sampleRate": sr,
        "duration": duration,
        "note": "Times are 't' (seconds) or 'ticks' (exact, seconds = tick / sampleRate). "
                "Indices of events_in and segment_at count the records left by the channel filter.",
        "cases": cases,
    }


def write(folder, commit: str = "unknown") -> dict:
    """Write conformance.xas and conformance.expected.json into `folder`."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    xas_path = folder / "conformance.xas"
    result = write_fixture(xas_path, commit)
    expected = expected_values(xas_path)
    expected_path = folder / "conformance.expected.json"
    with open(expected_path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(expected, f, separators=(",", ":"))
        f.write("\n")
    return {"xas": str(xas_path), "expected": str(expected_path), "bytes": result["bytes"],
            "streams": result["streams"], "cases": len(expected["cases"])}


__all__ = ["build_tracks", "response_recipes", "write_fixture", "expected_values", "write"]
