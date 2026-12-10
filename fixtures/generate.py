"""Regenerate the shared fixtures of this folder.

    .venv/Scripts/python fixtures/generate.py            # everything
    .venv/Scripts/python fixtures/generate.py viewer     # one group: xas2, audio, viewer, track, pages

The fixtures are what an implementation in another language is tested
against, so that it needs no Python. They are made here from the Python
reference: the pipeline (reader, decoder) and the Qt viewer in
`viewer/python/` (pages, musical time, summary, waveform levels). The
spectrogram reference is computed by the definition of
`viewer/spec/derived-data.md`, written out below in NumPy, and not by
librosa.

Run it after a change to the format, the reader operations, the decoder
or the rules of the viewer specification, and commit what changes.
See README.md beside this file.
"""
from __future__ import annotations

import hashlib
import json
import math
import subprocess
import sys
import types
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
XAS2, AUDIO, VIEWER = HERE / "xas2", HERE / "audio", HERE / "viewer"


def dump(path: Path, value) -> None:
    text = json.dumps(value, indent=1, ensure_ascii=False, allow_nan=False)
    path.write_text(text + "\n", encoding="utf-8", newline="\n")
    print(f"  {path.relative_to(HERE).as_posix()}  {path.stat().st_size} bytes")


def clean(value):
    """NumPy scalars and arrays to plain JSON values; floats to 6 places."""
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(v) for v in value]
    if isinstance(value, np.ndarray):
        return clean(value.tolist())
    if isinstance(value, (np.floating, float)):
        v = float(value)
        return None if not math.isfinite(v) else round(v, 6)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, np.bool_):
        return bool(value)
    return value


# ------------------------------------------------------------------- xas2

def make_xas2() -> None:
    """The reader conformance fixture of schemas/xas2.md, section 8."""
    XAS2.mkdir(exist_ok=True)
    subprocess.run([sys.executable, "-m", "sonosthesia_audio_pipeline", "conformance",
                    "-o", str(XAS2)], check=True)


# ------------------------------------------------------------------ audio

CLICKS = (1000, 20000, -500)        # samples; negative counts from the end
EXTRA = 137                         # the length is not a whole number of anything


def make_audio() -> None:
    """Small files in every format the pipeline can write, with what its
    decoder returns for each: the length and where the clicks are."""
    import soundfile as sf

    from sonosthesia_audio_pipeline.audio import file_hash, load_audio

    AUDIO.mkdir(exist_ok=True)
    cases = []
    for rate in (44100, 48000):
        n = rate + EXTRA
        clicks = [c if c >= 0 else n + c for c in CLICKS]
        x = np.zeros((n, 2), dtype=np.float32)
        for c in clicks:
            x[c, 0], x[c, 1] = 0.9, -0.9
        x[:, 0] += (0.05 * np.sin(2 * np.pi * 440.0 * np.arange(n) / rate)).astype(np.float32)
        for extension, options in ((".wav", {"subtype": "PCM_16"}), (".flac", {}),
                                   (".ogg", {}), (".mp3", {})):
            path = AUDIO / f"clicks-{rate}{extension}"
            sf.write(str(path), x, rate, **options)
            cases.append(_decoded(path, clicks, lossy=extension in (".ogg", ".mp3")))
        if rate == 48000:
            path = AUDIO / "clicks-48000-mono.wav"
            sf.write(str(path), x[:, 0], rate, subtype="PCM_16")
            cases.append(_decoded(path, clicks, lossy=False))
    dump(AUDIO / "audio.expected.json", {
        "about": "What the pipeline's decoder (librosa over libsndfile) returns for each file. "
                 "frames is the decoded length; a click is the sample of the largest magnitude "
                 "of the left channel within 2000 samples of where it was written.",
        "decoder": _decoder_versions(),
        "written": {"clicks": list(CLICKS), "left": 0.9, "right": -0.9,
                    "tone": {"hz": 440.0, "amplitude": 0.05, "channel": "left"}},
        "files": cases,
    })


def _decoder_versions() -> dict:
    import librosa
    import soundfile as sf
    return {"librosa": librosa.__version__, "soundfile": sf.__version__,
            "libsndfile": sf.__libsndfile_version__}


def _decoded(path: Path, clicks: list, lossy: bool) -> dict:
    from sonosthesia_audio_pipeline.audio import file_hash, load_audio
    y, rate = load_audio(path)
    found = []
    for c in clicks:
        a = max(0, c - 2000)
        found.append(int(a + np.argmax(np.abs(y[0, a:c + 2000]))))
    return {"file": path.name, "bytes": path.stat().st_size, "sha256": file_hash(path),
            "sampleRate": rate, "channels": int(y.shape[0]), "frames": int(y.shape[1]),
            "clicks": found, "clickTolerance": 1 if lossy else 0, "lossy": lossy}


# ----------------------------------------------------------------- viewer

def make_viewer() -> None:
    VIEWER.mkdir(exist_ok=True)
    source = XAS2 / "conformance.xas"
    if not source.is_file():
        make_xas2()
    from sonosthesia_audio_viewer import document
    xas = document.load_xas(source)
    _pages(xas)
    _time(xas)
    _summary(xas)
    _waveform()
    _spectrogram()


def _lane_kind(lane) -> str:
    from sonosthesia_audio_viewer.ui.lanes import LaneView
    return LaneView._kind(types.SimpleNamespace(lane=lane))


def _pages(xas) -> None:
    """The pages the Qt viewer lists for the conformance file."""
    from sonosthesia_audio_viewer import layout

    def resolve(state) -> list:
        out = []
        for page in layout.build_pages(xas, state):
            lanes = []
            for lane in page.lanes:
                layers = []
                for layer in lane.layers:
                    entry = {"renderer": layer.renderer, "signal": layer.signal,
                             "options": layer.options}
                    signal = xas.get(layer.signal) if layer.signal else None
                    if signal is not None and layer.renderer == layout.MARKERS:
                        entry["rows"] = [list(r) for r in layout.marker_rows(signal, layer.options)]
                    layers.append(entry)
                lanes.append({"key": lane.key, "title": lane.title, "height": lane.height,
                              "kind": _lane_kind(lane), "options": lane.options, "layers": layers})
            out.append({"name": page.name, "stems": page.stems, "stem": page.stem,
                        "summary": page.summary, "tree": page.tree, "notes": page.notes,
                        "lanes": lanes})
        return out

    ticked = ["mix.spectrum", "bar.phase", "timbre.position", "bass.notes", "drums.hits",
              "structure.sections", "bar.position", "harmony.key", "no.such.stream"]
    signals = [{"name": s.name, "kind": s.kind, "stream": s.stream, "badge": s.badge,
                "renderer": layout.renderer_for(s)} for s in xas.signals.values()]
    dump(VIEWER / "pages.json", clean({
        "about": "Pages, lanes and layers of the Qt viewer for xas2/conformance.xas "
                 "(viewer/spec/pages.md). `default` is a fresh view state; `ticked` has the "
                 "streams of `tickedStreams` ticked on the All page, one of which is not in "
                 "the file and is dropped.",
        "file": "xas2/conformance.xas",
        "stems": xas.stems,
        "signals": signals,
        "tree": [[stream, names] for stream, names in layout.tree(xas)],
        "default": resolve(layout.ViewState()),
        "tickedStreams": ticked,
        "ticked": [p for p in resolve(layout.ViewState(ticked=list(ticked))) if p["name"] == "All"],
        "withoutXas": [{"name": p.name, "summary": p.summary,
                        "lanes": [{"key": l.key, "title": l.title, "height": l.height,
                                   "layers": [{"renderer": y.renderer, "signal": y.signal}
                                              for y in l.layers]} for l in p.lanes]}
                       for p in layout.build_pages(None, layout.ViewState())],
    }))


def _time(xas) -> None:
    """Bar, beat and pulse, the tempo, the Now panel and the cursor values."""
    from sonosthesia_audio_viewer import musicaltime

    metre = musicaltime.Metre(xas)
    reader = xas.reader
    times = [round(0.37 + 1.93 * i, 2) for i in range(int(xas.duration / 1.93))]
    times += [0.0, 0.25, float(metre.bar_times[0]), float(metre.bar_times[9]),
              float(metre.bar_times[9]) - 0.0005, xas.duration]
    cases = []
    for t in sorted(set(times)):
        found = metre.at(t)
        cases.append({"t": t, "clock": musicaltime.clock_text(t),
                      "position": None if found is None else list(found),
                      "text": metre.text(t), "tempo": metre.tempo(t),
                      "now": [list(row) for row in musicaltime.now(xas, t)]})
    values = []
    for t in (3.21, 17.5, 30.004):
        row = {"t": t}
        for name in ("mix.loudness", "bar.phase", "harmony.key", "mix.spectrum"):
            row[name] = {"raw": np.atleast_1d(reader.sample(name, t)),
                         "normalised": np.atleast_1d(reader.normalised(name, t))}
        values.append(row)
    dump(VIEWER / "time.json", clean({
        "about": "Musical time at a list of times for xas2/conformance.xas "
                 "(viewer/spec/data.md): position is [bar, beat, pulse] from 1 or null; "
                 "now is the rows of the Now panel; values are reader answers at the cursor.",
        "file": "xas2/conformance.xas",
        "cases": cases, "values": values,
    }))


def _summary(xas) -> None:
    from sonosthesia_audio_viewer import summary
    dump(VIEWER / "summary.json", clean({
        "about": "Rows of the summary of the overview page for xas2/conformance.xas "
                 "(viewer/spec/window.md).",
        "file": "xas2/conformance.xas",
        "header": summary.header(xas), "metadata": summary.metadata(xas),
        "analysers": summary.analysers(xas), "streams": summary.streams(xas),
    }))


WAVE_RATE, WAVE_SAMPLES = 48000, 1_200_003


def wave_signal() -> np.ndarray:
    """[samples, 2] float32, from integers only, so that every language
    makes the same samples: a sawtooth of period 1009 on the left scaled
    by a ramp, a sawtooth of period 37 on the right."""
    i = np.arange(WAVE_SAMPLES, dtype=np.int64)
    left = ((i % 1009) - 504) / 504.0 * (i / (WAVE_SAMPLES - 1))
    right = ((i % 37) - 18) / 36.0
    return np.stack([left, right], axis=1).astype(np.float32)


def _waveform() -> None:
    from sonosthesia_audio_viewer import pyramid
    levels = pyramid.build(wave_signal(), WAVE_RATE)
    out_levels = []
    for size, low, high in zip(levels.sizes, levels.lows, levels.highs):
        picks = sorted({0, 1, 2, len(low) // 3, len(low) // 2, len(low) - 2, len(low) - 1})
        out_levels.append({"blockSize": size, "blocks": len(low),
                           "samples": [{"block": b, "low": low[b], "high": high[b]} for b in picks]})
    queries = []
    for first, last, pixels in ((0, WAVE_SAMPLES, 1200), (0, WAVE_SAMPLES, 300),
                                (480000, 528000, 1000), (100000, 100900, 1500),
                                (600000, 600064, 800), (1199000, 1300000, 500)):
        level = levels.level_for((min(last, WAVE_SAMPLES) - first) / max(1, pixels))
        times, low, high = levels.query(first, last, pixels)
        queries.append({"first": first, "last": last, "pixels": pixels, "level": level,
                        "points": len(times), "firstTime": times[0], "lastTime": times[-1],
                        "lowest": low.min(), "highest": high.max()})
    dump(VIEWER / "waveform.json", clean({
        "about": "Waveform levels (viewer/spec/derived-data.md) of a signal made from "
                 "integers: left[i] = ((i mod 1009) - 504) / 504 * (i / (samples - 1)), "
                 "right[i] = ((i mod 37) - 18) / 36, as float32. level -1 means the samples "
                 "themselves. Compare values to 1e-6.",
        "sampleRate": WAVE_RATE, "samples": WAVE_SAMPLES, "channels": 2,
        "levels": out_levels, "queries": queries,
    }))


# The spectrogram: the signal, and the transform as the specification defines it.
SPEC_RATE, SPEC_SAMPLES, HOP = 48000, 96000, 512
SPEC_TONES = [   # hz, amplitude, first sample, one past the last sample
    (55.0, 0.30, 0, 96000),
    (220.0, 0.40, 24000, 72000),
    (1760.0, 0.20, 12000, 48000),
    (440.0 * 2 ** (1 / 36), 0.20, 57600, 86400),
    (7040.0, 0.10, 48000, 84000),
]
SPEC_CLICKS = [(51200, 0.9)]        # sample (frame 100 exactly), amplitude
BINS_PER_OCTAVE, OCTAVES, C1_MIDI, DB_RANGE = 36, 9, 24, 80.0


def spectrogram_signal() -> np.ndarray:
    y = np.zeros(SPEC_SAMPLES, dtype=np.float64)
    i = np.arange(SPEC_SAMPLES)
    for hz, amplitude, first, last in SPEC_TONES:
        part = amplitude * np.sin(2 * np.pi * hz * i / SPEC_RATE)
        part[:first] = 0.0
        part[last:] = 0.0
        y += part
    for sample, amplitude in SPEC_CLICKS:
        y[sample] += amplitude
    return y.astype(np.float32)


def reference_spectrogram(mono: np.ndarray, rate: int, tuning: float = 0.0):
    """The definition of viewer/spec/derived-data.md, section 3, computed
    directly: (8-bit grid [rows, columns], pitch of row 0)."""
    per_semitone = BINS_PER_OCTAVE // 12
    low_midi = C1_MIDI + tuning - ((per_semitone - 1) // 2) / per_semitone
    fmin = 440.0 * 2.0 ** ((low_midi - 69.0) / 12.0)
    room = int(math.floor(BINS_PER_OCTAVE * math.log2(0.45 * rate / fmin)))
    rows = max(BINS_PER_OCTAVE, min(OCTAVES * BINS_PER_OCTAVE, room))
    columns = 1 + len(mono) // HOP
    r = 2.0 ** (1.0 / BINS_PER_OCTAVE)
    q = (r * r + 1.0) / (r * r - 1.0)
    x = mono.astype(np.float64)
    magnitude = np.zeros((rows, columns))
    for k in range(rows):
        f = fmin * 2.0 ** (k / BINS_PER_OCTAVE)
        length = q * rate / f
        m = np.arange(-(length // 2), length // 2)
        window = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(len(m)) / len(m))
        kernel = window / window.sum() * np.exp(-2j * np.pi * f * m / rate)
        half = int(-m[0])
        padded = np.concatenate([np.zeros(half), x, np.zeros(len(m))])
        for c in range(columns):
            a = c * HOP
            magnitude[k, c] = abs(np.dot(padded[a:a + len(m)], kernel))
        magnitude[k] *= math.sqrt(length)
    peak = magnitude.max()
    if peak <= 0:
        return np.zeros(magnitude.shape, dtype=np.uint8), low_midi
    db = 20.0 * np.log10(np.maximum(magnitude, peak * 10 ** (-DB_RANGE / 20.0)) / peak)
    return np.rint((db + DB_RANGE) / DB_RANGE * 255.0).astype(np.uint8), low_midi


def _spectrogram() -> None:
    from sonosthesia_audio_viewer import spectrogram as qt_spectrogram

    y = spectrogram_signal()
    grid, low_midi = reference_spectrogram(y, SPEC_RATE)
    (VIEWER / "spectrogram.u8").write_bytes(np.ascontiguousarray(grid).tobytes())
    print(f"  viewer/spectrogram.u8  {grid.size} bytes")
    # how far the Qt viewer (librosa's multi-rate transform) is from the definition
    qt = qt_spectrogram.compute(y, SPEC_RATE).levels[0].astype(np.int32)
    ref = grid.astype(np.int32)
    difference = np.abs(qt - ref)
    strong = ref >= 128
    stats = {"cells": int(ref.size), "strongCells": int(strong.sum()),
             "strongWithin4": float((difference[strong] <= 4).mean()),
             "strongWithin8": float((difference[strong] <= 8).mean()),
             "strongWithin16": float((difference[strong] <= 16).mean()),
             "strongWorst": int(difference[strong].max()),
             "allWithin16": float((difference <= 16).mean())}
    dump(VIEWER / "spectrogram.json", clean({
        "about": "Reference spectrogram (viewer/spec/derived-data.md, section 3) of a signal "
                 "made of gated sines and one click. spectrogram.u8 holds rows x columns "
                 "bytes, row 0 (the lowest pitch) first, each row from column 0. "
                 "A value is 0 at 80 dB below the loudest cell and 255 at the loudest.",
        "sampleRate": SPEC_RATE, "samples": SPEC_SAMPLES, "hop": HOP, "tuning": 0.0,
        "tones": [{"hz": hz, "amplitude": a, "first": first, "end": last}
                  for hz, a, first, last in SPEC_TONES],
        "clicks": [{"sample": s, "amplitude": a} for s, a in SPEC_CLICKS],
        "signal": "y[i] = sum of amplitude * sin(2 pi hz i / sampleRate) for first <= i < end, "
                  "plus amplitude at each click sample; float32",
        "rows": int(grid.shape[0]), "columns": int(grid.shape[1]),
        "binsPerOctave": BINS_PER_OCTAVE, "lowMidi": low_midi,
        "expectedRows": [{"hz": hz, "row": BINS_PER_OCTAVE * math.log2(hz / (440.0 * 2.0 ** ((low_midi - 69.0) / 12.0)))}
                         for hz, _, _, _ in SPEC_TONES],
        "tolerance": {"strong": 128, "steps": 8, "share": 0.98,
                      "rule": "of the cells whose reference value is at least `strong`, at "
                              "least `share` are within `steps` of the reference"},
        "qtViewer": stats,
    }))


# ------------------------------------------------------------------ track

TRACK = HERE / "track"
PEAK_TOLERANCE, PEAK_FLOOR = 0.05, -60.0


def peak_match(samples: np.ndarray, stored: np.ndarray, offsets, hop: int = HOP) -> dict:
    """The measure of viewer/spec/audio.md, section 3.1: for each offset,
    the share of the frames whose peak level agrees with `mix.peak`.
    `samples` is [channels, samples]."""
    from numpy.lib.stride_tricks import sliding_window_view
    magnitude = np.abs(samples).max(axis=0).astype(np.float64)
    low, high = min(offsets), max(offsets)
    before = hop // 2 - low + hop
    padded = np.concatenate([np.zeros(before), magnitude,
                             np.zeros(high + 2 * hop + len(stored) * hop)])
    highest = sliding_window_view(padded, hop).max(axis=1)
    frames = np.arange(len(stored))
    keep = stored > PEAK_FLOOR
    out = {}
    for d in offsets:
        level = 20.0 * np.log10(np.maximum(highest[frames * hop - hop // 2 + d + before], 1e-4))
        out[d] = float((np.abs(level - stored)[keep] <= PEAK_TOLERANCE).mean())
    return out


def make_track() -> None:
    """A short track analysed from an MP3, for the tests that need audio
    and analysis together: pairing, the checks and the alignment check."""
    import importlib.util

    import soundfile as sf

    from sonosthesia_audio_pipeline.audio import file_hash, load_audio
    from sonosthesia_audio_viewer import document

    root = HERE.parent
    sys.path.insert(0, str(root / "pipeline" / "tests"))
    spec = importlib.util.spec_from_file_location(
        "viewer_test_fixtures", root / "viewer" / "python" / "tests" / "fixtures.py")
    viewer_tests = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(viewer_tests)
    import synth

    TRACK.mkdir(exist_ok=True)
    rate = 44100
    y, _ = synth.drum_track([(4, 4)] * 6, 0.25, rate)
    audio = TRACK / "drums.mp3"
    sf.write(str(audio), y.T if y.ndim == 2 else y, rate)
    xas_path = viewer_tests.analyse(audio, profile="fast", stems="none")
    xas = document.load_xas(xas_path)
    decoded, decoded_rate = load_audio(audio)
    stored = xas.get("mix.peak").values.astype(np.float64)
    shift = 1105
    late = np.concatenate([np.zeros((decoded.shape[0], shift), dtype=decoded.dtype), decoded], axis=1)
    search = list(range(-4410, 4411))
    found = peak_match(late, stored, search)
    best = max(found, key=lambda d: (found[d], -abs(d)))
    loaded = document.load_audio(audio, *document.audio_part(xas))
    checks = document.run_checks(xas, loaded)
    dump(TRACK / "track.expected.json", clean({
        "about": "drums.mp3 is a synthetic drum pattern; drums.xas is its analysis with the "
                 "fast profile. For pairing, the checks (viewer/spec/data.md, section 4) and "
                 "the alignment check (viewer/spec/audio.md, section 3).",
        "audio": {"file": audio.name, "bytes": audio.stat().st_size, "sha256": file_hash(audio),
                  "sampleRate": decoded_rate, "channels": int(decoded.shape[0]),
                  "frames": int(decoded.shape[1])},
        "xas": {"file": xas_path.name, "bytes": xas_path.stat().st_size,
                "sampleRate": xas.sample_rate, "durationTicks": xas.duration_ticks,
                "sourceFile": xas.source.get("file"), "sourceSha256": xas.source.get("sha256"),
                "streams": len(xas.descriptor["streams"]), "signals": list(xas.signals)},
        "checks": [{"key": c.key, "ok": c.ok, "message": c.message} for c in checks],
        "alignment": {
            "hop": HOP, "tolerance": PEAK_TOLERANCE, "floor": PEAK_FLOOR,
            "frames": int(len(stored)), "framesAboveFloor": int((stored > PEAK_FLOOR).sum()),
            "match": {str(d): v for d, v in
                      peak_match(decoded, stored, [0, 1, -1, 2, 64, 512, -512, 1105]).items()},
            "shifted": {"about": "the decoded audio with `samples` zeros put before it, as a "
                                 "decoder that keeps the encoder's delay returns it",
                        "samples": shift, "searched": [search[0], search[-1]],
                        "offset": best, "match": found[best], "matchAtZero": found[0]},
        },
    }))
    print(f"  track/{audio.name}  {audio.stat().st_size} bytes")
    print(f"  track/{xas_path.name}  {xas_path.stat().st_size} bytes")


# ------------------------------------------------------------- page table

def make_pages() -> None:
    """The page table of the viewer specification, viewer/spec/pages.json,
    written from the table of the Qt viewer (`layout.PAGES`). The JSON is
    what the web and Rust viewers read; see viewer/spec/pages.md."""
    from sonosthesia_audio_viewer import layout

    pages = []
    for page in layout.PAGES:
        lanes = []
        for lane in page.lanes:
            entry = {"title": lane.title, "height": lane.height,
                     "layers": [{"pattern": pattern, **({"renderer": renderer} if renderer else {}),
                                 **({"options": options} if options else {})}
                                for pattern, renderer, options in lane.layers]}
            if lane.options:
                entry["options"] = lane.options
            if lane.each_stem:
                entry["eachStem"] = True
            if lane.split:
                entry["split"] = True
            lanes.append(entry)
        pages.append({"name": page.name, **({"perStem": True} if page.per_stem else {}),
                      "lanes": lanes})
    path = HERE.parent / "viewer" / "spec" / "pages.json"
    text = json.dumps(clean({
        "about": "The page table of the XAS viewer. Normative: see pages.md beside this file. "
                 "The pages Baked and All are built by rule and follow these, in that order.",
        "version": 1,
        "pages": pages,
    }), indent=1, ensure_ascii=False)
    path.write_text(text + "\n", encoding="utf-8", newline="\n")
    print(f"  viewer/spec/pages.json  {path.stat().st_size} bytes")


GROUPS = {"xas2": make_xas2, "audio": make_audio, "viewer": make_viewer,
          "track": make_track, "pages": make_pages}

if __name__ == "__main__":
    wanted = sys.argv[1:] or list(GROUPS)
    for name in wanted:
        print(name)
        GROUPS[name]()
