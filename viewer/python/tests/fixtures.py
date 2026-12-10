"""Tracks for the tests: synthetic audio from the pipeline's `pipeline/tests/synth.py`,
analysed by the pipeline as its own tests do. Each is made once per run.

No test here needs an audio device or downloads a model: beats come from
the librosa tracker.
"""
from __future__ import annotations

import atexit
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "pipeline" / "tests"))

import synth  # noqa: E402
from sonosthesia_audio_pipeline import analysers  # noqa: E402,F401
from sonosthesia_audio_pipeline import bake, config  # noqa: E402
from sonosthesia_audio_pipeline.cache import ArtifactCache  # noqa: E402
from sonosthesia_audio_pipeline.registry import Context, run_analysers  # noqa: E402

SR = 44100
_made = {}
_folder = None


def folder() -> Path:
    global _folder
    if _folder is None:
        _folder = Path(tempfile.mkdtemp(prefix="xas-viewer-tests-"))
        atexit.register(shutil.rmtree, _folder, ignore_errors=True)
    return _folder


def analyse(audio: Path, out: Path = None, **settings) -> Path:
    """Analyse without the cache and write the XAS file beside the audio."""
    cfg = config.load(audio, verbose=False, **settings)
    cfg.preferences = {"beats": ["beats.librosa"]}      # never a model
    ctx = run_analysers(Context(audio, cfg, ArtifactCache(enabled=False)))
    out = out or audio.with_suffix(".xas")
    bake.write(ctx, out)
    return out


def fast() -> tuple:
    """(audio, xas) of a drum pattern, `fast` profile, no stems."""
    if "fast" not in _made:
        here = folder() / "fast"
        here.mkdir()
        y, _ = synth.drum_track([(4, 4)] * 6, 0.25, SR)
        audio = here / "drums.wav"
        synth.write(audio, y, SR)
        _made["fast"] = (audio, analyse(audio, profile="fast", stems="none"))
    return _made["fast"]


def standard() -> tuple:
    """(audio, xas) of a band with supplied stems, `standard` profile,
    with the standard baked responses."""
    if "standard" not in _made:
        here = folder() / "standard"
        here.mkdir()
        stems, _ = synth.band(bars=12, bass_from=2, melody_bars=(4, 10))
        audio = synth.write_band(here, "song", stems, SR)
        (here / "song.xan.toml").write_text("[tempo]\npulse_bpm = 120\n", encoding="utf-8")
        _made["standard"] = (audio, analyse(audio, responses="standard"))
    return _made["standard"]


def click_track(path: Path, sr: int = SR, seconds: float = 4.0) -> np.ndarray:
    """A click every half second, for the check of the clock by ear and
    for tests that want audio with known content."""
    times = np.arange(0.5, seconds - 0.2, 0.5)
    y = synth.clicks(times, seconds, sr, kind="tone")
    synth.write(path, y, sr)
    return times
