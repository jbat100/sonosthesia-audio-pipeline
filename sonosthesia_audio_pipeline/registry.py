"""Analyser contract, registry, licence modes, profiles and the run context."""
from __future__ import annotations

from dataclasses import dataclass, field
from importlib import metadata
from pathlib import Path
from typing import Optional

import numpy as np

from . import audio as audio_io
from .cache import ArtifactCache, make_key
from .tracks import ContinuousTrack, EventTrack, Metadata

PERMISSIVE, NONCOMMERCIAL, COPYLEFT = "permissive", "noncommercial", "copyleft"
COMMERCIAL, ANY = "commercial", "any"
ENTRY_POINT_GROUP = "sonosthesia_audio_pipeline.analysers"


class AnalysisError(RuntimeError):
    pass


@dataclass
class Config:
    profile: str = "standard"
    licence: str = COMMERCIAL
    stems: str = "auto"               # auto | supplied | demucs | none
    model: str = "htdemucs"           # separation model
    start: float = 0.0
    duration: Optional[float] = None
    score: Optional[str] = None       # MIDI file
    corrections: dict = field(default_factory=dict)
    recipes: list = field(default_factory=list)
    preferences: dict = field(default_factory=dict)   # capability -> [analyser names]
    options: dict = field(default_factory=dict)       # analyser name -> {param: value}
    cache_only: bool = False
    verbose: bool = True


class Analyser:
    """One step of analysis. Subclasses set the class attributes and
    implement run()."""
    name = ""
    version = "1"
    provides = ""                 # capability
    requires: tuple = ()          # capabilities that must have run
    optional: tuple = ()          # capabilities used when present
    uses_stems = False
    licence = PERMISSIVE
    model: Optional[str] = None
    defaults: dict = {}

    def available(self) -> bool:
        return True

    def params(self, ctx: "Context") -> dict:
        merged = dict(self.defaults)
        merged.update(ctx.config.options.get(self.name, {}))
        return merged

    def run(self, ctx: "Context") -> list:
        raise NotImplementedError


class Context:
    """Everything an analyser can read: audio, stems and earlier results."""

    def __init__(self, path, config: Config, cache: Optional[ArtifactCache] = None):
        self.path = Path(path)
        self.config = config
        self.cache = cache or ArtifactCache()
        self.hop = audio_io.HOP
        self.n_fft = audio_io.N_FFT
        self.audio_hash = audio_io.file_hash(self.path)
        self.audio_key = make_key(self.audio_hash, config.start, config.duration)
        self.results: dict = {}       # capability -> list of tracks
        self.keys: dict = {}          # capability -> cache key
        self.provenance: list = []
        self.memo: dict = {}
        self._audio = None
        self._stems = None
        self._info = None
        self._params = None

    # -- audio -------------------------------------------------------------
    def log(self, message: str) -> None:
        if self.config.verbose:
            print(message, flush=True)

    def _load(self):
        if self._audio is None:
            if self.config.cache_only:
                raise AnalysisError("audio is needed but --cached-only was given")
            y, sr = audio_io.load_audio(self.path, self.config.start, self.config.duration)
            self._audio = y
            self._info = {"sample_rate": sr, "samples": int(y.shape[1])}
            self.cache.save_tracks("info", self.audio_key, [Metadata("info", self._info)])
        return self._audio

    @property
    def info(self) -> dict:
        if self._info is None:
            cached = self.cache.load_tracks("info", self.audio_key)
            if cached:
                self._info = cached[0].values
            else:
                self._load()
        return self._info

    @property
    def sr(self) -> int:
        return int(self.info["sample_rate"])

    @property
    def samples(self) -> int:
        return int(self.info["samples"])

    @property
    def duration(self) -> float:
        return self.samples / self.sr

    @property
    def period(self) -> float:
        return self.hop / self.sr

    @property
    def frames(self) -> int:
        return audio_io.frame_count(self.samples, self.hop)

    @property
    def frame_times(self) -> np.ndarray:
        return np.arange(self.frames) * self.period

    @property
    def audio(self) -> np.ndarray:
        """float32 [channels, samples]"""
        return self._load()

    @property
    def mono(self) -> np.ndarray:
        if "mono" not in self.memo:
            self.memo["mono"] = audio_io.to_mono(self.audio)
        return self.memo["mono"]

    # -- stems -------------------------------------------------------------
    @property
    def stems_key(self) -> str:
        from .analysers import separation
        return separation.stems_key(self)

    @property
    def stems(self) -> dict:
        """{name: mono float32 array at the mix sample rate and length}"""
        if self._stems is None:
            from .analysers import separation
            self._stems = separation.get_stems(self)
        return self._stems

    @property
    def stem_names(self) -> list:
        from .analysers import separation
        return separation.stem_names(self)

    def signal(self, name: str) -> np.ndarray:
        return self.mono if name == "mix" else self.stems[name]

    # -- earlier results ---------------------------------------------------
    def has(self, capability: str) -> bool:
        return capability in self.results

    def tracks(self, capability: str) -> list:
        return self.results.get(capability, [])

    def all_tracks(self) -> list:
        return [t for tracks in self.results.values() for t in tracks]

    def track(self, name: str):
        for t in self.all_tracks():
            if t.name == name:
                return t
        return None

    def component(self, name: str):
        """(track, values) of a continuous component found by name."""
        for t in self.all_tracks():
            if isinstance(t, ContinuousTrack):
                for c in t.components:
                    if c.name == name:
                        return t, t.get(name)
        return None, None

    def events(self, name: str) -> Optional[EventTrack]:
        t = self.track(name)
        return t if isinstance(t, EventTrack) else None

    def metadata(self) -> dict:
        out = {}
        for t in self.all_tracks():
            if isinstance(t, Metadata) and t.export:
                out.update(t.values)
        return out


# ------------------------------------------------------------------ registry

_REGISTRY: dict = {}
_ORDER: list = []            # capabilities in dependency order
_PREFERENCE: dict = {}       # capability -> {mode: [analyser names]}
PROFILES: dict = {"fast": [], "standard": [], "full": []}


def register(analyser: Analyser, profiles=("standard", "full"), rank: int = 0) -> None:
    """Add an analyser. Lower rank is preferred within its licence class."""
    _REGISTRY[analyser.name] = analyser
    cap = analyser.provides
    if cap not in _ORDER:
        _ORDER.append(cap)
    pref = _PREFERENCE.setdefault(cap, [])
    pref.append((rank, analyser.name))
    pref.sort()
    for p in profiles:
        if cap not in PROFILES[p]:
            PROFILES[p].append(cap)


def _load_plugins() -> None:
    try:
        eps = metadata.entry_points(group=ENTRY_POINT_GROUP)
    except Exception:
        return
    for ep in eps:
        try:
            ep.load()()          # a callable that calls register()
        except Exception as exc:   # a broken plugin must not stop the run
            print(f"analyser plugin {ep.name} failed to load: {exc}")


def analysers() -> dict:
    return dict(_REGISTRY)


def capability_order() -> list:
    return list(_ORDER)


def candidates(capability: str, config: Config) -> list:
    """Analysers for a capability in preference order, filtered by licence
    mode. In `any` mode non-permissive analysers come first: they are only
    registered when they are the stronger option."""
    names = config.preferences.get(capability) or [n for _, n in _PREFERENCE.get(capability, [])]
    found = [_REGISTRY[n] for n in names if n in _REGISTRY]
    if config.licence == COMMERCIAL:
        return [a for a in found if a.licence == PERMISSIVE]
    if capability in config.preferences:
        return found
    return ([a for a in found if a.licence != PERMISSIVE]
            + [a for a in found if a.licence == PERMISSIVE])


def run_analysers(ctx: Context) -> Context:
    """Run every capability of the profile, using cached artifacts where the
    key matches."""
    _load_plugins()
    wanted = PROFILES.get(ctx.config.profile)
    if wanted is None:
        raise AnalysisError(f"unknown profile {ctx.config.profile!r}")
    for capability in _ORDER:
        if capability not in wanted:
            continue
        chosen = None
        for a in candidates(capability, ctx.config):
            if not a.available():
                continue
            if any(r not in ctx.results for r in a.requires):
                continue
            chosen = a
            break
        if chosen is None:
            ctx.log(f"  - {capability}: skipped (no analyser available or inputs missing)")
            continue
        params = chosen.params(ctx)
        deps = [ctx.keys[r] for r in chosen.requires]
        deps += [ctx.keys.get(r, "") for r in chosen.optional]
        key = make_key(chosen.name, chosen.version, params, ctx.audio_key, deps,
                       ctx.stems_key if chosen.uses_stems else "")
        ctx._params = params
        tracks = ctx.cache.load_tracks(chosen.name, key)
        state = "cached"
        if tracks is None:
            if ctx.config.cache_only:
                raise AnalysisError(f"{chosen.name}: no cached artifact; run `analyse` first")
            state = "ran"
            tracks = chosen.run(ctx)
            for t in tracks:
                t.analyser = chosen.name
            ctx.cache.save_tracks(chosen.name, key, tracks)
        ctx.results[capability] = tracks
        ctx.keys[capability] = key
        if not tracks:                      # the analyser had nothing to work on
            continue
        ctx.log(f"  - {capability}: {chosen.name} ({state})")
        ctx.provenance.append({"capability": capability, "name": chosen.name,
                               "version": chosen.version, "licence": chosen.licence,
                               "model": chosen.model, "params": params})
    return ctx
