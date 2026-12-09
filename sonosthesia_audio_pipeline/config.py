"""Project configuration (`sonosthesia.toml`, found upwards from the audio
file) and per-track corrections (`<Track>.xan.toml` beside the audio)."""
from __future__ import annotations

import tomllib
from pathlib import Path
from typing import Optional

from . import recipes as recipes_mod
from .registry import Config

PROJECT_FILE = "sonosthesia.toml"
CORRECTIONS_SUFFIX = ".xan.toml"


def _read(path: Optional[Path]) -> dict:
    if path and Path(path).is_file():
        with open(path, "rb") as f:
            return tomllib.load(f)
    return {}


def find_project_file(start: Path) -> Optional[Path]:
    for folder in [start, *start.parents]:
        candidate = folder / PROJECT_FILE
        if candidate.is_file():
            return candidate
    return None


def corrections_path(audio_path: Path) -> Path:
    return audio_path.with_name(audio_path.stem + CORRECTIONS_SUFFIX)


def load(audio_path, *, profile=None, licence=None, stems=None, model=None, start=0.0,
         duration=None, score=None, corrections=None, recipes=None, responses=None,
         cache_only=False, verbose=True, project=None) -> Config:
    """Merge the project file, the corrections file and explicit arguments
    (which win)."""
    audio_path = Path(audio_path)
    project_data = _read(Path(project) if project else find_project_file(audio_path.parent))
    corr_data = _read(Path(corrections) if corrections else corrections_path(audio_path))
    recipe_data = _read(Path(recipes)) if recipes else {}

    cfg = Config(start=start, duration=duration, cache_only=cache_only, verbose=verbose)
    cfg.profile = profile or project_data.get("profile", cfg.profile)
    import os
    cfg.licence = (licence or os.environ.get("SONOSTHESIA_LICENCE")
                   or project_data.get("licence", cfg.licence))
    cfg.stems = stems or project_data.get("stems", cfg.stems)
    cfg.model = model or project_data.get("model", cfg.model)
    cfg.preferences = dict(project_data.get("analysers", {}))
    cfg.options = dict(project_data.get("options", {}))
    cfg.score = score or corr_data.get("score") or None
    if cfg.score and not Path(cfg.score).is_absolute():
        cfg.score = str((audio_path.parent / cfg.score))
    cfg.corrections = {k: v for k, v in corr_data.items() if k not in ("bake", "score", "axes", "tags")}
    # semantic axes and tags: those of the track replace those of the project, table by table
    cfg.semantic = {key: dict(corr_data.get(key) or project_data.get(key) or {}) for key in ("axes", "tags")}

    stem_names = None
    listed = []
    for data in (project_data, corr_data, recipe_data):
        bake = data.get("bake", {})
        if bake.get("preset"):
            listed.append(("preset", bake["preset"]))
        listed += [("recipe", r) for r in bake.get("signal", [])]
    if responses:
        listed.insert(0, ("preset", responses))
    cfg.recipes = []
    seen = set()
    for kind, item in listed:
        if kind == "preset":
            if stem_names is None:
                from . import audio as audio_io
                supplied = audio_io.find_supplied_stems(audio_path) if cfg.stems != "none" else {}
                stem_names = sorted(supplied) if supplied and cfg.stems in ("auto", "supplied") \
                    else (["bass", "drums", "other", "vocals"] if cfg.stems != "none" else [])
            items = recipes_mod.preset(item, stem_names)
        else:
            items = [item]
        for r in items:
            if r.get("name") in seen:        # a later recipe replaces an earlier one
                cfg.recipes = [x for x in cfg.recipes if x.get("name") != r.get("name")]
            seen.add(r.get("name"))
            cfg.recipes.append(r)
    return cfg
