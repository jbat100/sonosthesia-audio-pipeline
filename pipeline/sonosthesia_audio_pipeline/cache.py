"""Artifact cache: one entry per analyser run, keyed by everything that
determines its output."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import numpy as np

from .tracks import load_tracks, save_tracks


def default_cache_dir() -> Path:
    root = os.environ.get("SONOSTHESIA_CACHE")
    if root:
        return Path(root)
    base = os.environ.get("LOCALAPPDATA") or os.environ.get("XDG_CACHE_HOME") \
        or str(Path.home() / ".cache")
    return Path(base) / "sonosthesia-audio" / "cache"


def make_key(*parts) -> str:
    blob = json.dumps(parts, sort_keys=True, default=str, separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:24]


class ArtifactCache:
    def __init__(self, root=None, enabled: bool = True):
        self.root = Path(root) if root else default_cache_dir()
        self.enabled = enabled

    def _path(self, group: str, key: str, suffix: str) -> Path:
        return self.root / group[:16] / f"{key}{suffix}"

    def load_tracks(self, group, key):
        path = self._path(group, key, ".npz")
        if self.enabled and path.exists():
            try:
                return load_tracks(path)
            except Exception:
                return None
        return None

    def save_tracks(self, group, key, tracks) -> None:
        if self.enabled:
            save_tracks(self._path(group, key, ".npz"), tracks)

    def load_audio(self, group, key):
        """Returns ({name: mono float32 array}, sample_rate) or None."""
        path = self._path(group, key, ".stems.npz")
        if self.enabled and path.exists():
            with np.load(path) as data:
                sr = int(data["sample_rate"])
                return ({k[5:]: data[k].astype(np.float32) / 32767.0
                         for k in data.files if k.startswith("stem_")}, sr)
        return None

    def save_audio(self, group, key, stems: dict, sample_rate: int) -> None:
        if not self.enabled:
            return
        path = self._path(group, key, ".stems.npz")
        path.parent.mkdir(parents=True, exist_ok=True)
        arrays = {f"stem_{k}": np.clip(np.rint(v * 32767.0), -32768, 32767).astype(np.int16)
                  for k, v in stems.items()}
        tmp = path.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, sample_rate=np.int64(sample_rate), **arrays)
        tmp.replace(path)
