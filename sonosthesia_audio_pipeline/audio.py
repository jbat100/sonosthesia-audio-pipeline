"""Audio decoding, hashing and discovery of user-supplied stems."""
from __future__ import annotations

import hashlib
import re
from pathlib import Path

import numpy as np

AUDIO_EXTENSIONS = (".wav", ".flac", ".mp3", ".ogg", ".aif", ".aiff", ".m4a")
HOP = 512
N_FFT = 2048

# canonical stem names; anything else keeps its own lower-case name
STEM_ALIASES = {"drum": "drums", "vocal": "vocals", "vox": "vocals", "voice": "vocals",
                "instrument": "instruments", "melodies": "melody", "others": "other"}


def file_hash(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def load_audio(path, start: float = 0.0, duration=None):
    """Decode to float32 [channels, samples] at the file's sample rate."""
    import librosa
    y, sr = librosa.load(str(path), sr=None, mono=False, offset=start, duration=duration)
    if y.ndim == 1:
        y = y[None, :]
    return np.ascontiguousarray(y, dtype=np.float32), int(sr)


def to_mono(y: np.ndarray) -> np.ndarray:
    return y.mean(axis=0) if y.ndim == 2 else y


def stem_name(raw: str) -> str:
    name = re.sub(r"[^a-z0-9]+", "_", raw.strip().lower()).strip("_")
    return STEM_ALIASES.get(name, name)


def find_supplied_stems(path) -> dict:
    """Stems that sit beside a track. Recognised layouts:
    `<Track> STEMS <NAME>.<ext>` in the same folder, and the Demucs layout
    `<Track>/<model>/<Track>_<stem>.<ext>`."""
    path = Path(path)
    base = path.stem
    found = {}
    for other in sorted(path.parent.iterdir()):
        if other.suffix.lower() not in AUDIO_EXTENSIONS or other == path:
            continue
        m = re.match(re.escape(base) + r"[ _-]+stems?[ _-]+(.+)$", other.stem, re.IGNORECASE)
        if m:
            found[stem_name(m.group(1))] = other
    if found:
        return found
    folder = path.parent / base
    if folder.is_dir():
        for other in sorted(folder.rglob(f"{base}_*")):
            if other.suffix.lower() in AUDIO_EXTENSIONS:
                found.setdefault(stem_name(other.stem[len(base) + 1:]), other)
    return found


def frame_count(samples: int, hop: int = HOP) -> int:
    return 1 + samples // hop
