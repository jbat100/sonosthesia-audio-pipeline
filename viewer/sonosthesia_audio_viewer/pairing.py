"""Finding the audio for an XAS file and the reverse."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from sonosthesia_audio_pipeline.audio import AUDIO_EXTENSIONS

XAS_EXTENSION = ".xas"


class PairingError(ValueError):
    pass


@dataclass
class Pair:
    """What to load. Either side may be missing; `note` says why."""
    audio: Optional[Path] = None
    xas: Optional[Path] = None
    note: str = ""


def is_xas(path) -> bool:
    return Path(path).suffix.lower() == XAS_EXTENSION


def is_audio(path) -> bool:
    return Path(path).suffix.lower() in AUDIO_EXTENSIONS


def find_xas(audio) -> Optional[Path]:
    """`<Track>.xas` beside the audio, where `analyse` writes by default."""
    candidate = Path(audio).with_suffix(XAS_EXTENSION)
    return candidate if candidate.is_file() else None


def find_audio(xas, descriptor: Optional[dict]) -> Optional[Path]:
    """The file named in the descriptor (`source.file`), beside the XAS
    file. Failing that, an audio file with the name of the XAS file, which
    covers a pair that was renamed together; the checks of the document say
    whether it is the audio that was analysed."""
    xas = Path(xas)
    named = ((descriptor or {}).get("source") or {}).get("file")
    if named:
        candidate = xas.parent / Path(named).name
        if candidate.is_file():
            return candidate
    for extension in AUDIO_EXTENSIONS:
        candidate = xas.with_suffix(extension)
        if candidate.is_file():
            return candidate
    return None


def classify(paths) -> Pair:
    """Sort one or two paths into audio and XAS by their extension."""
    paths = [Path(p) for p in paths]
    if len(paths) > 2:
        raise PairingError("give an audio file, an XAS file, or one of each")
    pair = Pair()
    for path in paths:
        if is_xas(path):
            if pair.xas is not None:
                raise PairingError("two XAS files given; the viewer shows one")
            pair.xas = path
        elif is_audio(path):
            if pair.audio is not None:
                raise PairingError("two audio files given; the viewer plays one")
            pair.audio = path
        else:
            raise PairingError(f"{path.name}: neither an XAS file nor a known audio format")
    for path in paths:
        if not path.is_file():
            raise PairingError(f"not found: {path}")
    return pair


def resolve(paths, read_descriptor=None) -> Pair:
    """The pair to load for the paths given on the command line, opened or
    dropped. `read_descriptor(path)` returns the descriptor of an XAS file;
    it is called only when the audio has to be found from it."""
    pair = classify(paths)
    if pair.audio is not None and pair.xas is None:
        pair.xas = find_xas(pair.audio)
        if pair.xas is None:
            pair.note = (f"No {pair.audio.with_suffix(XAS_EXTENSION).name} beside the audio. "
                         "Open the XAS file of this track.")
    elif pair.xas is not None and pair.audio is None:
        descriptor = None
        if read_descriptor is not None:
            try:
                descriptor = read_descriptor(pair.xas)
            except (OSError, ValueError):
                descriptor = None       # the document reports the reader's error
        pair.audio = find_audio(pair.xas, descriptor)
        if pair.audio is None:
            named = ((descriptor or {}).get("source") or {}).get("file")
            pair.note = (f"The audio {named or 'of this file'} is not beside the XAS file. "
                         "Open it to hear the track and see its waveform.")
    return pair
