"""A loaded track: the XAS side, the audio side and the checks between them.

Nothing here uses Qt. The window runs these functions in a worker thread,
in the order of `load_xas`, `load_audio`, `build_spectrogram`.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np

from sonosthesia_audio_pipeline.reader import XasFile
from sonosthesia_audio_pipeline.tracks import ContinuousTrack, EventTrack

from . import pyramid as pyramid_mod
from . import spectrogram as spectrogram_mod

CONTINUOUS, POINT, SEGMENT = "continuous", "point", "segment"
MAX_AUDIO_SECONDS = 45 * 60         # longer audio is not decoded (it is held in memory whole)


class AudioTooLong(ValueError):
    pass


@dataclass
class Signal:
    """One thing a lane can draw: a component of a continuous stream, or
    an event stream."""
    name: str
    kind: str                       # continuous | point | segment
    stream: str
    source: str                     # estimated, score-guided, score-aligned, corrected
    entry: dict                     # its descriptor entry: the component, or the event stream
    stream_entry: dict
    track: object
    index: int = 0                  # order in the file

    @property
    def baked(self) -> bool:
        return bool(self.entry.get("baked"))

    @property
    def badge(self) -> str:
        return "baked" if self.baked else self.source

    @property
    def dimension(self) -> int:
        return int(self.entry.get("dimension", 1))

    @property
    def interpolation(self) -> str:
        return self.entry.get("interpolation", "linear")

    @property
    def monotonic(self) -> bool:
        return bool(self.entry.get("monotonic"))

    @property
    def unit(self) -> str:
        return self.entry.get("unit", "")

    @property
    def range(self):
        r = self.entry.get("range")
        return (float(r[0]), float(r[1])) if r else (0.0, 1.0)

    @property
    def values(self) -> np.ndarray:
        """Frames of a continuous signal: [frames] or [frames, dimension]."""
        return self.track.get(self.name)

    @property
    def times(self) -> np.ndarray:
        return self.track.times

    @property
    def count(self) -> int:
        return self.track.frames if self.kind == CONTINUOUS else len(self.track)


@dataclass
class XasData:
    path: Path
    reader: XasFile
    signals: dict                   # name -> Signal, in the order of the file
    loaded_at: float
    size: int

    @property
    def descriptor(self) -> dict:
        return self.reader.descriptor

    @property
    def sample_rate(self) -> int:
        return int(self.reader.sample_rate)

    @property
    def duration(self) -> float:
        return float(self.reader.duration)

    @property
    def duration_ticks(self) -> int:
        return int(round(self.reader.duration * self.reader.sample_rate))

    @property
    def source(self) -> dict:
        return self.descriptor.get("source") or {}

    @property
    def metadata(self) -> dict:
        return self.descriptor.get("metadata") or {}

    @property
    def stems(self) -> list:
        """Names of the stems the file has streams for, without the mix."""
        names = list((self.descriptor.get("stems") or {}).get("names") or [])
        for name in self.signals:
            prefix, _, rest = name.partition(".")
            if rest == "loudness" and prefix not in names and prefix not in ("mix", "baked"):
                names.append(prefix)
        return names

    def get(self, name: str) -> Optional[Signal]:
        return self.signals.get(name)

    def tuning(self) -> float:
        try:
            return float((self.metadata.get("harmony") or {}).get("tuning") or 0.0)
        except (TypeError, ValueError):
            return 0.0


def read_descriptor(path) -> dict:
    return XasFile(path, verify_crc=False).descriptor


def load_xas(path, verify_crc: bool = False) -> XasData:
    """Open an XAS file with the reference reader and decode every stream.
    The reader keeps the decoded streams and no handle on the file, so the
    file can be rewritten while it is shown. Raises ValueError with the
    reader's own message for anything that is not a finished XAS v2 file.

    Checksums are left for `verify`: checking them takes a second or two
    and the first picture should not wait for it."""
    path = Path(path)
    reader = XasFile(path, verify_crc=verify_crc)
    signals = {}
    for stream in reader.descriptor["streams"]:
        track = reader.container.read_stream(stream["id"])
        source = stream.get("source", "")
        if isinstance(track, ContinuousTrack):
            for component in stream["components"]:
                signals[component["name"]] = Signal(
                    component["name"], CONTINUOUS, stream["name"], source, component, stream,
                    track, len(signals))
        elif isinstance(track, EventTrack):
            kind = SEGMENT if stream.get("semantics") == "segment" else POINT
            signals[stream["name"]] = Signal(stream["name"], kind, stream["name"], source,
                                             stream, stream, track, len(signals))
    return XasData(path, reader, signals, time.time(), path.stat().st_size)


def verify(path) -> Optional[str]:
    """Read the file again with every checksum checked. Returns the
    reader's message when one fails, or None."""
    try:
        XasFile(path, verify_crc=True).container.tracks()
    except (ValueError, OSError) as exc:
        return str(exc)
    return None


@dataclass
class AudioData:
    path: Path
    samples: np.ndarray             # [samples, 2] float32: what the engine plays
    sample_rate: int
    sha256: str
    channels: int                   # of the file

    @property
    def duration(self) -> float:
        return self.samples.shape[0] / self.sample_rate

    def mono(self) -> np.ndarray:
        return self.samples.mean(axis=1)


def audio_seconds(path) -> Optional[float]:
    try:
        import librosa
        return float(librosa.get_duration(path=str(path)))
    except Exception:
        return None


def load_audio(path, start: float = 0.0, duration: Optional[float] = None,
               expected: Optional[float] = None) -> AudioData:
    """Decode the part of the audio that was analysed, with the function
    the analysis used, so that sample `n` of the result is tick `n`.
    `expected` is the length in seconds if it is known."""
    from sonosthesia_audio_pipeline.audio import file_hash, load_audio as decode

    path = Path(path)
    seconds = expected if expected is not None else (duration or audio_seconds(path))
    if seconds is not None and seconds > MAX_AUDIO_SECONDS:
        raise AudioTooLong(
            f"{path.name} is {seconds / 60:.0f} minutes long. The viewer holds the audio in "
            f"memory and does not load more than {MAX_AUDIO_SECONDS // 60} minutes.")
    y, rate = decode(path, start or 0.0, duration)
    channels = y.shape[0]
    if channels == 1:
        samples = np.repeat(y.T, 2, axis=1)
    else:
        samples = np.ascontiguousarray(y[:2].T)
    del y
    return AudioData(path, np.ascontiguousarray(samples, dtype=np.float32), rate,
                     file_hash(path), channels)


@dataclass
class Check:
    key: str                        # hash | rate | length | checksums
    ok: bool
    message: str


def run_checks(xas: Optional[XasData], audio: Optional[AudioData]) -> list:
    """Compare the audio with what the file says was analysed. A failed
    check is reported and stops nothing."""
    if xas is None or audio is None:
        return []
    checks = []
    wanted = xas.source.get("sha256")
    if wanted:
        same = wanted == audio.sha256
        checks.append(Check("hash", same,
                            "The audio is the file that was analysed." if same else
                            "The analysis was made from another version of this audio."))
    same = audio.sample_rate == xas.sample_rate
    checks.append(Check("rate", same,
                        f"Sample rate {audio.sample_rate} Hz, as analysed." if same else
                        f"The analysis used another sample rate ({xas.sample_rate} Hz, the audio "
                        f"decodes at {audio.sample_rate} Hz); the file is shown but times cannot "
                        "be trusted."))
    decoded, ticks = audio.samples.shape[0], xas.duration_ticks
    same = decoded == ticks
    checks.append(Check("length", same,
                        f"{decoded} samples, as analysed." if same else
                        "The audio decodes to a different length here than where it was analysed "
                        f"({decoded} samples against {ticks})."))
    return checks


@dataclass
class Document:
    """Everything the window shows for one track. Any part may be missing."""
    xas: Optional[XasData] = None
    audio: Optional[AudioData] = None
    pyramid: Optional[pyramid_mod.Pyramid] = None
    spectrogram: Optional[spectrogram_mod.Spectrogram] = None
    checks: list = field(default_factory=list)
    xas_error: str = ""
    audio_error: str = ""
    note: str = ""
    audio_pending: bool = False             # the audio is being decoded
    spectrogram_pending: bool = False       # the spectrogram is being computed

    @property
    def duration(self) -> float:
        if self.xas is not None:
            return self.xas.duration
        return self.audio.duration if self.audio is not None else 0.0

    @property
    def sample_rate(self) -> int:
        if self.xas is not None:
            return self.xas.sample_rate
        return self.audio.sample_rate if self.audio is not None else 0

    @property
    def title(self) -> str:
        for part in (self.audio, self.xas):
            if part is not None:
                return part.path.stem
        return ""

    def problems(self) -> list:
        """Messages for the banner of the overview page."""
        out = [m for m in (self.xas_error, self.audio_error, self.note) if m]
        return out + [c.message for c in self.checks if not c.ok]

    def set_audio(self, audio: Optional[AudioData]) -> None:
        self.audio = audio
        self.pyramid = None if audio is None else pyramid_mod.build(audio.samples, audio.sample_rate)
        self.spectrogram = None
        self.refresh_checks()

    def refresh_checks(self) -> None:
        kept = [c for c in self.checks if c.key == "checksums"]
        self.checks = run_checks(self.xas, self.audio) + kept

    def set_checksums(self, error: Optional[str]) -> None:
        self.checks = [c for c in self.checks if c.key != "checksums"]
        self.checks.append(Check("checksums", error is None,
                                 "Every checksum of the XAS file is right." if error is None else
                                 f"The XAS file is damaged: {error}."))

    def build_spectrogram(self) -> None:
        if self.audio is None:
            return
        tuning = self.xas.tuning() if self.xas is not None else 0.0
        self.spectrogram = spectrogram_mod.compute(self.audio.mono(), self.audio.sample_rate, tuning)


def audio_part(xas: Optional[XasData]):
    """(start, duration, expected seconds) of the audio to decode for a file."""
    if xas is None:
        return 0.0, None, None
    source = xas.source
    return float(source.get("start") or 0.0), source.get("duration"), xas.duration
