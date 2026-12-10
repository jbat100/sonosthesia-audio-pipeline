"""Loading in a worker thread, so the window stays responsive.

The order is that of the plan: the XAS file first, since the pages can be
shown from it alone; then the audio, its hash and the waveform levels;
then the spectrogram; last the checksums of the XAS file. Each part is
handed to the window as it is ready, tagged with the generation of the
load so that what belongs to a file since replaced is dropped.
"""
from __future__ import annotations

from typing import Optional

from PySide6 import QtCore

from .. import document, pairing
from .. import pyramid as pyramid_mod
from .. import spectrogram as spectrogram_mod


class Loader(QtCore.QThread):
    xasLoaded = QtCore.Signal(int, object, str)             # XasData or None, error
    audioLoaded = QtCore.Signal(int, object, object, str)   # AudioData, Pyramid, error
    spectrogramReady = QtCore.Signal(int, object, str)      # Spectrogram, error
    checksumsDone = QtCore.Signal(int, object)              # error text, or None when all is right

    def __init__(self, generation: int, pair: pairing.Pair,
                 xas: Optional[document.XasData] = None, audio: bool = True,
                 spectrogram: bool = True, parent=None):
        """`xas`, when given, is already loaded and only its checksums are
        checked. `audio` False leaves the audio as it is."""
        super().__init__(parent)
        self.generation = generation
        self.pair = pair
        self.xas = xas
        self.want_audio = audio
        self.want_spectrogram = spectrogram

    def run(self) -> None:
        g, pair = self.generation, self.pair
        xas = self.xas
        if xas is None and pair.xas is not None:
            try:
                xas = document.load_xas(pair.xas)
                self.xasLoaded.emit(g, xas, "")
            except Exception as exc:        # the reader's own message, shown as it is
                self.xasLoaded.emit(g, None, str(exc))
        audio = None
        if self.want_audio and pair.audio is not None:
            try:
                start, duration, expected = document.audio_part(xas)
                audio = document.load_audio(pair.audio, start, duration, expected)
                levels = pyramid_mod.build(audio.samples, audio.sample_rate)
                self.audioLoaded.emit(g, audio, levels, "")
            except Exception as exc:
                audio = None
                self.audioLoaded.emit(g, None, None, f"{pair.audio.name}: {exc}")
        if audio is not None and self.want_spectrogram:
            try:
                tuning = xas.tuning() if xas is not None else 0.0
                self.spectrogramReady.emit(
                    g, spectrogram_mod.compute(audio.mono(), audio.sample_rate, tuning), "")
            except Exception as exc:
                self.spectrogramReady.emit(g, None, str(exc))
        if xas is not None:
            self.checksumsDone.emit(g, document.verify(xas.path))
