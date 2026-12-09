"""Constant-Q spectrogram of the mix.

Rows are spaced by pitch and columns are the analysis frames of the
pipeline, so a note is a horizontal line at its own height and column `n`
sits at the time of frame `n` of every frame-rate stream.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from sonosthesia_audio_pipeline.audio import HOP

C1_MIDI = 24
OCTAVES = 9
BINS_PER_OCTAVE = 36
DB_RANGE = 80.0
COARSEST = 2048         # stop halving below this many columns
NOTE_NAMES = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")


def midi_to_hz(midi):
    return 440.0 * 2.0 ** ((np.asarray(midi, dtype=np.float64) - 69.0) / 12.0)


def hz_to_midi(hz):
    """MIDI pitch of a frequency; frequencies at or below zero map to 0."""
    hz = np.asarray(hz, dtype=np.float64)
    return np.where(hz > 0, 69.0 + 12.0 * np.log2(np.maximum(hz, 1e-9) / 440.0), 0.0)


def note_name(midi: float) -> str:
    n = int(round(midi))
    return f"{NOTE_NAMES[n % 12]}{n // 12 - 1}"


@dataclass
class Spectrogram:
    """`levels[0]` is [rows, columns] in 8-bit dB (0 is `DB_RANGE` below the
    loudest cell, 255 the loudest). Each further level halves the columns,
    keeping the larger of each pair, for zoomed-out views."""
    levels: list
    sample_rate: int
    hop: int
    bins_per_octave: int
    low_midi: float                 # pitch at the middle of row 0
    tuning: float = 0.0
    steps: list = field(default_factory=list)       # columns of level 0 per column of each level

    @property
    def rows(self) -> int:
        return self.levels[0].shape[0]

    @property
    def columns(self) -> int:
        return self.levels[0].shape[1]

    @property
    def rows_per_semitone(self) -> float:
        return self.bins_per_octave / 12.0

    @property
    def column_period(self) -> float:
        return self.hop / self.sample_rate

    def row_of(self, midi: float) -> float:
        return (midi - self.low_midi) * self.rows_per_semitone

    def midi_of(self, row: float) -> float:
        return self.low_midi + row / self.rows_per_semitone

    @property
    def midi_range(self):
        """Pitch at the lower edge of row 0 and at the upper edge of the top row."""
        half = 0.5 / self.rows_per_semitone
        return self.low_midi - half, self.midi_of(self.rows - 1) + half

    def view(self, t0: float, t1: float, pixels: int):
        """(image, start time, seconds per column) for a time range drawn on
        `pixels` pixels: the finest level with no more than two columns per
        pixel, cut to the range."""
        period = self.column_period
        first = max(0, int(math.floor(t0 / period)))
        last = min(self.columns, int(math.ceil(t1 / period)) + 1)
        if last <= first:
            return None, 0.0, period
        level = 0
        while (level + 1 < len(self.levels)
               and (last - first) / self.steps[level] > 2 * max(1, pixels)):
            level += 1
        step = self.steps[level]
        a, z = first // step, -(-last // step)
        image = self.levels[level][:, a:z]
        # column c of level 0 is centred on c * period
        return image, (a * step - 0.5) * period, step * period


def bins_that_fit(sample_rate: int, fmin: float, bins_per_octave: int = BINS_PER_OCTAVE,
                  octaves: int = OCTAVES) -> int:
    """Rows from `fmin` up: nine octaves, or as many as stay under the
    Nyquist frequency with room for the filters."""
    wanted = octaves * bins_per_octave
    room = int(math.floor(bins_per_octave * math.log2(0.45 * sample_rate / fmin)))
    return max(bins_per_octave, min(wanted, room))


def compute(mono: np.ndarray, sample_rate: int, tuning: float = 0.0,
            bins_per_octave: int = BINS_PER_OCTAVE, hop: int = HOP) -> Spectrogram:
    """Constant-Q spectrogram of a mono signal. `tuning` is in fractions of
    a semitone, as `metadata.harmony.tuning` of an XAS file: the rows move
    by it, so the middle row of each semitone stays on the pitch the
    harmony analysis used."""
    import librosa

    rows_per_semitone = bins_per_octave // 12
    # put the pitch on the middle row of its semitone (the first when there are two)
    low_midi = C1_MIDI + float(tuning) - ((rows_per_semitone - 1) // 2) / rows_per_semitone
    fmin = float(midi_to_hz(low_midi))
    n_bins = bins_that_fit(sample_rate, fmin, bins_per_octave)
    mono = np.ascontiguousarray(mono, dtype=np.float32)
    while True:
        try:
            # tuning=0.0: the offset is already in fmin; None would estimate one
            c = librosa.cqt(mono, sr=sample_rate, hop_length=hop, fmin=fmin, n_bins=n_bins,
                            bins_per_octave=bins_per_octave, tuning=0.0)
            break
        except librosa.util.exceptions.ParameterError:
            n_bins -= bins_per_octave // 3
            if n_bins < bins_per_octave:
                raise
    magnitude = np.abs(c)
    del c
    peak = float(magnitude.max()) if magnitude.size else 0.0
    if peak <= 0.0:
        base = np.zeros(magnitude.shape, dtype=np.uint8)
    else:
        db = 20.0 * np.log10(np.maximum(magnitude, peak * 10 ** (-DB_RANGE / 20.0)) / peak)
        base = np.rint((db + DB_RANGE) / DB_RANGE * 255.0).astype(np.uint8)
    del magnitude
    levels, steps = [np.ascontiguousarray(base)], [1]
    while levels[-1].shape[1] // 2 >= COARSEST:
        prev = levels[-1]
        even = prev[:, :prev.shape[1] // 2 * 2]
        half = np.maximum(even[:, 0::2], even[:, 1::2])
        if prev.shape[1] % 2:
            half = np.concatenate([half, prev[:, -1:]], axis=1)
        levels.append(np.ascontiguousarray(half))
        steps.append(steps[-1] * 2)
    return Spectrogram(levels, int(sample_rate), int(hop), int(bins_per_octave), low_midi,
                       float(tuning), steps)
