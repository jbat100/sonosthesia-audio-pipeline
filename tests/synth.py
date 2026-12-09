"""Synthetic audio with known ground truth, for tests."""
from __future__ import annotations

import numpy as np
import soundfile as sf


def burst(kind: str, sr: int, rng, length: float = 0.12) -> np.ndarray:
    """One percussive sound starting at its first sample, faded to silence."""
    n = int(length * sr)
    t = np.arange(n) / sr
    if kind == "kick":
        y = np.sin(2 * np.pi * (50 * t + 60 * 0.03 * (1 - np.exp(-t / 0.03)))) * np.exp(-t / 0.04)
    elif kind == "snare":
        y = (0.6 * rng.standard_normal(n) + 0.4 * np.sin(2 * np.pi * 190 * t)) * np.exp(-t / 0.03)
    elif kind == "hat":
        from scipy import signal
        sos = signal.butter(4, 6000, "highpass", fs=sr, output="sos")
        y = signal.sosfilt(sos, rng.standard_normal(n)) * np.exp(-t / 0.008) * 0.8
    elif kind == "tone":
        y = np.sin(2 * np.pi * 880 * t) * np.exp(-t / 0.04) * np.minimum(t / 0.002, 1.0)
    else:
        y = rng.standard_normal(n) * np.exp(-t / 0.015)
    fade = np.minimum(1.0, (n - np.arange(n)) / (0.01 * sr))
    return (y * fade).astype(np.float32)


def place(y: np.ndarray, sound: np.ndarray, time: float, sr: int, gain: float = 1.0) -> None:
    i = int(round(time * sr))
    if 0 <= i < len(y):
        n = min(len(sound), len(y) - i)
        y[i:i + n] += gain * sound[:n]


def clicks(times, duration: float, sr: int = 44100, kind: str = "noise", seed: int = 1,
           noise: float = 0.0005) -> np.ndarray:
    rng = np.random.default_rng(seed)
    y = (noise * rng.standard_normal(int(duration * sr))).astype(np.float32)
    for t in times:
        place(y, burst(kind, sr, rng), t, sr, 0.5)
    return y


def sine(freq: float, duration: float, sr: int = 44100, amplitude: float = 0.1) -> np.ndarray:
    t = np.arange(int(duration * sr)) / sr
    return (amplitude * np.sin(2 * np.pi * freq * t)).astype(np.float32)


def write(path, y: np.ndarray, sr: int = 44100) -> None:
    """y is [samples] or [channels, samples]."""
    sf.write(str(path), y.T if y.ndim == 2 else y, sr, subtype="PCM_16")


# ------------------------------------------------------------ whole patterns

def groups_of(numerator: int, denominator: int, unit: int) -> list:
    """Beat lengths in pulses, the way the pipeline groups by default."""
    from sonosthesia_audio_pipeline.metre import default_grouping
    return list(default_grouping(numerator, denominator, unit))


def drum_track(signatures, pulse_period: float, sr: int = 44100, unit: int = 8,
               lead_in: float = 1.0, tail: float = 1.0, seed: int = 3, jitter: float = 0.0):
    """A drum pattern with a bass note per bar, for a list of time
    signatures [(numerator, denominator)]. The pulse is 1/unit note.
    Kick and crash on the bar line, snare on the other beats, hat on every
    pulse. Returns (audio, truth) with truth = {"pulses": times, "bars":
    bar-line times including the end, "counts": pulses per bar}."""
    rng = np.random.default_rng(seed)
    counts = [int(n * unit / d) for n, d in signatures]
    total = sum(counts)
    duration = lead_in + total * pulse_period + tail
    y = (0.0003 * rng.standard_normal(int(duration * sr))).astype(np.float32)
    pulses, bars = [], []
    t = lead_in
    for bar, ((num, den), count) in enumerate(zip(signatures, counts)):
        bars.append(t)
        beat_starts = np.cumsum([0] + groups_of(num, den, unit))[:-1]
        # bass note for the bar, a different pitch each bar
        f = 55.0 * 2 ** ([0, 5, 7, 3][bar % 4] / 12)
        n = int(count * pulse_period * sr)
        tt = np.arange(n) / sr
        note = 0.18 * np.sin(2 * np.pi * f * tt) * np.minimum(1.0, tt / 0.01) \
            * np.minimum(1.0, (n - np.arange(n)) / (0.02 * sr))
        i = int(round(t * sr))
        y[i:i + n] += note[:len(y) - i].astype(np.float32)
        for k in range(count):
            at = t + k * pulse_period + (rng.normal(0, jitter) if jitter else 0.0)
            pulses.append(t + k * pulse_period)
            place(y, burst("hat", sr, rng), at, sr, 0.25)
            if k == 0:
                place(y, burst("kick", sr, rng), at, sr, 0.9)
                place(y, burst("noise", sr, rng, 0.3), at, sr, 0.15)      # crash
            elif k in beat_starts:
                place(y, burst("snare", sr, rng), at, sr, 0.6)
        t += count * pulse_period
    bars.append(t)
    return np.clip(y, -1, 1), {"pulses": np.array(pulses), "bars": np.array(bars),
                               "counts": counts}


def write_midi(path, signatures, quarter_bpm: float, ticks_per_beat: int = 480,
               drums: bool = False, unit: int = 8, bass: bool = False, tempo_change=None,
               markers=None) -> None:
    """A MIDI file with a tempo and the time signatures, one bar each;
    optionally the drum pattern of drum_track on channel 10, its bass note
    per bar, a tempo change (bar index, quarter bpm) and markers
    {bar index: text}."""
    import mido
    mid = mido.MidiFile(ticks_per_beat=ticks_per_beat)
    meta = mido.MidiTrack()
    mid.tracks.append(meta)
    meta.append(mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(quarter_bpm), time=0))
    previous, wait = None, 0
    events, bass_notes = [], []
    tick = 0
    for bar, (num, den) in enumerate(signatures):
        if tempo_change and bar == tempo_change[0]:
            meta.append(mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(tempo_change[1]), time=wait))
            wait = 0
        if markers and bar in markers:
            meta.append(mido.MetaMessage("marker", text=markers[bar], time=wait))
            wait = 0
        if (num, den) != previous:
            meta.append(mido.MetaMessage("time_signature", numerator=num, denominator=den, time=wait))
            previous, wait = (num, den), 0
        length = int(ticks_per_beat * 4 * num / den)
        pulse = int(ticks_per_beat * 4 / unit)
        count = int(num * unit / den)
        starts = np.cumsum([0] + groups_of(num, den, unit))[:-1]
        for k in range(count):
            events.append((tick + k * pulse, 42, 70))
            if k == 0:
                events.append((tick, 36, 110))
            elif k in starts:
                events.append((tick + k * pulse, 38, 100))
        bass_notes.append((tick, tick + length - 10, 33 + [0, 5, 7, 3][bar % 4]))
        wait += length
        tick += length
    meta.append(mido.MetaMessage("end_of_track", time=wait))
    if bass:
        track = mido.MidiTrack()
        mid.tracks.append(track)
        track.append(mido.MetaMessage("track_name", name="Bass", time=0))
        at = 0
        for a, z, note in bass_notes:
            track.append(mido.Message("note_on", channel=0, note=note, velocity=90, time=a - at))
            track.append(mido.Message("note_off", channel=0, note=note, velocity=0, time=z - a))
            at = z
    if drums:
        track = mido.MidiTrack()
        mid.tracks.append(track)
        track.append(mido.MetaMessage("track_name", name="Drums", time=0))
        messages = []
        for t, note, vel in events:
            messages.append((t, "note_on", note, vel))
            messages.append((t + 30, "note_off", note, 0))
        messages.sort(key=lambda m: (m[0], m[1] == "note_on"))
        at = 0
        for t, kind, note, vel in messages:
            track.append(mido.Message(kind, channel=9, note=note, velocity=vel, time=t - at))
            at = t
    mid.save(str(path))
