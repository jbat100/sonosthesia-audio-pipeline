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
    elif kind == "crash":
        from scipy import signal
        sos = signal.butter(4, 5000, "highpass", fs=sr, output="sos")
        y = signal.sosfilt(sos, rng.standard_normal(n)) * np.exp(-t / 0.15) * 0.8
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


# ------------------------------------------------------------------- stems

def tone(freq: float, length: float, sr: int, amplitude: float, harmonic: float = 0.3) -> np.ndarray:
    n = int(length * sr)
    t = np.arange(n) / sr
    y = np.sin(2 * np.pi * freq * t) + harmonic * np.sin(2 * np.pi * 2 * freq * t)
    fade = np.minimum(1.0, t / 0.005) * np.minimum(1.0, (n - np.arange(n)) / (0.02 * sr))
    return (amplitude * y * fade).astype(np.float32)


def midi_hz(note: float) -> float:
    return 440.0 * 2 ** ((note - 69) / 12)


def band(bars: int = 20, pulse: float = 0.5, sr: int = 44100, lead_in: float = 0.5,
         tail: float = 1.0, seed: int = 7, fill_bar=None, bass_from: int = 4,
         melody_bars=(8, 16), double_from=None):
    """Stems of a groove in 4/4 with ground truth: (stems, truth).

    drums: kick on the bar line and half a pulse before the fourth pulse,
    snare on pulses 2 and 4, hat on every other half pulse, a crash on the bar line. In `fill_bar` the second half is sixteenth-note snares. From
    bar `double_from` the kick is on every pulse and the snare between them.
    bass: a note every two pulses from bar `bass_from`.
    melody: a note per pulse during `melody_bars` (first, bar after last)."""
    rng = np.random.default_rng(seed)
    n = int((lead_in + bars * 4 * pulse + tail) * sr)
    stems = {k: (0.0002 * rng.standard_normal(n)).astype(np.float32) for k in ("drums", "bass", "melody")}
    truth = {"kick": [], "snare": [], "hat": [], "cymbal": [], "bass": [], "melody": [],
             "bars": lead_in + 4 * pulse * np.arange(bars + 1)}
    for bar in range(bars):
        t0 = lead_in + bar * 4 * pulse
        double = double_from is not None and bar >= double_from
        for half in range(8):
            at = t0 + half * pulse / 2
            kick = half % 2 == 0 if double else half in (0, 5)
            snare = half % 2 == 1 if double else half in (2, 6)
            if bar == fill_bar and half >= 4:
                kick, snare = False, True
            if kick:
                place(stems["drums"], burst("kick", sr, rng), at, sr, 0.9)
                truth["kick"].append(at)
            if snare:
                place(stems["drums"], burst("snare", sr, rng), at, sr, 0.6)
                truth["snare"].append(at)
            elif half:
                truth["hat"].append(at)
            if half:
                place(stems["drums"], burst("hat", sr, rng), at, sr, 0.25)
        place(stems["drums"], burst("crash", sr, rng, 0.6), t0, sr, 0.3)
        truth["cymbal"].append(t0)
        if bar == fill_bar:
            for quarter in range(4):
                at = t0 + 2 * pulse + (quarter + 0.5) * pulse / 2
                place(stems["drums"], burst("snare", sr, rng), at, sr, 0.5)
                truth["snare"].append(at)
            truth["fill"] = (t0 + 2 * pulse, t0 + 4 * pulse)
        if bar >= bass_from:
            for k in range(2):
                note = [40, 43, 45, 38][(2 * bar + k) % 4]
                at, length = t0 + 2 * k * pulse, 2 * pulse - 0.08
                place(stems["bass"], tone(midi_hz(note), length, sr, 0.3), at, sr)
                truth["bass"].append((at, length, note))
        if melody_bars and melody_bars[0] <= bar < melody_bars[1]:
            for k in range(4):
                note = [64, 67, 69, 72, 71, 67, 64, 62][(4 * bar + k) % 8]
                at, length = t0 + k * pulse, pulse - 0.1
                place(stems["melody"], tone(midi_hz(note), length, sr, 0.2, 0.2), at, sr)
                truth["melody"].append((at, length, note))
    for key in ("kick", "snare", "hat", "cymbal"):
        truth[key] = np.array(sorted(truth[key]))
    return {k: np.clip(v, -1, 1) for k, v in stems.items()}, truth


def write_band(folder, name: str, stems: dict, sr: int = 44100):
    """The mix as `<name>.wav` and each stem as `<name> STEMS <STEM>.wav`.
    Returns the path of the mix."""
    from pathlib import Path
    folder = Path(folder)
    write(folder / f"{name}.wav", np.clip(sum(stems.values()), -1, 1), sr)
    for stem, y in stems.items():
        write(folder / f"{name} STEMS {stem.upper()}.wav", y, sr)
    return folder / f"{name}.wav"


def song(form, pulse: float = 0.5, sr: int = 44100, lead_in: float = 0.5, tail: float = 1.0,
         seed: int = 11):
    """A mix with sections, for structure: `form` is a list of (kind, bars)
    in 4/4. Kind "quiet" is hats, a rim on the backbeat and a high pad;
    "full" adds kick, snare, a bass line and a melody; "other" is a full
    section with another groove, bass line and register. Returns (audio,
    truth) with the bar-line times and the bar at which each section starts."""
    rng = np.random.default_rng(seed)
    total = sum(bars for _, bars in form)
    n = int((lead_in + total * 4 * pulse + tail) * sr)
    y = (0.0003 * rng.standard_normal(n)).astype(np.float32)
    starts, bar = [], 0
    for kind, bars in form:
        starts.append(bar)
        for k in range(bars):
            t0 = lead_in + (bar + k) * 4 * pulse
            for half in range(8):
                at = t0 + half * pulse / 2
                place(y, burst("hat", sr, rng), at, sr, 0.2)
                if kind == "quiet":
                    if half in (2, 6):
                        place(y, burst("tone", sr, rng), at, sr, 0.15)
                elif kind == "full":
                    if half in (0, 5):
                        place(y, burst("kick", sr, rng), at, sr, 0.9)
                    if half in (2, 6):
                        place(y, burst("snare", sr, rng), at, sr, 0.6)
                else:
                    if half in (0, 3, 4, 7):
                        place(y, burst("kick", sr, rng), at, sr, 0.9)
                    if half == 4:
                        place(y, burst("snare", sr, rng), at, sr, 0.6)
            if kind == "quiet":
                place(y, tone(midi_hz(76 + [0, 3][k % 2]), 4 * pulse - 0.05, sr, 0.05, 0.1), t0, sr)
            else:
                notes = [40, 43, 45, 38] if kind == "full" else [36, 36, 41, 43]
                top = [64, 67, 69, 72] if kind == "full" else [79, 77, 74, 72]
                for j in range(2):
                    place(y, tone(midi_hz(notes[(2 * k + j) % 4]), 2 * pulse - 0.08, sr, 0.3),
                          t0 + 2 * j * pulse, sr)
                for j in range(4):
                    place(y, tone(midi_hz(top[(k + j) % 4]), pulse - 0.1, sr, 0.15, 0.2),
                          t0 + j * pulse, sr)
        bar += bars
    return np.clip(y, -1, 1), {"bars": lead_in + 4 * pulse * np.arange(total + 1), "starts": starts}


PITCH_CLASSES = {"C": 0, "C#": 1, "D": 2, "D#": 3, "E": 4, "F": 5, "F#": 6, "G": 7, "G#": 8, "A": 9,
                 "A#": 10, "B": 11}


def chord_notes(name: str) -> list:
    """Pitch classes of a triad named like "C" or "F#m"."""
    minor = name.endswith("m")
    root = PITCH_CLASSES[name[:-1] if minor else name]
    return [root, (root + (3 if minor else 4)) % 12, (root + 7) % 12]


def progression(chords, pulse: float = 0.5, sr: int = 44100, lead_in: float = 0.5, tail: float = 1.0,
                seed: int = 13, drums: bool = True):
    """A mix with one triad per bar of 4/4, for harmony: `chords` is a list
    of names like "C" or "Am". Each bar has the root in the bass and the
    triad as a held pad, struck again half way; with `drums`, a kick on
    pulses 1 and 3, a snare on 2 and 4 and hats. Returns (audio, truth)
    with the bar-line times and the chord names."""
    rng = np.random.default_rng(seed)
    n = int((lead_in + len(chords) * 4 * pulse + tail) * sr)
    y = (0.0003 * rng.standard_normal(n)).astype(np.float32)
    for bar, name in enumerate(chords):
        t0 = lead_in + bar * 4 * pulse
        if drums:
            for half in range(8):
                at = t0 + half * pulse / 2
                place(y, burst("hat", sr, rng), at, sr, 0.15)
                if half in (0, 4):
                    place(y, burst("kick", sr, rng), at, sr, 0.8)
                if half in (2, 6):
                    place(y, burst("snare", sr, rng), at, sr, 0.5)
        root, third, fifth = chord_notes(name)
        for j in range(2):
            at = t0 + 2 * j * pulse
            place(y, tone(midi_hz(36 + root), 2 * pulse - 0.06, sr, 0.25), at, sr)
            for k, pc in enumerate((root, third, fifth)):
                place(y, tone(midi_hz(60 + pc), 2 * pulse - 0.06, sr, 0.1, 0.2), at, sr)
                if k != 1:
                    place(y, tone(midi_hz(72 + pc), 2 * pulse - 0.06, sr, 0.04, 0.2), at, sr)
    return np.clip(y, -1, 1), {"bars": lead_in + 4 * pulse * np.arange(len(chords) + 1),
                               "chords": list(chords)}
