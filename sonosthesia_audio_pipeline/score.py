"""Reading a MIDI file as a score: tempo map, time signatures, bars, notes,
markers and lyrics, all in score time. Nothing here knows about the audio."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

# General MIDI percussion, reduced to the classes the pipeline uses
GM_DRUMS = {35: "kick", 36: "kick", 37: "snare", 38: "snare", 39: "clap", 40: "snare",
            41: "tom", 43: "tom", 45: "tom", 47: "tom", 48: "tom", 50: "tom",
            42: "hat", 44: "hat", 46: "hat_open", 49: "crash", 52: "crash", 55: "crash",
            57: "crash", 51: "ride", 53: "ride", 59: "ride", 54: "perc", 56: "perc"}


@dataclass
class ScoreBar:
    number: int            # from 1
    tick: int
    time: float            # seconds in score time
    numerator: int
    denominator: int
    quarter: float         # seconds per quarter note at the bar line


@dataclass
class ScoreTrack:
    index: int
    name: str
    drums: bool
    program: int
    start: np.ndarray      # seconds, score time
    duration: np.ndarray
    pitch: np.ndarray
    velocity: np.ndarray


@dataclass
class Score:
    path: Path
    ticks_per_beat: int
    tempos: list           # [(tick, microseconds per quarter)]
    signatures: list       # [(tick, numerator, denominator)]
    tracks: list = field(default_factory=list)
    markers: list = field(default_factory=list)     # [(seconds, text)]
    lyrics: list = field(default_factory=list)
    end_tick: int = 0

    def seconds(self, tick) -> np.ndarray:
        """Score time of a tick, through the tempo map."""
        tick = np.asarray(tick, dtype=np.float64)
        ticks = np.array([t for t, _ in self.tempos], dtype=np.float64)
        us = np.array([u for _, u in self.tempos], dtype=np.float64)
        starts = np.concatenate([[0.0], np.cumsum(np.diff(ticks) * us[:-1] / self.ticks_per_beat / 1e6)])
        i = np.clip(np.searchsorted(ticks, tick, side="right") - 1, 0, len(ticks) - 1)
        return starts[i] + (tick - ticks[i]) * us[i] / self.ticks_per_beat / 1e6

    def quarter_at(self, tick: int) -> float:
        us = self.tempos[0][1]
        for t, u in self.tempos:
            if t <= tick:
                us = u
        return us / 1e6

    @property
    def duration(self) -> float:
        return float(self.seconds(self.end_tick))

    @property
    def has_notes(self) -> bool:
        return any(len(t.start) for t in self.tracks)

    def bars(self) -> list:
        out = []
        tick, number = 0, 1
        sigs = sorted(self.signatures)
        while tick < max(self.end_tick, 1):
            num, den = 4, 4
            for t, n, d in sigs:
                if t <= tick:
                    num, den = n, d
            length = int(round(self.ticks_per_beat * 4 * num / den))
            nxt = tick + max(length, 1)
            for t, _, _ in sigs:                 # a signature change inside the bar cuts it short
                if tick < t < nxt:
                    nxt = t
            out.append(ScoreBar(number, tick, float(self.seconds(tick)), num, den,
                                self.quarter_at(tick)))
            tick, number = nxt, number + 1
        return out

    def unit(self) -> int:
        """Denominator of the pulse: the finest unit the time signatures count in."""
        return max([d for _, _, d in self.signatures] or [4])

    def all_onsets(self, drums_only: bool = False):
        """(times, velocities) of every note start, sorted."""
        tracks = [t for t in self.tracks if (t.drums or not drums_only) and len(t.start)]
        if not tracks:
            return np.zeros(0), np.zeros(0)
        times = np.concatenate([t.start for t in tracks])
        vel = np.concatenate([t.velocity for t in tracks]).astype(np.float64)
        order = np.argsort(times, kind="stable")
        return times[order], vel[order]


def available() -> bool:
    try:
        import mido  # noqa: F401
        return True
    except Exception:
        return False


def load(path) -> Score:
    import mido

    mid = mido.MidiFile(str(path))
    tempos, signatures, markers, lyrics, tracks = [], [], [], [], []
    end_tick = 0
    raw = []
    for index, track in enumerate(mid.tracks):
        tick = 0
        name, program = "", {}
        open_notes, notes = {}, []
        for msg in track:
            tick += msg.time
            if msg.type == "set_tempo":
                tempos.append((tick, msg.tempo))
            elif msg.type == "time_signature":
                signatures.append((tick, msg.numerator, msg.denominator))
            elif msg.type == "track_name" and not name:
                name = msg.name.strip()
            elif msg.type == "marker":
                markers.append((tick, msg.text.strip()))
            elif msg.type == "lyrics":
                lyrics.append((tick, msg.text))
            elif msg.type == "program_change":
                program[msg.channel] = msg.program
            elif msg.type == "note_on" and msg.velocity > 0:
                open_notes.setdefault((msg.channel, msg.note), []).append((tick, msg.velocity))
            elif msg.type in ("note_off", "note_on"):
                stack = open_notes.get((msg.channel, msg.note))
                if stack:
                    start, velocity = stack.pop(0)
                    notes.append((start, tick, msg.channel, msg.note, velocity))
        for (channel, note), stack in open_notes.items():      # notes never released
            notes += [(start, tick, channel, note, velocity) for start, velocity in stack]
        end_tick = max(end_tick, tick)
        raw.append((index, name, program, notes))
    tempos = sorted(set(tempos)) or [(0, 500000)]
    if tempos[0][0] != 0:
        tempos.insert(0, (0, 500000))
    signatures = sorted(set(signatures)) or [(0, 4, 4)]
    if signatures[0][0] != 0:
        signatures.insert(0, (0, 4, 4))
    score = Score(Path(path), mid.ticks_per_beat, tempos, signatures, end_tick=end_tick)
    for index, name, program, notes in raw:
        if not notes:
            continue
        # a track is split by channel so that drums (channel 10) stand alone
        for channel in sorted({n[2] for n in notes}):
            part = sorted(n for n in notes if n[2] == channel)
            start = score.seconds([n[0] for n in part])
            end = score.seconds([n[1] for n in part])
            drums = channel == 9
            label = name or ("drums" if drums else f"track{index}")
            tracks.append(ScoreTrack(index, label, drums, program.get(channel, 0), start,
                                     np.maximum(end - start, 0.0),
                                     np.array([n[3] for n in part]),
                                     np.array([n[4] for n in part])))
    score.tracks = tracks
    score.markers = [(float(score.seconds(t)), text) for t, text in sorted(markers)]
    score.lyrics = [(float(score.seconds(t)), text) for t, text in sorted(lyrics)]
    return score
