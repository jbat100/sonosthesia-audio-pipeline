"""Beat and downbeat tracking. The result is internal: the metre analyser
turns it into pulses, bars and beats.

Tracks produced (not exported):
- `tracker.beats`: events, attribute `downbeat` (1 or 0)
- `tracker.activation`: continuous, `tracker.beat` and `tracker.downbeat` in 0..1
"""
from __future__ import annotations

import numpy as np

from ..registry import Analyser
from ..tracks import Component, ContinuousTrack, EventTrack
from . import onsets, spectral


def _tracks(period, beat_act, downbeat_act, beats, downbeat_flags, has_downbeats):
    activation = ContinuousTrack.from_signals("tracker.activation", period, [
        (Component("tracker.beat", range=[0.0, 1.0]), beat_act),
        (Component("tracker.downbeat", range=[0.0, 1.0]), downbeat_act)], export=False)
    events = EventTrack("tracker.beats", beats, attributes={"downbeat": downbeat_flags},
                        labels=["downbeats" if has_downbeats else "beats-only"], export=False)
    return [activation, events]


class BeatThis(Analyser):
    """Beat This! (Foscarin, Schlüter, Widmer, ISMIR 2024). MIT code and
    weights."""
    name = "beats.beat_this"
    provides = "beats"
    model = "beat_this final0"
    defaults = {"checkpoint": "final0"}
    FPS = 50

    def available(self) -> bool:
        try:
            import beat_this.inference  # noqa: F401
            return True
        except Exception:
            return False

    def run(self, ctx):
        import torch
        from beat_this.inference import Audio2Frames
        from beat_this.model.postprocessor import Postprocessor

        device = "cuda" if torch.cuda.is_available() else "cpu"
        frames = Audio2Frames(checkpoint_path=ctx._params["checkpoint"], device=device,
                              float16=False)
        with torch.no_grad():
            beat_logits, downbeat_logits = frames(ctx.mono, ctx.sr)
            beats, downbeats = Postprocessor(type="minimal", fps=self.FPS)(beat_logits,
                                                                          downbeat_logits)
        beats = np.asarray(beats, dtype=np.float64)
        downbeats = np.asarray(downbeats, dtype=np.float64)
        flags = np.zeros(len(beats))
        if len(beats) and len(downbeats):
            nearest = np.abs(beats[:, None] - downbeats[None, :]).min(axis=1)
            flags = (nearest < 0.5 / self.FPS + 1e-6).astype(np.float64)
        sigmoid = lambda x: 1.0 / (1.0 + np.exp(-x.float().cpu().numpy()))
        return _tracks(1.0 / self.FPS, sigmoid(beat_logits), sigmoid(downbeat_logits),
                       beats, flags, True)


class LibrosaBeats(Analyser):
    """Dynamic-programming beat tracker on the onset envelope. No
    downbeats: the metre analyser places bars by accent."""
    name = "beats.librosa"
    provides = "beats"
    defaults = {"tightness": 100.0}

    def run(self, ctx):
        import librosa
        mel = spectral.mel_power(ctx, "mix")[:, :ctx.frames]
        env = onsets.flux_envelope(onsets.compress(mel, onsets.reference_power(mel)))
        _, frames = librosa.beat.beat_track(onset_envelope=env, sr=ctx.sr, hop_length=ctx.hop,
                                            tightness=ctx._params["tightness"], trim=True,
                                            units="frames")
        frames = np.asarray(frames, dtype=np.int64)
        beats = frames * ctx.period + onsets.WINDOW_LEAD * ctx.n_fft / ctx.sr
        scale = max(onsets.flux_scale(env), 1e-9)
        act = np.clip(env / scale, 0.0, 1.0)
        return _tracks(ctx.period, act, np.zeros_like(act), beats, np.zeros(len(beats)), False)
