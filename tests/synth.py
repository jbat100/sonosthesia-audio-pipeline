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
