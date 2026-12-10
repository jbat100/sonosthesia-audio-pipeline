"""Shared spectral helpers: STFT power, mel filterbanks, K-weighting."""
from __future__ import annotations

import numpy as np
from scipy import signal as sps

N_MELS = 96
EPS = 1e-10


def stft_power(y: np.ndarray, n_fft: int, hop: int) -> np.ndarray:
    """|STFT|^2 as float32 [bins, frames], Hann window, frame i centred on
    sample i * hop. The ends are padded by reflection, so the first and last
    frames keep their level instead of fading into padding."""
    import librosa
    if len(y) <= n_fft // 2:           # too short to reflect
        y = np.concatenate([y, np.zeros(n_fft // 2 + 1 - len(y), dtype=y.dtype)])
    spec = librosa.stft(y, n_fft=n_fft, hop_length=hop, window="hann", center=True,
                        pad_mode="reflect")
    return (spec.real ** 2 + spec.imag ** 2).astype(np.float32)


def mean_square_scale(n_fft: int) -> np.ndarray:
    """Per-bin factors turning one-sided |X|^2 into mean square of the signal."""
    window = sps.get_window("hann", n_fft, fftbins=True)
    scale = np.full(n_fft // 2 + 1, 2.0)
    scale[0] = 1.0
    if n_fft % 2 == 0:
        scale[-1] = 1.0
    return (scale / (n_fft * np.sum(window ** 2))).astype(np.float32)


def k_weighting(freqs: np.ndarray, sr: int) -> np.ndarray:
    """|H(f)|^2 of the ITU-R BS.1770 K-weighting pre-filter (a high shelf
    followed by a high-pass), applied here in the frequency domain so that
    it adds no delay."""
    def shelf(fc=1500.0, gain_db=4.0, q=1 / np.sqrt(2)):
        a_ = 10 ** (gain_db / 40)
        w0 = 2 * np.pi * fc / sr
        alpha = np.sin(w0) / (2 * q)
        c = np.cos(w0)
        b = [a_ * ((a_ + 1) + (a_ - 1) * c + 2 * np.sqrt(a_) * alpha),
             -2 * a_ * ((a_ - 1) + (a_ + 1) * c),
             a_ * ((a_ + 1) + (a_ - 1) * c - 2 * np.sqrt(a_) * alpha)]
        a = [(a_ + 1) - (a_ - 1) * c + 2 * np.sqrt(a_) * alpha,
             2 * ((a_ - 1) - (a_ + 1) * c),
             (a_ + 1) - (a_ - 1) * c - 2 * np.sqrt(a_) * alpha]
        return b, a

    def highpass(fc=38.0, q=0.5):
        w0 = 2 * np.pi * fc / sr
        alpha = np.sin(w0) / (2 * q)
        c = np.cos(w0)
        return [(1 + c) / 2, -(1 + c), (1 + c) / 2], [1 + alpha, -2 * c, 1 - alpha]

    out = np.ones(len(freqs))
    for b, a in (shelf(), highpass()):
        _, h = sps.freqz(b, a, worN=freqs, fs=sr)
        out *= np.abs(h) ** 2
    return out.astype(np.float32)


def mel_basis(sr: int, n_fft: int, n_mels: int = N_MELS, fmin: float = 30.0, fmax=None):
    import librosa
    fmax = float(fmax or min(16000.0, sr / 2))
    basis = librosa.filters.mel(sr=sr, n_fft=n_fft, n_mels=n_mels, fmin=fmin, fmax=fmax)
    centres = librosa.mel_frequencies(n_mels=n_mels + 2, fmin=fmin, fmax=fmax)[1:-1]
    return basis.astype(np.float32), centres


def db(power, floor: float = -80.0) -> np.ndarray:
    return np.maximum(10.0 * np.log10(np.maximum(power, EPS)), floor)


def mel_power(ctx, name: str) -> np.ndarray:
    """Mel power [N_MELS, frames] of the mix or a stem, memoised for the run."""
    key = ("mel", name)
    if key not in ctx.memo:
        basis, _ = mel_basis(ctx.sr, ctx.n_fft)
        ctx.memo[key] = basis @ stft_power(ctx.signal(name), ctx.n_fft, ctx.hop)
    return ctx.memo[key]


def mel_centres(ctx) -> np.ndarray:
    return mel_basis(ctx.sr, ctx.n_fft)[1]


def chroma_power(ctx) -> np.ndarray:
    """Energy per pitch class [12, frames] of the mix, memoised for the run."""
    key = ("chroma", "mix")
    if key not in ctx.memo:
        import librosa
        basis = librosa.filters.chroma(sr=ctx.sr, n_fft=ctx.n_fft)
        ctx.memo[key] = basis @ stft_power(ctx.mono, ctx.n_fft, ctx.hop)[:, :ctx.frames]
    return ctx.memo[key]
