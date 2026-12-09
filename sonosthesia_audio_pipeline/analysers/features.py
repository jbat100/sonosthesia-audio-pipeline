"""Layer 0: signal descriptors per analysis frame, unsmoothed, for the mix
and every stem. Everything is derived from one STFT per signal, so bands
carry no filter delay."""
from __future__ import annotations

import numpy as np

from ..registry import Analyser
from ..tracks import Component, ContinuousTrack, Metadata
from . import spectral

BANDS = (("sub", 20, 60), ("bass", 60, 250), ("lowmid", 250, 500), ("mid", 500, 2000),
         ("highmid", 2000, 4000), ("presence", 4000, 6000), ("air", 6000, 20000))
SPECTRUM_BANDS = 24
LOUDNESS_FLOOR = -70.0
PERC_KERNEL = 31


def _roughness(mag: np.ndarray, freqs: np.ndarray, peaks: int = 8) -> np.ndarray:
    """Sensory dissonance (Sethares) between the strongest spectral peaks of
    each frame, normalised by level so that it lies in 0..1."""
    keep = freqs <= 6000.0
    m, f = mag[keep], freqs[keep]
    is_peak = np.zeros_like(m, dtype=bool)
    is_peak[1:-1] = (m[1:-1] > m[:-2]) & (m[1:-1] >= m[2:])
    m = np.where(is_peak, m, 0.0)
    idx = np.argpartition(m, -peaks, axis=0)[-peaks:]            # [peaks, frames]
    amp = np.take_along_axis(m, idx, axis=0).astype(np.float64)
    frq = f[idx]
    a1, a2 = amp[:, None, :], amp[None, :, :]
    f1, f2 = frq[:, None, :], frq[None, :, :]
    fmin = np.minimum(f1, f2)
    s = 0.24 / (0.021 * fmin + 19.0)
    df = np.abs(f1 - f2)
    d = a1 * a2 * (np.exp(-3.5 * s * df) - np.exp(-5.75 * s * df))
    num = d.sum(axis=(0, 1))
    den = (a1 * a2).sum(axis=(0, 1)) + 1e-12
    return np.clip(num / den * 4.0, 0.0, 1.0)


def _frame_peak(y: np.ndarray, hop: int, frames: int) -> np.ndarray:
    pad = np.concatenate([np.zeros(hop // 2, y.dtype), np.abs(y),
                          np.zeros(frames * hop, y.dtype)])[:frames * hop]
    return pad.reshape(frames, hop).max(axis=1)


class Features(Analyser):
    name = "features.stft"
    version = "2"
    provides = "features"
    uses_stems = True

    def run(self, ctx):
        sr, n_fft, hop, frames = ctx.sr, ctx.n_fft, ctx.hop, ctx.frames
        freqs = np.fft.rfftfreq(n_fft, 1.0 / sr)
        ms_scale = spectral.mean_square_scale(n_fft)
        kw = spectral.k_weighting(freqs, sr) * ms_scale
        mel, _ = spectral.mel_basis(sr, n_fft)
        mel24, _ = spectral.mel_basis(sr, n_fft, SPECTRUM_BANDS)
        band_masks = [(n, (freqs >= lo) & (freqs < min(hi, sr / 2))) for n, lo, hi in BANDS]
        tracks, integrated = [], {}

        for name in ["mix"] + ctx.stem_names:
            mix = name == "mix"
            codec = "float32" if mix else "uint16"
            if mix and ctx.audio.shape[0] >= 2:
                left = spectral.stft_power(ctx.audio[0], n_fft, hop)
                right = spectral.stft_power(ctx.audio[1], n_fft, hop)
                power = 0.5 * (left + right)
                k_ms = kw @ left + kw @ right
                mono = spectral.stft_power(ctx.mono, n_fft, hop)
            else:
                left = right = None
                power = mono = spectral.stft_power(ctx.signal(name), n_fft, hop)
                k_ms = 2.0 * (kw @ power)
            power = power[:, :frames]
            k_ms = k_ms[:frames]
            # the mel spectrum other analysers share is that of the mono signal
            ctx.memo[("mel", name)] = mel @ mono
            mono_energy = mono[:, :frames].sum(axis=0)
            loud = np.maximum(-0.691 + 10 * np.log10(np.maximum(k_ms, 1e-12)), LOUDNESS_FLOOR)
            gated = k_ms[loud > LOUDNESS_FLOOR]
            integrated[name] = float(-0.691 + 10 * np.log10(gated.mean())) if gated.size else LOUDNESS_FLOOR
            peak = spectral.db(_frame_peak(np.abs(ctx.audio).max(axis=0) if mix
                                           else ctx.signal(name), hop, frames) ** 2)
            mag = np.sqrt(power)
            total = mag.sum(axis=0) + 1e-9
            centroid = (freqs[:, None] * mag).sum(axis=0) / total
            spread = np.sqrt((((freqs[:, None] - centroid[None, :]) ** 2) * mag).sum(axis=0) / total)
            cum = np.cumsum(power, axis=0)
            rolloff = freqs[np.argmax(cum >= 0.85 * cum[-1:], axis=0)]
            flat = np.exp(np.mean(np.log(power + 1e-10), axis=0)) / (power.mean(axis=0) + 1e-10)
            silent = loud <= LOUDNESS_FLOOR
            centroid[silent] = 0.0
            spread[silent] = 0.0
            rolloff[silent] = 0.0
            flat[silent] = 0.0
            logmel = spectral.db(ctx.memo[("mel", name)])
            flux = np.concatenate([[0.0], np.maximum(np.diff(logmel, axis=1), 0).mean(axis=0)])

            ref = None if mix else "mix"
            def comp(suffix, unit, live="yes", ranged=False, **kw_):
                rf = f"mix.{suffix}" if (ranged and ref) else None
                return Component(f"{name}.{suffix}", unit, codec, live=live, range_from=rf, **kw_)

            signals = [(comp("loudness", "LUFS", ranged=True), loud),
                       (comp("peak", "dB", ranged=True), peak)]
            for band, mask in band_masks:
                level = spectral.db((ms_scale[mask, None] * power[mask]).sum(axis=0))
                signals.append((comp(f"band.{band}", "dB", ranged=True), level))
            signals += [(comp("brightness", "Hz"), centroid), (comp("spread", "Hz"), spread),
                        (comp("rolloff", "Hz"), rolloff),
                        (comp("noisiness", "", range=[0.0, 1.0]), np.clip(flat, 0, 1)),
                        (comp("flux", "dB"), flux)]
            if mix:
                import librosa
                harm, perc = librosa.decompose.hpss(np.sqrt(ctx.memo[("mel", name)]),
                                                    kernel_size=PERC_KERNEL)
                pe, he = (perc ** 2).sum(axis=0), (harm ** 2).sum(axis=0)
                percussive = np.where(silent, 0.0, pe / (pe + he + 1e-12))
                signals.append((Component("mix.percussiveness", "", range=[0.0, 1.0], live="no",
                                          window=PERC_KERNEL * ctx.period, alignment="centred"),
                                percussive))
                if left is not None:
                    le, re = left[:, :frames].sum(axis=0), right[:, :frames].sum(axis=0)
                    # mid/side energies from the channel power and their sum
                    mid = mono_energy
                    side = np.maximum(0.5 * (le + re) - mid, 0.0)
                    width = np.where(silent, 0.0, side / (mid + side + 1e-12))
                    balance = np.where(silent, 0.0, (re - le) / (re + le + 1e-12))
                else:
                    width = balance = np.zeros(frames)
                signals += [(Component("mix.width", "", range=[0.0, 1.0], live="yes"), width),
                            (Component("mix.balance", "", range=[-1.0, 1.0], live="yes"), balance),
                            (Component("mix.roughness", "", range=[0.0, 1.0], live="yes"),
                             np.where(silent, 0.0, _roughness(mag, freqs)))]
                spectrum = spectral.db(mel24 @ power).T
                tracks.append(ContinuousTrack(
                    "mix.spectrum", ctx.period,
                    [Component("mix.spectrum", "dB", "uint8", dimension=SPECTRUM_BANDS, live="yes")],
                    spectrum))
            tracks.append(ContinuousTrack.from_signals(f"{name}.features", ctx.period, signals))
            del power, mag, left, right, mono

        tracks.append(Metadata("loudness", {
            "integratedLoudness": integrated.get("mix"),
            "stemLoudness": {k: v for k, v in integrated.items() if k != "mix"},
            "bands": {n: [lo, hi] for n, lo, hi in BANDS}}))
        return tracks
