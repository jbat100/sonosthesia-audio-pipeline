"""Stems: supplied by the user where they exist, otherwise separated with
Demucs through its Python API. Stems stay in memory (and in the artifact
cache as 16-bit PCM); nothing is written beside the audio."""
from __future__ import annotations

import numpy as np

from .. import audio as audio_io
from ..cache import make_key

DEMUCS_STEMS = ("drums", "bass", "other", "vocals")
# Licence class of the released weights. Demucs code and its htdemucs family
# of weights are MIT. A model not listed here needs `--licence any`.
MODEL_LICENCES = {"htdemucs": "permissive", "htdemucs_ft": "permissive",
                  "htdemucs_6s": "permissive", "hdemucs_mmi": "permissive",
                  "mdx": "permissive", "mdx_extra": "permissive",
                  "mdx_q": "permissive", "mdx_extra_q": "permissive"}


def _mode(ctx):
    mode = ctx.config.stems
    supplied = audio_io.find_supplied_stems(ctx.path) if mode in ("auto", "supplied") else {}
    if mode == "supplied" or (mode == "auto" and supplied):
        return "supplied", supplied
    if mode in ("auto", "demucs") and demucs_available():
        if ctx.config.licence != "any" and ctx.config.model not in MODEL_LICENCES:
            from ..registry import AnalysisError
            raise AnalysisError(f"separation model {ctx.config.model!r} is not known to be "
                                f"permissively licensed; use --licence any to allow it")
        return "demucs", {}
    return "none", {}


def demucs_available() -> bool:
    try:
        import demucs.api  # noqa: F401
        return True
    except Exception:
        return False


def stems_key(ctx) -> str:
    if "stems_key" not in ctx.memo:
        mode, supplied = _mode(ctx)
        if mode == "supplied":
            detail = {k: audio_io.file_hash(p) for k, p in supplied.items()}
        elif mode == "demucs":
            detail = {"model": ctx.config.model}
        else:
            detail = {}
        ctx.memo["stems_key"] = make_key("stems", mode, detail, ctx.audio_key)
    return ctx.memo["stems_key"]


def stem_names(ctx) -> list:
    mode, supplied = _mode(ctx)
    if mode == "supplied":
        return sorted(supplied)
    if mode == "demucs":
        return sorted(DEMUCS_STEMS)
    return []


def describe(ctx) -> dict:
    mode, supplied = _mode(ctx)
    out = {"mode": mode, "names": stem_names(ctx)}
    if mode == "demucs":
        out["model"] = ctx.config.model
        out["licence"] = MODEL_LICENCES.get(ctx.config.model, "unknown")
    return out


def _fit(y: np.ndarray, samples: int) -> np.ndarray:
    if len(y) >= samples:
        return np.ascontiguousarray(y[:samples])
    return np.concatenate([y, np.zeros(samples - len(y), dtype=y.dtype)])


def get_stems(ctx) -> dict:
    mode, supplied = _mode(ctx)
    if mode == "none":
        return {}
    key = stems_key(ctx)
    cached = ctx.cache.load_audio("stems", key)
    if cached is not None and cached[1] == ctx.sr:
        return {k: _fit(v, ctx.samples) for k, v in cached[0].items()}
    if ctx.config.cache_only:
        from ..registry import AnalysisError
        raise AnalysisError("stems are not cached; run `analyse` first")
    if mode == "supplied":
        import librosa
        stems = {}
        for name, path in supplied.items():
            y, sr = audio_io.load_audio(path, ctx.config.start, ctx.config.duration)
            y = audio_io.to_mono(y)
            if sr != ctx.sr:
                y = librosa.resample(y, orig_sr=sr, target_sr=ctx.sr)
            stems[name] = _fit(y.astype(np.float32), ctx.samples)
        ctx.log(f"  - stems: supplied ({', '.join(sorted(stems))})")
    else:
        stems = _separate(ctx)
        ctx.log(f"  - stems: separated with Demucs {ctx.config.model}")
    ctx.cache.save_audio("stems", key, stems, ctx.sr)
    return stems


def _separate(ctx) -> dict:
    import librosa
    import torch
    from demucs.api import Separator

    sep = Separator(model=ctx.config.model, device="cuda" if torch.cuda.is_available() else "cpu",
                    shifts=0, overlap=0.1, progress=False)
    wav = torch.from_numpy(ctx.audio if ctx.audio.shape[0] == 2
                           else np.repeat(ctx.audio[:1], 2, axis=0))
    with torch.no_grad():
        _, out = sep.separate_tensor(wav, ctx.sr)
    stems = {}
    for name, tensor in out.items():
        y = tensor.mean(0).cpu().numpy().astype(np.float32)
        if sep.samplerate != ctx.sr:
            y = librosa.resample(y, orig_sr=sep.samplerate, target_sr=ctx.sr)
        stems[name] = _fit(y, ctx.samples)
    return stems


ROLES = (("drums", ("drum", "perc", "kit")), ("bass", ("bass",)),
         ("melody", ("voc", "vox", "melod", "lead", "sing")))


def role(name: str) -> str:
    """What a stem is, from its name: drums, bass, melody or other."""
    low = name.lower()
    for found, keys in ROLES:
        if any(k in low for k in keys):
            return found
    return "other"


def with_role(ctx, wanted: str) -> list:
    """Names of the stems with a role."""
    return [n for n in stem_names(ctx) if role(n) == wanted]
