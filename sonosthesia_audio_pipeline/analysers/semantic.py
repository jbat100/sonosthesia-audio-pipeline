"""Layer 5, with a model: semantic axes and tags from a text-audio
embedding (CLAP, through `transformers`).

The model places ten seconds of audio and a line of text in one space. An
axis is a pair of descriptions; its value says which of the two a passage
is nearer to. Tags are descriptions scored against the whole track. Both
are what a general model makes of the words, not measurements: try the
wording on your own material.

Two steps, cached apart: the embeddings of the audio (slow, depends on the
audio only) and the reading of axes and tags from them (fast, depends on
the words)."""
from __future__ import annotations

import numpy as np

from ..registry import Analyser, AnalysisError
from ..tracks import Component, ContinuousTrack, Metadata
from .mood import principal_axes
from .pitch import hold

CHECKPOINT = "laion/clap-htsat-unfused"
SHARPNESS = 4.0         # an axis is tanh(SHARPNESS * difference of the two similarities)
SILENT = -60.0          # LUFS
AXES = {
    "calm_aggressive": ["calm, gentle, quiet music", "aggressive, intense, loud music"],
    "dark_bright": ["dark, ominous, sad music", "bright, happy, uplifting music"],
    "organic_synthetic": ["acoustic instruments played by hand", "synthesizers and electronic sounds"],
    "sparse_dense": ["sparse, minimal music with few instruments", "dense, busy music with many layers"],
}
TAGS = {
    "genre": ["ambient", "classical", "jazz", "blues", "folk", "pop", "rock", "punk", "metal", "hip hop",
              "funk", "reggae", "house", "techno", "drum and bass", "dubstep", "trance", "synthwave",
              "film score"],
    "mood": ["calm", "happy", "sad", "tense", "angry", "dreamy", "dark", "epic", "playful", "melancholic"],
    "instrument": ["piano", "acoustic guitar", "electric guitar", "bass guitar", "drums", "synthesizer",
                   "strings", "brass", "singing voice", "choir"],
}
TEMPLATES = {"genre": "{} music", "mood": "{} music", "instrument": "the sound of {}"}
TOP = 3

_models: dict = {}


def load_model(checkpoint: str):
    """(model, processor), loaded once per run."""
    if checkpoint not in _models:
        from transformers import ClapModel, ClapProcessor
        try:
            _models[checkpoint] = (ClapModel.from_pretrained(checkpoint).eval(),
                                   ClapProcessor.from_pretrained(checkpoint))
        except Exception as exc:
            raise AnalysisError(f"cannot load the model {checkpoint!r} ({exc}); it is downloaded "
                                "on first use, or give a local folder as `checkpoint`") from exc
    return _models[checkpoint]


def _vectors(output) -> np.ndarray:
    """Unit vectors [n, dims] from what the model returns."""
    import torch
    tensor = output if torch.is_tensor(output) else output.pooler_output
    return torch.nn.functional.normalize(tensor, dim=-1).cpu().numpy().astype(np.float32)


def embed_text(checkpoint: str, texts: list) -> np.ndarray:
    import torch
    model, processor = load_model(checkpoint)
    with torch.no_grad():
        return _vectors(model.get_text_features(**processor.tokenizer(list(texts), padding=True,
                                                                      return_tensors="pt")))


def embed_audio(checkpoint: str, y: np.ndarray, sr: int, centres: np.ndarray, batch: int = 8):
    """(unit vectors [len(centres), dims], window in seconds): the embedding
    of the window of audio around each centre (seconds)."""
    import torch
    from scipy import signal as sps
    model, processor = load_model(checkpoint)
    extractor = processor.feature_extractor
    rate = int(extractor.sampling_rate)
    window = float(getattr(extractor, "max_length_s", 10))
    if sr != rate:
        y = sps.resample_poly(y, rate, sr).astype(np.float32)
    half = int(window * rate / 2)
    out = []
    for first in range(0, len(centres), batch):
        pieces = []
        for c in centres[first:first + batch]:
            middle = int(round(c * rate))
            piece = y[max(0, middle - half):max(middle + half, 1)]
            pieces.append(piece if len(piece) >= rate // 10 else np.zeros(rate, dtype=np.float32))
        with torch.no_grad():
            out.append(_vectors(model.get_audio_features(**extractor(pieces, sampling_rate=rate,
                                                                     return_tensors="pt"))))
    return np.concatenate(out) if out else np.zeros((0, 1), dtype=np.float32), window


def logit_scale(checkpoint: str) -> float:
    model, _ = load_model(checkpoint)
    return float(model.logit_scale_a.detach().exp())


# -------------------------------------------------------------- pure functions

def read_axes(given) -> dict:
    """{name: [negative text, positive text]} from the `[axes]` table of a
    configuration, checked. Without one, the built-in axes."""
    if not given:
        return dict(AXES)
    out = {}
    for name, pair in given.items():
        ok = isinstance(pair, (list, tuple)) and len(pair) == 2 and all(isinstance(t, str) and t.strip()
                                                                       for t in pair)
        if not ok or not str(name).replace("_", "").isalnum():
            raise AnalysisError(f"axis {name!r}: give a name of letters, digits and _ and two "
                                f"descriptions, like calm_aggressive = [\"calm music\", \"aggressive music\"]")
        out[str(name)] = [pair[0].strip(), pair[1].strip()]
    return out


def read_tags(given) -> dict:
    """{group: [tag, ...]} from the `[tags]` table of a configuration.
    Without one, the built-in groups; a group set to an empty list is left out."""
    groups = dict(TAGS)
    for name, tags in (given or {}).items():
        if not isinstance(tags, (list, tuple)) or not all(isinstance(t, str) for t in tags):
            raise AnalysisError(f"tags {name!r}: give a list of words")
        groups[str(name)] = [t.strip() for t in tags if t.strip()]
    return {k: v for k, v in groups.items() if v}


def axis_values(audio: np.ndarray, negative: np.ndarray, positive: np.ndarray,
                sharpness: float = SHARPNESS) -> np.ndarray:
    """-1..1 per audio vector [n, dims]: towards the negative or the
    positive description (unit vectors [dims])."""
    return np.tanh(sharpness * (audio @ positive - audio @ negative))


def tag_scores(audio: np.ndarray, texts: np.ndarray, scale: float) -> np.ndarray:
    """Shares that sum to 1 over the tags of a group, for one audio vector
    [dims] and text vectors [tags, dims]: a softmax of the similarities."""
    logits = scale * (texts @ audio)
    weights = np.exp(logits - logits.max())
    return weights / weights.sum()


def positions(vectors: np.ndarray, sounding: np.ndarray) -> tuple:
    """(positions [n, 3] in the unit cube, share of the variance on each
    axis): the three main directions in which the embeddings of the track
    vary, each scaled to fill 0..1, held where nothing sounds."""
    if sounding.sum() < 4:
        return np.full((len(vectors), 3), 0.5), np.zeros(3)
    axes, share = principal_axes(vectors[sounding])
    projected = (vectors - vectors[sounding].mean(axis=0)) @ axes.T
    reach = np.percentile(np.abs(projected[sounding]), 99.0, axis=0)
    reach = np.maximum(reach, reach[0] / 4.0)
    out = np.clip(0.5 + projected / np.maximum(2.0 * reach, 1e-9), 0.0, 1.0)
    for k in range(3):
        out[:, k] = hold(out[:, k], sounding)
    return out, share


# ------------------------------------------------------------------- analysers

def _installed() -> bool:
    import importlib.util
    return all(importlib.util.find_spec(m) is not None for m in ("transformers", "torch"))


class ClapEmbedding(Analyser):
    """Embeddings of the audio, one every `hop` seconds. Not written to the file."""
    name = "embedding.clap"
    version = "1"
    provides = "embedding"
    requires = ("features",)
    model = CHECKPOINT
    defaults = {"checkpoint": CHECKPOINT, "hop": 2.0}

    def available(self) -> bool:
        return _installed()

    def run(self, ctx):
        p = ctx._params
        step = max(1, int(round(float(p["hop"]) / ctx.period)))
        centres = np.arange(0, ctx.frames, step) * ctx.period
        vectors, window = embed_audio(p["checkpoint"], ctx.mono, ctx.sr, centres)
        _, loud = ctx.component("mix.loudness")
        half = int(round(window / 2 / ctx.period))
        sounding = np.array([(loud[max(0, int(c / ctx.period) - half):int(c / ctx.period) + half + 1]
                              > SILENT).mean() for c in centres])
        return [ContinuousTrack(
                    "embedding.clap", ctx.period * step,
                    [Component("embedding.clap", "", dimension=vectors.shape[1], live="no", window=window,
                               alignment="centred")], vectors, export=False),
                ContinuousTrack.from_signals("embedding.sounding", ctx.period * step, [
                    (Component("embedding.sounding", "", range=[0.0, 1.0], live="no"), sounding)],
                    export=False),
                Metadata("embedding", {"checkpoint": p["checkpoint"], "window": window}, export=False)]


class ClapSemantics(Analyser):
    name = "semantic.clap"
    version = "1"
    provides = "semantic"
    requires = ("embedding",)
    model = CHECKPOINT
    defaults = {"sharpness": SHARPNESS}

    def available(self) -> bool:
        return _installed()

    def params(self, ctx):
        merged = super().params(ctx)
        merged["axes"] = read_axes(ctx.config.semantic.get("axes"))
        merged["tags"] = read_tags(ctx.config.semantic.get("tags"))
        return merged

    def run(self, ctx):
        p = ctx._params
        track, vectors = ctx.component("embedding.clap")
        _, share = ctx.component("embedding.sounding")
        info = next(t.values for t in ctx.tracks("embedding") if isinstance(t, Metadata))
        checkpoint, window = info["checkpoint"], info["window"]
        sounding = share >= 0.05
        described = {"model": checkpoint, "window": window, "axes": {}, "tags": {}}

        signals = []
        names = list(p["axes"])
        if names:
            texts = embed_text(checkpoint, [t for name in names for t in p["axes"][name]])
            for k, name in enumerate(names):
                values = np.where(sounding, axis_values(vectors, texts[2 * k], texts[2 * k + 1],
                                                        float(p["sharpness"])), 0.0)
                signals.append((Component(f"mood.axis.{name}", "", range=[-1.0, 1.0], live="no",
                                          window=window, alignment="centred"), values))
                described["axes"][name] = {
                    "negative": p["axes"][name][0], "positive": p["axes"][name][1],
                    "mean": round(float(values[sounding].mean()) if sounding.any() else 0.0, 3)}
        tracks = []
        if signals:
            tracks.append(ContinuousTrack.from_signals("mood.axes", track.period, signals))

        where, variance = positions(vectors, sounding)
        tracks.append(ContinuousTrack(
            "semantic.position", track.period,
            [Component("semantic.position", "", "uint16", range=[0.0, 1.0], dimension=3, live="no",
                       window=window, alignment="centred")], where))
        described["explained"] = [round(float(x), 3) for x in variance]

        if sounding.any() and p["tags"]:
            whole = vectors[sounding].mean(axis=0)
            whole = whole / max(float(np.linalg.norm(whole)), 1e-9)
            scale = logit_scale(checkpoint)
            for group, tags in p["tags"].items():
                template = TEMPLATES.get(group, "{}")
                scores = tag_scores(whole, embed_text(checkpoint, [template.format(t) for t in tags]), scale)
                best = np.argsort(-scores)[:TOP]
                described["tags"][group] = [[tags[int(i)], round(float(scores[i]), 3)] for i in best]
        tracks.append(Metadata("semantic", {"semantic": described}))
        return tracks
