"""Layer 5: lyrics, as lines and words on the time of the audio.

From a lyrics file with times (`<Track>.lrc` beside the audio) when there
is one: the lines, and the words if the file times them. Otherwise, in the
`full` profile and with a vocal stem, from speech recognition (Whisper,
through `transformers`) on that stem. Recognition of singing is far from
exact: expect wrong and missing words, and check before showing them."""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np

from ..registry import Analyser, AnalysisError
from ..tracks import EventTrack, Metadata, SEGMENT

CHECKPOINT = "openai/whisper-small"
VOCAL = ("voc", "vox", "sing")          # in the name of a stem that is a voice
PAUSE = 0.7             # seconds of silence between words that start a new line
MOST = 12               # words in a line at most
LINE_CAP = 10.0         # seconds a line of a lyrics file lasts at most
WORD_CAP = 2.0          # seconds a timed word of a lyrics file lasts at most
QUIET = 35.0            # dB under the loud passages of the stem at which it counts as silent

_TAG = re.compile(r"\[(\d+):(\d+(?:[.:]\d+)?)\]")
_WORD = re.compile(r"<(\d+):(\d+(?:[.:]\d+)?)>")
_OFFSET = re.compile(r"\[offset:\s*([+-]?\d+)\s*\]", re.IGNORECASE)


def _seconds(minutes: str, seconds: str) -> float:
    return 60.0 * int(minutes) + float(seconds.replace(":", "."))


def parse_lrc(text: str, duration: float = float("inf")):
    """(lines, words) of a lyrics file in LRC form.

    lines: [(start, end, text)] sorted by start. A line ends where the next
    starts (a time with no text only ends the line before it), after
    LINE_CAP seconds at most.
    words: [(start, end, text, line index)] for lines whose words are timed
    (`<mm:ss.xx>word`, the enhanced form); empty otherwise.
    `[offset:ms]` shifts every time: positive makes the lyrics earlier."""
    shift = 0.0
    found = _OFFSET.search(text)
    if found:
        shift = -int(found.group(1)) / 1000.0
    entries = []                                    # (time, raw text)
    for raw in text.splitlines():
        rest, times = raw.strip(), []
        while True:                                 # a line may open with several times
            tag = _TAG.match(rest)
            if not tag:
                break
            times.append(_seconds(*tag.groups()) + shift)
            rest = rest[tag.end():].lstrip()
        entries += [(at, rest) for at in times]
    entries.sort(key=lambda e: e[0])
    lines, words = [], []
    for k, (start, body) in enumerate(entries):
        plain = _WORD.sub("", body).strip()
        if not plain or start >= duration:
            continue
        following = entries[k + 1][0] if k + 1 < len(entries) else start + LINE_CAP
        end = min(max(following, start), start + LINE_CAP, duration)
        marks = list(_WORD.finditer(body))
        if marks:
            timed = []
            for m, after in zip(marks, marks[1:] + [None]):
                word = body[m.end():after.start() if after else len(body)].strip()
                if word:
                    timed.append((_seconds(*m.groups()) + shift, word))
            for j, (at, word) in enumerate(timed):
                until = timed[j + 1][0] if j + 1 < len(timed) else end
                words.append((at, min(max(until, at), at + WORD_CAP), word, len(lines)))
        lines.append((max(start, 0.0), end, " ".join(plain.split())))
    return lines, words


def split_lines(words: list, pause: float = PAUSE, most: int = MOST) -> list:
    """Line index of each word [(start, end, text)]: a new line after a word
    that ends a sentence, after a pause, and after `most` words."""
    out, line, count = [], 0, 0
    for k, (start, end, text) in enumerate(words):
        out.append(line)
        count += 1
        if k + 1 < len(words):
            gap = words[k + 1][0] - end
            if text.rstrip("\"')")[-1:] in ".?!" or gap > pause or count >= most:
                line, count = line + 1, 0
    return out


def trim_to_sound(start: float, end: float, sounding: np.ndarray, period: float):
    """(start, end) moved inwards to where the stem sounds between them, or
    None if it does not: recognition stretches a word over the silence
    beside it, and invents words in silence."""
    a, z = int(np.floor(start / period)), int(np.ceil(end / period))
    a, z = max(a, 0), min(max(z, a + 1), len(sounding))
    inside = np.flatnonzero(sounding[a:z])
    if len(inside) == 0:
        return None
    return float(max(start, (a + inside[0]) * period)), float(min(end, (a + inside[-1] + 1) * period))


def recognise(checkpoint: str, y: np.ndarray, sr: int, language: str = "") -> list:
    """[(start, end, text)] of the words heard in a signal."""
    from scipy import signal as sps
    from transformers import pipeline
    try:
        asr = pipeline("automatic-speech-recognition", model=checkpoint)
    except Exception as exc:
        raise AnalysisError(f"cannot load the model {checkpoint!r} ({exc}); it is downloaded on "
                            "first use, or give a local folder as `checkpoint`") from exc
    rate = 16000
    y = sps.resample_poly(y, rate, sr).astype(np.float32) if sr != rate else y.astype(np.float32)
    extra = {"generate_kwargs": {"language": language}} if language else {}
    result = asr({"raw": y, "sampling_rate": rate}, return_timestamps="word", chunk_length_s=30, **extra)
    out = []
    for chunk in result.get("chunks", []):
        start, end = chunk.get("timestamp") or (None, None)
        text = (chunk.get("text") or "").strip()
        if start is None or not text:
            continue
        out.append((float(start), float(end if end is not None else start), text))
    return out


def supplied_file(ctx):
    """Path of the lyrics file of this track, or None."""
    named = (ctx.config.corrections.get("lyrics") or {}).get("file")
    path = ctx.path.parent / named if named else ctx.path.with_suffix(".lrc")
    if named and not Path(path).is_file():
        raise AnalysisError(f"lyrics file {path} not found")
    return Path(path) if Path(path).is_file() else None


def _events(name: str, items: list, attributes: dict, source: str) -> EventTrack:
    """A segment stream of (start, end, text) with the texts as labels."""
    texts = sorted({text for _, _, text in items})
    index = {text: k for k, text in enumerate(texts)}
    return EventTrack(name, [s for s, _, _ in items], [max(e - s, 0.0) for s, e, _ in items],
                      label=[index[text] for _, _, text in items], attributes=attributes,
                      labels=texts, semantics=SEGMENT, source=source, live="no")


class Lyrics(Analyser):
    name = "lyrics.words"
    version = "1"
    provides = "lyrics"
    requires = ("features",)
    uses_stems = True
    model = CHECKPOINT
    defaults = {"checkpoint": CHECKPOINT, "language": "", "pause": PAUSE}

    def params(self, ctx):
        merged = super().params(ctx)
        given = ctx.config.corrections.get("lyrics") or {}
        if given.get("language"):
            merged["language"] = str(given["language"])
        path = supplied_file(ctx)
        merged["supplied"] = path.read_text(encoding="utf-8-sig", errors="replace") if path else ""
        merged["recognise"] = ctx.config.profile == "full"
        return merged

    def run(self, ctx):
        p = ctx._params
        if p["supplied"]:
            lines, words = parse_lrc(p["supplied"], ctx.duration)
            if not lines:
                raise AnalysisError("the lyrics file has no line with a time, like [00:12.50]words")
            line_of = [k for _, _, _, k in words]
            words = [(s, e, text) for s, e, text, _ in words]
            source, described = "supplied", {"source": "supplied"}
        else:
            import importlib.util
            stems = [s for s in ctx.stem_names if any(k in s.lower() for k in VOCAL)]
            if not (p["recognise"] and stems and importlib.util.find_spec("transformers")):
                return []
            stem = stems[0]
            _, loud = ctx.component(f"{stem}.loudness")
            sounding = loud > max(float(np.percentile(loud, 95.0)) - QUIET, -60.0)
            if sounding.mean() < 0.01:
                return []
            words = []
            for start, end, text in recognise(p["checkpoint"], ctx.stems[stem], ctx.sr, p["language"]):
                kept = trim_to_sound(start, end, sounding, ctx.period)
                if kept is not None:
                    words.append((kept[0], kept[1], text))
            if not words:
                return []
            line_of = split_lines(words, float(p["pause"]))
            lines = []
            for k in range(line_of[-1] + 1):
                own = [w for w, line in zip(words, line_of) if line == k]
                lines.append((own[0][0], own[-1][1], " ".join(text for _, _, text in own)))
            source = "estimated"
            described = {"source": "recognised", "model": p["checkpoint"], "stem": stem,
                         "language": p["language"] or "detected"}

        counts = np.bincount(np.asarray(line_of, dtype=np.int64), minlength=len(lines)) if words \
            else np.zeros(len(lines))
        tracks = [_events("vocals.lines", lines, {"index": np.arange(len(lines)), "words": counts}, source)]
        if words:
            in_line, seen = [], {}
            for line in line_of:
                in_line.append(seen.get(line, 0))
                seen[line] = in_line[-1] + 1
            tracks.append(_events("vocals.words", words, {"line": line_of, "index": in_line}, source))
        described.update({"lines": len(lines), "words": len(words),
                          "text": "\n".join(text for _, _, text in lines)})
        tracks.append(Metadata("lyrics", {"lyrics": described}))
        return tracks
