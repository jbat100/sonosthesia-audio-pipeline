"""The file summary of the overview page, from the descriptor.

The metadata lines are worded as `sonosthesia-audio inspect` words them,
so the two can be read side by side.
"""
from __future__ import annotations

import json

from .document import CONTINUOUS, XasData


def header(xas: XasData) -> list:
    """(label, value) pairs for the file itself."""
    container = xas.reader.container
    d = xas.descriptor
    tool = d.get("tool") or {}
    stems = d.get("stems") or {}
    rows = [
        ("File", xas.path.name),
        ("Format", f"XAS {container.major}.{container.minor}"),
        ("Duration", f"{xas.duration:.2f} s"),
        ("Sample rate", f"{xas.sample_rate} Hz"),
        ("Streams", f"{len(container.streams)} in {container.chunk_count} chunks, "
                    f"{xas.size / 1024:.0f} KiB"),
        ("Tool", f"{tool.get('name')} {tool.get('version')}"),
        ("Profile", str(d.get("profile"))),
        ("Licence mode", str(d.get("licenceMode"))),
    ]
    if stems:
        model = f", {stems['model']}" if stems.get("model") else ""
        rows.append(("Stems", f"{stems.get('mode')}{model}: {', '.join(stems.get('names') or [])}"))
    source = xas.source
    if source.get("file"):
        part = ""
        if source.get("start") or source.get("duration"):
            part = f" from {source.get('start') or 0:g} s"
            if source.get("duration"):
                part += f" for {source['duration']:g} s"
        rows.append(("Audio analysed", f"{source['file']}{part}"))
    return rows


def _metre(mt):
    if mt.get("source", "none") == "none":
        return None
    return (f"{mt['main']} ({mt['source']})  {mt['tempo']} pulses/min  "
            f"{mt['bars']} bars  {mt['regions']} tempo region(s)"
            f"{'' if len(mt['metres']) < 2 else '  ' + str(mt['metres'])}")


def _structure(st):
    return (f"{st['form']} ({st['source']})  {st['phrases']} phrases  "
            f"{st['drops']} drop(s)  {st['builds']} build(s)")


def _harmony(hm):
    return (f"{hm['key']} ({hm['source']}, or {hm['alternative']})  "
            f"{hm['chords']} chord(s)  clarity {hm['clarity']:.2f}  tuning {hm['tuning']:+.2f}")


def _mood(md):
    return f"arousal {md['arousal']:+.2f}" + (f"  valence {md['valence']:+.2f}" if "valence" in md else "")


def _semantic(sm):
    text = "  ".join(f"{k} {v['mean']:+.2f}" for k, v in sm["axes"].items())
    for group, best in (sm.get("tags") or {}).items():
        text += f"\n{group}: " + ", ".join(f"{tag} {share:.0%}" for tag, share in best)
    return text


def _lyrics(ly):
    return f"{ly['lines']} line(s), {ly['words']} timed word(s) ({ly['source']})"


def _alignment(al):
    if "matched" in al:
        return (f"{al['level']}  matched {al['matched']:.0%}  residual {al['residual'] * 1000:.1f} ms"
                f"  unaligned spans {al.get('unaligned', [])}")
    return f"{al['level']}  {al.get('reason', '')}"


_WORDED = {"metre": _metre, "structure": _structure, "harmony": _harmony, "mood": _mood,
           "semantic": _semantic, "lyrics": _lyrics, "alignment": _alignment}


def _plain(value) -> str:
    text = json.dumps(value, ensure_ascii=False)
    return text if len(text) <= 400 else text[:397] + "..."


def metadata(xas: XasData) -> list:
    """(key, text) for each metadata entry. The entries `inspect` prints
    come first, worded as it words them; the others follow as they are."""
    meta = xas.metadata
    rows = []
    for key, wording in _WORDED.items():
        if key not in meta:
            continue
        try:
            text = wording(meta[key])
        except (KeyError, TypeError, ValueError, AttributeError):
            text = _plain(meta[key])        # written by something else: show what is there
        if text:
            rows.append((key, text))
    for key, value in meta.items():
        if key not in _WORDED:
            rows.append((key, _plain(value)))
    return rows


def inspect_line(key: str, text: str) -> str:
    """The line `inspect` prints for a metadata entry, without its indent."""
    first = text.split("\n")[0]
    return f"score alignment: {first}" if key == "alignment" else f"{key} {first}"


def analysers(xas: XasData) -> list:
    """Rows (capability, name, version, licence, model)."""
    return [(str(a.get("capability", "")), str(a.get("name", "")), f"v{a.get('version', '')}",
             str(a.get("licence", "")), str(a.get("model") or ""))
            for a in xas.descriptor.get("analysers") or []]


def streams(xas: XasData) -> list:
    """Rows (name, kind, count or period, size, source)."""
    container = xas.reader.container
    rate = xas.sample_rate
    rows = []
    for s in xas.descriptor["streams"]:
        size = sum(entry[3] for entry in container.index.get(s["id"], []))
        if s["kind"] == CONTINUOUS:
            period = s["periodTicks"] / rate
            what = (f"{len(s['components'])} component(s), a frame every "
                    f"{s['periodTicks']} ticks ({period * 1000:.1f} ms)")
            kind = "continuous"
        else:
            kind = s.get("semantics", "point")
            what = f"{s.get('count', '?')} {'segments' if kind == 'segment' else 'events'}"
            if s.get("channels"):
                what += f", channels {', '.join(s['channels'])}"
        rows.append((s["name"], kind, what, f"{size / 1024:.1f} KiB", s.get("source", "")))
    return rows
