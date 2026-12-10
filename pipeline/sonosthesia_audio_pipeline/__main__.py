"""Command line: sonosthesia-audio <analyse|bake|inspect|export|recipes|check|conformance>."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

from . import __version__
from .audio import AUDIO_EXTENSIONS


def _audio_files(paths, recursive=False) -> list:
    """Audio files named directly, or found in folders. Supplied stem files
    (`<Track> STEMS <NAME>.<ext>`) are inputs of their track, not tracks."""
    found = []
    for p in map(Path, paths):
        if p.is_dir():
            walker = p.rglob("*") if recursive else p.glob("*")
            found += sorted(f for f in walker
                            if f.suffix.lower() in AUDIO_EXTENSIONS and " STEMS " not in f.stem)
        elif p.is_file():
            found.append(p)
        else:
            print(f"not found: {p}", file=sys.stderr)
    return found


def _output_path(audio: Path, output, count: int) -> Path:
    if output is None:
        return audio.with_suffix(".xas")
    output = Path(output)
    if output.suffix.lower() == ".xas" and count == 1:
        return output
    output.mkdir(parents=True, exist_ok=True)
    return output / (audio.stem + ".xas")


def _context(args, audio, cache_only: bool = False):
    """Configuration and analysis (from the cache where possible) of one file."""
    from . import analysers  # noqa: F401  (registers the built-in analysers)
    from . import config as config_mod
    from .cache import ArtifactCache
    from .registry import Context, run_analysers

    cfg = config_mod.load(
        audio, profile=args.profile, licence=args.licence, stems=args.stems,
        model=args.model, start=args.start, duration=args.duration, score=args.score,
        corrections=args.corrections, recipes=args.recipes, responses=args.responses,
        cache_only=cache_only, verbose=not args.quiet, project=args.project)
    ctx = Context(audio, cfg, ArtifactCache(args.cache, enabled=not args.no_cache))
    return run_analysers(ctx)


def _run(args, cache_only: bool) -> int:
    from . import bake
    from .registry import AnalysisError

    files = _audio_files(args.paths, args.recursive)
    if not files:
        print("no audio files", file=sys.stderr)
        return 2
    failures = 0
    for audio in files:
        started = time.time()
        print(f"{audio.name}")
        try:
            ctx = _context(args, audio, cache_only)
            out = _output_path(audio, args.output, len(files))
            result = bake.write(ctx, out)
            print(f"  -> {out}  {result['bytes'] / 1024:.0f} KiB, {result['streams']} streams, "
                  f"{time.time() - started:.1f} s")
        except AnalysisError as exc:
            failures += 1
            print(f"  failed: {exc}", file=sys.stderr)
    return 1 if failures else 0


def _corrections(args) -> int:
    """Write the estimated metre map as a draft corrections file to edit."""
    from . import bake
    from .config import corrections_path

    for audio in _audio_files(args.paths, args.recursive):
        target = Path(args.output) if args.output else corrections_path(audio)
        if target.is_dir():
            target = target / corrections_path(audio).name
        if target.exists() and not args.force:
            print(f"{target} exists; use --force to overwrite", file=sys.stderr)
            return 1
        ctx = _context(args, audio)
        m = bake.metre_of(ctx)
        lines = [f"# Corrections for {audio.name}. Draft written from the analysis: edit what is",
                 "# wrong, delete what is right. Bars are numbered from 1.", ""]
        if m is None:
            lines += ["# No metre map was found. State the tempo to get one:", "# [tempo]",
                      "# pulse_bpm = 120", "# first_downbeat = 0.0", ""]
        else:
            inside = m.pulses[(m.pulses >= 0) & (m.pulses <= ctx.duration)]
            bpm = 60.0 / float(np.median(np.diff(inside)))
            first = float(m.bar_times()[int(np.argmax(m.bar_numbers >= 1))])
            lines += ["[tempo]",
                      f"# pulse_bpm = {bpm:.2f}          # pulses per minute, as found",
                      f"# first_downbeat = {max(first, 0.0):.3f}   # seconds; bar 1 was put here",
                      "# scale = 0.5               # if the pulse was found at double speed",
                      "# downbeat_shift = 1        # if bars start one pulse later", ""]
            # runs of equal bars, from bar 1
            runs, unit = [], m.unit or 4
            for b in range(m.bars):
                number = int(m.bar_numbers[b])
                if number < 1:
                    continue
                num, den = m.signatures[b]
                text = f"{num}/{den or unit}"
                if not runs or runs[-1][1] != text:
                    runs.append((number, text))
            for number, text in runs:
                lines += ["[[meter]]", f"from_bar = {number}", f'pattern = "{text}"', ""]
            lines += ["# [[anchor]]               # pin a bar to a time", "# bar = 33",
                      "# time = 71.482", ""]
            sections = ctx.events("structure.sections")
            if sections is not None and len(sections):
                lines += ["# Sections as found. Sections listed here replace the estimate: move a",
                          "# start, rename, delete to merge. The same label means the same material.", ""]
                for bar, label in zip(sections.attributes["bar"], sections.label):
                    lines += ["[[section]]", f"start_bar = {max(int(bar), 1)}",
                              f'label = "{sections.labels[int(label)]}"', ""]
            lines += ["# [[cue]]                  # an event of your own, at a bar or a time",
                      '# name = "lights_out"', "# bar = 49", ""]
        harmony = ctx.metadata().get("harmony")
        if harmony:
            lines += ["[harmony]",
                      f'# key = "{harmony["key"]}"          # as found; the next best guess was '
                      f'{harmony["alternative"]}', ""]
        target.write_text("\n".join(lines), encoding="utf-8")
        print(f"wrote {target}")
    return 0


def _audition(args) -> int:
    """Mix clicks on the pulses, beats and downbeats over the audio, to
    check a metre map by ear."""
    import soundfile as sf

    from . import bake

    for audio in _audio_files(args.paths, args.recursive):
        ctx = _context(args, audio)
        m = bake.metre_of(ctx)
        if m is None:
            print(f"{audio.name}: no metre map", file=sys.stderr)
            continue
        sr = ctx.sr
        y = ctx.audio.copy() * 0.7
        weights = m.pulse_weights()

        def click(freq, gain):
            t = np.arange(int(0.03 * sr)) / sr
            return (gain * np.sin(2 * np.pi * freq * t) * np.exp(-t / 0.006)).astype(np.float32)

        sounds = {1: click(1500, 0.25), 2: click(1500, 0.4), 3: click(2500, 0.7)}
        for time, weight in zip(m.pulses, weights):
            i = int(round(time * sr))
            if 0 <= i < y.shape[1]:
                snd = sounds[int(weight)]
                n = min(len(snd), y.shape[1] - i)
                y[:, i:i + n] += snd[:n]
        out = Path(args.output) if args.output else audio.with_name(audio.stem + ".audition.wav")
        if out.is_dir():
            out = out / (audio.stem + ".audition.wav")
        out.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(out), np.clip(y, -1, 1).T, sr, subtype="PCM_16")
        print(f"wrote {out}")
    return 0


def _inspect(args) -> int:
    from .xas import XasContainer

    for path in args.paths:
        xas = XasContainer(path)
        d = xas.descriptor
        if args.json:
            print(json.dumps(d, indent=2))
            continue
        tool = d.get("tool", {})
        print(f"{path}")
        print(f"  XAS {xas.major}.{xas.minor}  {xas.duration:.2f} s  {xas.sample_rate} Hz  "
              f"{len(xas.streams)} streams  {xas.chunk_count} chunks  "
              f"{xas.path.stat().st_size / 1024:.0f} KiB")
        print(f"  tool {tool.get('name')} {tool.get('version')}  profile {d.get('profile')}  "
              f"licence mode {d.get('licenceMode')}")
        stems = d.get("stems", {})
        if stems:
            print(f"  stems {stems.get('mode')} {stems.get('names')}")
        meta = d.get("metadata", {})
        if meta.get("metre", {}).get("source", "none") != "none":
            mt = meta["metre"]
            print(f"  metre {mt['main']} ({mt['source']})  {mt['tempo']} pulses/min  "
                  f"{mt['bars']} bars  {mt['regions']} tempo region(s)"
                  f"{'' if len(mt['metres']) < 2 else '  ' + str(mt['metres'])}")
        if "structure" in meta:
            st = meta["structure"]
            print(f"  structure {st['form']} ({st['source']})  {st['phrases']} phrases  "
                  f"{st['drops']} drop(s)  {st['builds']} build(s)")
        if "harmony" in meta:
            hm = meta["harmony"]
            print(f"  harmony {hm['key']} ({hm['source']}, or {hm['alternative']})  "
                  f"{hm['chords']} chord(s)  clarity {hm['clarity']:.2f}  tuning {hm['tuning']:+.2f}")
        if "mood" in meta:
            md = meta["mood"]
            print(f"  mood arousal {md['arousal']:+.2f}"
                  + (f"  valence {md['valence']:+.2f}" if "valence" in md else ""))
        if "semantic" in meta:
            sm = meta["semantic"]
            print("  semantic " + "  ".join(f"{k} {v['mean']:+.2f}" for k, v in sm["axes"].items()))
            for group, best in sm["tags"].items():
                print(f"    {group}: " + ", ".join(f"{tag} {share:.0%}" for tag, share in best))
        if "lyrics" in meta:
            ly = meta["lyrics"]
            print(f"  lyrics {ly['lines']} line(s), {ly['words']} timed word(s) ({ly['source']})")
        if "alignment" in meta:
            al = meta["alignment"]
            print(f"  score alignment: {al['level']}"
                  + (f"  matched {al['matched']:.0%}  residual {al['residual'] * 1000:.1f} ms"
                     f"  unaligned spans {al.get('unaligned', [])}" if "matched" in al else
                     f"  {al.get('reason', '')}"))
        for a in d.get("analysers", []):
            model = f"  model {a['model']}" if a.get("model") else ""
            print(f"  analyser {a['capability']:<12} {a['name']} v{a['version']} [{a['licence']}]{model}")
        for s in d["streams"]:
            if s["kind"] == "continuous":
                comps = s["components"]
                print(f"  ~ {s['name']:<28} {len(comps)} components, "
                      f"{s['frameSize']} B/frame, period {s['periodTicks']} ticks")
                if args.verbose:
                    for c in comps:
                        extra = " baked" if c.get("baked") else ""
                        print(f"      {c['name']:<34} {c.get('codec', 'float32'):<8}"
                              f"{c.get('unit', ''):<12} range {c.get('range')}{extra}")
            else:
                print(f"  : {s['name']:<28} {s.get('count', '?')} {s.get('semantics', 'point')} events"
                      f"  channels {s.get('channels')}")
                if args.verbose:
                    if s.get("labels"):
                        print(f"      labels {s['labels']}")
                    print(f"      attributes {s.get('attributes', [])}")
    return 0


def _export(args) -> int:
    """Dump an XAS file to JSON (events and descriptor) plus CSV files for
    continuous streams."""
    import numpy as np

    from .tracks import ContinuousTrack
    from .xas import XasContainer

    xas = XasContainer(args.path)
    out = Path(args.output) if args.output else Path(args.path).with_suffix("")
    out.mkdir(parents=True, exist_ok=True)
    events = {}
    for t in xas.tracks():
        if isinstance(t, ContinuousTrack):
            header = ",".join(["time"] + [c.name for c in t.components for _ in range(c.dimension)])
            data = np.column_stack([t.times, t.values])
            np.savetxt(out / f"{t.name}.csv", data, delimiter=",", header=header, comments="",
                       fmt="%.6g")
        else:
            labels = t.labels
            events[t.name] = [
                {"start": round(float(t.start[i]), 6), "duration": round(float(t.duration[i]), 6),
                 "channel": t.channels[int(t.channel[i])] if t.channels else int(t.channel[i]),
                 **({"label": labels[int(t.label[i])]} if labels else {}),
                 **{k: round(float(v[i]), 6) for k, v in t.attributes.items()}}
                for i in range(len(t.start))]
    with open(out / "events.json", "w", encoding="utf-8") as f:
        json.dump({"descriptor": xas.descriptor, "events": events}, f, indent=1)
    print(f"exported to {out}")
    return 0


def _recipes(args) -> int:
    from . import recipes

    stems = [s for s in args.stems.split(",") if s]
    print(recipes.to_toml(recipes.preset(args.preset, stems)))
    return 0


def _check(args) -> int:
    """Report what is installed and which analysers each licence mode uses.
    With --licence commercial and files: fail if a file was made with
    anything not permissive."""
    from . import analysers  # noqa: F401
    from . import registry
    from .analysers import separation
    from .xas import XasContainer

    if args.paths:
        bad = 0
        for path in args.paths:
            d = XasContainer(path).descriptor
            used = [a for a in d.get("analysers", []) if a.get("licence") != registry.PERMISSIVE]
            stems = d.get("stems", {})
            if stems.get("licence") not in (None, registry.PERMISSIVE):
                used.append({"name": f"separation {stems.get('model')}", "licence": stems["licence"]})
            if used:
                bad += 1
                listing = ", ".join(f"{a['name']} [{a['licence']}]" for a in used)
                print(f"{path}: NOT commercial-safe: {listing}")
            else:
                print(f"{path}: commercial-safe (mode {d.get('licenceMode')})")
        return 1 if bad and args.licence == registry.COMMERCIAL else 0

    registry._load_plugins()
    print(f"sonosthesia_audio_pipeline {__version__}")
    print(f"separation (demucs): {'available' if separation.demucs_available() else 'not installed'}")
    for mode in (registry.COMMERCIAL, registry.ANY):
        print(f"licence mode '{mode}':")
        cfg = registry.Config(licence=mode, profile="full")
        for cap in registry.capability_order():
            names = []
            for a in registry.candidates(cap, cfg):
                state = "" if a.available() else " (not installed)"
                names.append(f"{a.name} [{a.licence}]{state}")
            print(f"  {cap:<14} {', '.join(names) if names else '-'}")
    return 0


def _conformance(args) -> int:
    """Write the conformance fixture and the reference reader's results."""
    import subprocess

    from . import conformance

    commit = args.commit
    if commit is None:
        try:
            commit = subprocess.run(
                ["git", "rev-parse", "--short", "HEAD"], cwd=Path(__file__).parent,
                capture_output=True, text=True, check=True).stdout.strip() or "unknown"
        except (OSError, subprocess.CalledProcessError):
            commit = "unknown"
    result = conformance.write(args.output, commit)
    print(f"{result['xas']}: {result['bytes']} bytes, {result['streams']} streams")
    print(f"{result['expected']}: {result['cases']} cases (pipeline commit {commit})")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="sonosthesia-audio",
        description="Musical analysis of audio files, baked to XAS v2 for real-time control.")
    parser.add_argument("--version", action="version", version=__version__)
    sub = parser.add_subparsers(dest="command")

    def common(p):
        p.add_argument("paths", nargs="+", help="audio files or folders")
        p.add_argument("-o", "--output", help="output .xas file or folder (default: beside the audio)")
        p.add_argument("-r", "--recursive", action="store_true")
        p.add_argument("--profile", choices=["fast", "standard", "full"])
        p.add_argument("--licence", "--license", choices=["commercial", "any"],
                       help="commercial (default): permissively licensed analysers only; "
                            "any: allow every installed analyser")
        p.add_argument("--stems", choices=["auto", "supplied", "demucs", "none"])
        p.add_argument("--model", help="separation model (default htdemucs)")
        p.add_argument("--score", help="MIDI file of the track")
        p.add_argument("--corrections", help="corrections file (default <Track>.xan.toml)")
        p.add_argument("--responses", help="preset of baked responses, e.g. standard")
        p.add_argument("--recipes", help="TOML file of baked response recipes")
        p.add_argument("--project", help="project file (default: sonosthesia.toml found upwards)")
        p.add_argument("--start", type=float, default=0.0, help="seconds")
        p.add_argument("--duration", type=float, default=None, help="seconds")
        p.add_argument("--cache", help="cache folder")
        p.add_argument("--no-cache", action="store_true")
        p.add_argument("-q", "--quiet", action="store_true")

    common(sub.add_parser("analyse", aliases=["analyze"],
                          help="analyse audio and write XAS files"))
    common(sub.add_parser("bake", help="rewrite XAS files from cached analysis "
                                       "(after editing corrections or recipes)"))

    p = sub.add_parser("corrections", help="write the estimated metre map as a draft "
                                           "<Track>.xan.toml to edit")
    common(p)
    p.add_argument("--force", action="store_true", help="overwrite an existing file")
    common(sub.add_parser("audition", help="write the audio with clicks on pulses, beats "
                                           "and downbeats, to check the metre by ear"))

    p = sub.add_parser("inspect", help="describe XAS files")
    p.add_argument("paths", nargs="+")
    p.add_argument("-v", "--verbose", action="store_true")
    p.add_argument("--json", action="store_true", help="print the descriptor")

    p = sub.add_parser("export", help="dump an XAS file to CSV and JSON")
    p.add_argument("path")
    p.add_argument("-o", "--output")

    p = sub.add_parser("recipes", help="print a preset of baked responses as editable TOML")
    p.add_argument("--preset", default="standard")
    p.add_argument("--stems", default="drums,bass,other,vocals")

    p = sub.add_parser("conformance", help="write the fixture and expected values that "
                                           "readers of XAS v2 are tested against")
    p.add_argument("-o", "--output", default=".", help="folder to write into")
    p.add_argument("--commit", help="pipeline commit recorded in the fixture "
                                    "(default: asked from git)")

    p = sub.add_parser("check", help="list analysers and licences, or verify files")
    p.add_argument("paths", nargs="*", help="XAS files to verify")
    p.add_argument("--licence", "--license", choices=["commercial", "any"])
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    if args.command in ("analyse", "analyze"):
        return _run(args, cache_only=False)
    if args.command == "bake":
        return _run(args, cache_only=True)
    if args.command == "corrections":
        return _corrections(args)
    if args.command == "audition":
        return _audition(args)
    if args.command == "inspect":
        return _inspect(args)
    if args.command == "export":
        return _export(args)
    if args.command == "recipes":
        return _recipes(args)
    if args.command == "check":
        return _check(args)
    if args.command == "conformance":
        return _conformance(args)
    build_parser().print_help()
    return 2


if __name__ == "__main__":
    sys.exit(main())
