# AGENTS.md

What an agent needs to know before changing this repository. The
[README](README.md) says what is where, and
[pipeline/README.md](pipeline/README.md) what the tool does and how to
use it; this file says what is easy to get wrong.

## What this is

A repository of several tools in several languages around one file
format, one folder per toolchain (reorganised on 2026-12-10).

`sonosthesia_audio_pipeline`, in `pipeline/`, analyses a music file and
writes an `.xas` file of signals and events, which a real-time engine
reads alongside the audio. The command is `sonosthesia-audio`
(`analyse`, `bake`, `inspect`, `export`, `audition`, `corrections`,
`recipes`, `check`, `conformance`).

`sonosthesia_audio_viewer`, in `viewer/python/`, is a second package: a
desktop viewer that draws an `.xas` file against its audio and plays the
audio (`sonosthesia-audio-view`). It depends on the pipeline; the
pipeline does not depend on it. It is called the Qt viewer below.

`viewer/spec/` specifies what a viewer does without reference to a
language. `viewer/web/` (TypeScript) and `viewer/rust/` (Rust) are two
viewers planned from it, each with a `PLAN.md`; neither may need
Python. The web one has W0 to W8 done (measurements, reader and
model, drawing, the window, audio, the waveform and the spectrogram,
files and watching, export, performance; C15 waits for
`fixtures/export/`); the
Rust one is not started.

## Branches and state

| Branch | Holds |
| --- | --- |
| `dev` | Version 3 (`3.0.0.dev0`), which writes XAS version 2. Not on PyPI. Work happens here |
| `release/2.2` | Version 2.2, XAS version 1, published on PyPI. Fixes only |
| `main` | Last merged at 2.1.1 |

Not written yet: the resolution pyramid, and the export of a subset
of a file ([docs/Phase3.md](docs/Phase3.md), planned on 2026-12-10). The viewer of
[docs/Phase2.md](docs/Phase2.md) is built (version 0.1.0, not on PyPI);
what it still needs is checking by ear, listed at the top of that
document. It is too slow to move on a real track, which is why the web
and Rust viewers are planned; whether both are built is the owner's to
say ([viewer/spec/README.md](viewer/spec/README.md), open point 5). The
Unity reader for XAS version 2 lives
in another repository (`shader-ai-playground`, package
`com.sonosthesia.xas`) and is tested against the conformance fixture
(`conformance.py`, `sonosthesia-audio conformance`): after a change to the
reader operations or the format, regenerate the fixture there.

## Commands

Use the virtual environment at the repository root. Do not count on a
`python` on the PATH.

```
python -m venv .venv
.venv/Scripts/pip install -e "pipeline[all]"                      # .venv/bin/pip elsewhere
.venv/Scripts/python -m unittest discover -s pipeline/tests       # all tests
.venv/Scripts/python -m unittest discover -s pipeline/tests -p "test_[xo]*.py"   # quick: format and reader operations
.venv/Scripts/pip install -e viewer/python                        # the Qt viewer, once
.venv/Scripts/python -m unittest discover -s viewer/python/tests  # its tests, about a minute
.venv/Scripts/python fixtures/generate.py                         # the shared fixtures, all groups
```

Run them from the root. On Windows set `PYTHONIOENCODING=utf-8` for
`fixtures/generate.py`, which prints characters the console's code page
lacks.

The web and Rust viewers have their own commands, in their plans.
Node.js was installed on the owner's machine for the web viewer on
2026-12-10, with the owner's leave; Rust is not: ask before installing
it.

Tests are `unittest`; pytest is not installed. Tests that need a model
(Beat This!, CLAP, Whisper) skip themselves when the package or the
model is missing. A test must never download a model. The viewer's
tests need no audio device and no screen: the engine is tested by
calling its callback, and the window with `QT_QPA_PLATFORM=offscreen`.

## Layout

| Path | What |
| --- | --- |
| `pipeline/` | The pipeline package, with its `pyproject.toml`, README and tests |
| `pipeline/sonosthesia_audio_pipeline/__main__.py` | The command line |
| `…/registry.py` | Analyser contract, registry, licence modes, profiles, run context |
| `…/analysers/` | The analysers, registered in dependency order in `__init__.py` |
| `…/xas.py`, `tracks.py` | Writing and reading the XAS container; the track types |
| `…/reader.py`, `ops.py` | The reference reader and the reader operations |
| `…/bake.py`, `recipes.py` | Baked responses |
| `…/conformance.py` | The conformance fixture and expected values for readers in other languages (`schemas/xas2.md` section 8) |
| `…/cache.py` | The artifact cache |
| `pipeline/tests/synth.py` | Synthetic tracks with known ground truth, used by every test |
| `pipeline/playground/`, `pipeline/NOTES.md` | Old experiments and notes from version 1. Out of date; do not rely on them |
| `schemas/xas2.md` | The specification of XAS version 2. `xas1.md` is the released format |
| `docs/` | See [Documents](#documents) |
| `fixtures/` | Test data for implementations in any language, and `generate.py`, which makes it from the Python reference |
| `viewer/spec/` | The specification of the viewer, and `pages.json`, the page table as data |
| `viewer/python/` | The Qt viewer package, with its own `pyproject.toml`, README and tests |
| `viewer/python/sonosthesia_audio_viewer/*.py` | What needs no Qt: pairing, the loaded document, page layout, waveform levels, spectrogram, audio engine and clock, reload rules |
| `viewer/python/sonosthesia_audio_viewer/ui/` | The Qt side: window, transport, navigator, pages, lanes, panels |
| `viewer/python/tests/fixtures.py` | XAS files for the Qt viewer's tests, made by the pipeline from `pipeline/tests/synth.py` |
| `viewer/web/` | The web viewer: `PLAN.md` (its state and measurements), `src/`, `test/`, `scripts/` |
| `viewer/rust/` | The planned Rust viewer: a `PLAN.md`, a README and an ignore file |

Each toolchain folder has its own ignore file. The one at the root
covers only what sits at the root (`.venv/`, editor folders, what old
builds left there). The Python
template ignores `lib/` and `dist/` anywhere, which is why it must not
sit at the root over the web sources.

## Rules

**Format.** `schemas/xas2.md` is the contract with readers in other
languages. A change to what `xas.py` writes goes with a change to the
specification, to `reader.py` and to `pipeline/tests/test_xas.py`, in
one commit, and with the fixtures regenerated when a reader would see
the difference (`fixtures/README.md`).
Ticks are samples: `ticksPerSecond` is the sample rate and tick 0 is the
first sample analysed. Frames use `HOP = 512` and `N_FFT = 2048`
(`audio.py`).

**Facts, not responses.** A file stores what was measured, without
smoothing. Smoothing, envelopes and anticipation belong to the reader
(`ops.py`) or to a baked stream made from a recipe. Do not smooth inside
an analyser to make a signal look better.

**Analysers.** An analyser is a class with `name`, `version`,
`provides`, `requires`, `optional`, `licence` and `run()`, registered in
`analysers/__init__.py` with the profiles it belongs to.

- Raise `version` whenever the output of an analyser changes. The cache
  key is made of the name, the version, the parameters and the keys of
  what it depends on, so without a new version old results are served
  from the cache and the change seems to do nothing.
- Declare the `licence` class truthfully. The default mode,
  `commercial`, runs permissive analysers only, and each file records
  what produced it.

**Dependencies.** The base install is `numpy`, `scipy`, `librosa` and
`soundfile`, and stays that way. Anything heavier is an extra in
`pipeline/pyproject.toml`, imported inside the analyser that needs it, with
`available()` answering whether it is installed. Extras install
permissively licensed code and weights only.

**The Qt viewer.** It is a second package under `viewer/python/` with
its own `pyproject.toml` and its own version.

- Work on it changes nothing under `pipeline/` or `schemas/` and adds
  no dependency to `pipeline/pyproject.toml`. What
  it needs from the pipeline and does not find is recorded in
  `docs/Phase2.md` and worked around inside the viewer.
- It only reads. It writes no `.xas`, corrections or recipe file and
  runs no analyser. Phase 3 will make one exception, the subset of
  `docs/Phase3.md`, written through the pipeline's own function and
  never over the file on view; until that is built the rule stands as
  written.
- It reads XAS files through `reader.py` and decodes audio with
  `audio.load_audio`, never with a decoder of its own: sample `n` of
  what is played has to be tick `n` of the file.
- The audio callback (`engine.py`, `render`) only copies samples. It
  takes no lock, calls nothing of Qt, and allocates nothing beyond the
  fade ramps, which are built once per length.
- Modules outside `ui/` do not import Qt at module level, so their
  tests run without it.
- Only the lanes of the page on view are built. Curves, stems and the
  waveform cache their pixels (`CACHED` in `ui/items.py`), which is what
  keeps the playhead at display rate; a new item drawn under the
  playhead needs the same.

**The viewer specification.** `viewer/spec/` is the contract of the
web and Rust viewers, as `schemas/xas2.md` is that of readers.

- It names no language, library or toolkit. What is particular to one
  implementation goes in that implementation's `PLAN.md`.
- A change to it is made known to both plans: each has a *Spec changes*
  list in its section 10 for what the other one caused.
- `viewer/spec/pages.json` and everything under `fixtures/` are
  generated by `fixtures/generate.py`. Do not edit them by hand. The
  page table's source is `PAGES` in the Qt viewer's `layout.py` for as
  long as that viewer is kept.
- Do not regenerate fixtures to make a test pass, nor for nothing: the
  conformance file records the commit that made it and so differs after
  every commit (`fixtures/README.md`).
- The web and Rust viewers are tested against the files of `fixtures/`
  and never run Python, in a test or otherwise.
- The measurements and the state of each viewer are kept in its
  `PLAN.md`, in the change that produced them.

**Line endings.** Files are committed with mixed endings (about twenty
with CRLF, the rest with LF) and `.gitattributes` says nothing about
endings. Keep the
endings a file has; new files take LF. `git ls-files --eol` says what a
file has. After an edit, run `git diff --stat`: a one-line
change shown as a whole-file diff means the endings were rewritten, and
has to be undone.

**Audio files** (`.wav`, `.flac`, `.mp3`, `.ogg`, `.aif`, `.aiff`,
`.m4a`) are kept in Git LFS, by `.gitattributes` (since 2026-12-10).
A clone needs Git LFS installed (`git lfs install`, once per machine):
without it the fixtures and `pipeline/tests/data/speech.ogg` are small
text files, and the tests that decode them fail. A new audio format
needs its line in `.gitattributes` before the first file is added.

**Git.** Commit and push only when asked. Never push a tag unless asked:
a tag publishes to PyPI.

## Releasing

Pushing a tag runs a workflow that checks the tag against the version
of the package and publishes to PyPI. The name of the tag depends
on the branch, because GitHub runs the workflow file of the tagged
commit.

| What | Tag | Where |
| --- | --- | --- |
| Pipeline 3.x | `pipeline-v<version>` | `dev`, `.github/workflows/publish.yml`, version in `pipeline/pyproject.toml` |
| Pipeline 2.2.x | `v<version>` | `release/2.2`, which has the older workflow file |
| Viewer | `viewer-v<version>` | `dev`, `.github/workflows/publish-viewer.yml`, version in `viewer/python/pyproject.toml` |

Both workflows build from the package's folder (`working-directory`),
changed for the new layout on 2026-12-10 and not yet run since.

On `dev` a tag named `v3.0.0` starts nothing and reports nothing. No
`viewer-v*` tag before a pipeline 3.x release is on PyPI and the PyPI
project `sonosthesia-audio-viewer` has its trusted publisher entry.

## Documents

| Document | Role |
| --- | --- |
| [README.md](README.md) | What is where |
| [pipeline/README.md](pipeline/README.md) | What is built, for users. Also the page of the package on PyPI |
| [docs/Signals.md](docs/Signals.md) | Every signal a file can hold |
| [schemas/xas2.md](schemas/xas2.md) | The format and the reader operations |
| [docs/Corrections.md](docs/Corrections.md), [docs/Recipes.md](docs/Recipes.md) | The corrections file and baked responses |
| [docs/Phase1.md](docs/Phase1.md) | The design of the analysis and of XAS version 2. Parts of it are not built |
| [docs/Viewer.md](docs/Viewer.md), [viewer/python/README.md](viewer/python/README.md) | The Qt viewer as built, for users |
| [docs/Phase2.md](docs/Phase2.md) | The plan of the Qt viewer, with its decisions and what was measured. Its paths are those before the reorganisation |
| [docs/Phase3.md](docs/Phase3.md) | The plan for subsets of a file on the Python side: the reference, the command, the fixtures, the panel of the Qt viewer. Not built |
| [viewer/spec/](viewer/spec/README.md) | What a viewer does, in any language; its decisions and open points |
| [viewer/web/PLAN.md](viewer/web/PLAN.md), [viewer/rust/PLAN.md](viewer/rust/PLAN.md) | How each planned viewer is to be built, its state and its measurements |
| [fixtures/README.md](fixtures/README.md) | The shared test data and when to regenerate it |

- Where the design and the code differ, `pipeline/README.md`,
  `Signals.md` and `xas2.md` describe what was built. Keep those three
  in step with the code when behaviour changes. For the Qt viewer the
  same holds for `Viewer.md` and `viewer/python/README.md`; and when
  its behaviour changes, `viewer/spec/` changes with it or says why it
  does not.
- **Phase** names a document: Phase 1 is the analysis and XAS version 2,
  Phase 2 is the viewer, Phase 3 is subsets of a file. **Stage** 0 to 5
  names a step of the Phase 1 roadmap. The commits titled "Phase 0" to
  "Phase 5" are those stages, named before the word changed.
- Decisions taken with the owner are recorded, dated, in the
  "Decisions" section of the document they belong to. Add to that table;
  do not reopen what is in it without asking.
- Spelling is British: licence, analyser, metre, colour, normalised.
