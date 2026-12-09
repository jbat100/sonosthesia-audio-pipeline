# AGENTS.md

What an agent needs to know before changing this repository. The
[README](README.md) says what the tool does and how to use it; this file
says what is easy to get wrong.

## What this is

`sonosthesia_audio_pipeline` analyses a music file and writes an `.xas`
file of signals and events, which a real-time engine reads alongside the
audio. The command is `sonosthesia-audio` (`analyse`, `bake`, `inspect`,
`export`, `audition`, `corrections`, `recipes`, `check`, `conformance`).

`sonosthesia_audio_viewer`, in `viewer/`, is a second package: a desktop
viewer that draws an `.xas` file against its audio and plays the audio
(`sonosthesia-audio-view`). It depends on the pipeline; the pipeline
does not depend on it.

## Branches and state

| Branch | Holds |
| --- | --- |
| `dev` | Version 3 (`3.0.0.dev0`), which writes XAS version 2. Not on PyPI. Work happens here |
| `release/2.2` | Version 2.2, XAS version 1, published on PyPI. Fixes only |
| `main` | Last merged at 2.1.1 |

Not written yet: the resolution pyramid. The viewer of
[docs/Phase2.md](docs/Phase2.md) is built (version 0.1.0, not on PyPI);
what it still needs is checking by ear, listed at the top of that
document. The Unity reader for XAS version 2 lives
in another repository (`shader-ai-playground`, package
`com.sonosthesia.xas`) and is tested against the conformance fixture
(`conformance.py`, `sonosthesia-audio conformance`): after a change to the
reader operations or the format, regenerate the fixture there.

## Commands

Use the virtual environment at the repository root. Do not count on a
`python` on the PATH.

```
python -m venv .venv
.venv/Scripts/pip install -e ".[all]"                     # .venv/bin/pip elsewhere
.venv/Scripts/python -m unittest discover -s tests        # all tests
.venv/Scripts/python -m unittest tests.test_xas tests.test_ops   # quick: format and reader operations
.venv/Scripts/pip install -e viewer                       # the viewer, once
.venv/Scripts/python -m unittest discover -s viewer/tests # its tests, about a minute
```

Tests are `unittest`; pytest is not installed. Tests that need a model
(Beat This!, CLAP, Whisper) skip themselves when the package or the
model is missing. A test must never download a model. The viewer's
tests need no audio device and no screen: the engine is tested by
calling its callback, and the window with `QT_QPA_PLATFORM=offscreen`.

## Layout

| Path | What |
| --- | --- |
| `sonosthesia_audio_pipeline/__main__.py` | The command line |
| `sonosthesia_audio_pipeline/registry.py` | Analyser contract, registry, licence modes, profiles, run context |
| `sonosthesia_audio_pipeline/analysers/` | The analysers, registered in dependency order in `__init__.py` |
| `sonosthesia_audio_pipeline/xas.py`, `tracks.py` | Writing and reading the XAS container; the track types |
| `sonosthesia_audio_pipeline/reader.py`, `ops.py` | The reference reader and the reader operations |
| `sonosthesia_audio_pipeline/bake.py`, `recipes.py` | Baked responses |
| `sonosthesia_audio_pipeline/conformance.py` | The conformance fixture and expected values for readers in other languages (`schemas/xas2.md` section 8) |
| `sonosthesia_audio_pipeline/cache.py` | The artifact cache |
| `schemas/xas2.md` | The specification of XAS version 2. `xas1.md` is the released format |
| `docs/` | See [Documents](#documents) |
| `tests/synth.py` | Synthetic tracks with known ground truth, used by every test |
| `viewer/` | The viewer package, with its own `pyproject.toml`, README and tests |
| `viewer/sonosthesia_audio_viewer/*.py` | What needs no Qt: pairing, the loaded document, page layout, waveform levels, spectrogram, audio engine and clock, reload rules |
| `viewer/sonosthesia_audio_viewer/ui/` | The Qt side: window, transport, navigator, pages, lanes, panels |
| `viewer/tests/fixtures.py` | XAS files for the viewer's tests, made by the pipeline from `tests/synth.py` |
| `playground/`, `NOTES.md` | Old experiments and notes from version 1. Out of date; do not rely on them |

## Rules

**Format.** `schemas/xas2.md` is the contract with readers in other
languages. A change to what `xas.py` writes goes with a change to the
specification, to `reader.py` and to `tests/test_xas.py`, in one commit.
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
`pyproject.toml`, imported inside the analyser that needs it, with
`available()` answering whether it is installed. Extras install
permissively licensed code and weights only.

**The viewer.** It is a second package under `viewer/` with its own
`pyproject.toml` and its own version.

- Work on it changes nothing under `sonosthesia_audio_pipeline/` or
  `schemas/` and adds no dependency to the root `pyproject.toml`. What
  it needs from the pipeline and does not find is recorded in
  `docs/Phase2.md` and worked around inside the viewer.
- It only reads. It writes no `.xas`, corrections or recipe file and
  runs no analyser.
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

**Line endings.** Files are committed with mixed endings (about twenty
with CRLF, the rest with LF) and there is no `.gitattributes`. Keep the
endings a file has. After an edit, run `git diff --stat`: a one-line
change shown as a whole-file diff means the endings were rewritten, and
has to be undone.

**Git.** Commit and push only when asked. Never push a tag unless asked:
a tag publishes to PyPI.

## Releasing

Pushing a tag runs a workflow that checks the tag against the version
of the package and publishes to PyPI. The name of the tag depends
on the branch, because GitHub runs the workflow file of the tagged
commit.

| What | Tag | Where |
| --- | --- | --- |
| Pipeline 3.x | `pipeline-v<version>` | `dev`, `.github/workflows/publish.yml` |
| Pipeline 2.2.x | `v<version>` | `release/2.2`, which has the older workflow file |
| Viewer | `viewer-v<version>` | `dev`, `.github/workflows/publish-viewer.yml`, version in `viewer/pyproject.toml` |

On `dev` a tag named `v3.0.0` starts nothing and reports nothing. No
`viewer-v*` tag before a pipeline 3.x release is on PyPI and the PyPI
project `sonosthesia-audio-viewer` has its trusted publisher entry.

## Documents

| Document | Role |
| --- | --- |
| [README.md](README.md) | What is built, for users |
| [docs/Signals.md](docs/Signals.md) | Every signal a file can hold |
| [schemas/xas2.md](schemas/xas2.md) | The format and the reader operations |
| [docs/Corrections.md](docs/Corrections.md), [docs/Recipes.md](docs/Recipes.md) | The corrections file and baked responses |
| [docs/Phase1.md](docs/Phase1.md) | The design of the analysis and of XAS version 2. Parts of it are not built |
| [docs/Viewer.md](docs/Viewer.md), [viewer/README.md](viewer/README.md) | The viewer as built, for users |
| [docs/Phase2.md](docs/Phase2.md) | The plan of the viewer, with its decisions and what was measured |

- Where the design and the code differ, the README, `Signals.md` and
  `xas2.md` describe what was built. Keep those three in step with the
  code when behaviour changes. For the viewer the same holds for
  `Viewer.md` and `viewer/README.md`.
- **Phase** names a document: Phase 1 is the analysis and XAS version 2,
  Phase 2 is the viewer. **Stage** 0 to 5 names a step of the Phase 1
  roadmap. The commits titled "Phase 0" to "Phase 5" are those stages,
  named before the word changed.
- Decisions taken with the owner are recorded, dated, in the
  "Decisions" section of the document they belong to. Add to that table;
  do not reopen what is in it without asking.
- Spelling is British: licence, analyser, metre, colour, normalised.
