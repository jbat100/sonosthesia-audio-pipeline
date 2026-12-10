# Sonosthesia Audio Pipeline: Phase 3, Subsets of a File

Status: planned on 2026-12-10. Nothing is built.

Phase 1 ([Phase1.md](Phase1.md)) produced the analysis and XAS version
2, and Phase 2 ([Phase2.md](Phase2.md)) the Qt viewer. This phase adds
one thing to the Python side: choosing some of the signals of a file
and writing them as a second, lighter file.

What a subset is, what a selection is and what a viewer shows are
defined in the viewer specification,
[viewer/spec/export.md](../viewer/spec/export.md). This document does
not repeat it. It says what the pipeline and the Qt viewer need so that
the definition has a reference, a command and fixtures.

## Contents

1. [Why](#1-why)
2. [What is built](#2-what-is-built)
3. [The pipeline](#3-the-pipeline)
4. [The Qt viewer](#4-the-qt-viewer)
5. [The format document](#5-the-format-document)
6. [Fixtures](#6-fixtures)
7. [Testing](#7-testing)
8. [Milestones](#8-milestones)
9. [Decisions](#9-decisions)
10. [Risks](#10-risks)
11. [Open points](#11-open-points)

## 1. Why

A file from the `standard` profile holds about fifty streams and is 0.6
to 8 MB for a track. A piece in an engine binds a handful of signals.
Shipping the whole file costs build size and loading time for values
nobody reads, and gives away an analysis that may be worth keeping.

The owner asked on 2026-12-10 for the ability to select a subset of the
information and export a lighter version of the file.

The Python side comes first because the other implementations are
tested against it: the web viewer ([viewer/web/PLAN.md](../viewer/web/PLAN.md))
writes subsets itself, in the browser, and conformance test C15 holds
it to the bytes the pipeline writes.

## 2. What is built

| Part | Where | For |
| --- | --- | --- |
| The reference: resolving a selection, writing a subset | `pipeline/sonosthesia_audio_pipeline/subset.py` | Everything else |
| A command, `sonosthesia-audio subset` | `__main__.py` | Scripts, and every track of a project at once |
| A line in `inspect` | `__main__.py` | Seeing that a file is a subset, and of what |
| A section of the format document | `schemas/xas2.md` | Readers in other languages |
| Fixtures | `fixtures/export/` | C15 of the viewers |
| The export panel | `viewer/python/…/ui/export.py` | Choosing by eye, in the one viewer that runs today |

Not built: anything that changes a value. See the open points of
[the specification](../viewer/spec/README.md), point 6.

## 3. The pipeline

### 3.1 `subset.py`

Works on the bytes of the source, not on the track model of
`tracks.py`. That is the point of the design: a payload that is copied
cannot differ, and a property of the descriptor that this code does
not know is carried over untouched. Reading the source into tracks and
writing them again with `xas.py` would quantise again and drop what
`xas.py` does not write.

```python
selection = load_selection(path)            # or Selection(keep=[…], drop=[…], musical_time=True)
resolution = resolve(descriptor, selection) # .kept, .unmatched, .notes, .size
report = write_subset(source, target, selection)
```

| Function | Does |
| --- | --- |
| `load_selection`, `dump_selection` | The JSON of [export.md](../viewer/spec/export.md), section 2.1, with its refusals |
| `resolve(descriptor, selection)` | Section 2.2 to 2.4: the kept signals in file order, the patterns that matched nothing, the notes, and the size of section 3.4 |
| `write_subset(source, target, selection)` | Section 3: reads the header, the descriptor and the index of the source with the structures of `xas.py`; copies or rewrites chunks; writes under a temporary name beside the target and renames |

- Patterns are matched with `fnmatch.fnmatchcase`, as `layout.py`
  matches those of the page table.
- A rewritten chunk is made with one slice per kept component over a
  view of the payload shaped as `recordCount` by `frameSize` bytes.
- The descriptor is written as `xas.py` writes it (`ensure_ascii=False`,
  no spaces). Python's `json` reads and writes a number back to the
  same value, so the requirement of section 3.2 holds without effort.
- `write_subset` refuses a target that is the source, and a selection
  that keeps nothing, with the messages of the specification.
- No dependency is added.

### 3.2 The command

The name `export` is taken (it dumps a file to CSV and JSON), so the
command is `subset`.

```
sonosthesia-audio subset Track.xas --selection piece.xsel.json         # writes Track.subset.xas
sonosthesia-audio subset Track.xas --keep "mix.loudness" --keep "drums.*" --drop "*.mfcc"
sonosthesia-audio subset *.xas --selection piece.xsel.json -o light/   # a folder: the same names in it
sonosthesia-audio subset Track.xas --selection piece.xsel.json --list  # what would be kept; writes nothing
```

| Option | Effect |
| --- | --- |
| `--selection <file>` | A selection file |
| `--keep <pattern>`, `--drop <pattern>` | Repeatable. Added to those of the selection file, or a selection of their own without one |
| `--no-musical-time` | `musicalTime` false |
| `-o <file or folder>` | The target. Without it, `<name>.subset.xas` beside the source. A folder is required for several sources |
| `--list` | Print the kept signals with their sizes, the total against the source, and the notes; write nothing |

It prints what the viewers put in their status bar (`<name>: <n>
signals, <size> KiB (<p>% of <source>)`) and the notes on the standard
error. A refusal ends with its message and the status the other
commands use for one.

### 3.3 `inspect`

A file with `subset` in its descriptor gets a line under its header:
`subset     14 of 213 signals of Track.xas`. `summary.py` of the Qt
viewer words its summary as `inspect` does, so the row of
[data.md](../viewer/spec/data.md), section 10, is added there in the
same change.

### 3.4 The reference reader

`reader.py` keeps streams in a dictionary by `id` and needs no change
for ids with gaps. A test opens a subset with it and compares every
kept signal with the source.

## 4. The Qt viewer

The panel of [export.md](../viewer/spec/export.md), section 4, as a
dialog: the tree with sizes, the buttons, *Keep musical time*, the
total, the notes, *Export…*; and *Export again*.

- It calls `subset.resolve` and `subset.write_subset`. It has no writer
  of its own, as it has no reader and no decoder of its own.
- Writing runs on a worker thread, as loading does (`ui/loader.py`).
- The selection and the target are kept on the document for as long as
  the track is on view, with what else survives a reload.
- This is the first thing the Qt viewer writes. The rule "it only
  reads" in [AGENTS.md](../AGENTS.md) and in
  [Viewer.md](Viewer.md) is reworded in the same change: it never
  writes the file on view, a corrections file or a recipe file.

The Qt viewer is to be replaced, and this panel is the least that lets
the feature be used and judged before the web viewer exists. Nothing in
it is drawn by hand: it is standard widgets.

## 5. The format document

[schemas/xas2.md](../schemas/xas2.md) describes what is built, so it
changes with milestone M1 and not before. It gains:

- In section 3: `subset` as an optional property of the descriptor,
  and the sentence that the ids of streams need not be consecutive.
- A section 9, *Subsets*: what a subset guarantees (the stored values
  of a kept signal are those of the source), what a reader may meet in
  one (a baked signal without the signals of its recipe; position
  signals absent), and a pointer to the viewer specification for
  selections.
- In section 8: the subset fixture.

No version number changes: the header is the same, and a reader
already ignores properties it does not know.

## 6. Fixtures

A new group `export` of `fixtures/generate.py`, with
`xas2/conformance.xas` as the source:

| File | Holds |
| --- | --- |
| `export/selection.xsel.json` | A selection that exercises the rules: a name, a pattern, a pattern that matches nothing, a `drop` that takes a component out of a stream otherwise kept, a baked signal kept without its source, `musicalTime` left to its default |
| `export/subset.xas` | What `write_subset` gives |
| `export/export.expected.json` | The kept signals, the unmatched patterns, the notes, the size; per stream its `id` and `frameSize`; per chunk its stream, `payloadSize` and `payloadCrc32` |

The Unity reader keeps a copy of `xas2/`; it takes `export/subset.xas`
as well (`shader-ai-playground`,
`Docs/ControlSignals/Phase8-XasSubsetFiles.md`).

## 7. Testing

`pipeline/tests/test_subset.py`, on files made from `synth.py` and on
the conformance file:

| Test | Passes when |
| --- | --- |
| Resolving | Each rule of sections 2.2 to 2.4 of the specification, `drop` over `keep` and over musical time included |
| Round trip | Every kept signal read from the subset with `reader.py` equals the same signal read from the source, value for value; every other signal is absent |
| Copies | The chunks of a stream kept whole are byte for byte those of the source |
| Everything kept | A selection without `keep` gives chunks equal to the source's, and a descriptor that differs by `subset` alone |
| Descriptor | Properties this code does not know survive; `baked` is filtered; `frameSize` is right |
| A subset of a subset | `subset.of` is that of the first |
| Checksums | The subset passes `check` |
| Refusals | Nothing selected; the source as target; a file that is not a selection; a selection of version 2 |
| The same twice | Two runs give the same bytes |

`viewer/python/tests`: the dialog with `QT_QPA_PLATFORM=offscreen`
(ticks to selection and back, the total, the notes, an export to a
temporary folder, export again after a reload).

## 8. Milestones

| # | What | Done when |
| --- | --- | --- |
| M1 | `subset.py`, the command, `inspect`, `schemas/xas2.md`, `pipeline/README.md` | `test_subset.py` passes; `subset` on a real `standard` file gives a file the Unity reader opens |
| M2 | The fixtures, and C15 read against them | `fixtures/export/` is committed; [conformance.md](../viewer/spec/conformance.md) no longer says "not made yet"; anything the specification got wrong is corrected there and noted in both viewer plans |
| M3 | The panel in the Qt viewer | Its tests pass; a subset is exported from a real track and opened; [Viewer.md](Viewer.md) and the README of the viewer describe it |

M1 and M2 are what the web viewer and the Unity reader wait for. M3
can come at any time after M1.

## 9. Decisions

Taken with the owner on 2026-12-10:

| # | Question | Decision |
| --- | --- | --- |
| 1 | Subsets | A subset of the information of a file can be selected and exported as a lighter file |

Taken in writing this plan, without the owner:

| # | Question | Decision |
| --- | --- | --- |
| 2 | Where the definition lives | In the viewer specification, with this plan and the format document pointing at it |
| 3 | Name of the command | `subset`; `export` keeps its meaning |
| 4 | How the subset is written | From the bytes of the source, never through the track model |
| 5 | The Qt viewer | It gets the panel, in its plainest form |
| 6 | Version of the format | Unchanged |

## 10. Risks

| Risk | If it happens |
| --- | --- |
| A descriptor holds a value that is not JSON (`NaN` from `json.dumps`) | Python reads it back, a browser does not. Find out in M1 whether the pipeline can write one, and stop it at the writer if so: that is a fault of the files, with or without subsets |
| A reader somewhere takes ids to be consecutive | The Python and Unity readers do not. The format document says so from M1 |
| The specification and the code disagree once the code exists | M2 is where that is settled, before a second implementation is written against either |
| Analysers of dropped streams stay listed | Meant: the file still says everything that ran on the audio and under which licence. Do not prune the list |

## 11. Open points

1. **Whether the Qt viewer gets the panel at all**, given that it is to
   be replaced. Proposed: yes (decision 5), because nothing else can
   show the feature this side of the web viewer.
2. **A selection written by the engine.** The Unity side knows which
   signals its graphs ask for and could write the selection file
   itself. That is planned there, not here.
3. Those of [the specification](../viewer/spec/README.md), points 6
   to 8.
