# XAS viewer specification

What a viewer of an XAS file does, written without reference to a
language or a toolkit. A viewer loads a music file with its `.xas` file,
draws the analysis against the audio on one time axis, and plays the
audio with a playhead over everything drawn.

Version 1, written on 2026-12-10 from the Qt viewer as built
(`viewer/python/`, version 0.1.0). It describes that viewer, and adds
what an implementation needs once it no longer has the pipeline's Python
code beside it: its own reader, its own audio decoder, its own
spectrogram, and a performance budget. It also adds one thing no viewer
has yet: exporting some of the signals of a file as a lighter file
([export.md](export.md)).

## Documents

| Document | Holds |
| --- | --- |
| [data.md](data.md) | The track: pairing, loading, signals, checks, reload, musical time, the panels' contents |
| [audio.md](audio.md) | Decoding, the alignment check, playback, the clock, the output device |
| [derived-data.md](derived-data.md) | Waveform levels, levels for curves and images, the spectrogram |
| [drawing.md](drawing.md) | Renderers, lane kinds, colours, ruler, grid, playhead, picking |
| [pages.md](pages.md), [pages.json](pages.json) | The page table as data, and how it is resolved against a file |
| [window.md](window.md) | The parts of the window, input, follow modes, settings, the two hosts |
| [export.md](export.md) | Choosing some of the signals of a file and writing them as a lighter XAS file |
| [performance.md](performance.md) | Budgets, and how they are measured |
| [conformance.md](conformance.md) | The tests every implementation passes, against the shared fixtures |

The bytes of a file and the reader operations are not repeated here:
[schemas/xas2.md](../../schemas/xas2.md) specifies them. The signals a
file can hold are in [docs/Signals.md](../../docs/Signals.md).

## Implementations

| Folder | What | State |
| --- | --- | --- |
| [viewer/python/](../python/) | PySide6 and pyqtgraph. The viewer this specification was written from, and the reference for the fixtures | Built, 0.1.0. Too slow to move: see [performance.md](performance.md) |
| [viewer/web/](../web/) | TypeScript, WebGL2 | Built, W0 to W9 of [PLAN.md](../web/PLAN.md). C15 waits for `fixtures/export/`; P13 is met with a track loaded, not once every page has been drawn (PLAN.md, section 9) |
| [viewer/rust/](../rust/) | Rust, egui and wgpu | Planned: [PLAN.md](../rust/PLAN.md) |

## Words

**Must**, **should** and **may** are used as in a standard: a
requirement, a recommendation with room for a reason not to, and a
permission.

| Word | Meaning |
| --- | --- |
| Tick | A sample of the analysed audio. `ticksPerSecond` is its sample rate and tick 0 its first sample |
| Hop | 512 ticks: the period of the frame-rate streams (`analysisHop`) |
| Stream | A continuous stream or an event stream of the file |
| Signal | What a lane draws: one component of a continuous stream, or one event stream ([data.md](data.md), section 3) |
| Track | The pair on view: an audio file, an XAS file, or both |
| Lane | One plot on the shared time axis. It draws one or more layers |
| Layer | One signal in a lane, with its renderer and options; or the waveform; or the spectrogram |
| Page | A named list of lanes |
| Range on view | The time range `[t0, t1]` shown by every lane |
| Playhead | The time being heard, or the cursor while paused |
| Pixel | A logical pixel (a CSS pixel; a point on a display with scaling) |

**Hosts.** Two host profiles differ in what the platform allows. The
differences are collected in [window.md](window.md), section 9.

- **Desktop**: a native program. It is given paths, sees the folder of a
  file, watches files and lists audio devices.
- **Browser**: a page in a web browser. It sees only the files and
  folders the user hands it.

## What a viewer never does

- It runs no analysis, and writes no corrections or recipe file.
- It never changes the file on view. The one XAS file it writes is the
  subset of [export.md](export.md), which is a second file made of
  values copied from the first.
- It computes nothing that it then stores: a subset holds stored values
  of the source and no other.
- It plays the mix only. Stem streams are drawn; stem audio is neither
  loaded nor played.
- It reads XAS version 2 only.

## Fixtures

Shared test data is in [fixtures/](../../fixtures/), made by
`fixtures/generate.py` from the Python reference. An implementation in
another language is tested against the files, not against Python.
[conformance.md](conformance.md) says which test uses which file.

## Where this differs from the Qt viewer

| Subject | Qt viewer | This specification |
| --- | --- | --- |
| Reading XAS | The pipeline's `reader.py` | A reader of the implementation's own, passing the conformance fixture |
| Decoding audio | The pipeline's `load_audio` (librosa over libsndfile) | A decoder of the implementation's own, held to [audio.md](audio.md), sections 1 to 3 |
| Sample `n` is tick `n` | By construction: the same function decoded for the analysis | Checked: length, and the alignment check against `mix.peak` ([audio.md](audio.md), section 3) |
| Spectrogram | `librosa.cqt` | The transform of [derived-data.md](derived-data.md), section 3, which `librosa.cqt` follows to within the tolerance stated there |
| Curves on long tracks | Every frame drawn, with pyqtgraph's downsampling | Levels of minimum and maximum, as the waveform has ([derived-data.md](derived-data.md), section 2) |
| Frame time | 3 to 12 ms for the playhead, 20 to 180 ms in centred follow | The budget of [performance.md](performance.md) |
| Exporting a subset | Not there | [export.md](export.md). The pipeline's Python code is to be its reference ([docs/Phase3.md](../../docs/Phase3.md)) |
| The Now panel on a file whose `harmony.key` is continuous or whose `*.active` is an event stream | Raised an error (fixed in the Qt viewer on 2026-12-10) | Rows are taken by kind as well as by name ([data.md](data.md), section 7) |

## Decisions

Taken with the owner on 2026-12-10:

| # | Question | Decision |
| --- | --- | --- |
| 1 | Python for the viewer | Not required. An XAS file is a portable format, and a viewer reads it without the pipeline |
| 2 | What follows the Qt viewer | A web version and a Rust version, each in a folder of its own with a plan of its own, both written from a specification that names no platform |
| 3 | Repository | Reorganised for several toolchains |
| 10 | Exporting | A viewer lets the user choose some of the information of a file and export a lighter file. This ends "a viewer only reads" for that one output |

Taken in writing this specification, without the owner. Any of them can
be changed without touching the rest:

| # | Question | Decision |
| --- | --- | --- |
| 3a | Layout of the repository | One folder per toolchain: `pipeline/`, `viewer/python/`, `viewer/web/`, `viewer/rust/`. The specification (`viewer/spec/`), the format (`schemas/`), the documents (`docs/`) and the fixtures (`fixtures/`) belong to no toolchain |
| 4 | The definition of the spectrogram | The transform written out in [derived-data.md](derived-data.md), section 3, and not "what librosa returns". The Qt viewer agrees with it on 99.9% of the strong cells of the fixture to within 2.5 dB |
| 5 | Sample `n` against tick `n` without the pipeline's decoder | The alignment check of [audio.md](audio.md), section 3: the peak level of each frame of the decoded audio is compared with `mix.peak` of the file, and a constant offset is found and applied |
| 6 | Page table | [pages.json](pages.json) is the table. The web and Rust viewers read it; the Qt viewer's `layout.py` is its source until that viewer is retired |
| 7 | Frame budget | 8 ms at the 95th percentile on every page and in every follow mode ([performance.md](performance.md)) |
| 8 | Fixtures | Committed under `fixtures/`, 1.7 MB, with the script that makes them |
| 9 | Messages | The wording of the Qt viewer is kept, so that the documents and the three viewers say the same thing |
| 11 | What can be chosen for export | Signals, whole. The values kept are copied, never computed again, so a subset loses nothing of what it keeps ([export.md](export.md), section 1) |
| 12 | The choice as a file | A selection is a small JSON file of patterns, so that one choice serves every track of a project, an engine can write it from what it uses, and the pipeline can apply it without a window ([export.md](export.md), section 2) |
| 13 | Musical time in a subset | Kept unless asked otherwise: readers need the position signals for durations in beats and bars without the user ever naming them |
| 14 | Stream ids in a subset | Kept, with gaps, so that chunks are copied as they are. The Python and Unity readers already look streams up by id |
| 15 | The reference for export | The pipeline's Python code, once it has it. Until then C15 has no fixture and cannot be run ([conformance.md](conformance.md)) |

## Open points

1. **Upper rows of the spectrogram.** Above about 4.9 kHz at 48 kHz the
   window of a row is shorter than the hop, so a transient that falls
   between two frames is not seen in those rows
   ([derived-data.md](derived-data.md), section 3.4). The Qt viewer has
   the same gap. Proposed: keep the definition for version 1, and decide
   on the finer transform after looking at a real track.
2. **Stems.** Stem audio stays out, as decided for the Qt viewer
   ([docs/Phase2.md](../../docs/Phase2.md), decision 8).
3. **`.m4a`.** The pipeline decodes it through whatever the platform
   offers, so there is no reference decode to hold an implementation to.
   The checks of [audio.md](audio.md) still apply.
4. **Pages from a file of the user's.** Now that the table is JSON, a
   viewer could read extra pages from a file beside the track. Proposed:
   not in version 1.
5. **One viewer or two.** Both plans begin with a milestone that
   measures frame time and load time on a real track. Whether both
   versions are then built to the end, or one is chosen on those
   numbers, is the owner's to say.
6. **Lighter by other means.** A subset keeps whole signals as they
   are. A file could also be made lighter by storing a signal in fewer
   bits or at a lower rate, by keeping part of the track, or by keeping
   some channels, labels or attributes of an event stream. Each of
   those changes values or what a reader can ask, and needs its own
   rules in [schemas/xas2.md](../../schemas/xas2.md). Proposed: not in
   version 1; look at the sizes of real subsets first.
7. **Exporting without being asked.** After a reload, a viewer could
   write the subset again by itself, so that an engine watching the
   subset sees each bake. Proposed: not in version 1; *Export again* is
   one key.
8. **Exporting without a window and without Python.** The pipeline's
   command applies a selection from a script. A project with no Python
   has only the window. Proposed: a command-line switch of the desktop
   viewer, if the Rust version is built.
