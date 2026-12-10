# Rust viewer: plan

A viewer of XAS files as a native program, written in Rust with egui
for the window and wgpu for the lanes. It does what
[the specification](../spec/README.md) says and is one executable file
with no Python beside it.

| | |
| --- | --- |
| State | Planned on 2026-12-10. Nothing is built: this folder holds this plan, a README and a `.gitignore` |
| Written for | The agents and engineers who build it, starting from this document and the repository alone |
| Next step | Milestone R0 (section 6) |

## 1. How to use this plan

1. Read [AGENTS.md](../../AGENTS.md) at the root. Its rules hold here:
   commit and push only when asked, never push a tag, British spelling,
   decisions with the owner are recorded and not reopened.
2. Read the specification, all of it: [viewer/spec/](../spec/README.md).
   It is about 1,800 lines and is the contract. This plan says how the
   Rust version meets it and never repeats it.
3. Read [schemas/xas2.md](../../schemas/xas2.md), sections 1 to 6.3 and
   8: the bytes of a file and the reader operations a viewer needs.
4. Read [fixtures/README.md](../../fixtures/README.md).
5. Work the milestones of section 6 in order. Each says what to build,
   which sections of the specification it covers and what must pass.
6. Keep section 10 (state) and section 9 (measurements) up to date in
   the same change as the work. The next agent starts from them.

**When the specification is wrong or silent.** It was written from the
Qt viewer ([viewer/python/](../python/)), which is the reference for
behaviour: run it, or read its code (table in section 4.7). When the
specification has to change, change it in the same piece of work, say
so in section 10, and add a line to the *Spec changes* list of
[the web plan](../web/PLAN.md), section 10, so that the other
implementation follows. Do not make the Rust version differ quietly.

**When a fixture and the code disagree,** find out which is wrong before
changing either ([conformance.md](../spec/conformance.md), section 4).
Do not regenerate fixtures to make a test pass.

## 2. Before starting

No Rust toolchain was installed on the owner's machine (Windows 11) on
2026-12-10: no `cargo`, no `rustc`. Visual Studio is installed, so the
linker of the MSVC target should be there. Ask the owner before
installing anything on the machine.

| Needed | For | Note |
| --- | --- | --- |
| Rust, the stable toolchain, through `rustup` | Everything | On Windows: `winget install Rustlang.Rustup`, target `x86_64-pc-windows-msvc` |
| The C++ build tools of Visual Studio | Linking on Windows | Present; `rustup` says so if not |
| On Linux: the development packages of ALSA, and of X11 or Wayland | `cpal`, the window | Named in the README when a Linux build is first made |
| Python environment of the repository (`.venv`) | Only to regenerate fixtures or to run the Qt viewer beside this one | Not needed to build or test |

Versions are not fixed by this plan. R0 takes the current stable
release of each crate, commits `Cargo.lock`, and writes the versions
in section 9. The interfaces of `egui`, `wgpu` and `cpal` change
between releases: read the documentation of the version taken, not
what this plan remembers.

In Git Bash, `link.exe` on the path is a GNU tool of the same name.
Cargo finds the right one by itself; do not put a linker on the path.

## 3. Stack

| Part | Crate | Why |
| --- | --- | --- |
| Window and widgets | `eframe`, `egui`, `egui_extras` | Panels, tables, trees, menus and splitters without a retained tree to keep in step |
| Lanes | `wgpu`, through the paint call-backs of `egui_wgpu` | Section 4.3 |
| Audio output | `cpal` | WASAPI, Core Audio and ALSA behind one interface, with the time each block is heard |
| Decoding | `symphonia`, with `enable_gapless` | Every format of the specification in Rust, no C library |
| Resampling, when the device refuses the rate | `rubato` | Section 4.5 |
| FFT | `rustfft` or `realfft` | Section 4.8 |
| Threads for loading | `rayon` and channels of the standard library | Section 4.2 |
| Descriptor, page table, settings | `serde`, `serde_json` | |
| Hash | `sha2` | SHA-256 of the audio file |
| Checksum | `crc32c` | CRC-32C (Castagnoli). `crc32fast` is the other CRC-32 and is wrong here |
| Watching | `notify`, and a look once a second | [data.md](../spec/data.md), section 5, asks for both |
| Open and save dialogs | `rfd` | The dialogs of the system |
| Command line | `clap` | [window.md](../spec/window.md), section 9 |

Licences: all of these were MIT or Apache-2.0 when this was written,
except `symphonia` (MPL-2.0) and `notify` (CC0). The repository is
MIT. MPL-2.0 allows the use as a library; say so in the README and
list the licences of what is shipped (section 8).

## 4. Design

### 4.1 Layout of the folder

A Cargo workspace:

```text
viewer/rust/
  PLAN.md  README.md  Cargo.toml  Cargo.lock
  crates/
    xas/           The reader: header, descriptor, index, chunks,
                   CRC-32C, and the operations sample, normalised,
                   events_in, segment_at. Selections and the writer of
                   subsets. No other crate of ours.
    viewer-core/   Signals, pages, musical time, the panels' contents,
                   summary, checks, pairing, reload; waveform levels,
                   levels for curves and images, the transform; the
                   alignment measure; the texts of messages.
    viewer-audio/  Decoding, the part analysed, resampling, the
                   engine, the playhead clock, devices.
    viewer/        The program: window, lanes on wgpu, input, settings,
                   command line, watching, bench mode.
```

- `xas` and `viewer-core` have no window, no graphics and no audio
  device among their dependencies. Their tests run anywhere.
- `xas` is kept fit to stand alone: another tool of this repository,
  or the web viewer through WASM, may want a reader in Rust.
- The page table is `include_str!` of `../spec/pages.json`, not a copy.
- Tests read `fixtures/` from the root by a path built from
  `CARGO_MANIFEST_DIR`. Nothing is copied from there.
- The program is named `xas-viewer` (decision 6 of section 8). The Qt
  viewer's command is `sonosthesia-audio-view` and the two can be
  installed together.

### 4.2 Threads

| Thread | Does | Never does |
| --- | --- | --- |
| Main | The window: input, egui, one frame | Reading files, decoding, hashing, building levels, transforms |
| Loader | One load at a time, in the order of [data.md](../spec/data.md), section 2, sending each part when ready; uses `rayon` inside a part | Touch the window, but to ask for a repaint |
| Watcher | File events, and the look once a second | |
| The audio call-back of `cpal` | Copies samples | Lock, allocate, free, log, or wait for anything |

- Results come to the main thread on a channel, each with the number
  of its load. A result of an old load is dropped. On sending, the
  loader calls `request_repaint` so that the window wakes.
- Large data is shared as `Arc<[T]>`. Nothing large is copied between
  threads.
- When the track changes, the old audio must not be freed by the audio
  call-back: the main thread keeps its own reference until the
  call-back has let go.

### 4.3 Drawing

egui draws the window, the captions, the axes and all text. Each lane
gets its rectangle from egui and draws its content there through a
paint call-back of `egui_wgpu`, in egui's own render pass. egui sets
the viewport and the scissor to the rectangle.

**The frame.** The window sleeps until something changes (egui's
reactive mode). While playing, each frame asks for the next. A frame
redraws what is on view from data already on the graphics processor.
Nothing is kept from the frame before: if R0 shows this to be too
slow, lanes are drawn to a texture and reused, and that is a
fall-back, not the plan.

**The technique** is that of [performance.md](../spec/performance.md),
section 6. In wgpu terms:

| What | How |
| --- | --- |
| Continuous signals, waveform | A storage buffer of (lowest, highest) pairs holding every level of every signal of the page's file, read in the vertex shader by index. One instanced draw per layer, an instance per pixel column, and a small uniform per layer: where its levels are in the buffer, the mapping of its values, its colour, its mode |
| Level factor | 4 for curves, as the waveform has. A column then reads at most five blocks |
| Events (bands, gates, markers, notes, grid lines) | One vertex buffer per stream and renderer, an instance per record, sorted by start, with the start and the end as integers in ticks. A frame draws the range of instances found by a binary search |
| Images (heat map, spectrogram, colour strips) | `R8Unorm` or `Rgba8Unorm` textures in tiles of 4096 columns. A coarser copy is a texture of its own, made by us with the rule of [derived-data.md](../spec/derived-data.md), section 2.1, not a mip level made by averaging. Nearest sampling in time. Where a pixel covers several rows, the fragment shader takes the largest of them |
| Colour maps | A 256 by 1 texture each |
| Text | egui's painter, drawn after the call-back of the lane so that it lies on top, and clipped to its segment |
| Playhead, grid | Lines of egui's painter over the lanes, or the last draw of each call-back; whichever R0 measures as cheaper |

Things that will bite:

- **Precision.** Do all time arithmetic of a frame in `f64`, and give
  the shaders the left edge as an integer tick or frame and a
  fraction, plus pixels per tick. Subtract as integers in the shader.
  A time in seconds as `f32` is wrong by tens of pixels at the closest
  zoom on a long track.
- **Empty blocks.** Store lowest `3e38` and highest `-3e38` and test
  `lowest > highest`. Do not rely on NaN in a shader.
- **Breaks.** For `position`, `wrap` and pitch lines, prepare the array
  that is drawn (phase taken, Hz converted, unvoiced frames emptied)
  before the levels are built, so that an empty frame is empty at
  every level. Keep, per block, whether it holds a wrap, so that a
  column is not joined across one.
- **The samples themselves.** Below 16 samples a pixel the waveform is
  drawn from samples. Do not upload the track: keep a window of about
  260,000 samples around the view in a buffer and replace it when the
  view leaves it.
- **Limits.** The default limits of wgpu give textures up to 8192 a
  side and storage buffer bindings up to 128 MB. Level 0 of a
  45-minute waveform is about 65 MB as pairs of `f32`. Ask for the
  limits needed, and check what the adapter gives.
- **Many clip rectangles.** Each label clipped to its own segment is a
  primitive of its own for egui, so a page of lyrics makes hundreds of
  small draws. R0 measures this. The fall-back is an atlas of our own:
  each different label rasterised once and drawn as an instance, as
  the web version does.
- **Shaping.** egui's text did not shape complex scripts or order
  right-to-left text when this was written, and its built-in fonts
  have no Chinese, Japanese or Korean. Labels come from lyrics and can
  be in any language. R0 looks at where egui stands. At the least,
  load a font of the system for the scripts the built-in ones lack.
  If shaping is still missing, lane labels go through `cosmic-text`
  into the atlas above, and the panels stay as egui has them; record
  what is not shaped as a difference.
- **Allocation** is not the worry it is with a collector, but a frame
  still must not build a `Vec` per record. Reuse.
- **A window without a console.** A release build for Windows hides
  the console (`windows_subsystem = "windows"`), and then
  `--list-devices`, `--version` and a refused pair print nowhere.
  Attach to the console of the parent process at start.

**Picking** is done on arrays, not on the picture: the lane from the
layout, then a binary search in its records
([drawing.md](../spec/drawing.md), section 9).

### 4.4 The window

| Part of [window.md](../spec/window.md), section 1 | egui |
| --- | --- |
| Menu | A menu bar in the window. On macOS it is not the menu bar of the system; record that as a difference |
| Transport, navigator, status bar | Top and bottom panels. The navigator is a lane like the others |
| Page list, side panel | Side panels that can be resized |
| Lanes | A vertical scroll area in the central panel; each lane allocates its rectangle |
| Now, Cursor, Selection, summary | Tables of `egui_extras` |
| Tree of the "All" page | Collapsing headers with tick boxes |
| Help (F1) | A window |

- State is one struct owned by the application. egui is immediate:
  a part is a function of the state, and there is nothing to keep in
  step.
- Wheel and drag over a lane belong to the lane, not to the scroll
  area: the wheel zooms ([window.md](../spec/window.md), section 7).
- Keys through egui's input, with its `command` modifier so that
  Command stands for Ctrl on macOS.
- Settings: `eframe`'s own store, which also keeps the size and place
  of the window.
- Colours of [drawing.md](../spec/drawing.md), section 2, are constants
  shared by the egui style and the shaders.
- Dropped files arrive from egui with their paths.

### 4.5 Audio

**Decoding.** `symphonia` with `enable_gapless` set, the whole file to
`f32` at its own rate. Then the part analysed, the alignment check and
one buffer in which sample `n` is tick `n`
([audio.md](../spec/audio.md), sections 1 to 3). The length limit is
taken from the XAS file or from what the demuxer reports before any
packet is decoded.

C9 says whether `symphonia` is to the sample on MP3 and exact in
length on Ogg. If it is not, the alignment check still finds and
applies a constant offset, and the difference is recorded in section 9.

**The engine** is a struct with one function that fills a block:
`render(&mut self, out: &mut [f32])`. `cpal` calls it from its
call-back; C13 calls it from a test, with no device.

- What the window asks (play, pause, seek, scrub, gain) reaches the
  engine as atomics or through a ring without locks, as
  [audio.md](../spec/audio.md), section 4, requires.
- Fades, the cross-fade of a seek and grains are done in `render`.
- **The playhead** ([audio.md](../spec/audio.md), section 5): the
  call-back is given the instant its block will be heard. It writes
  three numbers for the window: the tick of the block, the latency
  (heard less called), and the instant of the call. They must be read
  as a set: a sequence counter around them does it without a lock.
  The window computes `tick + (now - call instant - latency - offset)
  * rate` and keeps it within the limits of that section. The
  arithmetic is a pure function and is tested as one.

**The rate of the device.** On Windows the shared mode of WASAPI plays
at the rate of the system's mixer and `cpal` does not convert. A file
at 44.1 kHz on a device at 48 kHz is therefore the ordinary case, not
a rare one: the audio is resampled once after decoding
([audio.md](../spec/audio.md), section 6), the engine plays the
resampled copy, and every position that leaves the engine is turned
back into ticks of the file. The waveform, the spectrogram and the
checks use the audio as decoded, never the resampled copy.

**Devices.** The system's default, the *Playback* menu,
`--device <number or name>` and `--list-devices`. A latency of 50 ms
is asked for as a buffer size where the device takes one.

### 4.6 Files

- The command line of [window.md](../spec/window.md), section 9, with
  the refusals of [data.md](../spec/data.md), section 1, printed and
  status 2 before any window opens.
- The open dialog takes one or two files. Dropped files are treated
  the same.
- Pairing looks in the folder of the file. Write it against a small
  trait (*list the names beside this file*, *does this name exist*) so
  that C11 runs on a folder made by the test.
- The XAS file is read whole and closed at once: nothing holds it
  while `bake` rewrites it. Do not map it into memory.
- The reload rules of [data.md](../spec/data.md), section 5, are a
  state machine in `viewer-core` driven by a clock given to it (C12).
  The watcher only tells it that the time or the size of a file has
  changed.

### 4.7 The reference code

Where the Qt viewer does what a module here does. Read it for
behaviour, not for structure.

| Subject | Python |
| --- | --- |
| Reader, operations | `pipeline/sonosthesia_audio_pipeline/reader.py`, `xas.py` |
| Signals, loading, checks | `viewer/python/sonosthesia_audio_viewer/document.py` |
| Page table, resolving, renderer by rule | `…/layout.py` |
| Pairing | `…/pairing.py` |
| Musical time, Now panel | `…/musicaltime.py` |
| Summary | `…/summary.py` |
| Waveform levels | `…/pyramid.py` |
| Spectrogram | `…/spectrogram.py`; the transform as specified is `reference_spectrogram` in `fixtures/generate.py` |
| Alignment measure | `peak_match` in `fixtures/generate.py` |
| Engine, clock | `…/engine.py`, `…/clock.py` |
| Watching | `…/watcher.py` |
| Renderers | `…/ui/items.py`, `…/ui/lanes.py` |
| Window | `…/ui/window.py`, `transport.py`, `panels.py`, `navigator.py`, `pageview.py` |

### 4.8 The spectrogram

[derived-data.md](../spec/derived-data.md), section 3, defines it by a
sum that is too slow to run and allows any method within a tolerance.
The method to build:

1. Rows are taken 36 at a time from the top. The top 36 are computed
   on the signal as it is; each group below on the signal halved in
   rate once more (a symmetric low-pass filter, then every other
   sample), with the hop halved too: 512, 256, … 2.
2. For a group, one FFT per column gives all 36 rows: each row is the
   product of the spectrum with the transform of its window, which is
   narrow and is kept as a short list of bins.
3. Keep column `c` centred on sample `c * hop` through every halving:
   the filter is symmetric and its delay is taken out.
4. Values are scaled as section 3.2 has them, so that a steady sine
   gives the same number by either method, then made 8-bit as section
   3.3 says, with the peak of the whole grid.

Columns are independent: `rayon` over the columns of a group, with an
FFT plan and a scratch buffer per thread. `librosa.cqt` works this way
and is within the tolerance (99.9% of the strong cells), so the method
is known to pass; C8 says whether the code does.

### 4.9 Exporting a subset

[export.md](../spec/export.md): the user ticks signals and the viewer
writes a second XAS file holding those alone. It is the one place where
this viewer writes a file.

- **In the crate `xas`**, so that a tool without a window can use it:
  `resolve(&descriptor, &selection)` for sections 2.2 to 2.4 of the
  specification, and `write_subset(source: &[u8], &selection) ->
  Vec<u8>` for section 3.
- **Work on the bytes of the source**, not on the decoded arrays: a
  chunk kept whole is a slice copied, a chunk that loses components is
  rebuilt frame by frame from byte ranges worked out once per stream.
- **The descriptor** is a `serde_json::Value`, changed in place and
  written back, so that properties this code does not know survive.
  Turn on `preserve_order`. Check in a test that every number of the
  conformance descriptor is written back to the same value.
- **Writing**: to a temporary name in the folder of the target, then a
  rename. The source as target is refused by comparing canonical paths.
- **The panel** is a window of egui over the main one, with the tree
  of the "All" page and a second set of ticks. The save dialog is that
  of `rfd`. Writing runs on the loader thread.
- A switch of the command line that exports with no window is open
  point 8 of [the specification](../spec/README.md). It is not built
  unless the owner asks; `write_subset` being in `xas` is what would
  make it small.

## 5. Tests

| Run by | What |
| --- | --- |
| `cargo test --workspace` | C1 to C13 and C15, and unit tests. No window, no graphics processor, no audio device |
| `cargo run --release -p viewer -- --bench <audio> [xas] --bench-out <file>` | C14: the bench mode of [performance.md](../spec/performance.md), section 5 |
| `cargo clippy --workspace --all-targets`, `cargo fmt --check` | Clean before a milestone is called done |

- A test names the conformance test it implements: `c05_musical_time`.
- Tests never fetch from the network.
- Cases the fixtures lack (`text`, `gates`, per-stem pages:
  [conformance.md](../spec/conformance.md), section 3) are written by
  hand from the specification, as small descriptors built in the test.
- Shaders are checked without a window: every WGSL file is parsed and
  validated by a test (`naga`).
- **Frame times.** The bench presents without waiting for the display
  (`AutoNoVsync`), so that the time between frames is the cost of a
  frame, and records the time of our own work beside it. Where the
  adapter has timestamp queries, the time on the graphics processor is
  recorded too. Never from a debug build.
- **A synthetic track** for the bench, made in memory when no file is
  given (`--bench-synthetic 45`): fifty continuous signals of noise
  and sines at the frame rate, two thousand labelled segments, twenty
  thousand point events, thirty thousand notes and a spectrogram of
  noise, for the number of minutes asked. It measures frames (P1 to
  P5) on a long track without analysing one.

## 6. Milestones

Each ends with its tests passing, sections 9 and 10 updated, and
nothing committed unless the owner asked. Sizes are relative.

### R0. Measure (small, and it decides the rest)

Answer the open questions with numbers before building. The code may
be rough, but it goes where the real code will go, and what is kept is
kept.

| Question | Measure | Budget |
| --- | --- | --- |
| Is a frame fast enough? | The synthetic track at 5 and at 45 minutes, a page of 35 lanes of three curves each, with 300 labels on view and a spectrogram lane; centred follow, then zooming. On the built-in graphics, at scale 1 and at scale 2 | P1 to P4 |
| What do labels cost in egui? | The same page with and without the 300 clipped labels | Within P1 |
| Does `symphonia` decode to the sample? | C9 on `fixtures/audio/`: length and clicks per file | [audio.md](../spec/audio.md), section 2 |
| Is the transform fast enough? | The method of section 4.8 on five minutes of noise at 48 kHz | P10, less P9 |
| Is loading fast enough? | Start to an empty window; parsing a real file; decoding and hashing a real MP3 of five minutes | P7, P8, P9 |
| Is the clock good? | A click track through `cpal` with the playhead of section 4.5, by eye and ear; and what the device does with 44.1 kHz | P14 |
| Where does egui's text stand? | A label in Arabic, one in Hindi, one in Japanese | Section 4.3, shaping |

Also: set the workspace up (section 4.1), commit `Cargo.lock`, and
have `cargo test`, `clippy` and `fmt` run clean on it.

**Done when** section 9 holds the numbers, each open question has an
answer, and the owner has seen them: the specification leaves it to
the owner whether both viewers are then built
([README](../spec/README.md), open point 5).

### R1. The reader (small)

The crate `xas`, at the basic level of
[schemas/xas2.md](../../schemas/xas2.md), section 5: header,
descriptor, index, every stream decoded to `f32` per signal; the four
operations; the refusals with their messages; checksums on request.

**Passes:** C1, C2.

### R2. The model (medium)

`viewer-core`, without the derived data: signals, stems, tuning
([data.md](../spec/data.md), section 3); the page table resolved
([pages.md](../spec/pages.md)); musical time, the Now panel, values
under the pointer, the selection, the summary (sections 6 to 10);
pairing and reload (sections 1 and 5).

**Passes:** C3 to C6, C11, C12.

### R3. Drawing a file (large)

The program opens an XAS file given on the command line and shows its
pages. No audio.

- The frame, the view, zoom and pan ([window.md](../spec/window.md),
  sections 3 and 7).
- Levels for curves and images
  ([derived-data.md](../spec/derived-data.md), section 2).
- Every renderer of [drawing.md](../spec/drawing.md), section 4, but
  the waveform and the spectrogram; lane kinds and axes (section 3);
  options (section 5); labels; the ruler (section 6); the grid and a
  playhead that is only a value (section 7); picking (section 9).

**Passes:** every page of the conformance file and of a real
`standard` file draws; side by side with the Qt viewer the differences
are listed in section 10 and settled. The frame times of R0 still hold
with real renderers.

### R4. The window (medium)

The rest of [window.md](../spec/window.md): transport, navigator
([drawing.md](../spec/drawing.md), section 8), header of a page,
banner, the three panels, the summary, the tree of the "All" page,
status bar, menus, keys, help, follow modes, settings.

**Passes:** every row of the tables of [window.md](../spec/window.md),
sections 7 and 8, checked by a test of the state where it can be, and
by hand and noted where it cannot.

### R5. Audio (large)

`viewer-audio`: decoding, the part analysed, the hash, the checks of
[data.md](../spec/data.md), section 4, the alignment check, resampling
for the device, the engine, the playhead, devices, the latency offset.

**Passes:** C9, C10, C13; P14 by eye and ear on a click track, at 44.1
and at 48 kHz; no drop-out while a page is being drawn (P6).

### R6. Waveform and spectrogram (medium)

Waveform levels, the window of samples for the closest zoom, the
transform of section 4.8, tiles and their coarser copies, the two
renderers of [drawing.md](../spec/drawing.md), section 4.6, the
navigator's waveform, and the messages of a lane that waits
([data.md](../spec/data.md), section 2).

**Passes:** C7, C8; a note of a real track sits on its pitch under the
piano roll; P9 and P10.

### R7. Files (small)

The whole command line, the open dialog, dropped files, completing a
track, loading in the order of [data.md](../spec/data.md), section 2,
with each part shown when ready, the watcher, reload on change and by
hand, `--no-watch`.

**Passes:** the loop of [data.md](../spec/data.md), section 5, by
hand: run `sonosthesia-audio bake` on a track on view and see the new
file within P12, without a break in playback.

### R8. Export (small)

Section 4.9: selections, resolving, the writer, the panel, *Export
again*, the `Subset` row of the summary
([export.md](../spec/export.md); [data.md](../spec/data.md),
section 10).

- The writer and `resolve` can be written as soon as R1 is done; the
  panel needs R4.
- C15 needs `fixtures/export/`, which the Python side makes
  ([docs/Phase3.md](../../docs/Phase3.md), milestone M2). If it is not
  there yet, test the writer against our own reader, as
  [conformance.md](../spec/conformance.md), section 3, says, and note
  in section 10 that C15 is owed.

**Passes:** C15; a subset of a real file opens in this viewer, in the
Qt viewer and in the Unity reader; P15.

### R9. Performance and finish (medium)

- The bench mode; every budget measured on the reference track and the
  long track; what misses is fixed or recorded with its reason.
- A page-by-page comparison with the Qt viewer on two real tracks.
- A release build for Windows; the size of the executable and the time
  to an empty window (P7) noted.
- [README.md](README.md) for a user, with the licences of what is
  shipped; [docs/Viewer.md](../../docs/Viewer.md) and the state column
  of [the specification's README](../spec/README.md) updated.
- A workflow that builds executables for other systems, and any
  release, are for the owner to ask for.

**Passes:** C14, with P1 to P13 in section 9.

## 7. Risks

| # | Risk | Seen in | If it happens |
| --- | --- | --- | --- |
| 1 | `symphonia` is not to the sample on MP3 or Ogg | R0, C9 | The alignment check finds and applies the offset, and the banner then warns on every such file. If that means a warning on every MP3, take the decoder's known offset out after decoding, and keep the check as the judge |
| 2 | Hundreds of clipped labels make hundreds of draws | R0 | An atlas of our own, section 4.3 |
| 3 | Lyrics in a script egui does not shape | R0 | `cosmic-text` for lane labels; the panels recorded as a difference. This is the one place where the web version is plainly better served, and the owner should know before choosing |
| 4 | The interfaces of egui, wgpu and cpal move between releases | Always | Pin, and upgrade as a piece of work of its own |
| 5 | The device does not play the file's rate | R0, R5 | Section 4.5: it is expected on Windows |
| 6 | Start-up is slow because the graphics device takes long to make | R0 | Try the other backend of the system (DX12 or Vulkan on Windows); show the window before the device is asked for anything heavy |
| 7 | Memory on the long track: 45 minutes of stereo floats is 1 GB, and the resampled copy as much again | R0 | Resample in place of the decoded copy only after the waveform and the transform are done, or keep the copy for playback as 16-bit. P13 is stated for the reference track |
| 8 | macOS and Linux are not looked at | R9 | The plan is built and measured on Windows. Say in the README what was run where |

## 8. Decisions

Taken with the owner on 2026-12-10, in
[the specification](../spec/README.md): Python is not required; there
is a web version and a Rust version, each with a plan.

Taken in writing this plan, without the owner. Each can be changed at
R0:

| # | Question | Decision |
| --- | --- | --- |
| 1 | Window | egui through eframe |
| 2 | Lanes | wgpu in egui's paint call-backs, not egui's own shapes: a curve drawn as an egui shape is built on the processor each frame, which is what the Qt viewer does wrong |
| 3 | Decoding | `symphonia`, no C library |
| 4 | Output | `cpal`, the audio resampled once when the device refuses the rate |
| 5 | Crates | Four, with the reader alone in its own |
| 6 | Name of the program | `xas-viewer` |
| 7 | Systems | Built and measured on Windows first |

Licences of what is shipped (filled at R0 from `Cargo.lock`):

| Crate | Licence |
| --- | --- |
| | |

**Open, for the owner:** the name of the program; whether executables
are published with a release of the repository, and for which systems.

## 9. Measurements

Filled by R0 and R9. One block per run: the date, the commit, the
machine, its graphics, the display and its scale, the backend, the
track.

**Versions taken** (R0):

| Crate or tool | Version |
| --- | --- |
| | |

**Reference track and long track** (name, length, rate, profile,
number of streams; the files are not committed):

| Track | |
| --- | --- |
| | |

**Decoding** (R0), per file of `fixtures/audio/`: length, clicks,
verdict.

**Frames** (R0, R9), per page and mode: median, 95th percentile,
largest, frames. Against P1 to P5.

**Loading** (R0, R9): P7 to P13.

## 10. State

| Milestone | State | Notes |
| --- | --- | --- |
| R0 Measure | Not started | |
| R1 The reader | Not started | |
| R2 The model | Not started | |
| R3 Drawing a file | Not started | |
| R4 The window | Not started | |
| R5 Audio | Not started | |
| R6 Waveform and spectrogram | Not started | |
| R7 Files | Not started | |
| R8 Export | Not started | Needs `fixtures/export/` for C15 |
| R9 Performance and finish | Not started | |

**Spec changes** since this plan was written:

- 2026-12-10: [export.md](../spec/export.md) added at the owner's
  request, with C15 and P15. Covered by section 4.9 and milestone R8.

**Spec changes** made by the web version that this one must follow:

- 2026-12-10 (web W1): [data.md](../spec/data.md), section 10: the
  size of a stream on the Streams tab is the sum of the *payload* sizes
  of its chunks (`payloadSize` of the index), not the stored sizes.
  That is what the Qt viewer and `fixtures/viewer/summary.json` do.
- 2026-12-10 (web W4): [conformance.md](../spec/conformance.md), C10:
  `match` at the offsets listed is checked to `0.04`, not `0.01`, where
  the MP3 decoder clips at full scale. The browsers' decoders do; the
  reference keeps the peaks of `drums.mp3` above full scale. A Rust
  decoder that keeps them is held to `0.01`.

**Differences from the Qt viewer** found when comparing, and how each
was settled:

- None yet.
