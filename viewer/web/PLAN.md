# Web viewer: plan

A viewer of XAS files that runs in a browser, written in TypeScript and
drawn with WebGL2. It does what [the specification](../spec/README.md)
says and needs neither Python nor a server: the built viewer is a folder
of static files.

| | |
| --- | --- |
| State | Planned on 2026-12-10; W0 to W9 done by 2026-12-11 (section 10). Owed: C15 (waits for `fixtures/export/`), the page-by-page comparison with the Qt viewer, and P6 and P14 by ear |
| Written for | The agents and engineers who build it, starting from this document and the repository alone |
| Next step | What the owner settles of what is owed (section 10, *W9*); putting it on a public host when the owner asks |

## 1. How to use this plan

1. Read [AGENTS.md](../../AGENTS.md) at the root. Its rules hold here:
   commit and push only when asked, never push a tag, British spelling,
   decisions with the owner are recorded and not reopened.
2. Read the specification, all of it: [viewer/spec/](../spec/README.md).
   It is about 1,800 lines and is the contract. This plan says how the
   web version meets it and never repeats it.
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
[the Rust plan](../rust/PLAN.md), section 10, so that the other
implementation follows. Do not make the web version differ quietly.

**When a fixture and the code disagree,** find out which is wrong before
changing either ([conformance.md](../spec/conformance.md), section 4).
Do not regenerate fixtures to make a test pass.

## 2. Before starting

Nothing of the web toolchain was installed on the owner's machine
(Windows 11) on 2026-12-10: no Node.js, npm, bun or deno. Ask the owner
before installing anything on it. With the owner's leave, W0 installed
Node.js (with winget) and Playwright's Chromium and Firefox the same
day; the versions are in section 9.

On that machine, Git Bash does not have Node.js on its `PATH` until a
new shell is started (`export PATH="/c/Program Files/nodejs:$PATH"`),
and a shell may start Node with the drive letter in lower case (`c:\`),
which breaks Vitest; `npm test` goes through `scripts/vitest.mjs`,
which corrects it.

| Needed | For | Note |
| --- | --- | --- |
| Node.js, the current long-term release, with npm | Build and tests | On Windows: `winget install OpenJS.NodeJS.LTS` |
| The browsers of Playwright | Tests in a browser, the bench | `npx playwright install chromium firefox`, a download of a few hundred MB |
| Chrome or Edge | The reference browser | Installed |
| Python environment of the repository (`.venv`) | Only to regenerate fixtures or to run the Qt viewer beside this one | Not needed to build or test |

Versions are not fixed by this plan. W0 picks the current stable release
of each tool, pins exact versions in `package.json`, commits the lock
file, and writes them in section 9.

The page must be served over `http://localhost` or HTTPS. Opened from
`file://` it has no module workers and no `crypto.subtle`.

## 3. Stack

| Part | Choice | Why |
| --- | --- | --- |
| Language | TypeScript, `strict` | The reader and the model are data code: types pay for themselves |
| Build | Vite | Workers and a static build without configuration |
| Tests without a browser | Vitest, in Node | C1 to C8, C11, C12 and the playhead are pure code |
| Tests in a browser | Playwright (`@playwright/test`) | Decoding, WebGL, Web Audio, the bench |
| Lanes, ruler, navigator | WebGL2, one context | Section 4.3 |
| Everything else on screen | The DOM, without a framework | Section 4.4 |
| Audio | Web Audio: `AudioBufferSourceNode` and `GainNode` | Section 4.5 |
| Decoding | The browser's own (`decodeAudioData`), checked | Section 4.5 |
| Hash | `crypto.subtle.digest` | Native speed |
| Heavy work | Web Workers | Section 4.2 |
| Files | File System Access API where there is one; file input and drop elsewhere | Section 4.6 |
| Writing a subset | A writer of our own; `showSaveFilePicker` where there is one, a download elsewhere | Section 4.9 |

**No runtime dependency to begin with.** The built viewer is our code
only. A dependency is added when a milestone shows the need (a WASM
decoder is the likely one, section 7), with its licence recorded in
section 8. The repository is MIT.

**Browsers.** Chrome and Edge are the reference: everything works
there. Firefox and Safari must show and play a track; they lack file
watching and, in part, the choice of output device, as
[window.md](../spec/window.md), section 9, allows.

## 4. Design

### 4.1 Layout of the folder

```text
viewer/web/
  PLAN.md  README.md  package.json  tsconfig.json  vite.config.ts
  index.html
  src/
    xas/       reader (header, descriptor, index, chunks, CRC-32C), the
               operations: sample, normalised, eventsIn, segmentAt, and
               the writer of subsets
    model/     signals, pages, musical time, Now, Cursor, Selection,
               summary, checks, pairing, reload, selections for export,
               texts of messages
    derived/   waveform levels, levels for curves and images, FFT,
               decimation, constant-Q transform
    audio/     header sniffing, decoding, the part analysed, alignment,
               engine, playhead clock, output device
    gl/        context, programs, data on the processor, label atlas,
               one module per renderer, the frame
    ui/        window, transport, page list, header, banner, panels,
               summary, tree, status, menu, keys, settings, help, the
               export panel
    host/      opening, dropping, folders, handles, watching
    workers/   entry points of the workers
    bench/     bench mode
    main.ts
  test/
    unit/      Vitest: conformance C1 to C8, C11, C12, C15, and unit
               tests
    browser/   Playwright: C9, C10, C13, drawing smoke tests, bench
  scripts/     bench.mjs (npm run bench), vitest.mjs (npm test)
  bench-results/  the JSON of each bench run; not committed
```

- `xas/`, `model/` and `derived/` import nothing of the browser (no
  DOM, no WebGL, no Web Audio). That is what lets them run in Node and
  in a worker, and what a test relies on.
- The page table is imported from `../spec/pages.json`, not copied.
- Tests read `../../fixtures/` by path. Nothing is copied from there.

### 4.2 Threads

| Thread | Does | Never does |
| --- | --- | --- |
| Main | Input, the DOM, one WebGL frame per display refresh, starting and stopping audio nodes | Parsing, hashing, level building, transforms, anything over a millisecond or two that is not drawing |
| Load worker | Reads the XAS file: header, descriptor, index, every stream to typed arrays; later the checksums | |
| Derive worker | Waveform levels, the peak envelope of the alignment check, levels for curves and images | |
| Transform workers | The spectrogram, an octave each (section 4.8) | |
| The browser's audio thread | Playback, through nodes | Run our code: there is no worklet in the design |

- Typed arrays cross between threads by transfer, never by copy.
- **The decoded audio is the exception.** `decodeAudioData` exists on
  the main thread only and returns an `AudioBuffer` whose channels
  cannot be transferred. The main thread hands the samples to the
  derive worker in pieces of about a million samples
  (`copyFromChannel` into a fresh array, then transfer), one piece per
  task, so that no task copies for more than a millisecond or two.
  With cross-origin isolation a `SharedArrayBuffer` would do it at
  once; do not depend on it, the usual static hosts cannot send the
  headers it needs.
- Every message carries the number of its load
  ([data.md](../spec/data.md), section 2). A result of an old load is
  dropped on arrival.

### 4.3 Drawing

One `<canvas>` with one WebGL2 context lies under the whole window. The
DOM is laid over it and is opaque except where a plot is. Each frame
draws the navigator, the ruler and the lanes on view, each in its own
viewport and scissor rectangle taken from the layout. One context means
one copy of every texture, and no limit on the number of lanes.

**The frame.** `requestAnimationFrame`, and a frame is drawn only when
something changed: the view, the playhead, the page, the size, data
arriving, the pointer over the playhead. A frame redraws everything on
view from data already on the graphics processor. Nothing is kept from
the frame before: if W0 shows this to be too slow, lanes are drawn to a
texture and reused, and that is a fall-back, not the plan.

**The technique** is that of [performance.md](../spec/performance.md),
section 6. In WebGL2 terms:

| What | How |
| --- | --- |
| Continuous signals, waveform | `RG32F` textures of (lowest, highest) per block, one texture per signal holding all its levels, laid out in rows of 4096 texels. One instanced draw per layer, an instance per pixel column, no vertex buffer but a unit quad. The vertex shader uses `texelFetch` |
| Level factor | 4 for curves, as the waveform has. A column then reads at most five blocks |
| Events (bands, gates, markers, notes, grid lines) | One vertex buffer per stream and renderer, an instance per record, sorted by start, with integer attributes (`vertexAttribIPointer`) for the start and the end in ticks. A frame draws the range of instances found by a binary search |
| Images (heat map, spectrogram, colour strips) | `R8` or `RGBA8` textures in tiles of 4096 columns. A coarser copy is a texture of its own, made by us, before uploading, with the rule of [derived-data.md](../spec/derived-data.md), section 2.1. `generateMipmap` must not be used: it halves the rows too, and averages. `NEAREST` in time. Where a pixel covers several rows, the fragment shader takes the largest of them |
| Colour maps | A 256 by 1 texture each |
| Labels of segments | An atlas: each different text is drawn once with a 2D canvas at the scale of the display and packed in a texture. A label is an instance: its segment in ticks, its row, its rectangle in the atlas. The vertex shader places it 3 pixels inside the segment or the view and clips it to the segment |
| Ruler labels and bar numbers | The same atlas, holding the ten digits, the colon and the full stop |
| Axis labels, captions, the lane's waiting message | DOM. They change only when the page is built or the mode changes |
| Playhead, grid | Lines drawn last in each viewport |

Things that will bite:

- **Precision.** Do all time arithmetic of a frame in JavaScript
  numbers (doubles), and give the shaders the left edge as an integer
  tick or frame and a fraction, plus pixels per tick. Subtract as
  integers in the shader. A time in seconds as a 32-bit float is wrong
  by tens of pixels at the closest zoom on a long track.
- **No NaN or infinity in a texture.** Their handling in GLSL ES is not
  defined. An empty block is stored as lowest `3e38`, highest `-3e38`
  and tested with `lowest > highest`. Values that are not numbers are
  made 0 when the stream is read ([data.md](../spec/data.md),
  section 3).
- **Breaks.** For `position`, `wrap` and pitch lines, prepare the array
  that is drawn (phase taken, Hz converted, unvoiced frames emptied)
  before the levels are built, so that an empty frame is empty at every
  level. Keep, per block, whether it holds a wrap, so that a column is
  not joined across one.
- **The samples themselves.** Below 16 samples a pixel the waveform is
  drawn from samples. Do not upload the track: keep a window of about
  260,000 samples around the view in a texture and replace it when the
  view leaves it.
- **Texture size.** `MAX_TEXTURE_SIZE` may be as low as 2048 by the
  standard and is 8192 or 16384 in practice. Read it, and lay rows and
  tiles out to fit.
- **Cutting a label.** `text` cuts a label with an ellipsis where it
  does not fit. Cut at the pixel and draw the ellipsis as a second
  instance. That differs from the Qt viewer, which cuts between
  letters; note it when comparing.
- **The display's scale.** The canvas is sized in device pixels
  (`ResizeObserver` with `devicePixelContentBoxSize` where there is
  one). Lines are a whole number of device pixels. The atlas is drawn
  again when the scale changes.
- **Losing the context.** On `webglcontextlost`, stop; on
  `webglcontextrestored`, upload everything again from the arrays kept.
- **Allocation.** No array, object or closure is made per frame in the
  drawing path. Uniform values are written into arrays kept for that.

**Vertical scrolling.** The lanes scroll in a container of the DOM, and
the frame reads its offset. If plots are seen to trail their captions,
take the scrolling over: keep the offset ourselves and move the
captions with a transform in the same frame.

**Picking** is done on arrays, not on the picture: the lane from the
layout, then a binary search in its records
([drawing.md](../spec/drawing.md), section 9).

### 4.4 The window

The DOM without a framework: the parts are few, and what changes often
is text in known places.

- One module per part of [window.md](../spec/window.md), section 1.
  Each makes its elements once and has an `update` taking the state.
- State lives in one place (`ui/window`), with a small publish and
  subscribe of our own. No part reads another part.
- Text that follows the playhead (position, tempo, the Now panel) is
  written only when its string changes, at the rates the specification
  gives: 30 a second for the transport, 10 for Now, at most 30 for
  Cursor.
- The layout is a CSS grid; the draggable boundaries are elements that
  change the sizes of its tracks.
- A browser has no menu bar of the system. A menu in the page reaches
  everything the desktop menus do ([window.md](../spec/window.md),
  sections 7 and 9).
- Keys: one listener on the window, `preventDefault` on those the
  viewer takes. Ctrl and wheel together is the pinch of a trackpad:
  treat it as zoom.
- Settings: one JSON value in `localStorage`. Folder handles: IndexedDB.
- Colours and sizes come from [drawing.md](../spec/drawing.md),
  section 2, as custom properties of CSS, shared with the shaders.

### 4.5 Audio

**Decoding.**

1. Sniff the header ourselves to learn the sample rate, the channels
   and the length before decoding: WAV, AIFF, FLAC, MP3 (the first
   frame, and its Xing or LAME tag with the delay and the padding),
   Ogg Vorbis (first and last page), M4A. This gives the length limit
   of [audio.md](../spec/audio.md), section 1, the rate to decode at,
   and what the length must be.
2. Decode with `new OfflineAudioContext(2, 1, rate).decodeAudioData`.
   A context at the rate of the file is what stops the browser from
   resampling.
3. Compare the length with step 1. Browsers have differed on whether
   an MP3 comes back with the encoder's delay removed. If the length
   is that of the whole frames, remove the delay and the padding the
   tag gives.
4. Run the alignment check ([audio.md](../spec/audio.md), section 3).
   It is the judge: whatever a decoder did, a constant offset is found
   and applied.
5. Build one `AudioBuffer` in which sample `n` is tick `n`: the part
   analysed, moved by the offset found. Everything after uses that
   buffer and no arithmetic on offsets.

If a supported browser fails C9 on a format after step 3, that format
gets a decoder of our own, compiled to WASM and run in a worker
(section 7, risk 1).

**Playback** uses nodes only, so that the browser's audio thread does
the work and drawing cannot make it stutter:

| Action of [audio.md](../spec/audio.md), section 4 | Nodes |
| --- | --- |
| Play | A new `AudioBufferSourceNode` into a `GainNode` that ramps from 0 over 5 ms, `start(when, tick / rate)` |
| Pause | Ramp to 0 over 5 ms, then `stop` |
| Seek while playing | The old source ramps down while a new one ramps up |
| Grain | A source of 50 ms whose gain follows a Hann curve (`setValueCurveAtTime`) |
| Volume | One `GainNode` before the destination |
| End | `onended` of the source, when it was not stopped by us |

- The context is `new AudioContext({ sampleRate: rate, latencyHint:
  "interactive" })`, made or resumed on the first press of play: a
  browser refuses sound before a gesture.
- **The playhead** ([audio.md](../spec/audio.md), section 5): each run
  of playback records its starting tick and the context time of its
  `start`. At a frame, `getOutputTimestamp()` gives the context time
  for now, and the tick heard is `start tick + (context time - start
  time - outputLatency - offset) * rate`, kept within the limits of
  that section. The arithmetic is a pure function of those numbers and
  is tested in Node.
- **The engine takes its context as a parameter**, so that C13 runs it
  on an `OfflineAudioContext` and reads the samples it produced.
- Output device: `AudioContext.setSinkId` where there is one.

### 4.6 Files

| Way in | Gives | Watching |
| --- | --- | --- |
| `showOpenFilePicker`, `showDirectoryPicker` (Chrome, Edge) | Handles | Yes: `getFile()` every 0.1 s (W6: once a second would leave P12 to chance), compare `lastModified` and `size` |
| Drop, with `getAsFileSystemHandle` (Chrome, Edge) | Handles | Yes |
| Drop or `<input type="file">` elsewhere | `File` objects | No: the status bar says so |

- **Pairing in a browser.** "The same folder" is what the user handed
  over ([window.md](../spec/window.md), section 9). The pairing rules
  of [data.md](../spec/data.md), section 1, are written against an
  interface with two functions, *list the names beside this file* and
  *open this name*, so that the same code serves a granted folder, a
  set of dropped files, and the tests.
- A folder granted is remembered (the handle in IndexedDB) and offered
  again on the next visit; the browser asks the user again for the
  permission, on a gesture.
- The XAS file is read whole with `arrayBuffer()` and nothing is kept
  open. The reload rules of [data.md](../spec/data.md), section 5, are
  a state machine driven by a clock given to it, tested in Node.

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

Each group is a job for a worker and takes the same number of FFTs.
The signal of a group is transferred to its worker, so nothing is
copied. `librosa.cqt` works this way and is within the tolerance (99.9%
of the strong cells), so the method is known to pass; C8 says whether
the code does.

If JavaScript is too slow for P10, compile the transform to WASM. Do
not start there.

### 4.9 Exporting a subset

[export.md](../spec/export.md): the user ticks signals and the viewer
writes a second XAS file holding those alone. It is the one place where
this viewer writes a file, and it does so in the browser, with no
server and no Python.

**Two pure functions** in `xas/` and `model/`, which run in Node for
the tests and in the load worker in the page:

| Function | Does |
| --- | --- |
| `resolve(descriptor, selection)` | Sections 2.2 to 2.4 of the specification: the kept signals, the unmatched patterns, the notes, the size |
| `writeSubset(source: Uint8Array, selection)` | Section 3: returns the bytes of the subset |

- **Work on the bytes of the source**, not on the decoded arrays. A
  chunk kept whole is one `subarray` copied; a chunk that loses
  components is rebuilt frame by frame from byte ranges worked out once
  per stream. Nothing is decoded and encoded again, so nothing can
  differ.
- **The source is read again** for the export, through its handle or
  the `File` it came from. The load worker need not keep the bytes of
  every file on view.
- **The descriptor** goes through `JSON.parse` and `JSON.stringify`.
  A number comes back as the same 64-bit value, which is what the
  specification asks; `1.0` is written `1`, which is the same JSON
  number. Two things to check at W1, not here: `JSON.parse` refuses
  `NaN`, which Python's writer can produce, and loses integers above
  2^53, which no descriptor holds today.
- **Patterns** are those of the page table: one matcher serves both.

**Saving.**

| Browser | How |
| --- | --- |
| Chrome, Edge | `showSaveFilePicker` with the name offered, then `createWritable`, `write`, `close`. The browser writes beside the target and swaps on `close`, so a reader never sees half a file. `isSameEntry` against the handle of the source gives the refusal of section 4.2 |
| Others | A `Blob` and a link with `download`. The browser chooses the folder, so the status bar names the file and no place |

The selection file is read and written by the same two means.

**The panel** is a `<dialog>` with the tree of the "All" page, built
from the same data and a second set of ticks. A few hundred lines at
most: no virtual list.

**Export again** keeps the selection as data and the handle of the
target. Without a handle (a download), it downloads again.

## 5. Tests

| Run by | What |
| --- | --- |
| `npm test` | Vitest in Node: C1 to C8, C11, C12, C15, the playhead arithmetic of C13, and unit tests |
| `npm run test:browser` | Playwright, Chromium and Firefox: C9, C10, the rest of C13, a smoke test that every page of the conformance file draws without a WebGL error, and that an empty and a silent track do |
| `npm run bench -- <audio> <xas> --vsync` | C14: Playwright starts Chromium on the bench mode of the window (`?bench&xas=&audio=`, W8) for the pair and for its long version (`&long=45`), and writes the JSON of [performance.md](../spec/performance.md), section 5, with the time to an empty window and the memory. `test/browser/bench.spec.ts` runs the bench mode, shortened, on `drums` |
| `npm run check` | `tsc --noEmit` and the linter |

- A test names the conformance test it implements: `C5 musical time`.
- Tests never fetch from the network.
- Cases the fixtures lack (`text`, `gates`, per-stem pages:
  [conformance.md](../spec/conformance.md), section 3) are written by
  hand from the specification, as small descriptors built in the test.
- **Frame times in a browser.** `performance.now()` around our own work
  misses what the graphics process does afterwards. The bench
  therefore records three times per frame: the wall time between
  frames, our own work, and the time on the graphics processor from
  `EXT_disjoint_timer_query_webgl2` (which Chrome has). It runs at the
  display's own rate (`npm run bench -- --vsync`): a frame that costs
  more than a refresh shows as a wall time of two refreshes.
  *Changed at W0.* This plan first said to unlock the frame rate
  (`--disable-frame-rate-limit --disable-gpu-vsync`; the flags still
  exist) so that the time between frames is the cost of a frame. It is
  not: unlocked, the page submits about 2000 frames a second, the
  graphics process falls behind, and the page is held back for 20 to
  130 ms every 100 to 200 ms, while the graphics processor's own time
  stays under 1 ms (section 9). Those stalls are the browser's, and
  measure nothing of ours. Without `--vsync` the script still runs
  unlocked, for comparison.
- **Headless Chromium draws WebGL in software** (SwiftShader) on
  Windows. The bench therefore runs headed by default, and records the
  renderer, which says `SwiftShader` when it is software (risk 10).
- **The graphics processor.** On a machine with two, Chrome chooses one
  for its whole graphics process, and `powerPreference` of the context
  did not change it on the owner's machine: both settings drew on the
  built-in one. The budget names the built-in one, so that is what is
  measured. Sound without a gesture needs
  `--autoplay-policy=no-user-gesture-required`.
- **A synthetic track** for the bench, made in the page when no file is
  given (`?bench&synthetic=45`): fifty continuous signals of noise and
  sines at the frame rate, two thousand labelled segments, twenty
  thousand point events, thirty thousand notes and a spectrogram of
  noise, for the number of minutes asked. It measures frames (P1 to
  P5) on a long track without analysing one.

## 6. Milestones

Each ends with its tests passing, sections 9 and 10 updated, and
nothing committed unless the owner asked. Sizes are relative.

### W0. Measure (small, and it decides the rest)

Answer the open questions with numbers before building. The code may
be rough, but it goes where the real code will go, and what is kept is
kept.

| Question | Measure | Budget |
| --- | --- | --- |
| Is a frame fast enough? | The synthetic track at 5 and at 45 minutes, a page of 35 lanes of three curves each, with 300 labels on view and a spectrogram lane; centred follow, then zooming. On the built-in graphics, at scale 1 and at scale 2 | P1 to P4 |
| Does the browser decode to the sample? | C9 on `fixtures/audio/` in Chromium and Firefox, and Safari when a Mac is at hand: length and clicks per file | [audio.md](../spec/audio.md), section 2 |
| Is the transform fast enough? | The method of section 4.8 on five minutes of noise at 48 kHz, in workers | P10, less P9 |
| Is loading fast enough? | Parsing `fixtures/track/drums.xas` and a real file; decoding and hashing a real MP3 of five minutes | P8, P9 |
| Is the clock good? | A click track played with the playhead of section 4.5, by eye and ear | P14 |
| How much memory? | The page with a real track loaded | P13 |

Also: set the project up (section 4.1), pin versions, and have `npm
test`, `npm run test:browser` and `npm run check` run on an empty
suite.

**Done when** section 9 holds the numbers, each open question has an
answer, and the owner has seen them: the specification leaves it to
the owner whether both viewers are then built
([README](../spec/README.md), open point 5).

### W1. Reader and model (medium)

`xas/` and `model/`, no screen.

- The reader at the basic level of [schemas/xas2.md](../../schemas/xas2.md),
  section 5, with its refusals and messages; CRC-32C (Castagnoli, not
  the CRC-32 of zip) as a table of our own.
- Signals, stems, tuning ([data.md](../spec/data.md), section 3); the
  page table resolved ([pages.md](../spec/pages.md)); musical time, the
  Now panel, values under the pointer, the selection, the summary
  ([data.md](../spec/data.md), sections 6 to 10); pairing and reload
  as pure code (sections 1 and 5).
- Frames of a stream are interleaved, with a codec per component: take
  them apart once into one `Float32Array` per signal. Header fields of
  64 bits are read with `getBigUint64` and made numbers.

**Passes:** C1 to C6, C11, C12.

### W2. Drawing a file (large)

`gl/` and the least of `ui/` that shows a page: a file picker, the page
list, the ruler, lanes. No audio.

- The frame, the view, zoom and pan ([window.md](../spec/window.md),
  sections 3 and 7).
- Levels for curves and images
  ([derived-data.md](../spec/derived-data.md), section 2).
- Every renderer of [drawing.md](../spec/drawing.md), section 4, but
  the waveform and the spectrogram; lane kinds and axes (section 3);
  options (section 5); the label atlas; the ruler (section 6); the
  grid and a playhead that is only a value (section 7); picking
  (section 9).

**Passes:** every page of the conformance file and of a real
`standard` file draws; side by side with the Qt viewer the differences
are listed in section 10 and settled. The frame times of W0 still hold
with real renderers.

### W3. The window (medium)

The rest of [window.md](../spec/window.md): transport, navigator
([drawing.md](../spec/drawing.md), section 8), header of a page,
banner, the three panels, the summary, the tree of the "All" page,
status bar, menu, keys, help, follow modes, settings.

**Passes:** every row of the tables of [window.md](../spec/window.md),
sections 7 and 8, checked by a Playwright test or, where that cannot
be done, by hand and noted.

### W4. Audio (large)

`audio/`: sniffing, decoding, the part analysed, the hash, the checks
of [data.md](../spec/data.md), section 4, the alignment check, the
engine, the playhead, the output device, the latency offset.

**Passes:** C9 and C10 in Chromium and Firefox; C13; P14 by eye and ear
on a click track; no drop-out while a page is being drawn (P6).

### W5. Waveform and spectrogram (medium)

`derived/` and the two renderers of [drawing.md](../spec/drawing.md),
section 4.6: waveform levels, the window of samples for the closest
zoom, the transform of section 4.8 in workers, tiles and their coarser
copies, the navigator's waveform, and the messages of a lane that
waits ([data.md](../spec/data.md), section 2).

**Passes:** C7, C8; a note of a real track sits on its pitch under the
piano roll; P9 and P10.

### W6. Files (medium)

`host/`: opening, dropping, a folder granted and remembered, pairing
in the browser, completing a track, loading in the order of
[data.md](../spec/data.md), section 2, with each part shown when
ready, reload on change and by hand.

**Passes:** the loop of [data.md](../spec/data.md), section 5, by hand
in Chrome: run `sonosthesia-audio bake` on a track on view and see the
new file within P12, without a break in playback. In Firefox the
status bar says there is no watching.

### W7. Export (medium)

Section 4.9: selections, resolving, the writer, the panel, saving,
*Export again*, the `Subset` row of the summary
([export.md](../spec/export.md); [data.md](../spec/data.md),
section 10).

- The writer and `resolve` can be written as soon as W1 is done; the
  panel needs W3, and saving needs W6.
- C15 needs `fixtures/export/`, which the Python side makes
  ([docs/Phase3.md](../../docs/Phase3.md), milestone M2). If it is not
  there yet, test the writer against our own reader, as
  [conformance.md](../spec/conformance.md), section 3, says, and note
  in section 10 that C15 is owed.

**Passes:** C15; a subset of a real file, written in Chrome and in
Firefox, opens in this viewer, in the Qt viewer and in the Unity
reader; P15.

### W8. Performance (medium)

The bench mode of [performance.md](../spec/performance.md), section 5,
as `?bench`; the run through Playwright; every budget measured on the
reference track and the long track; what misses is fixed or recorded
with its reason.

**Passes:** C14, with P1 to P13 in section 9.

### W9. Finish (small)

- A page-by-page comparison with the Qt viewer on two real tracks.
- The static build (`npm run build`), with relative paths so that it
  runs from any folder of a host.
- [README.md](README.md) for a user; [docs/Viewer.md](../../docs/Viewer.md)
  and the state column of [the specification's README](../spec/README.md)
  updated.
- Putting the viewer on a public host is publishing. It is done when
  the owner asks, not as part of this milestone.

## 7. Risks

| # | Risk | Seen in | If it happens |
| --- | --- | --- | --- |
| 1 | A browser's MP3 or Ogg decoding is not to the sample | W0, C9 | Step 3 of section 4.5 covers a delay left in. The alignment check covers any constant offset. Failing both, a WASM decoder in a worker for that format: check its licence against MIT, and its speed against P9 |
| 2 | Per-pixel work on the Baked page is too much for built-in graphics at scale 2 | W0 | The technique costs per column, not per pixel. If a frame is still late, draw lanes to a texture and reuse it while only the playhead moves |
| 3 | The transform misses P10 | W0 | WASM for the FFT and the kernels; more workers |
| 4 | Text: thousands of different labels on a lyrics page | W2 | Draw labels into the atlas in slices of a few milliseconds, the ones on view first |
| 5 | Memory on the long track: 45 minutes of stereo floats is 1 GB before anything else | W0 | A tab on a desktop is normally given that much. If it is not, there is no way round it: an `AudioBuffer` holds floats. The limit of [audio.md](../spec/audio.md), section 1, would then have to be lower in a browser, which is a change of the specification for the owner to decide |
| 6 | The collector pauses a frame | W8 | Section 4.3, allocation. Find the source with the profiler, do not guess |
| 7 | No watching outside Chrome and Edge | Known | Allowed by [window.md](../spec/window.md), section 9 |
| 8 | A key belongs to the browser | W3 | Every action is also in the menu of the page |
| 9 | Measuring frames wrongly | W0 | Section 5: the time between frames with the rate unlocked, not our own work alone |
| 10 | A machine without a graphics processor draws WebGL in software | W8 | Say so in the status bar when the renderer reported is a software one; no budget holds there |
| 11 | The reference for export is not built when W7 starts | W7 | The writer is tested against our own reader until `fixtures/export/` exists; C15 is then run, and any difference settled against the specification before either side is changed |

## 8. Decisions

Taken with the owner on 2026-12-10, in
[the specification](../spec/README.md): Python is not required; there
is a web version and a Rust version, each with a plan.

Taken in writing this plan, without the owner. Each can be changed at
W0:

| # | Question | Decision |
| --- | --- | --- |
| 1 | Drawing | WebGL2, not WebGPU: it is in every browser, and nothing here needs more |
| 2 | Framework for the window | None |
| 3 | Decoding | The browser's, checked and corrected; a WASM decoder only where that fails |
| 4 | Playback | Nodes of Web Audio, no worklet |
| 5 | Runtime dependencies | None to begin with; each one added is listed here with its licence |
| 6 | Reference browsers | Chrome and Edge; Firefox and Safari without watching |
| 7 | Where the viewer is hosted | Not decided; nothing is published without the owner |
| 8 | Writing subsets | In the page, by a writer of our own: the viewer has to work with no Python and no server |

Dependencies added:

| Package | For | Licence | Milestone |
| --- | --- | --- | --- |
| None at run time | The built viewer is our code only | | W0 |

The tools of section 3 (TypeScript, Vite, Vitest, Playwright, ESLint
with `typescript-eslint`, `@types/node`) are development dependencies,
pinned in `package.json` and listed in section 9; none of them is in the
built viewer. All are MIT or Apache 2.0.

Taken with the owner on 2026-12-10, at W4:

| # | Question | Decision |
| --- | --- | --- |
| 9 | Ogg Vorbis decoded short (Chromium returns 128 samples too few) | Pad, then check: in every browser, when the decoded length is short of the header's (the last page's granule) by less than 2048 samples, silence is added at the end and the length check is made after |
| 10 | The playhead formula | `getOutputTimestamp().contextTime` is the time heard, as the Web Audio standard defines it: `outputLatency` is not taken off again. The other reading stays on `?clock` (a box). P14, by eye and ear, is owed by the owner |
| 11 | C10 in the browsers | The browsers' MP3 decoders clip at full scale (Firefox's also rounds to 16 bits); the reference keeps the peaks of `drums.mp3` above it. `match` is checked to 0.04 for such a decoder, 0.01 otherwise; the rest of C10 is unchanged. A spec change (section 10) |

**Open, for the owner:** whether the viewer is put on a public address
(GitHub Pages would do: it is a static folder), and whether it should
install as an application of the system, which would let a `.xas` file
be opened with it from the file manager in Chrome and Edge.

## 9. Measurements

Filled by W0 and W8. One block per run: the date, the commit, the
machine, the display and its scale, the browser and its version, the
track.

**Tools pinned** (W0, 2026-12-10):

| Tool | Version |
| --- | --- |
| Node.js | 26.15.0 (LTS), npm 11.21.3 |
| TypeScript | 6.0.3 |
| Vite | 8.4.2 |
| Vitest | 5.1.2 |
| Playwright | 1.65.2: Chromium 159.0.8154.6, Firefox 159.0 |
| ESLint | 10.16.0, `@eslint/js` 10.0.1, `typescript-eslint` 8.75.0 |
| `@types/node` | 26.6.12 |

**The machine** of every W0 run: the owner's laptop, Windows 11 Pro
(10.0.26200), Intel Core i7-11800H (8 cores, 16 threads), 32 GB, Intel
UHD Graphics (built in) and an NVIDIA GeForce RTX 3060 Laptop GPU. The
built-in display at 1920 by 1080, 144 Hz. Window of 1500 by 950 logical
pixels at scale 1 and 2. Chromium 159 of Playwright, headed. Measured
at commit 7fcf809 with the W0 work not committed.

**Reference track and long track** (name, length, rate, profile,
number of streams; the files are not committed):

| Track | |
| --- | --- |
| Reference | `ES_jonquilla.mp3` and `.xas` from the owner's `music` folder beside this repository: 4.1 minutes (247.7 s), 48 kHz, MP3 of 9.9 MB, XAS of 6.2 MB. No track of 5 minutes was at hand; the budgets were checked on this one and scale with length |
| Second | `Anubis.mp3` and `.xas`, same folder: 3.0 minutes, 48 kHz, XAS of 4.5 MB (the track of the Qt viewer's measurements, [performance.md](../spec/performance.md), section 1) |
| Long | The synthetic track of section 5 at 45 minutes, for frames. No real track of 45 minutes was at hand |

**Decoding** (W0), per browser and file of `fixtures/audio/`, by
`test/browser/w0-decode.spec.ts`: the browser's own decoder, in an
`OfflineAudioContext` at the rate of the file.

| File | Chromium 159 | Firefox 159 |
| --- | --- | --- |
| `clicks-44100.wav`, `.flac`, `clicks-48000.wav`, `.flac`, `clicks-48000-mono.wav` | Length and every click exact | Length and every click exact |
| `clicks-44100.mp3`, `clicks-48000.mp3` | Length and every click exact: the decoder removes the delay and the padding of the LAME tag itself | Same |
| `clicks-44100.ogg`, `clicks-48000.ogg` | Clicks on the reference's samples; **128 samples short at the end** (44109 for 44237, 48009 for 48137) | Length and every click exact |

So risk 1 does not happen for MP3 in either browser. The one fault is
Chromium dropping the end of an Ogg Vorbis file; W4 decides what to do
(section 10). Header sniffing (`src/audio/sniff.ts`) gives the
reference length, rate and channels of all nine files and of
`drums.mp3`, by its unit test.

**Frames** (W0), on the synthetic track (`?bench`), Intel UHD Graphics,
at the display's rate (section 5). Each mode is that of
[performance.md](../spec/performance.md), section 5: play with follow
off and centred follow 5 s each, zoom 3 s. Times in ms: the graphics
processor's time, median / 95th percentile / largest, and the frames
whose wall time went over 16 ms. Our own work on the main thread was
at most 0.8 ms at the 95th percentile in every run.

| Scale | Length | Layout | On view | Play | Follow | Zoom | Over 16 ms |
| ---: | ---: | --- | --- | --- | --- | --- | ---: |
| 1 | 5 min | page | 5 lanes, 305 labels | 0.6 / 0.7 / 1.3 | 0.6 / 0.7 / 1.5 | 0.7 / 1.0 / 1.7 | 0 |
| 1 | 5 min | dense | 43 lanes, 305 labels | 2.2 / 2.6 / 3.1 | 2.2 / 2.6 / 3.4 | 2.3 / 3.4 / 4.2 | 0 |
| 1 | 45 min | page | 5 lanes, 326 labels | 0.6 / 1.0 / 1.4 | 0.6 / 1.0 / 1.6 | 0.6 / 1.5 / 2.3 | 0 |
| 1 | 45 min | dense | 43 lanes, 326 labels | 2.3 / 2.8 / 4.0 | 2.2 / 2.9 / 4.3 | 2.5 / 5.0 / 5.6 | 0 |
| 2 | 5 min | page | 5 lanes | 3.1 / 3.7 / 4.5 | 3.2 / 4.1 / 5.3 | 3.2 / 4.1 / 4.7 | 0 |
| 2 | 5 min | dense | 43 lanes | 6.3 / 8.7 / 16.0 | 6.0 / 8.3 / 12.8 | 5.9 / 9.1 / 11.0 | 17, 3, 1 |
| 2 | 45 min | page | 5 lanes | 3.1 / 3.7 / 4.4 | 3.2 / 4.2 / 4.7 | 3.0 / 4.6 / 5.4 | 0 |
| 2 | 45 min | dense | 43 lanes | 5.8 / 7.5 / 11.6 | 5.9 / 7.2 / 11.2 | 6.2 / 10.5 / 17.6 | 4, 5, 5 |

- *page*: the lanes at their heights, the page at its top, the costly
  lanes first (spectrogram 240, piano roll of 30,000 notes 240,
  sections, four text lanes of three rows, markers of 20,000 events,
  then 35 lanes of three curves). *dense*: every lane squeezed onto the
  window without captions, curves 9 pixels high: the worst case the
  question asks about, more than a page of the specification ever puts
  on view.
- At scale 2 in the dense layout a frame misses a refresh of 6.9 ms
  now and then (wall time 13.9 ms at the 95th percentile); on a 60 Hz
  display it would not. The cost is fill, not lanes: four times the
  pixels of scale 1 for the same lanes. Risk 2's fall-back is not
  needed for any page as laid out.
- Unlocked (`npm run bench` without `--vsync`), scale 1, 5 min, page:
  median 0.4 ms between frames, but 12 to 46 frames in 5 s over 16 ms,
  each a stall of 20 to 130 ms in our GL calls, with the graphics
  processor at 0.6 / 0.9 / 2.0 ms. Section 5 says why that is not ours.
- What W0 draws: curves (linear), bands, text labels from the atlas
  (cut without the ellipsis), marker stems, notes, the spectrogram from
  tiles and their coarser copies, the navigator's curve, ruler ticks,
  the playhead. Not yet: steps, wraps and breaks, the waveform, colour
  strips, the grid, axis text. W2 checks that the numbers hold with
  them.

**Frames with the renderers of W2** (2026-12-10, the same machine,
display, window and browser, the work of W2 not committed). The bench
draws through the renderers of W2: steps, breaks, fills, the level rule
of section 4.3. Same columns as above.

| Scale | Length | Layout | Play | Follow | Zoom | Over 16 ms |
| ---: | ---: | --- | --- | --- | --- | ---: |
| 1 | 5 min | page | 0.6 / 0.7 / 1.0 | 0.6 / 0.7 / 0.8 | 0.6 / 0.9 / 1.2 | 1, 0, 0 |
| 1 | 5 min | dense | 3.0 / 3.6 / 4.1 | 3.1 / 3.8 / 5.0 | 2.7 / 4.5 / 5.4 | 0 |
| 1 | 45 min | page | 0.6 / 1.0 / 1.3 | 0.6 / 1.0 / 1.3 | 0.6 / 1.6 / 2.0 | 0 |
| 1 | 45 min | dense | 2.7 / 3.2 / 3.7 | 2.8 / 3.5 / 4.5 | 4.0 / 7.3 / 10.4 | 0 |
| 2 | 5 min | page | 3.1 / 5.0 / 9.1 | 3.3 / 3.8 / 7.0 | 3.5 / 4.3 / 6.4 | 1, 0, 0 |
| 2 | 5 min | dense | 9.1 / 15.7 / 27.0 | 9.8 / 16.1 / 38.8 | 9.8 / 15.6 / 19.2 | 71, 78, 40 |
| 2 | 45 min | page | 3.2 / 5.5 / 9.9 | 2.4 / 3.0 / 5.6 | 3.1 / 4.8 / 7.6 | 0 |
| 2 | 45 min | dense | 8.9 / 14.2 / 26.8 | 9.1 / 11.9 / 15.3 | 8.3 / 18.7 / 53.8 | 55, 52, 46 |

- Our own work on the main thread: at most 0.9 ms at the 95th
  percentile in every run.
- Every page layout holds, at both scales and lengths: the graphics
  processor at most 5.5 ms at the 95th percentile, and at most one
  frame over 16 ms in a mode (W0 had none; another run had up to 8 at
  scale 2, page, on a warm machine).
- The dense layout at scale 2 measured slower than in W0 in every run
  of W2, and so did the code of W0 itself, run again in the same hour
  from a worktree of its commit: 7.3 / 8.9 and 8.3 / 13.0 ms in play,
  5 and 45 minutes, against 5.8 to 6.3 recorded at W0. The machine was
  slower then (warm after runs one after another). Compared under the
  same conditions, W2 costs about a tenth more than W0 in that case:
  the reads of the edges for steps and breaks. It misses a 144 Hz
  refresh at scale 2 either way and would not on a 60 Hz display; no
  page as specified is that dense. W8 measures it again, cold.
- A first version of W2 chose the level whose blocks are a quarter of a
  column, for a tighter envelope (up to 17 reads a column). In the
  dense case at scale 2 its 95th percentile was 12 to 13 ms against
  8 to 11 with the rule of section 4.3, measured one after the other;
  it was put back to the rule of
  section 4.3: the coarsest level whose blocks are no longer than the
  column, at most five reads.

**Building a page** (W2, P5 is at most 100 ms from choosing a page to
its first frame): the plans of its lanes, the levels of its curves, its
images and the uploads, on the main thread, the first time a page is
shown (later visits take under 1 ms: everything stays on the graphics
processor for the track). Chromium / Firefox, ms, by
`TIMES=1 npx playwright test viewer`:

| Track | Overview | Signal | Onsets | Time | Harmony | Others |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Jonquilla | 2.4 / 3 | 45.7 / 39 | 6.4 / 4 | 13.7 / 12 | 18.0 / 15 | at most 8 |
| Anubis | 1.3 / 2 | 36.9 / 27 | 5.0 / 4 | 8.8 / 8 | 10.8 / 10 | at most 6 |

Signal is the heat map of 24 rows (19 ms to make its bytes, 11 to
make its coarser copies and upload them) and the levels of its curves
(15 ms). Label texts are drawn into the atlas in slices of 4 ms a
frame, those on view first (risk 4): before that, Time took 53 ms and
the Overview 64 ms the first time.

**Loading** (W0), in Chromium, the bytes in hand (read from the disk
by the test), each the first load of a new browser. The XAS file is
read in the load worker, the audio decoded and hashed at once, the
samples handed to the derive worker in pieces of 2^20, the waveform
levels built there, then the spectrogram on nine transform workers.

| | Jonquilla, 4.1 min | Anubis, 3.0 min | `drums`, 14 s | Budget |
| --- | ---: | ---: | ---: | --- |
| XAS read, every stream in typed arrays on the main thread (P8 less drawing) | 144 ms | 131 ms | 21 ms | P8 0.3 s |
| Checksums (P11) | 34 ms | 23 ms | 4 ms | 1 s |
| Decoding the MP3 | 842 ms | 501 ms | 22 ms | |
| SHA-256 of the MP3 (`crypto.subtle`) | 22 ms | 15 ms | 2 ms | |
| Decoded, hashed, waveform levels built (P9; the alignment check not yet) | 1.25 s | 0.76 s | 49 ms | 2 s |
| To the spectrogram's 8-bit grid (P10) | 3.44 s | 2.52 s | 0.25 s | 4 s |
| Longest piece handed over on the main thread | 6.8 ms | 4.7 ms | 2.0 ms | A frame |

An earlier run in a browser already warm gave Jonquilla 67, 20, 603,
17, 818 and 1945 ms on the same rows.

**The transform alone** (P10 less P9: 2 s): five minutes of noise at
48 kHz, from the samples handed to the derive worker to the 8-bit grid:
1.94 s the first time, 1.75 s warm, in Chromium. Each of the nine
groups takes 0.9 to 1.0 s on its worker; the halving of the rate,
sequential in the derive worker, is the rest. In Node on one thread a
group takes 0.33 to 0.48 s and the halving 0.5 s
(`TIMING=1 npm test`). Its accuracy: C8 passes, 99.98% of the strong
cells within 8 (the Qt viewer has 99.94%), worst 9.

**Memory** (W0, P13 400 MB): the private bytes of every process of the
browser, before and after a track is loaded, garbage collected, in MiB
(`--js-flags=--expose-gc`):

| | Before | After | Held by the page |
| --- | ---: | ---: | ---: |
| Jonquilla, 4.1 min | 255 MB | 724 MB (+469) | 110 MB: the audio 91, the streams 12, the spectrogram 7 |
| Anubis, 3.0 min | 246 MB | 617 MB (+371) | 81 MB |

P13 is missed by the browser as a whole: the page holds what it should,
and the rest is the workers. The derive worker keeps three arrays the
length of the track (lowest, highest, mono: 143 MB on Jonquilla) and
the halved signals, the transform workers their magnitudes in floats,
and `decodeAudioData` its own copy of the file; workers are kept alive
and not collected by the `gc` of the page. What W4 and W5 change: the
derive worker builds level 0 per piece and keeps no full-length arrays
but the mono signal, and lets it go once halved; transform workers
drop their floats once quantised and the pool ends idle workers.
Measured again at W8.

**The clock** (P14): not measured. `?clock` plays a click track made in
the page, with the playhead of section 4.5 drawn over the clicks and a
square that lights when it crosses one; it needs a person, by eye and
ear, on a wired output. It also lets the person compare the formula
with and without `outputLatency` (section 10).

**W4, the audio of a track**, from the files handed over to playable:
read, decoded and hashed, the alignment check, the buffer built
(`TIMES=1 npx playwright test playback -g "real tracks"`, headless,
2026-12-10). P9 allows 2 s, with the waveform (W5):

| | Chromium: decode | alignment | playable | Firefox: decode | alignment | playable |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Jonquilla, 4.1 min, MP3 | 523 ms | 372 ms | 1329 ms | 995 ms | 380 ms | 1452 ms |
| Anubis, 3.0 min, MP3 | 398 ms | 310 ms | 1038 ms | 651 ms | 296 ms | 998 ms |

The alignment check uses at most 2000 frames whatever the length, so
its time is nearly the same for every track; it runs on the main
thread in slices of 8 ms. Every check passes on both tracks in both
browsers, the offset found 0.

**W5, the waveform and the spectrogram** (P9, P10), from the files
handed over, in the window, with the same test (headless, 2026-12-10):

| | Chromium: playable | waveform | spectrogram | Firefox: playable | waveform | spectrogram |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Jonquilla, 4.1 min, MP3 | 1388 ms | 1699 ms | 2962 ms | 1542 ms | 1804 ms | 3301 ms |
| Anubis, 3.0 min, MP3 | 1159 ms | 1396 ms | 2314 ms | 1178 ms | 1394 ms | 2474 ms |

P9 (2 s to playable with the waveform) and P10 (4 s to the
spectrogram) are met on both tracks in both browsers. The waveform
comes about 0.3 s after the audio is playable: the mono signal is
handed to the derive worker in pieces of 2^18 samples, one per task,
and level 0 is built as they arrive. The spectrogram's groups go to
the transform workers one at a time as they are halved, so the first
groups are computed while the later ones are still being made.

**W4, C10 in the browsers**: `match` of `drums.mp3` against
`track.expected.json`:

| Offset | Reference | Chromium | Firefox |
| ---: | ---: | ---: | ---: |
| 0 | 1.000 | 0.983 | 0.969 |
| ±1 | 0.997 | 0.980 | 0.966 |
| 64 | 0.880 | 0.866 | 0.854 |
| 512 | 0.515 | 0.514 | 0.512 |
| 1105 (shifted, found) | 1.000 | 0.983 | 0.969 |

The 18 frames that fail at 0 in Chromium are those whose stored peak is
above 0 dB (up to +1.54): the decoder returns at most 1.0. Firefox
fails 15 more, quiet frames near -60 dB, which it rounds to 16 bits
(decision 11).

**W6, reload on change** (P12): from the rewritten file complete to the
new XAS side read, `TIMES=1 npx playwright test files -g P12`
(2026-12-10). The rewrite is played as `bake` writes: the file with its
header blank (refused), then whole 0.6 s later.

| | Chromium | Firefox |
| --- | ---: | ---: |
| Paused | 263 to 676 ms headless; headed 336 to 343 | 21 to 362 ms |
| Playing | 1.4 to 2.4 s headless; headed as paused | 335 to 385 ms |

P12 (0.5 s, of which 0.3 s is the wait) is met in Firefox and in
Chromium headed; headless Chromium goes over it at times. The handle is looked at
every 0.1 s and each try made when it is due. A try of the blank file is
due every 0.25 s, so the whole file can be read before its own change is
noticed (Firefox's 21 ms). Headless Chromium draws WebGL in software on
the page's thread, so while playing (a frame per refresh) the watch
waits for frames; headed, on the GPU, it does not.

**W7, writing a subset** (P15): from *Export…* to the file written, on
the reference track (6.2 MB), `TIMES=1 npx playwright test export -g P15`
(headless, 2026-12-10). Chromium writes through a handle of the
private file system, Firefox through a download.

| | Chromium | Firefox |
| --- | ---: | ---: |
| Every signal (chunks copied) | 34 to 52 ms | 35 to 52 ms |
| Three components of a stream (chunks written again) | 23 to 25 ms | 28 to 32 ms |

P15 (1 s) is met many times over: the source is read again, the
subset written in the load worker, and saved. The frames drawn meanwhile
(P15 asks for none over P1) are measured at W8.

**W8, the bench mode of the window** (C14), 2026-12-10, at commit
bbbe359 with the work of W8 not committed. The owner's laptop as at W0,
Intel UHD Graphics, window of 1500 by 950 at scale 1 and 2, Chromium
159 of Playwright, headed, at the display's own rate (`--vsync`):
`npm run bench -- ES_jonquilla.mp3 ES_jonquilla.xas --vsync`. The
bench opens the pair in the viewer itself, then on each of the 21
pages and stems of Jonquilla (12 pages, the per-stem ones for each of
mix and four stems) plays 5 s with follow off, 5 s in centred follow,
and zooms about the middle for 3 s; the audio plays through the
engine. Times in ms; the worst page of each mode.

| Run | Mode | Between frames, median / 95th | Our work, 95th / largest | Graphics processor, 95th / largest | Over 16 ms |
| --- | --- | --- | --- | --- | ---: |
| Jonquilla, scale 1 | Play | 7.6 / 8.4 | 0.6 / 1.3 | 1.18 / 2.07 | 6 to 8 in 21 runs of 5 s |
| | Follow | 7.6 / 8.2 | 0.5 / 1.2 | 0.99 / 2.27 | 8 to 10 |
| | Zoom | 7.6 / 8.2 | 0.3 / 0.7 | 1.00 / 1.60 | 4 to 6 |
| Jonquilla, scale 2 | Play | 7.6 / 8.2 | 0.5 / 1.1 | 1.29 / 1.71 | 8 |
| | Follow | 7.6 / 8.3 | 0.5 / 1.1 | 1.36 / 1.86 | 8 |
| | Zoom | 7.6 / 8.5 | 0.3 / 0.7 | 1.53 / 1.80 | 3 |
| Long (Jonquilla × 11, 45.4 min, no audio), scale 1 | Play | 8.0 / 8.2 | 0.5 / 1.0 | 0.90 / 1.42 | 8 |
| | Follow | 8.0 / 8.2 | 0.5 / 1.1 | 0.90 / 1.46 | 11 |
| | Zoom | 8.0 / 8.2 | 0.3 / 0.4 | 1.60 / 1.74 | 3 |
| `conformance.xas`, *Baked* (28 lanes, no audio), scale 1 | Play, follow, zoom | 8.0 / 8.1 | 0.5 / 1.0 | 0.86 / 1.25 | 1, 0, 1 |
| Its long version (× 66, 45.6 min) | Play, follow, zoom | 8.0 / 8.2 | 0.5 / 1.0 | 1.03 / 1.22 | 0, 1, 0 |

- **P1 to P4 are met by every frame the viewer draws.** Our own work
  is at most 0.6 ms at the 95th percentile and 1.3 ms at most; the
  graphics processor at most 1.6 ms at the 95th percentile and 2.3 ms
  at most, on every page and stem, both tracks, both scales, the
  Baked page of 28 lanes included (the Qt viewer: about 180 ms a
  frame there). The time between frames is the display's refresh
  (7.6 to 8 ms that day; 6.9 ms at W0), so its 95th percentile of 8.1
  to 8.5 ms is the refresh, not a cost.
- **Every frame over 16 ms is a pause of 1.0 s** (989 to 1042 ms),
  about one every 10 to 15 s, in every page and mode alike, with or
  without audio, on the empty *All* page too. They are not ours: the
  synthetic page of W0, unchanged since W2 and without them then, had
  them that day too (3 runs of 5 and 45 min: one in 4 of its follow
  modes), and a 4 ms timer in the page ran on through such a pause
  while only `requestAnimationFrame` stopped (the page's thread was
  free; the browser or the display stopped giving frames). Owed: the
  same run on another day, or on the display at 60 Hz, to see them
  gone.
- **P5** (100 ms): at most 47.6 ms on Jonquilla (Signal, mix, the
  heat map), 22.9 Harmony, 16.1 Time, the others under 12; the Baked
  page 12.4. The long track is outside P5's budget (P4 names P1 to
  P3) and takes up to 421 ms for Signal, 181 for Baked, 148 Harmony,
  118 Time, 90 Structure, the others under 100: the heat map's bytes
  and the curves' levels are made on the main thread in proportion to
  the length (11 times Jonquilla's 38 ms). A cost for a later
  milestone if 45-minute tracks matter: those could be made in the
  load worker.
- **Loading** (P8 to P11), in the window, from the pair handed over,
  three runs: first page drawn 132 to 166 ms (0.3 s); playable 1104 to
  1424, with the waveform 1327 to 1632 ms (2 s); the spectrogram 2374
  to 2733 ms (4 s); the checksums 138 to 171 ms (1 s). All met. The
  long track (68 MB) shows its first page at 485 ms and verifies in
  646 ms.
- **P7** (1 s), from the start of the page to the empty window's first
  frame: 564 to 593 ms in a fresh browser (three runs), 106 to 154 ms
  for a later page. The bench's own first page right after the build
  took 1.2 and 2.2 s once each, the machine still busy; 561 ms on a
  third run.
- **P15**: the subset of every signal written in 15 to 20 ms while the
  audio plays; the frames meanwhile 7.5 to 8.5 ms apart, our work 0.6
  ms, none over 16 ms.
- **P13** (400 MB), the private bytes of the browser's processes,
  collected, against the empty window of the same browser:

  | | Empty window | Track loaded | Every page drawn |
  | --- | ---: | ---: | ---: |
  | All processes | 292 MB | 652 MB (+360) | 848 MB (+556) |
  | The page and its workers | 79 | 301 (+222) | 242 |
  | The graphics process | 152 | 248 (+96) | 482 (+330) |
  | The browser and utilities | 61 | 103 | 124 |

  Met once the track is loaded (+360 MB, against +469 at W0: the
  workers no longer hold the track's length, section 10, W4 and W5),
  missed once every page has been drawn (+556). The page holds what it
  should (the audio 95 MB, the streams, a JavaScript heap of 123 MB).
  The graphics process grows by 330 MB while our uploads for every
  page come to 25 MB (`Gpu.bytes`) with the waveform and spectrogram
  textures besides; it settles there (476 to 520 MB over three more
  rounds of every page, zoomed in and out: no leak). What it keeps
  is the browser's (ANGLE on Direct3D 11) and was not looked into
  further. The long track, no audio: 1247 MB in all at the end.
- **P6, P14** are owed by ear, as before; **P12** is W6's.

## 10. State

| Milestone | State | Notes |
| --- | --- | --- |
| W0 Measure | Done 2026-12-10 | Every question has an answer, below and in section 9. Committed as 18e601f |
| W1 Reader and model | Done 2026-12-10 | C1 to C6, C11, C12 pass in `npm test`. See *W1* below |
| W2 Drawing a file | Done 2026-12-10 | Every page of the conformance file, `drums`, Jonquilla and Anubis draws in Chromium and Firefox without an error. See *W2* below |
| W3 The window | Done 2026-12-10 | Every row of window.md, sections 7 and 8, that needs no audio, files dropped or export is checked in `test/browser/window.spec.ts`, in Chromium and Firefox. See *W3* below |
| W4 Audio | Done 2026-12-10 | C9, C10 (with decision 11) and C13 pass in Chromium and Firefox. P14 and P6 are owed by ear. See *W4* below |
| W5 Waveform and spectrogram | Done 2026-12-10 | C7 and C8 pass in `npm test`; P9 and P10 are met on Jonquilla and Anubis in Chromium and Firefox; the notes of Jonquilla's bass sit on their pitch over the spectrogram (by eye). See *W5* below |
| W6 Files | Done 2026-12-10 | Opening, dropping, folders granted and remembered, pairing among what was handed over, watching and reload, in `test/browser/files.spec.ts` in Chromium and Firefox; P12 met (section 9). The loop with `bake` itself is owed by hand: there is no Python on this machine. See *W6* below |
| W7 Export | Done 2026-12-10, C15 owed | The writer is tested against our own reader (conformance.md, section 3) in `npm test`; the panel, saving, the selection file and *Export again* in `test/browser/export.spec.ts` in Chromium and Firefox; P15 met. C15 waits for `fixtures/export/` (Phase 3, M2); opening a subset in the Qt viewer and the Unity reader is the owner's. See *W7* below |
| W8 Performance | Done 2026-12-10, P13 in part | C14: the bench mode of the window runs on the reference track, its long version and the Baked page of the conformance file, in `npm run bench`; P1 to P5, P7 to P11 and P15 met (section 9); P13 met with the track loaded, missed by the browser's graphics process once every page has been drawn. P6 and P14 owed by ear. See *W8* below |
| W9 Finish | Done 2026-12-11, the comparison owed | The static build runs from a folder of a host that is not its root, in Chromium and Firefox (`test/browser/build.spec.ts`). README.md is written for a user; docs/Viewer.md, the READMEs of the repository, of `viewer/` and of the specification say it is built. The page-by-page comparison with the Qt viewer on two real tracks is owed: no Python on this machine. Not published. See *W9* below |

**W0, the answers** (the numbers are in section 9):

| Question | Answer |
| --- | --- |
| Is a frame fast enough? | Yes, on the built-in graphics, for every page as the specification lays it out, at scale 1 and 2, on 5 and 45 minutes: the graphics processor's 95th percentile at most 4.6 ms, our work under 1 ms, no frame over 16 ms. The worst case of every lane squeezed onto the window misses a 144 Hz refresh now and then at scale 2 (95th percentile 7.2 to 10.5 ms). One context and redrawing from data on the graphics processor are kept; drawing lanes to a texture is not needed |
| Does the browser decode to the sample? | MP3, WAV and FLAC: yes in Chromium and Firefox, MP3 gapless in both. Ogg Vorbis: yes in Firefox; Chromium places the clicks on their samples but returns 128 samples too few at the end. Safari not tried (no Mac at hand) |
| Is the transform fast enough? | Yes: 1.75 to 1.94 s for five minutes of noise in nine workers, against the 2 s left of P10. JavaScript, no WASM. C8 passes with 99.98% |
| Is loading fast enough? | Yes: the XAS file of the reference track in 0.14 s, its checksums in 0.03 s, decoded and hashed with its waveform in 1.25 s, the spectrogram at 3.4 s, all from a cold browser |
| Is the clock good? | Owed: by eye and ear, on `?clock`, by the owner |
| How much memory? | Over budget as built: +469 MB for the reference track, against 400 MB, of which the page holds 110 MB. The excess is in the workers and is removable (section 9) |

**W0, what the next milestones take from it:**

- *Measuring frames* (section 5 changed): at the display's rate, with
  the graphics processor's time from the timer query, headed. Not
  unlocked, not headless.
- *Ogg Vorbis in Chromium* (W4): the length check would fail on every
  Ogg file. The proposal: when the decoded length is short of the
  length of the header (the last page's granule) by less than one block
  of Vorbis (2048 samples), pad the end with silence and pass the check,
  as [audio.md](../spec/audio.md), section 3.2, already does for
  samples missing after an offset. It changes nothing of the
  specification if the length check is read as "the length of the
  audio", but is for the owner to accept, since the check is then made
  after a correction. *Accepted at W4* (section 8, decision 9).
- *The playhead formula* (W4): the plan subtracts `outputLatency` from
  the time of `getOutputTimestamp()`, whose `contextTime` the Web
  Audio standard defines as the time being heard already. One of the
  two counts the latency twice. `?clock` shows both; P14 decides.
  *Decided at W4* (section 8, decision 10): not taken off; P14 is still
  owed.
- *Handing the audio over* (W4): pieces of 2^20 samples took up to
  12.9 ms on the main thread once (6.8 ms cold, usually under 5). Use
  pieces of 2^18.
- *Memory* (W4, W5): see section 9.
- *The graphics processor*: `powerPreference` is passed to the context
  but did not move Chrome off the built-in graphics; nothing to do.

**What W0 built**, kept for the milestones that own it:
`src/xas/` (CRC-32C and a reader of the whole file, W1 finishes it),
`src/derived/` (levels, FFT, the transform of section 4.8), `src/audio/`
(header sniffing, the playhead arithmetic), `src/gl/` (context,
curves, rectangles, labels and their atlas, image tiles, solid
rectangles, the view), `src/workers/` (load, derive, transform and
their pool), `src/bench/` (the synthetic track, the bench mode, the
probes, the clock page), `scripts/bench.mjs` and `scripts/vitest.mjs`,
and tests: unit (CRC, reader on both fixtures, sniffing of every
fixture, C8, the playhead arithmetic of C13) and browser (decoding,
a smoke test of the bench page in Chromium and Firefox).

**W1, what was built.** `src/xas/`: the reader refuses as before and
now keeps the descriptor's text; `pyjson.ts` reads JSON as Python
writes it (NaN and Infinity, which `JSON.parse` refuses; a key named
`__proto__` stays a key); `ops.ts` is the basic level of
[schemas/xas2.md](../../schemas/xas2.md), section 6, in seconds with
the reference reader's arithmetic (records kept sorted by start, a
channel filter cached per stream). `src/model/`: `signals.ts` (signals,
stems, tuning), `pages.ts` (the table of `viewer/spec/pages.json`,
imported at build time, resolved; marker rows; lane kinds; Baked and
All), `time.ts` (musical time, the Now panel), `panels.ts` (Cursor and
Selection), `summary.ts` (the four tabs and the checks but alignment),
`pairing.ts` and `reload.ts` (pure, the host and the clock passed in),
`pyfmt.ts` (see below). Tests: one file per subject in `test/unit/`,
each named after its conformance test.

**W1, what the next milestones should know:**

- *Text as Python writes it.* The panels and the summary must read as
  the Qt viewer's, and the fixtures compare them as text. `pyfmt.ts`
  rounds as Python does (half to even, on the exact value of the
  double, through BigInt: `toFixed` breaks ties upwards) and writes
  `repr`, `str`, `:g` and `json.dumps`. The descriptor is read twice:
  once as plain values, once keeping whether a number had a point
  (`240.0` against `240`) and the order of keys, for the text.
- *Pairing* takes a `Lookup` from the host: `beside(file, name)` (in
  the browser: among what was handed over) and `sourceFile(xas)`. A
  note names `source.file` as the descriptor writes it, folders
  included.
- *Reload* takes the stamp (time of modification and size) from the
  host and a clock; W6 calls `changed()` once a second and `poll()`
  while pending. `kept()` says what each kind of reload keeps.
- *Not in W1:* the alignment check (W4) and the summary of a file
  without XAS needs the audio's name, duration and rate (W4).

**W2, what was built.** `src/model/lanes.ts`: the plan of a lane, pure
(a port of the Qt viewer's `ui/lanes.py`): kind, axis, rows, ticks,
caption, the items it draws with their colours and the arrays they are
made from, and what a click selects. `src/model/ruler.ts` (time and
bar ticks, the grid's median spacing, with no allocation per frame) and
`src/model/range.ts` (window.md, section 3). `src/gl/`: `gpu.ts` (the
renderers, the colour maps and a cache of what is uploaded for a track,
by the key of each item), `lane.ts` (a plan uploaded and drawn),
`frame.ts` (the ruler, the lanes in their viewports, the grid, the
playhead); the renderers of W0 now draw steps, wraps and breaks, fills,
fitted curves, colour strips (cyclic and RGB), stems, flags, notes, cut
labels with their ellipsis, and dashed reference lines. `src/ui/`:
`layout.ts` (sizes, stacking of lanes) and `viewer.ts`, the least of a
window: Open…, the page list, the ruler, lanes with captions and axes
in the DOM, a Selection panel, zoom, pan, picking, the keys N, B and
Ctrl+0. The load worker hands over the whole file. Tests:
`test/unit/lanes.test.ts`, `view.test.ts`, and
`test/browser/viewer.spec.ts` (every page of four files, whole and
zoomed; the wheel and a click).

**W2, what the next milestones should know:**

- *The window is one class* (`ui/viewer.ts`). W3 splits it into the
  parts of section 4.4, with the state in one place; the drawing
  (`gl/frame.ts`, `gl/lane.ts`) and the plans need not change.
- *The cache of the graphics processor* is keyed by item (`curve:<name>:<element>`,
  `labels:<lane>|…`): pages share uploads, a new track calls
  `gpu.clear()`, a change of scale uploads the labels again.
- *Levels and images are made on the main thread* when a page is first
  shown, not in the derive worker as section 4.2 has it. P5 is met
  (section 9, at most 46 ms); W8 moves them if C14 asks for it. Label
  texts are sliced (risk 4).
- *The playhead is a value*: a click in the ruler sets it, the pointer
  over it shows it in the warning colour; W4 makes it move and drag.
- *The waveform and the spectrogram* lanes say `no audio` and draw
  nothing; their items are in the plans for W5.
- *For tests*: `window.__viewer` (`ViewerProbe`); with `SHOTS=<folder>`
  the browser test saves every page, whole and zoomed, for comparing.
- *Vertical scrolling* is the DOM's; the frame reads its offset. No
  trailing was seen in the tests; not yet judged by eye while scrolling.

**W3, what was built.** `src/ui/window.ts` (was `viewer.ts`): the state
of the track and of the window in one place, the input, the frame. One
module per part, each making its elements once with an `update`:
`menu.ts` (File, View, Playback, Help), `transport.ts`, `parts.ts`
(banner, header of a page, side panel, status bar), `summary.ts` (the
four tabs, and the tree of "All"), `help.ts` (F1, with the version),
`settings.ts` (one JSON value in local storage; a value of the wrong
type is replaced by its default). `src/gl/navigator.ts`: loudness
mirrored, sections, the frame, the playhead. `src/model/follow.ts`:
follow modes and the targets of Left and Right. The checksums are
verified after the file is shown and reported as the fourth check.
Tests: `test/unit/window.test.ts`, `test/browser/window.spec.ts`.

**W3, the rows of window.md, sections 7 and 8:**

| Row | Where checked |
| --- | --- |
| Wheel, horizontal scroll, drag in a lane | `window.spec.ts`, first test (zoom about the pointer to 0.75, pan by the width dragged) |
| Click in the ruler or the navigator | Second test |
| Drag the playhead | Second test, paused; grains and the seek while playing in C13 (`audio.spec.ts`) |
| Click in a lane, move over a lane | Third test (Selection, Cursor) |
| The frame of the navigator and its edges | Fourth test |
| Drop files | W6: `test/browser/files.spec.ts` (files dropped; a folder dropped by hand) |
| Space; the volume; latency offset; output device | `playback.spec.ts` (W4): Space, Stop, the volume and the latency offset as settings, follow while playing. The device is chosen in the browser by a person: not tested |
| Home, Left, Right (records of the lane, else bar lines), N, B, F, Ctrl+0, Ctrl+=, Ctrl+- | Fifth test |
| F5, Ctrl+O, F1 | Sixth test. Since W6, Ctrl+O opens the picker of handles where there is one, and F5 reads both files again |
| Ctrl+E, Ctrl+Shift+E | W7: the menu has them, disabled |
| Settings kept between runs; the page and the range not | Seventh test (Normalised, Bar lines, Follow, the width of the page list); defaults, eighth |
| The size and place of the window | Not the page's: the browser's window |

- *Playing* (W4): `playPause`, `stop` and `followFrame` are in
  `window.ts`, empty or not yet called; the transport's buttons are
  disabled and the output says `no audio`. Follow applies only while
  playing, as window.md, section 6, has it.
- *Bar lines* now default to off, as the settings table has them (W2
  drew them on).
- *Not judged by eye yet*: the lanes scrolled vertically against their
  captions (section 4.3) and the menus' look.

**W4, what was built.** `src/audio/`: `sniff.ts` reads M4A too (the
rate and the channels of its sound track, its length in seconds);
`decode.ts` (the length limit, the browser's decoder at the file's
rate, the MP3 delay taken off when the frames came back whole, Ogg
padded, the part analysed, the hash, the buffer in which sample n is
tick n); `align.ts` (the alignment check, pure, in slices: the
sliding maximum computed once per frame over every offset by two
passes, magnitudes compared, not decibels); `engine.ts` (nodes only:
a source per run under a gain that fades, crossfades on a seek, grains
under a Hann curve, one gain for the volume, the end from `onended`;
its context and its clock are parameters); `output.ts` (the context at
the file's rate, or the browser's with the note of audio.md, section 6;
the time heard; the device by `setSinkId` where the browser has it,
from the browser's own chooser where it has one; Chrome names its
outputs only to a page allowed a microphone, so its list may hold the
default alone).
`src/host/files.ts`: "beside" among the files handed over, and
`source.file` read from the descriptor alone. The window: one or two
files opened and paired, a file completing the track on view, the
audio decoded after the XAS file is read (the part and the length limit
come from it), the checks in their order, the banner with the audio's
error and the pairing note, Play, Pause, Stop, scrubbing, follow while
playing, the volume, the dialog of the output device and the latency
offset (*Playback* menu). Tests: `test/unit/audio.test.ts`,
`test/browser/audio.spec.ts` (C9, C10, C13, through
`src/bench/audioprobes.ts` on `?probe`), `test/browser/playback.spec.ts`
(the window).

**W4, what the next milestones should know:**

- *The audio held* is one `AudioBuffer` (two channels, or one for a
  mono file, which the output plays on both); the decoded channels are
  let go once it is built. The browser's own buffer is used as it is
  when nothing had to change (no offset, the whole file, two channels
  or fewer). W5 takes the mono signal from it, in pieces of 2^18.
- *The waiting text* of a waveform lane is empty once the audio is
  decoded and of a spectrogram lane `computing the spectrogram…`: W5
  draws them.
- *The output* is made on the first gesture that needs sound (Space,
  the play button, a drag of the playhead), at the rate of the file. A
  new track at another rate makes a new context.
- *Drop-outs* (audio.md, section 6): no browser reports them to the
  page in a form the transport can show; nothing is shown. P6 is by
  ear.
- *The alignment check* runs on the main thread (about 0.3 s, sliced).
  W8 may move it to the derive worker with the levels, which will have
  the samples already.
- *Not judged by ear yet*: P14 (`?clock`, and a real track) and P6
  (playing while pages are drawn, while a file is reloaded). Both are
  the owner's.

**W5, what was built.** `src/derived/levels.ts`: `WaveformBuilder`
builds the waveform's level 0 a piece at a time (blocks of 16 samples)
and the coarser levels at the end, by 4, down to 256 blocks;
`waveView` chooses the level for a span and a width, or the samples
themselves (level -1) below 16 samples a pixel. `src/workers/`: the
derive worker takes the mono signal in pieces, builds level 0 as they
come, posts the levels at the end, then the spectrogram's groups one at
a time, each halved from the one before it and then handed over; the
pool ends the transform workers once the result is in (`endTransform`).
`src/gl/audio.ts`: `AudioGl` holds the levels, the `AudioBuffer` (for
the window of samples of the closest zoom: three times the span on
view, at least 2^14 samples, uploaded again only when the view leaves
it) and the spectrogram as an image through the renderer of images of
W2 (tiles, coarser copies, `max`), placed between the pitches it
covers. The waveform and the spectrogram renderers of lanes, the
navigator's waveform (the loudness until it is in), the pitch range of
an `autoPitch` lane from the spectrogram, the waiting texts
(`decoding the audio…`, `computing the spectrogram…`), and a page of
the audio alone (*Overview*: waveform and spectrogram) when there is
no XAS file. The shader's `edge()` in `src/gl/curves.ts` takes the
lowest and the highest value of a column, so the waveform's levels draw
as a band; curves pass the same value twice and are unchanged. Tests:
`test/unit/waveform.test.ts` (C7, the levels built whole and in
pieces, the queries), `test/unit/spectrogram.test.ts` (C8, since W0),
and the *W5* tests of `test/browser/playback.spec.ts` (zooms down to
the samples without a GL error or a lane left waiting; the pitch range
following the spectrogram).

**W5, what the next milestones should know:**

- *The view rate* is the model's rate, else the audio's; the levels and
  the spectrogram are in samples of the audio and are scaled by
  `viewRate / audioRate` when drawn. When a file of another rate is
  loaded, `AudioGl.setViewRate` follows.
- *Dropping the audio* (a new track, a reload) clears `AudioGl` and
  ends the transform workers; a result arriving for an older load is
  ignored, as the levels and groups are.
- *Memory*: the derive worker now keeps only level 0 and the mono
  signal, which it lets go as the groups are handed over; measured
  again at W8 (section 9).
- *Checked by eye*: the drums at every zoom down to the samples, and
  Jonquilla's *Pitch* page (bass) from 1:00 to 1:08 and 1:02 to 1:04,
  where each note sits on its line of the spectrogram.
- *The spectrogram at the closest zooms* shows its frames as wide
  columns (a hop of 512 samples): this is what it holds, not a fault.

**W6, what was built.** `src/host/files.ts`: a `Source` is a file
handed over, its `File` and its handle where the browser gave one
(`current()` reads it again through the handle); the lookup of pairing
over the files handed over, then those beside in a folder; a folder's
XAS and audio files to a depth of 3 (`listFolder`), grouped into
tracks by folder and stem (`tracksOf`). `src/host/access.ts`: the
pickers of Chrome and Edge, permission asked again on a gesture, the
path of a handle in the folder granted (`resolve`), a drop read at once
in its event (handles where there are, else `File` objects, and a
folder through the entries API where there are no handles), the folder
kept in IndexedDB. `src/host/watch.ts`: the `Reloader` of W1 driven by
a handle. `src/ui/tracks.ts`: the list of a folder's tracks. The
window: *Open…* (Ctrl+O) gives handles where the browser can; *Open
folder…* where it can; *Tracks in <folder>…* for the folder granted, or
the one of an earlier visit, asked for again; drops of files or a
folder; the XAS file watched when it has a handle, else the status bar
says `this browser cannot watch the file`; a rewrite from the same
audio replaces the XAS side only (playback goes on, the checks run
again, the checksums are verified again), any other loads everything
again keeping the page, the range and the playhead; `reloaded at
HH:MM:SS` until the next; *Reload* (F5) reads both files again keeping
the page, the range, the playhead and the ticks, and asks for a file
again when it can no longer be read. The load worker answers a
verification of a file it no longer holds. Tests:
`test/browser/files.spec.ts` (through the origin's private file
system, whose handles behave as the picker's), `test/unit/host.test.ts`.

**W6, what the next milestones should know:**

- *Choices not in the spec*, kept small: a folder of many tracks is
  listed for the user to choose one (the spec says a folder can be
  granted or dropped, not what then shows); a track is the files of one
  stem in one folder; its other side is looked for in its own folder
  only; a file opened through the picker from inside the folder granted
  is paired within it too. *Tracks in …* in the File menu is the offer
  of the folder on the next visit.
- *Numbers of the load worker*: every read has its own number
  (`requests`), apart from the number of the load (`loads`), so that a
  try of a rewritten file that the reader refuses does not drop the
  spectrogram still being made for the track on view.
- *Only the XAS file is watched*, as in the Qt viewer. The alignment
  check is not run again when only the XAS side is replaced, as in the
  Qt viewer: the audio is the same.
- *Not checked in a test*: a folder dropped (a test cannot make one),
  the pickers themselves, a permission asked again in Chrome (the
  private file system needs none), and the loop with `bake` (no Python
  here). Each is the owner's, by hand, in Chrome.

**W7, what was built.** `src/model/selection.ts` (pure): the
selection file read and written, with the refusals of export.md,
section 2.1; the signals of a file; `resolve` (sections 2.2 to 2.4: the
signals kept in the order of the file, the patterns that matched
nothing, the notes, and the plan of each stream kept: whole, or which
components); the size of section 3.4. `src/xas/subset.ts` (pure):
`writeSubset` from the bytes of the source: chunks of a stream kept
whole copied as they are, others written again frame by frame from
byte ranges, the index entries copied with their new place and sizes,
the header and descriptor written again; the descriptor through
`parsePy` and a compact `dumps` as the pipeline writes it
(`dumpsCompact` in `src/model/pyfmt.ts`), so every number is written
as it was. `src/xas/reader.ts` gained `readDescriptor` and
`readIndexEntries` for it; `src/model/pattern.ts` holds the one
matcher of pages and selections. The load worker writes the subset.
`src/host/access.ts`: the save dialog where there is one (else a
download under the name offered), writing through a handle, a text file
chosen. `src/ui/export.ts`: the panel (the tree with sizes, the
filter, the six buttons, *Keep musical time*, the total, the notes).
The window: *Export subset…* (Ctrl+E), *Export again*
(Ctrl+Shift+E), the refusal of the source as the target (by
`isSameEntry`), the reload first when the source changed on disk,
the status of section 4.2. Tests: `test/unit/subset.test.ts`,
`test/browser/export.spec.ts`.

**W7, what the next milestones should know:**

- *C15 is owed.* Until `fixtures/export/` exists the writer is tested
  against our reader: every kept signal reads back with the values it
  had, every other is absent, every checksum is right, the C1 cases of
  a kept signal answer as on the source, a selection without `keep`
  gives the source's chunks byte for byte, and a subset of a subset
  names the first file.
- *Choices C15 will settle*, where export.md leaves room:
  `subset.selection` is written with `keep` when the selection has
  one, `drop` always (`[]` when none, as in the example of section
  3.2) and `musicalTime`; the sources of a baked signal are joined
  with `, ` in the order the recipe names them; `Not kept:` lists
  positions in the order of the file; `subset.tool` is
  `sonosthesia-xas-viewer-web` and the version of `package.json`.
- *The panel's keep list* names signals, so its own patterns never miss:
  only a selection file loaded can bring the note of an unmatched
  pattern, which is shown until the ticks change.
- *The total* is `fixed(KiB, 0)` and the share `fixed(%, 1)`.
- *Opening a subset in the Qt viewer and the Unity reader* is the
  owner's (no Python here; the Unity reader is in another repository).

**W8, what was built.** `src/bench/window.ts`: the bench mode of the
window, `?bench&xas=<url>[&audio=<url>][&long=<minutes>][&time=][&pause=]`,
which opens the files in an `AppWindow` through its probe and drives
it: load times, every page and stem, the three modes, the export, one
JSON document. The window gives the bench a hook around each frame
(its own work in ms, and a place to begin and end the timer query of
the graphics processor), a clock for the playhead where there is no
audio, and the times of the load (P8 to P11) and of choosing a page
(P5). `src/bench/tile.ts`: the long track, a real XAS file played
again end to end, the payloads untouched and every checksum right
(`test/unit/tile.test.ts`). `scripts/bench.mjs` runs it (`--parts=`
window, long, synthetic, load, transform), measures the time to an
empty window and the memory by type of process.

**W8, what the next milestones should know:**

- *The routes of `/__files/`* (the tests' and the bench's) answer only
  a path that starts with it: the bench's own address names a file in
  its query, and was answered 404 before.
- *Frames are not the cost now*; loading a page of a long track is
  (section 9, P5). If 45-minute tracks matter, the heat map's bytes and
  the curves' levels move to the load worker.
- *Memory* is the browser's graphics process once every page has been
  drawn (section 9). A lane's data could be let go from the graphics
  processor when its page is left, at the cost of building it again
  (under 50 ms on the reference track); whether that frees the
  process's memory is not known.
- *Owed by hand*: P6 and P14 by ear; the bench again on another day to
  see the 1 s pauses gone.

**W9, what was done.** `vite.config.ts` had `base: "./"` from W0;
`test/browser/build.spec.ts` now serves `dist/` under
`/some/deep/folder/` of a host and opens a file, so that the page, its
styles and its three kinds of worker are found by relative paths. The
page names an empty icon, so a host is not asked for `/favicon.ico`.
The viewer does not run from `file://` (modules and workers); its
README says so.

**W9, what is owed, for the owner:**

- *The page-by-page comparison with the Qt viewer on two real tracks*
  (W9's first item): there is no Python on the machine this was built
  on, so the Qt viewer could not be run. W2 compared with its code, and
  `SHOTS=<folder> npx playwright test viewer` saves every page of the
  test files and the real tracks for that comparison. The differences
  known are listed below (*Differences from the Qt viewer*).
- *C15*, when `fixtures/export/` exists; a subset opened in the Qt
  viewer and the Unity reader (W7).
- *P6 and P14 by ear*, on `?clock` and a click track; the bake loop
  by hand (W6); folder drops and the pickers by hand.
- *The version* stays 0.0.0 in `package.json` (shown by F1 and written
  in `subset.tool`) until the owner gives it one.
- *A public host* is publishing, for the owner to ask for.

**Spec changes** since this plan was written:

- 2026-12-10: [export.md](../spec/export.md) added at the owner's
  request, with C15 and P15. Covered by section 4.9 and milestone W7.
- 2026-12-10 (W1): [data.md](../spec/data.md), section 10, said the
  size of a stream on the Streams tab is the sum of the *stored* sizes
  of its chunks. The Qt viewer and `fixtures/viewer/summary.json` sum
  the *payload* sizes (without the 48-byte chunk header and padding),
  and the two differ at one decimal. The specification now says
  payload; the Rust plan has the line.
- 2026-12-10 (W4): [conformance.md](../spec/conformance.md), C10:
  `match` is checked to 0.04 where the MP3 decoder clips at full
  scale, as the browsers' do; 0.01 otherwise (section 8, decision 11;
  section 9). The Rust plan has the line.

**Spec changes** made by the Rust version that this one must follow:

- None yet.

**Differences from the Qt viewer** found when comparing, and how each
was settled. W2 compared with the Qt viewer's code, not side by side:
there is no Python on the machine W2 was built on (and the web viewer
must not need it). The pictures of `SHOTS` are for the owner to compare
with the Qt viewer's.

- *Time ticks of the ruler*: a round step from a fixed list (1, 2, 5,
  10, 15, 30 seconds and minutes…) that puts labels at least 72 pixels
  apart; pyqtgraph chooses its own spacing and adds minor ticks. The
  text is the same. Kept: drawing.md asks for round steps only.
- *Value axes*: steps of 1, 2 or 5 about every 30 pixels, never fewer
  than two ticks; pyqtgraph's spacing differs. Kept.
- *Labels* are cut at the pixel with an ellipsis; the Qt viewer cuts
  between letters (section 4.3 decided it). Kept.
- *A curve zoomed out*: a column draws the lowest and highest of the
  blocks that cover its frames, which may reach up to a block past its
  edges (section 4.3); the Qt viewer draws pyqtgraph's line. Kept.
- *Labels of a page shown for the first time* may appear over a few
  frames (risk 4). Kept.
