# Sonosthesia Audio Pipeline: Phase 2, XAS Viewer

Status: implemented on 2026-12-09, milestones M0 to M6, as version 0.1.0
of the viewer. The plan was written and revised the same day, with the
decisions in [section 14](#14-decisions). The viewer as built is
described in [Viewer.md](Viewer.md); the state of each milestone and
what was measured are in [section 13.1](#131-state-and-measurements).

**Paths.** This document names paths as they were on 2026-12-09. On
2026-12-10 the repository was reorganised for several toolchains: the
pipeline, its tests and its `pyproject.toml` are in `pipeline/`, and
this viewer is in `viewer/python/`. The same day a specification of the
viewer was written from it ([viewer/spec/](../viewer/spec/README.md)),
with plans for a web version and a Rust version, because this one is
too slow to move on a real track (section 13.1).

**Still to do, none of it code:**

- The check of the clock **by ear** on a click track
  ([section 12](#12-testing)), at 44.1 and 48 kHz, on the laptop's
  output and on one external device. The engine was run on real devices
  and measured, but nobody has listened to it.
- A look at the spectrogram on a real display at 36 and at 24 rows per
  octave ([section 16](#16-open-points), point 2). 36 was kept on its
  timing alone.
- The trusted publisher entry on PyPI, and the first `viewer-v*` tag
  after a pipeline 3.x release ([section 4.1](#41-publishing)).

Phase 1 ([Phase1.md](Phase1.md)) produced the analysis pipeline and XAS
version 2. This phase adds a second tool: a desktop viewer that loads an
audio file with its `.xas` file, draws the analysis against the audio,
and plays the audio with a playhead moving over everything drawn.

## Contents

1. [Summary](#1-summary)
2. [Goals, constraints and non-goals](#2-goals-constraints-and-non-goals)
3. [Tools](#3-tools)
4. [Packaging](#4-packaging)
5. [Loading a track](#5-loading-a-track)
6. [The window](#6-the-window)
7. [Lanes](#7-lanes)
8. [Pages](#8-pages)
9. [Playback](#9-playback)
10. [Reload on change](#10-reload-on-change)
11. [Performance](#11-performance)
12. [Testing](#12-testing)
13. [Milestones](#13-milestones)
14. [Decisions](#14-decisions)
15. [Risks](#15-risks)
16. [Open points](#16-open-points)
17. [Later](#17-later)

## 1. Summary

A file made with the `standard` profile holds some fifty streams. Today
the only ways to look at them are `inspect` (text), `export` (CSV and
JSON) and `audition` (clicks mixed over the audio). None of them shows
whether a section boundary, a chord or a kick sits where the music puts
it.

The viewer answers that by eye and by ear:

- One window with a time axis shared by everything in it.
- An **overview** page: waveform, spectrogram, loudness, sections, bars
  and tempo, key and chords, layers, the main accents, and a summary of
  the file.
- A **page per analysis sector**: signal descriptors, onsets, musical
  time, layers, drums, pitch and notes, structure, harmony, direction,
  mood and timbre, lyrics and score, baked responses.
- **Playback** of the mix, with seek and scrubbing, and a playhead line
  over every curve, event and segment.
- The view **reloads** when `bake` rewrites the file.

It is a second Python package in this repository,
`sonosthesia_audio_viewer`, built on PySide6, pyqtgraph and sounddevice.
It reads files through the reference reader of the pipeline. The
pipeline package, its dependencies and the XAS format do not change. It
is published to PyPI on its own tag, apart from the pipeline.

## 2. Goals, constraints and non-goals

**Goals.**

- Show every stream of any XAS version 2 file, including streams the
  viewer has never heard of.
- Keep sound, picture and analysis on one clock, to within a few
  milliseconds. The tool exists to judge timing, so a playhead that
  drifts from the sound would make it useless.
- Show what a consumer would get: the values come from the reference
  reader (`reader.py`), raw and normalised.

**Constraints.**

- Nothing under `sonosthesia_audio_pipeline/` or `schemas/` changes, and
  the root `pyproject.toml` gains no dependency and no entry point. The
  one edit outside `viewer/` and `docs/` is the tag rule of the
  pipeline's publish workflow (section 4.1), made on 2026-12-09. The
  implementation added to that the viewer's publish workflow, and the
  viewer's entries in the root README and in `AGENTS.md`.
- The viewer only reads. It writes no `.xas`, corrections or recipe
  file, and never runs an analyser.
- Where the viewer needs something the pipeline does not offer, the need
  is recorded in [section 16](#16-open-points) and worked around inside
  the viewer.

**Non-goals for this phase.** Listening to stems, or showing their
audio: the stem *streams* of the file are drawn, but the only audio
loaded is the mix (decision 8). Editing corrections or recipes; running
`analyse` or `bake` from the window; XAS version 1 files; live input;
tracks too long to hold decoded in memory (section 15). Section 17 lists
what was considered and left for later.

## 3. Tools

| Role | Choice | Licence | Why |
| --- | --- | --- | --- |
| Windows, widgets, threads, file watching | PySide6 (the `PySide6-Essentials` wheel) | LGPL 3 | The official Qt binding. Docking, trees, tables, settings and shortcuts come ready-made |
| Plots | pyqtgraph | MIT | Made for this: linked time axes, a movable vertical line, region bands, images with colour maps, automatic downsampling of long curves |
| Audio output | sounddevice (PortAudio) | MIT | A callback stream fed from a NumPy array, with the output latency reported for each buffer |
| Reading XAS | `sonosthesia_audio_pipeline.reader` | MIT | The reference reader. No second decoder to keep in step with the format |
| Decoding audio | `sonosthesia_audio_pipeline.audio.load_audio` | MIT | The function the analysis used, so sample `n` of what is played is tick `n` of the file |
| Spectrogram | librosa (already a dependency of the pipeline) | ISC | Constant-Q spectrogram with the hop of the analysis: its columns are the analysis frames and its rows are pitches (section 7.1) |

A pip dry run on 2026-12-09 found wheels for Python 3.14 on Windows for
all three new dependencies: PySide6 6.12.1, pyqtgraph 0.14.0 and
sounddevice 0.5.6.

**Why sounddevice and not Qt Multimedia.** `QMediaPlayer` decodes the
file itself and reports its position in coarse steps. Its decoder may
place the first sample of an MP3 differently from the decoder the
analysis used, and seeking in a compressed file is not exact. With
sounddevice the viewer plays the array that was analysed and counts the
samples it hands to the device, so the position is exact. It also means
the `PySide6-Essentials` wheel is enough, without the Qt add-on modules
of the full PySide6 install. That pyqtgraph works with the Essentials
wheel alone is checked in M0.

**Alternatives considered.**

| Alternative | Why not |
| --- | --- |
| Dear PyGui | Fast plots and a small install, but weak text and labels, no tree or table widgets to speak of, and layout by hand |
| Local web app (Python server, browser front end) | Good audio and easy to share, but most of the tool would be JavaScript, and the browser's decoder is not the pipeline's |
| matplotlib (as in `playground/`) | Too slow to move a playhead over a dozen plots at display rate |
| Sonic Visualiser with exported label files | No new code, but one layer per export, no knowledge of XAS, and nothing reloads |

## 4. Packaging

A second distribution in this repository:

```text
viewer/
  pyproject.toml                  name sonosthesia_audio_viewer
  README.md
  sonosthesia_audio_viewer/
    __main__.py                   command line, starts the application
    document.py                   a loaded track: audio, XAS, checks
    pairing.py                    finding the audio for an XAS file and the reverse
    summary.py                    the file summary, worded as `inspect`
    pyramid.py                    min and max levels of the waveform
    spectrogram.py                constant-Q spectrogram of the mix
    layout.py                     pages as data; which lane draws which stream
    musicaltime.py                bar, beat and pulse at a time; the Now panel
    engine.py                     audio callback, seek, scrub
    clock.py                      the audible position, from the callback's timing
    watcher.py                    reload on change
    ui/                           window, transport, navigator, pages, lanes, panels
  tests/
```

`summary.py` and `musicaltime.py` were added during implementation, to
keep what can be tested without Qt out of `ui/`.

- **Names** (decision 6): folder `viewer/`, package
  `sonosthesia_audio_viewer`, command `sonosthesia-audio-view`, PyPI
  project `sonosthesia-audio-viewer`.
- **Version:** its own, starting at 0.1.0. It does not follow the
  version of the pipeline.
- **Dependencies:** `sonosthesia_audio_pipeline>=3.0.0.dev0`,
  `PySide6-Essentials`, `pyqtgraph`, `sounddevice`, `numpy`.
- **Install,** from a clone, until both packages are on PyPI:
  `pip install -e . -e viewer`.
- The root `pyproject.toml` lists its packages by name, so `viewer/` is
  not swept into the pipeline wheel.
- What the viewer imports from the pipeline: `reader.XasFile`, `tracks`,
  `ops` and `audio` (`load_audio`, `file_hash`). All of it is used as it
  is.

```text
sonosthesia-audio-view Track.mp3              # finds Track.xas beside it
sonosthesia-audio-view Track.xas              # finds the audio named in the file
sonosthesia-audio-view Track.mp3 Other.xas    # an explicit pair
sonosthesia-audio-view                        # empty window; open or drop a file
```

Options: `--device` (output device), `--list-devices`, `--no-watch`.

### 4.1 Publishing

Each package is published by its own workflow, on its own tag
(decisions 7 and 10).

| Package | Tag | Workflow | Version read from |
| --- | --- | --- | --- |
| Pipeline | `pipeline-v<version>` | `.github/workflows/publish.yml` | `pyproject.toml` |
| Viewer | `viewer-v<version>` | `.github/workflows/publish-viewer.yml` | `viewer/pyproject.toml` |

- **Pipeline tags changed from `v*` to `pipeline-v*`** on 2026-12-09, in
  `publish.yml` on `dev`: the pattern that starts the workflow and the
  check of the tag against the version. The old pattern `v*` also
  matched `viewer-v0.1.0`, because that name begins with `v`. The next
  pipeline release from `dev` is tagged `pipeline-v3.0.0`, not `v3.0.0`.
- **`release/2.2` keeps `v*`.** GitHub runs the workflow file of the
  tagged commit, and that branch has the old file. A fix release there
  is still tagged `v2.2.1`. The tags `v2.1.0`, `v2.1.1` and `v2.2.0`
  stay as they are.
- **Viewer workflow:** the pipeline's workflow with three differences.
  It builds in `viewer/`, it checks the tag against `viewer-v<version>`,
  and it publishes to the PyPI project `sonosthesia-audio-viewer`.
- **PyPI side, done by hand once:** the pipeline's workflow publishes
  without a stored token (PyPI trusted publishing). The new PyPI project
  needs its own trusted publisher entry, naming the new workflow file,
  before the first viewer tag.
- **Order of releases:** PyPI has pipeline 2.2.0, and the viewer needs
  3.x. The first `viewer-v*` tag therefore comes after the first 3.x
  release of the pipeline (a pre-release is enough). Until then the
  viewer installs from a clone only.
- The viewer workflow was written with the last milestone (section 13).
  It has not run: its first run is the first `viewer-v*` tag.

## 5. Loading a track

**Pairing.** Given the audio, the XAS file is `<Track>.xas` beside it,
which is where `analyse` writes by default. Given the XAS file, the
audio is the file named in the descriptor (`source.file`), looked for
beside the XAS file. When neither is found, the window asks for the
missing one.

As built: when the named audio is not there, an audio file with the stem
of the XAS file is taken. The window does not open a dialog for a
missing side: it shows the side it has, with a banner that says what was
looked for, and a file opened or dropped afterwards completes the track.

**Time base.** The descriptor records which part of the audio was
analysed (`source.start`, `source.duration`). The viewer decodes that
part with `load_audio`, at the file's own rate. Sample `n` of the result
is tick `n`, and everything drawn is placed in seconds as
`tick / ticksPerSecond`.

**Checks**, shown as a banner on the overview page. None of them stops
the file from loading.

| Check | Message when it fails |
| --- | --- |
| SHA-256 of the audio equals `source.sha256` | The analysis was made from another version of this audio |
| Decoded sample rate equals `sampleRate` | The analysis used another sample rate; the file is shown but times cannot be trusted |
| Decoded length equals `durationTicks` | The audio decodes to a different length here than where it was analysed |
| Magic and major version | Not an XAS version 2 file (the reader's own error, shown as it is) |
| Checksums of the chunks (added in M0, decision 13) | The file is damaged |

**Order of work**, in a worker thread so the window stays responsive:

1. Open the XAS file and decode every stream (a file is a few
   megabytes). The pages can be built and shown at this point.
2. Decode the audio, hash it, and build the waveform levels. Playback
   becomes available.
3. Compute the spectrogram (section 7.1).

Every stream is decoded at load and the file is then closed. The viewer
holds no handle on it, so `bake` can rewrite it at any time (section
10).

## 6. The window

```text
+----------------------------------------------------------------------------+
| |<  >  []   01:12.480   bar 33.2.1   140.0 /min   vol   follow             |  transport
+----------------------------------------------------------------------------+
| A      B          A        C           B           B         D             |  navigator:
| ▁▃▅▇▇▆▅▅▆▇▇▇▅▃▂▁▂▃▅▇▇▇▇▆▅[======|=====]▇▇▇▆▅▅▆▇▇▇▇▇▆▅▃▂▁▁▂▃▅▆▅▃▂▁          |  whole track
+------------+---------------------------------------------------+-----------+
| Overview   |  29        30        31        32        33       | Now       |
| Signal     |  --------------------------------------|--------- | section B |
| Onsets     |  waveform                              |          | chord F#m |
| Time       |  --------------------------------------|--------- | key A maj |
| Layers     |  spectrogram                           |          | bar 33 7/8|
| Drums      |  --------------------------------------|--------- |           |
| Pitch      |  mix.loudness                          |          | Cursor    |
| Structure  |  --------------------------------------|--------- | 71.482 s  |
| Harmony    |  sections | B                          |  | C     | loudness  |
| Direction  |  --------------------------------------|--------- |  -9.4 LUFS|
| Mood       |  chords   | F#m   | D     | A     | E  |  | F#m   |  0.81 norm|
| Lyrics     |  --------------------------------------|--------- |           |
| Baked      |                                     playhead      | Selection |
| All        |                                                   | (a record)|
+------------+---------------------------------------------------+-----------+
```

- **Transport.** Start, play or pause, stop; the position in time and,
  when the file has a metre map, as bar, beat and pulse; the tempo;
  volume; follow mode.
- **Navigator.** The whole track at all times: the waveform envelope,
  the sections as colour bands, a frame for the range on view (drag to
  move it, drag its edges to zoom) and the playhead. A click seeks.
- **Page list.** The overview, a page per sector, and "All". A page
  whose streams are all absent from the file is not listed. A file made
  with the `fast` profile shows Overview, Signal, Onsets and All.
- **Lanes.** The page on view is a stack of lanes with one time axis.
  The range on view is a property of the window, so it stays when the
  page changes. The ruler shows seconds, and bar numbers when the file
  has a metre map. Bar and beat lines can be switched on over every
  lane.
- **Side panel.**
  - *Now*: what the reader answers at the playhead for the segment
    streams: section, role, phrase, key, chord, bar and metre, lyric
    line, layers present.
  - *Cursor*: the time under the mouse, and the value of each lane on
    view there, raw and normalised through its `range`.
  - *Selection*: the record clicked, with its channel, label and every
    attribute, or the descriptor entry of the lane clicked, with its
    recipe when it is baked.

**Mouse and keys.** Wheel: zoom around the pointer. Drag in a lane: pan.
Click in the ruler or the navigator: seek. Drag the playhead: scrub.
Space: play or pause. Home: back to the start. Left and right: previous
and next record of the lane under the pointer (bar lines when there is
none).

## 7. Lanes

A lane draws one stream, or a few related ones on one axis. The renderer
is chosen from what the descriptor says about the stream, so any file
can be drawn without the viewer knowing its signal names. The pages of
section 8 add grouping, order and a few overrides on top of these rules.

| Renderer | Chosen when | Drawn as |
| --- | --- | --- |
| Curve | Continuous, one value, `linear` | A line. The axis is the component's `range` with its `unit`, or 0 to 1 in normalised mode |
| Step | Continuous, `step` | A stepped line, filled when the range is 0 to 1 (gates such as `<stem>.active`) |
| Wrap | Continuous, `wrap` | A line broken where the value wraps, over a hue strip of the same value |
| Position | Continuous, `monotonic` | The fraction of the value as a sawtooth: the phase a consumer would take |
| Heat map | Continuous, `dimension` above 3 | An image, one row per value (24 for `mix.spectrum`, 12 for `harmony.chroma`) |
| Trajectory | Continuous, `dimension` 3 | Three lines, over a strip coloured with the three values as red, green and blue |
| Markers | Point events | A vertical stem per event, as tall as a chosen attribute (`strength`, `velocity`, `level`), one row and colour per channel or label. Events with a duration get a horizontal bar of that length |
| Piano roll | Events with a `pitch` attribute | A rectangle per note at its pitch, more opaque with `velocity`. The pitch curve of the same stem is drawn over it where the stem is voiced |
| Bands | Segments | A rectangle per segment with its label, coloured by label, one row per channel. A label is drawn only where it fits |
| Text | Segments with one label per record (lyrics) | Bands whose text is cut to the width of the segment |

Each lane shows the name of what it draws, and a badge for the stream's
`source` (`estimated`, `score-guided`, `score-aligned`, `corrected`,
`baked`). The audio itself has two lanes that do not come from the XAS
file: the **waveform** (the lowest and highest sample per pixel, from
precomputed levels) and the **spectrogram** (section 7.1). Both show the
mix, on every page.

**Raw and normalised.** A switch on the window draws continuous lanes
either in their unit or through `range` as a reader's `normalised`
gives them. Stems share the range of the mix for loudness and bands, and
the normalised mode is where that shows.

**Colour.** Labels and channels take colours from one fixed categorical
list by their index, so section `B` or the `kick` row has the same
colour on every page. Heat maps use one sequential map.

### 7.1 Spectrogram

A constant-Q spectrogram of the mix, in dB (decision 9). Its rows are
spaced by pitch, not by frequency, so a note is a horizontal line at its
own height and the picture can sit under the piano roll.

| Property | Value |
| --- | --- |
| Computed with | `librosa.cqt` on the mono mix, hop 512 (the `HOP` of the pipeline), so column `n` is analysis frame `n` |
| Range | Nine octaves from C1 (32.7 Hz) to C10 (16.7 kHz). At a sample rate too low for the top octaves, the rows that fit |
| Resolution | 36 rows per octave, three per semitone: 324 rows |
| Tuning | When the file has `metadata.harmony.tuning`, the rows are moved by it, so the middle row of each semitone is the pitch the harmony analysis used |
| Vertical axis | Note names at each C, with Hz beside them |
| Kept as | 8-bit dB: about 9 MB for five minutes |

- **Curves in Hz** (`brightness`, `spread`, `rolloff`) are placed on the
  same logarithmic axis.
- **The piano roll and the pitch curves** use the same vertical scale,
  so the Pitch page can draw them over the spectrogram.
- **Cost.** Measured on 2026-12-09 with librosa 1.0.1 on this machine:
  about 0.4 s per minute of audio at 36 rows per octave, against 0.1 s
  for a mel spectrogram. That is some 2 s for a five-minute track, once
  per load, in the worker thread. The first call in the process took 9 s,
  which is probably librosa warming up and was not looked into; M0
  times it on a real track.
- **Measured in M0** on a real track (section 13.1): 0.45 to 0.67 s per
  minute, and the slow first call is the import of the libraries, not
  the transform.

## 8. Pages

A page is data: a name and a list of lanes, each naming the streams it
draws by pattern (`<stem>.band.*`). A lane whose streams are absent is
left out. Pages marked "per stem" have a stem selector, which chooses
whose streams are drawn. The waveform and the spectrogram stay those of
the mix, since no stem audio is loaded in this phase.

| Page | Lanes |
| --- | --- |
| **Overview** | File summary (below). Waveform; spectrogram; `mix.loudness`; `structure.sections` with `structure.roles`; `bar.bars` with `pulse.tempo`; `harmony.key` and `harmony.chords`; `<stem>.active` for each stem; `director.accents` of level 4 and 5 with `director.climaxes` and `structure.drops`; `vocals.lines`; `cues` |
| **Signal** (per stem) | `loudness` and `peak`; the seven `band.*` levels; `brightness`, `spread` and `rolloff` in Hz, over the spectrogram for the mix and on the same axis without it for a stem; `noisiness`; `flux`. For the mix also `percussiveness`, `width`, `balance`, `roughness` and `mix.spectrum` |
| **Onsets** (per stem) | Waveform; `flux`; `<stem>.onsets`, a row per channel, with a choice of the attribute that sets the height |
| **Time** | Waveform; `pulse.pulses`, `beat.beats` and `bar.bars` (label: metre and bar number); the phase of `bar.position`, `beat.position` and `pulse.position`; `pulse.tempo` and `beat.tempo`; the three confidences; `tempo.regions`; `beat.feel` |
| **Layers** | For each stem `active` over `loudness`; `layers.count`; `layers.changes` |
| **Drums** | Waveform; `drums.hits`, a row per class; `drums.kick.rate` and `drums.snare.rate`; `drums.blast`; `drums.patterns`; `drums.fills`; `drums.density` and `drums.syncopation` |
| **Pitch** (per stem with pitch) | Piano roll of `<stem>.notes` with `<stem>.pitch`, drawn over the spectrogram, which can be switched off; `<stem>.voicing` |
| **Structure** | `structure.sections`; `structure.roles`; `structure.phrases`; `structure.novelty` with a line at 0.5; `structure.builds` and `structure.drops`; the phase of `section.position` and `phrase.position` |
| **Harmony** | The spectrogram between 55 Hz and 2 kHz, the band the chroma is taken from; `harmony.chroma`; `harmony.key`; `harmony.chords`; `harmony.fifths`; `harmony.clarity`; `harmony.majorness`; `harmony.tension`; `harmony.rate` |
| **Direction** | `director.accents`, a row per level; `director.climaxes`; `director.tension` |
| **Mood** | `mood.arousal` and `mood.valence`; each `mood.axis.*`; `timbre.position`; `semantic.position` |
| **Lyrics and score** | `vocals.lines`; `vocals.words`; piano roll of `score.notes`; `score.hits`; `score.markers`; `score.lyrics`; `alignment.confidence` with the unaligned spans of the metadata |
| **Baked** | Each `baked.*` stream, with its recipe, over the stream the recipe names as its source |
| **All** | A tree of every stream and component with a tick box each. What is ticked is drawn with the renderer of section 7 |

**File summary** on the overview page, from the descriptor:

- what `inspect` prints: duration, sample rate, tool and version,
  profile, licence mode, stems, and the metre, structure, harmony, mood,
  semantic, lyrics and alignment entries of the metadata;
- the analysers, with version, model and licence class;
- the streams, with kind, count or period, and size;
- the result of the checks of section 5.

## 9. Playback

### 9.1 Engine

One `sounddevice.OutputStream` at the sample rate of the file, stereo,
`float32`. Its callback copies the next block of the mix, starting at a
cursor (a sample index), and advances the cursor. The callback does
nothing else: no allocation, no lock, no Qt call.

The mix is the only thing played in this phase. The callback reads from
an array it is handed, so another source of the same length (a stem)
can be added later without changing the clock (section 17).

| Action | Effect |
| --- | --- |
| Play, pause | The callback writes the mix, or silence. The stream stays open |
| Seek | The cursor is set. A fade of a few milliseconds on each side avoids a click |
| End of track | Playback stops with the cursor at the end |
| Scrub (drag the playhead while paused) | Short windowed grains, about 50 ms, are played from the position of the drag while it moves, and nothing when it rests |
| Drag the playhead while playing | Continuous seek: playback carries on from where the drag is |

### 9.2 Clock and playhead

The sample being heard is not the cursor: the block just written reaches
the loudspeaker later. PortAudio tells the callback when the first
sample of each block will be heard (`outputBufferDacTime`). The callback
stores that time with the block's first sample index. The window then
computes

```text
audible sample = block sample + (stream time now - block DAC time) * sample rate
```

on a timer at display rate, and moves the playhead of the navigator and
of each lane on view. While paused the playhead is the cursor exactly.

A manual **offset** in milliseconds, kept in the settings, corrects a
device that reports its latency wrongly (Bluetooth does).

**Follow modes:** off; page (the view jumps on when the playhead leaves
it); centred (the playhead stays in the middle and the lanes move).

### 9.3 Position readout

Time as `mm:ss.mmm`. With a metre map also bar, beat and pulse, from
`bar.bars`, `beat.beats` and `pulse.pulses`, and the tempo from
`pulse.tempo`. The *Now* panel (section 6) is refreshed at a lower rate,
ten times a second.

## 10. Reload on change

The loop this serves: edit `<Track>.xan.toml` or the recipes, run
`sonosthesia-audio bake Track.mp3`, look at the result.

- A `QFileSystemWatcher` watches the folder of the XAS file, since a
  rewritten file can drop out of a watch on the file itself.
- The pipeline writes a file in place and its header last, so a file
  still being written has no valid header. After a change the viewer
  waits 300 ms, then tries to open the file, and tries again until the
  reader accepts it or ten seconds pass.
- If `source.sha256` is unchanged, only the XAS side is replaced. The
  audio, the spectrogram, the range on view, the playhead, the page, the
  stem chosen on a per-stem page and the ticks of the "All" page are
  kept, and playback is not interrupted.
- If it changed, the audio was changed too, and the track is loaded
  again from the start.
- The status bar says when the file was last reloaded. `--no-watch`
  switches this off.

## 11. Performance

Sizes for a five-minute track at 48 kHz: 14 million samples per channel;
28 000 frames in a frame-rate curve; a few thousand records in the
largest event streams.

| Target | How |
| --- | --- |
| Playhead at display rate over a page of ten lanes | Only the line moves; curves are not rebuilt. If repainting the curves under it costs too much, a single line on a transparent layer over the page replaces the line per lane (decided by the spike, M0). As built: a line per lane, over curves that keep their pixels (decision 11) |
| Zoom and pan without visible delay | pyqtgraph's downsampling and clip-to-view on curves; the waveform from min and max levels, one level per factor of 4; events of a row as one path, not an item each; labels only where they fit |
| First picture within a second of opening | The XAS side is shown before the audio is decoded |
| No work for what is not on view | Only the lanes of the current page are built and updated |
| Spectrogram soon after the audio | About 2 s for five minutes (section 7.1), in the worker thread; the lane shows a placeholder until it is ready. Drawn as one image, with coarser copies for zoomed-out views |
| Memory | The mix as decoded (115 MB for five minutes of stereo `float32`), plus about 9 MB of spectrogram |

## 12. Testing

Tests are `unittest` modules under `viewer/tests`, run with
`python -m unittest discover -s viewer/tests`, as for the pipeline. XAS
files for them are made by the pipeline from the synthetic tracks of
`tests/synth.py`, as the pipeline's tests do.

| Area | What is checked | Needs |
| --- | --- | --- |
| Pairing | Audio from XAS and the reverse; the missing cases | Nothing |
| Checks | Hash, rate and length mismatches are each reported | Nothing |
| Layout | For a `fast` and a `standard` file: the pages listed, the lanes of each, the renderer chosen for every stream, and that no stream of the file is unreachable | Nothing |
| Waveform levels | Minimum and maximum of each block equal a direct computation | Nothing |
| Spectrogram | One column per analysis frame; a sine at A4 is brightest in the A4 row, and stays there when the file carries a tuning offset and the sine is detuned by it | Nothing |
| Engine | Cursor advance, seek, end of track, scrub grains, with the callback called by the test | Nothing: no audio device |
| Clock | Audible sample from block time and stream time, with the offset | Nothing |
| Reload | State carried over; a half-written file is retried; a changed hash reloads the audio | Nothing |
| Window | The window builds, every page builds and takes a playhead position without error | Qt with `QT_QPA_PLATFORM=offscreen` |

**By hand, on a click track** from `tests/synth.py`: each click is heard
as the playhead crosses its onset marker, at 44.1 and at 48 kHz, on the
laptop's output and on one external device. This is the test of the
clock; it is recorded with the milestone that delivers playback.

**Not done.** The implementation could not listen. What was done in its
place is in section 13.1; `click_track` in `viewer/tests/fixtures.py`
writes the track for the check.

## 13. Milestones

Each ends with something that runs.

| # | Milestone | Delivers | Done when |
| --- | --- | --- | --- |
| M0 | Spike and skeleton | The `viewer/` package and its install. A throwaway window: waveform, spectrogram, ten curves, a playhead, play and pause | Frame rate of the playhead over ten lanes and the spectrogram is measured; the latency reported by sounddevice is checked by ear on a click track; files at 44.1 and 48 kHz both play on the laptop; the spectrogram of a real track is timed. The numbers decide the playhead drawing of section 11 and confirm sounddevice and the spectrogram settings |
| M1 | Document | Pairing, loading in a worker thread, checks, the file summary, the command line | Any XAS version 2 file opens, with or without its audio, and its summary matches `inspect` |
| M2 | Time axis and lanes | The shared range, navigator, ruler, every renderer of section 7, the spectrogram of section 7.1, the "All" page | Every stream of a `full` file can be ticked and drawn |
| M3 | Playback | Engine, clock, transport, playhead, seek, scrub, follow, position readout | The click-track check of section 12 passes |
| M4 | Pages | The overview and sector pages, bar and beat lines, raw and normalised modes, the side panel | Each page of section 8 shows on a `standard` file; a `fast` file lists only the pages it has |
| M5 | Reload | The watcher and the state carried over | Editing a corrections file and running `bake` updates the window without touching it |
| M6 | Finish and publish | Settings kept between runs, shortcuts, `viewer/README.md`, a section in the root README, `docs/Viewer.md`. The viewer's publish workflow of section 4.1 | A new user can install and use the viewer from the documentation alone. Both workflows are in place; the first `viewer-v*` tag, and so the first real run, waits for a pipeline 3.x release |

M2 and M3 do not depend on each other and can be taken in either order.

### 13.1 State and measurements

On 2026-12-09, after implementation.

| # | State | Note |
| --- | --- | --- |
| M0 | Done, apart from the check by ear | The measurements below. The throwaway window was not kept |
| M1 | Done | The summary is tested against the output of `inspect`, line by line |
| M2 | Done | Tried on a `standard` file of a real track and on synthetic `fast` and `standard` files. No `full` file was made: the Lyrics page and the semantic lanes are tested only for their layout |
| M3 | Done, apart from the check by ear | The engine and the clock are tested with the callback called by the test, and were run silently on two devices |
| M4 | Done | Each page was looked at on a real `standard` file |
| M5 | Done | Tried with the real command: a recipe added to `<Track>.xan.toml`, then `sonosthesia-audio bake`. The window showed the new stream and kept page, range, playhead and audio |
| M6 | Done | Settings, shortcuts, the three documents, the workflow. The workflow has not run |

Tests: 75 in `viewer/tests`, about a minute, all passing. The pipeline's
own tests are unaffected: nothing under `sonosthesia_audio_pipeline/`,
`schemas/` or the root `pyproject.toml` was touched.

**Measured** on this machine (Windows 11, Python 3.14) with a real track
of 3.1 minutes, a 48 kHz MP3 analysed with the `standard` profile:

| What | Result |
| --- | --- |
| Reading the XAS file and decoding every stream | 0.07 s without the checksums, 1.73 s with them |
| Decoding the MP3 and hashing it | About 11 s the first time in a process |
| Waveform levels | 1.2 s |
| Constant-Q spectrogram, 36 rows per octave | 2.1 s once the libraries are loaded (1.45 s at 24 rows). The first call in a process took 7 to 25 s, which is import time |
| Whole load, cold, without a screen | About 20 s. The XAS side is on view long before |
| Moving the playhead, per frame | 33 ms on the Signal page and 84 ms on the Baked page with pyqtgraph as it comes, all of it repainting curves. 3 to 12 ms on every page once curves keep their pixels |
| Centred follow, per frame | 20 to 50 ms on the sector pages, about 180 ms on the Baked page of 35 lanes |
| pyqtgraph with the `PySide6-Essentials` wheel alone | Works |

**Audio output**, run silently (gain 0), speed as samples taken by the
device per second of its own clock, over the rate asked for:

| Device | File at 44.1 kHz | File at 48 kHz | Latency reported |
| --- | --- | --- | --- |
| The default output (MME) | 1.0000 | 1.0000 | 51 ms |
| The built-in output through WASAPI | 0.9971, with WASAPI converting the rate | 1.0001 | 60 ms |

The 0.9971 was measured over a short run and was not looked into. It
does not move the playhead off the sound, since the playhead is placed
from the samples handed over and the time the device gives for them, but
it is one more reason for the check by ear.

## 14. Decisions

Taken on 2026-12-09: 1 to 5 before the plan was written, 6 to 10 on
reading it.

| # | Question | Decision |
| --- | --- | --- |
| 1 | Toolkit | PySide6 and pyqtgraph, with sounddevice for audio (section 3) |
| 2 | Packaging | A second package in this repository, `viewer/`, depending on the pipeline package (section 4) |
| 3 | Scope beyond viewing and playing the mix | Reload on change is in. Clicks on events and a preview of reader responses are left for later (section 17). Listening to stems was chosen here at first and then withdrawn by decision 8 |
| 4 | XAS format and pipeline machinery | Unchanged in this phase (section 2) |
| 5 | Names of phases | The documents are Phase 1 and Phase 2. The steps of the Phase 1 roadmap are now called stages 0 to 5 |
| 6 | Names | Folder `viewer/`, package `sonosthesia_audio_viewer`, command `sonosthesia-audio-view` (section 4) |
| 7 | Publishing | A second workflow, on a `viewer-v*` tag (section 4.1) |
| 8 | Stems | No support for stem audio for now: nothing is loaded from supplied stem files or from the cache, and only the mix is played. The stem streams of the XAS file are still drawn. The design that was dropped is kept in section 17 |
| 9 | Spectrogram scale | Constant-Q, so that it lines up with pitches (section 7.1) |
| 10 | Pipeline release tags | `pipeline-v*` in place of `v*`, so that they cannot be confused with `viewer-v*` (section 4.1) |

### 14.1 Taken during implementation

Taken on 2026-12-09 by the implementation, where the plan left the
choice to M0 or did not speak. They were not taken with the owner, and
any of them can be changed without touching the rest.

| # | Question | Decision |
| --- | --- | --- |
| 11 | Playhead drawing (section 11) | A line per lane, as planned first. Curves, stems and the waveform keep their pixels (Qt's device-coordinate cache), so a moving line repaints none of them. The overlay line and OpenGL were not needed |
| 12 | Spectrogram resolution (section 16, point 2) | 36 rows per octave, kept on its timing: 2.1 s for 3.1 minutes. The two were not compared by eye |
| 13 | Checksums | Verified in the worker thread after the first picture and reported as a fourth check, because verifying costs 25 times the read |
| 14 | A device that refuses the sample rate of the file (section 15) | First WASAPI's own conversion, then one resampling at load with `soxr`. The playhead stays in samples of the file |
| 15 | Longest audio (section 15) | 45 minutes. Longer audio is refused with a message and the XAS side is still shown |
| 16 | Audio for an XAS file whose named audio is missing | An audio file with the same stem beside it |
| 17 | Colours | A dark theme. Eight categorical colours and one sequential map from the reference palette of the data visualisation guidelines in use. The palette's validator was not run here (it needs Node.js, which this machine lacks) |
| 18 | Licence file | A copy of `LICENSE` in `viewer/`, so that the viewer's distributions carry it |

## 15. Risks

| Risk | Mitigation |
| --- | --- |
| Moving the playhead repaints every curve under it and the frame rate drops | Measured first (M0). Fallbacks in order: one overlay line for the page; pyqtgraph's OpenGL drawing; a playhead at 30 frames a second |
| The device reports its latency wrongly, so the playhead leads or lags the sound | The manual offset of section 9.2; the click-track check |
| The output device refuses the sample rate of the file | Checked in M0. PortAudio's WASAPI backend can convert rates itself (to be confirmed with sounddevice's settings); failing that, resample once at load with `soxr`, which librosa already installs, and keep a ratio between played samples and ticks |
| An MP3 decodes with a different leading gap on another machine or decoder | The same function as the pipeline is used; the length check of section 5 reports a mismatch |
| The spectrogram is slower on a real track than on the test signal, or too heavy to draw | Timed and drawn in M0. Fallbacks in order: 24 rows per octave (half the time, measured); coarser copies for zoomed-out views; a mel spectrogram, which loses the pitch rows |
| A pipeline release from `dev` is tagged `v3.0.0` out of habit, and nothing is published | Nothing starts and nothing fails, so it is easy to miss. The tag rule is stated in section 4.1, and M6 adds a note on releasing to the root README |
| A `viewer-v*` tag is put on a commit of `release/2.2`, whose workflow still starts on `v*` | Its version check fails the run before anything is published. Viewer tags belong on commits that have `viewer/`, which that branch does not |
| The viewer is on PyPI before a pipeline release it can install against | The first viewer tag waits for a pipeline 3.x release (section 4.1) |
| A long recording does not fit in memory (an hour of stereo is 1.4 GB as `float32`) | Out of scope here; the viewer refuses above a set length with a clear message. Holding audio as 16-bit would halve it (section 17) |
| PySide6 is LGPL in an MIT repository | It is a dependency installed by pip, in a separate package from the pipeline; nothing of Qt is copied into the repository. Shipping a frozen executable later would need the LGPL terms to be met |
| macOS and Linux are not tried | Nothing in the design is specific to Windows; the first target is the machine in use. Other platforms are checked when someone needs them |

## 16. Open points

Names, publishing, stems and the spectrogram scale were open here and
are now decisions 6 to 9. What is left does not block M0.

1. **Pages as a file.** The pages are data inside the viewer. Reading
   extra pages from a TOML file would let you add your own without code.
   Proposed: not in this phase.
2. **Spectrogram resolution.** 36 rows per octave is proposed. 24 would
   halve the time and the memory and still separate semitones. Settled
   in M0 by looking at both on a real track. *Half settled:* 36 was kept
   on timing (decision 12); the look at both is still to do.
3. **The trusted publisher on PyPI** for `sonosthesia-audio-viewer`
   (section 4.1) has to be set up by the owner of the PyPI account. It
   is needed only before the first viewer tag.
4. **What the viewer wanted from the pipeline and did not find**
   (section 2). One thing: `inspect` prints its summary and offers no
   function that returns it, so `summary.py` words the same lines again.
   A test compares the two, and fails when `inspect` changes its words.
5. **Centred follow** does not reach display rate on large pages
   (section 13.1). Moving the lanes each frame redraws every curve.
   Drawing curves from precomputed levels, as the waveform is, would fix
   it. Proposed: only if the mode is used.
6. **Other platforms.** The viewer was run on Windows only.

## 17. Later

Considered and left out of this phase.

| Idea | Note |
| --- | --- |
| Listening to stems, and their waveform and spectrogram | Left out by decision 8. The design that was dropped: a source selector in the transport; supplied stems found with `audio.find_supplied_stems` and fitted to the mix; separated stems read from the artifact cache of the pipeline (`<cache>/stems/<key>.stems.npz`), their key rebuilt from the descriptor. The pipeline has no public function that finds the stems of a file, and adding one is the clean way to do this, so it belongs with a phase that may change the pipeline |
| Clicks on the events of a chosen stream during playback | A live `audition`. Left out by decision 3; the engine of section 9 can mix a second source when it is wanted |
| Preview of a reader response (`window`, `envelope`, `approach`) on a signal | Would let recipe parameters be tried before baking, with the functions of `ops.py`. Left out by decision 3 |
| Loop a selected range; half-speed playback | Small additions to the engine |
| Two XAS files of one track side by side | Before and after a correction, or the two licence modes |
| Editing corrections in the window | A different tool: it writes files. The viewer would be its base |
| Long recordings | Audio held as 16-bit, or read from disk in blocks |
| XAS version 1 files | Only if the `release/2.2` line needs it |
| Exporting some of the signals of a file as a lighter file | Asked for by the owner on 2026-12-10 and planned as Phase 3: [Phase3.md](Phase3.md), section 4 for this viewer |
