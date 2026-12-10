# The XAS viewer

`sonosthesia-audio-view` loads a music file with its `.xas` file, draws
the analysis against the audio on one time axis, and plays the audio
with a playhead over everything drawn. This document describes what was
built. The plan it was built from, with the decisions and the
measurements, is [Phase2.md](Phase2.md).

This is the Qt viewer, in `viewer/python/`. What any viewer of XAS
files does is specified, without reference to Python or Qt, in
[viewer/spec/](../viewer/spec/README.md). A web version, written from
that specification, is built in `viewer/web/`
([its README](../viewer/web/README.md)); a Rust version is planned
([viewer/](../viewer/README.md)).

## Contents

1. [Install and start](#1-install-and-start)
2. [The window](#2-the-window)
3. [How a stream is drawn](#3-how-a-stream-is-drawn)
4. [Pages](#4-pages)
5. [Checks](#5-checks)
6. [Playback](#6-playback)
7. [Reload on change](#7-reload-on-change)
8. [Settings](#8-settings)
9. [Limits](#9-limits)
10. [Code and tests](#10-code-and-tests)

## 1. Install and start

The viewer is a second package of this repository, in `viewer/python/`.
From the root of a clone:

```
pip install -e pipeline -e viewer/python
```

```
sonosthesia-audio-view Track.mp3              # finds Track.xas beside it
sonosthesia-audio-view Track.xas              # finds the audio named in the file
sonosthesia-audio-view Track.mp3 Other.xas    # an explicit pair
sonosthesia-audio-view                        # empty window: open or drop a file
```

| Option | Effect |
| --- | --- |
| `--device <number or name>` | Output device, as listed by `--list-devices` |
| `--list-devices` | List the output devices and stop |
| `--no-watch` | Do not reload when the XAS file is rewritten |

**Pairing.** Given the audio, the XAS file is `<Track>.xas` beside it.
Given the XAS file, the audio is the file its descriptor names
(`source.file`) beside it, or failing that an audio file with the same
stem. When one side is missing the window shows the other and says what
it looked for. Opening or dropping the missing file completes the track.

The XAS side is shown first, usually within a second. The audio, the
waveform and the spectrogram follow as they are ready. The first
spectrogram of a session takes several seconds longer than later ones,
because the libraries it needs are loaded then.

## 2. The window

| Part | Holds |
| --- | --- |
| Transport | Start, play or pause, stop. The position as `mm:ss.mmm` and, with a metre map, as bar.beat.pulse, and the tempo. Volume, follow mode, raw or normalised values, bar and beat lines. The state of the audio output |
| Navigator | The whole track: the waveform envelope (the loudness curve when there is no audio), the sections as colour bands, a frame for the range on view, the playhead |
| Page list | The pages the file has streams for |
| Lanes | The page on view: a stack of lanes under one ruler. The ruler shows seconds, and bar numbers when the file has a metre map |
| Side panel | *Now*: what the reader answers at the playhead (section, role, phrase, key, chord, bar and metre, lyric line, layers present). *Cursor*: the time under the mouse and the value of each lane there, raw and normalised. *Selection*: the record clicked with its channel, label and attributes, or the descriptor entry of the stream, with its recipe when it is baked |
| Status bar | Messages, and when the file was last reloaded |

The range on view belongs to the window, so it stays when the page
changes.

| Input | Effect |
| --- | --- |
| Wheel | Zoom around the pointer |
| Drag in a lane | Pan |
| Click in the ruler or the navigator | Seek |
| Drag the playhead | Scrub while paused, continuous seek while playing |
| Click in a lane | Show the record or the stream in the Selection panel |
| Drag the frame of the navigator, or its edges | Move or zoom the view |
| Space | Play or pause |
| Home | Back to the start |
| Left, Right | Previous and next record of the lane under the pointer (bar lines when it has none, five seconds when there are no bars) |
| N | Raw or normalised values |
| B | Bar and beat lines over every lane |
| F | Next follow mode |
| Ctrl+0, Ctrl+=, Ctrl+- | The whole track, zoom in, zoom out |
| F5 | Load the files again |
| Ctrl+O | Open |
| F1 | The list of keys |

## 3. How a stream is drawn

The renderer is chosen from what the descriptor says about a stream, so
a file is drawn without the viewer knowing its signal names. The pages
add grouping, order and a few overrides.

| Renderer | Chosen when | Drawn as |
| --- | --- | --- |
| Curve | Continuous, one value | A line, on the component's `range` with its `unit`, or 0 to 1 in normalised mode |
| Step | Continuous, `step` | A stepped line. Gates such as `<stem>.active` are filled |
| Wrap | Continuous, `wrap` | A line broken where the value wraps, over a hue strip of the value |
| Position | Continuous, `monotonic` | The fraction of the value as a sawtooth: the phase a consumer would take |
| Heat map | Continuous, more than 3 values | An image, one row per value |
| Trajectory | Continuous, 2 or 3 values | A line per value, over a strip coloured with the values as red, green and blue |
| Markers | Point events | A stem per event, as tall as an attribute (`strength`, `velocity`, `level`, `weight`), one row and colour per channel or label. Events with a duration get a bar of that length |
| Piano roll | Events with a `pitch` attribute | A rectangle per note at its pitch, more opaque with `velocity` |
| Bands | Segments | A rectangle per segment with its label, coloured by label, one row per stream. A label is drawn where it fits and stays at the left edge while its segment is on view |
| Text | Segments with about one label each (lyrics) | Bands whose text is cut to the width of the segment |

Each lane names what it draws, with a badge for the `source` of its
streams (`estimated`, `score-guided`, `score-aligned`, `corrected`,
`baked`).

**Raw and normalised.** Continuous lanes are drawn in their unit, or
through `range` as a reader's `normalised` gives them. Stems share the
range of the mix for loudness and bands, and the normalised mode is
where that shows.

**Colour.** Labels and channels take colours from one fixed list of
eight by their index, so section `B` or the `kick` row has the same
colour on every page. Heat maps and the spectrogram use one sequential
map.

**The audio** has two lanes that do not come from the XAS file, both of
the mix:

- The **waveform**: the lowest and the highest sample per pixel, from
  levels computed at load (blocks of 16 samples, then a factor of 4 per
  level), and the samples themselves when zoomed far in.
- The **spectrogram**: a constant-Q spectrogram in dB over 80 dB, with
  the hop of the analysis (512 samples), so its columns are the analysis
  frames. Nine octaves from C1, 36 rows per octave. Rows are pitches, so
  the piano roll, the pitch curves and the curves in Hz (`brightness`,
  `spread`, `rolloff`) are drawn over it on one scale. When the file
  records a tuning (`metadata.harmony.tuning`) the rows are moved by it,
  so the middle row of each semitone is the pitch the harmony analysis
  used. The axis shows note names at each C, with Hz.

## 4. Pages

A page is listed when the file has at least one of its streams, and a
lane is left out when it has none of its own. A file made with the
`fast` profile shows Overview, Signal, Onsets and All.

| Page | Lanes |
| --- | --- |
| **Overview** | Waveform; spectrogram; `mix.loudness`; sections and roles; bars with `pulse.tempo`; key and chords; `<stem>.active` of each stem; accents of level 4 and 5 with climaxes and drops; lyric lines; cues. Below the lanes, the summary of the file |
| **Signal** (per stem) | `loudness` and `peak`; the seven bands; `brightness`, `spread` and `rolloff` over the spectrogram (for a stem, on the same axis without it); `noisiness`; `flux`; for the mix also `percussiveness`, `width`, `roughness`, `balance` and the 24-band `spectrum` |
| **Onsets** (per stem) | Waveform; `flux`; the onsets, a row per channel, with a choice of the attribute that sets the height |
| **Time** | Waveform; pulses, beats and bars; the phase of `bar.position`, `beat.position` and `pulse.position`; the tempos; the confidences; `tempo.regions`; `beat.feel` |
| **Layers** | For each stem `active` over `loudness`; `layers.count`; `layers.changes` |
| **Drums** | Waveform; `drums.hits`, a row per class; kick and snare rate; `drums.blast`; patterns; fills; density and syncopation |
| **Pitch** (per stem with notes or pitch) | The notes with the pitch curve where the stem is voiced, over the spectrogram, which can be switched off; `voicing` |
| **Structure** | Sections; roles; phrases; `structure.novelty` with a line at 0.5; builds and drops; the phase of `section.position` and `phrase.position` |
| **Harmony** | The spectrogram between 55 Hz and 2 kHz; chroma; key; chords; fifths; clarity; majorness; tension; rate |
| **Direction** | `director.accents`, a row per level; climaxes; `director.tension` |
| **Mood** | Arousal and valence; a lane per `mood.axis.*`; `timbre.position`; `semantic.position` |
| **Lyrics** | Lines and words; the notes, hits, markers and lyrics of a score; `alignment.confidence` with the unaligned spans of the metadata |
| **Baked** | Each `baked.*` stream over the stream its recipe names as its source |
| **All** | A tree of every stream with a tick box each. What is ticked is drawn with the renderer of section 3 |

On a per-stem page the stem selector chooses whose streams are drawn.
The waveform and the spectrogram stay those of the mix: no stem audio is
loaded.

**The summary** on the overview has four tabs:

- *File*: what `sonosthesia-audio inspect` prints (duration, sample
  rate, tool, profile, licence mode, stems and the metadata lines, in
  the same words).
- *Analysers*: each with its version, model and licence class.
- *Streams*: each with its kind, its count or period, and its size.
- *Checks*: the results of section 5.

## 5. Checks

Shown on the *Checks* tab, and as a banner over the page when one fails.
None of them stops the file from being shown.

| Check | Message when it fails |
| --- | --- |
| SHA-256 of the audio equals `source.sha256` | The analysis was made from another version of this audio |
| Decoded sample rate equals `sampleRate` | The analysis used another sample rate; times cannot be trusted |
| Decoded length equals `durationTicks` | The audio decodes to a different length here than where it was analysed |
| Checksums of the chunks | The file is damaged |
| Magic and version | The reader's own error, as it is (the audio is still shown) |

The checksums are verified after the first picture, not before it:
verifying takes many times longer than reading the streams.

## 6. Playback

The viewer plays the mix, and nothing else. It decodes the part of the
audio that was analysed (`source.start`, `source.duration`) with the
function the pipeline used, so sample `n` of what is played is tick `n`
of the file.

**Clock.** The audio callback hands blocks to the device and records,
for each, the time at which the device says its first sample will be
heard. The playhead is

```text
audible sample = block sample + (stream time now - block time - offset) * sample rate
```

computed at display rate. It is never behind the point playback started
from, and while paused it is the cursor exactly.

**Offset.** *Playback > Latency offset* adds a correction in
milliseconds for a device that reports its latency wrongly. Raise it
when the playhead runs ahead of what you hear. Bluetooth devices need
it.

**Device.** *Playback > Output device*, or `--device`. When the device
refuses the sample rate of the file, the viewer first asks WASAPI to
convert, then resamples the audio once to the rate of the device. The
playhead stays in samples of the file in both cases, and the transport
says which was done. Without any output device the window works without
sound.

| Action | Effect |
| --- | --- |
| Play, pause | A fade of 5 ms on each side. The stream stays open |
| Seek | A cross-fade of 5 ms from the old place to the new |
| End of track | Playback stops with the playhead at the end |
| Scrub (drag the playhead while paused) | Grains of 50 ms from where the drag is, while it moves |
| Drag the playhead while playing | Playback carries on from where the drag is |

**Follow modes.** *off*; *page*: the view jumps on when the playhead
leaves it; *centred*: the playhead stays in the middle and the lanes
move. Centred is the costly one: on a page of many lanes it does not
reach display rate (section 9).

## 7. Reload on change

The loop this serves: edit `<Track>.xan.toml` or the recipes, run
`sonosthesia-audio bake Track.mp3`, look at the result.

- The folder of the XAS file and the file itself are watched, and the
  file is also looked at once a second, since not every system reports a
  file rewritten in place.
- After a change the viewer waits 300 ms and tries to open the file. The
  pipeline writes the header last, so a file still being written is
  refused by the reader; the viewer tries again every 250 ms, for ten
  seconds.
- When `source.sha256` is unchanged, only the XAS side is replaced. The
  audio, the spectrogram, the range on view, the playhead, the page, the
  stem chosen on each page and the ticks of the "All" page are kept, and
  playback is not interrupted.
- When it changed, the track is loaded again from the start, keeping the
  page and the range.
- The status bar says when the file was last reloaded. `--no-watch`
  switches all of this off; F5 reloads by hand.

Every stream is decoded at load and the file is then closed, so the
viewer never stands in the way of `bake`.

## 8. Settings

Kept between runs (on Windows in the registry, under `Sonosthesia` and
`Audio Viewer`): the geometry of the window, the volume, the latency
offset, the output device, the follow mode, raw or normalised, bar and
beat lines, the spectrogram under the notes, and the folder of the last
file opened. The page, the range and the ticks belong to a track and are
not kept.

## 9. Limits

- **Read only.** No `.xas`, corrections or recipe file is written and no
  analyser is run.
- **XAS version 2 only.**
- **The mix only.** Stem streams are drawn; stem audio is not loaded or
  played.
- **Audio of up to 45 minutes.** The audio is held decoded in memory
  (115 MB for five minutes). Longer audio is refused with a message, and
  the XAS side is still shown.
- **Centred follow on large pages.** Moving every lane each frame costs
  20 to 50 ms on the sector pages and more on a page of some thirty
  lanes, so the motion is not smooth there. The *page* mode has no such
  cost.
- **Windows is the platform it was built and tried on.** Nothing in it
  is specific to Windows, but macOS and Linux have not been run.

## 10. Code and tests

```text
viewer/python/sonosthesia_audio_viewer/
  __main__.py      command line
  pairing.py       finding the audio for an XAS file and the reverse
  document.py      a loaded track: signals, audio, checks
  summary.py       the file summary, worded as `inspect`
  layout.py        pages as data; the renderer of a stream
  musicaltime.py   bar, beat and pulse at a time; the Now panel
  pyramid.py       min and max levels of the waveform
  spectrogram.py   constant-Q spectrogram and its coarser copies
  engine.py        the audio callback: play, seek, scrub
  clock.py         the audible position
  watcher.py       reload on change
  ui/              window, transport, navigator, pages, lanes, panels, theme
```

Everything outside `ui/` runs without Qt, apart from the timer and the
file watcher at the end of `watcher.py`. The viewer reads XAS files only
through `sonosthesia_audio_pipeline.reader`, and decodes audio only with
`sonosthesia_audio_pipeline.audio.load_audio`.

```
.venv/Scripts/python -m unittest discover -s viewer/python/tests
```

The tests make their XAS files with the pipeline from the synthetic
tracks of `pipeline/tests/synth.py`. They need no audio device (the test calls
the audio callback itself), no screen (`QT_QPA_PLATFORM=offscreen` is
set by the window tests) and no model.

**Adding a page or a lane.** The pages are the `PAGES` table of
`layout.py`. A lane names its streams by pattern (`<stem>.band.*`), and
the renderer follows from the descriptor unless the lane names one.

**Releasing.** The version is in `viewer/python/pyproject.toml`. Pushing the
tag `viewer-v<version>` runs `.github/workflows/publish-viewer.yml`,
which publishes the package to PyPI. See the
[README](../pipeline/README.md#releasing).
