# sonosthesia-audio-pipeline

Analyses music files and writes what it finds to a compact streaming file
(`.xas`), for driving procedural visuals, lighting or anything else from the
music in a real-time engine. The file is read alongside the audio, for
example on a Unity Timeline.

> **Version 3 is in development on this branch.** It writes XAS version 2,
> which the readers for version 1 files do not open. The released version
> (2.2, XAS version 1) is on the `release/2.2` branch and on PyPI.
> The design is in [docs/Phase1.md](../docs/Phase1.md). A [viewer](#viewer)
> for XAS files is a second package of this repository.

## Install

Python 3.11 or later. Version 3 is not on PyPI yet; install it from a clone
of this branch, from its root (the package is in `pipeline/`):

```
pip install -e "pipeline[all]"
```

The base install analyses the mix. Extras add capabilities, all with
permissively licensed code and model weights:

| Extra | Adds |
| --- | --- |
| `separation` | Stem separation with Demucs, when you have no stems of your own |
| `beats` | Beat and downbeat tracking with Beat This! (without it, beats come from librosa and bar lines from accents alone) |
| `score` | Reading MIDI files of a track |
| `semantic` | Semantic axes and tags with CLAP (`--profile full`; the model, about 600 MB, is downloaded on first use) |
| `lyrics` | Words of a vocal stem with Whisper (`--profile full`; the default model, `whisper-small`, is about 1 GB, downloaded on first use) |
| `all` | All of the above |

## Use

```
sonosthesia-audio analyse Track.mp3
```

writes `Track.xas` beside the audio. Folders are accepted (`-r` to recurse),
and `-o` chooses another output file or folder.

```
sonosthesia-audio inspect Track.xas -v        # what the file contains
sonosthesia-audio export Track.xas            # CSV and JSON, for a look at the data
sonosthesia-audio audition Track.mp3          # the track with clicks on pulses, beats and bars
sonosthesia-audio corrections Track.mp3       # draft corrections file from the analysis
sonosthesia-audio check                       # analysers installed, and their licences
sonosthesia-audio conformance -o out          # fixture and expected values for testing a reader
```

### Stems

Signals are produced for the mix and for each stem. If stems sit beside the
track they are used:

```
Track.mp3
Track STEMS DRUMS.mp3
Track STEMS BASS.mp3
```

(any names; the Demucs folder layout `Track/<model>/Track_<stem>.wav` is also
recognised). Drum, bass and lead analysis go by the stem name: a name with
`drum`, `bass`, or `voc`, `melod` or `lead` in it. Otherwise the track is separated with Demucs if it is
installed. `--stems none` analyses the mix only; `--model` selects the Demucs
model (default `htdemucs`, the cheapest).

### Profiles

`--profile fast` runs the signal-level analysis only. `standard` (the
default) adds the musical layers: time, drums, pitch, structure, harmony,
mood. `full` adds what needs a large model: semantic axes and tags, and
recognition of lyrics.

### Musical time, corrections and scores

The `standard` profile finds pulses, beats and bars. Steady tracks get an
exact tempo grid; tempo and metre changes are followed. What the audio
cannot tell (7/8 or 7/4, where bar 1 is, how a passage of changing metres
is counted) comes from a corrections file or from a MIDI file of the track:

```
sonosthesia-audio analyse Track.mp3 --score Track.mid
```

The MIDI file does not have to match the recording in tempo, start or
length: its time signatures guide the bar lines in any case, and its notes
are written to the file where they can be aligned to the audio. See
[docs/Corrections.md](../docs/Corrections.md).

### Licence modes

By default only analysers and models under permissive licences run, so the
output can be used commercially. `--licence any` (or `licence = "any"` in the
project file, or the environment variable `SONOSTHESIA_LICENCE=any`) allows
every installed analyser. Each file records what produced it:

```
sonosthesia-audio check Track.xas --licence commercial
```

fails if anything not permissive was used.

### Facts and responses

A file stores facts as measured, without smoothing. Responses (smoothing,
envelopes, anticipation) are either computed by the reader, per binding, or
baked into the file on request:

```
sonosthesia-audio analyse Track.mp3 --responses standard
```

See [docs/Recipes.md](../docs/Recipes.md).

### Configuration and the cache

A `sonosthesia.toml` in the folder of the audio, or above it, sets defaults
for the tracks below it:

```toml
profile = "standard"
licence = "commercial"
stems = "auto"

[bake]
preset = "standard"
```

`[axes]` and `[tags]` tables define semantic axes and tag lists
([docs/Signals.md](../docs/Signals.md#semantic-axes-and-tags)), and
`[options."<analyser>"]` sets the options of an analyser, for instance
`checkpoint = "openai/whisper-large-v3-turbo"` under
`[options."lyrics.words"]`.

`<Track>.xan.toml` beside a track holds what is specific to it
([corrections](../docs/Corrections.md) and recipes).

Analysis results are cached per analyser (in `%LOCALAPPDATA%/sonosthesia-audio`
or `~/.cache/sonosthesia-audio`; `--cache` or `SONOSTHESIA_CACHE` to move
it). Running again repeats only what changed, and

```
sonosthesia-audio bake Track.mp3
```

rewrites the file from the cache after editing recipes or corrections.

## What a file contains

[docs/Signals.md](../docs/Signals.md) lists the signals. Implemented so far:

- Signal descriptors per frame for the mix and each stem: loudness, peak,
  seven band levels, brightness, spread, rolloff, noisiness, flux; for the
  mix also percussiveness, stereo width and balance, roughness and a 24-band
  spectrum.
- Onsets per stem, and per frequency band for the mix, with strength, level,
  attack, brightness and metrical weight.
- Musical time: pulses, beats and bars with metre and grouping, positions in
  bars, beats and pulses, tempo and tempo regions, half-time and double-time
  feel, confidence.
- From a MIDI file of the track: notes, drum hits, markers and lyrics on the
  time of the audio.
- With stems: which stems are playing and where they enter and leave; drum
  hits by class, kick and snare rate, blast beats, bar patterns, fills,
  density, syncopation and feel; pitch and notes of the bass and of a lead
  or vocal stem.

- Structure: sections with repetition letters and roles, phrases, novelty,
  builds and drops; accents ranked over the track, climaxes, tension.
- Harmony: chroma, key of the track and local keys, chords (major and minor
  triads) with their bass note, position on the circle of fifths, clarity,
  majorness, harmonic tension and harmonic rhythm.
- Mood and timbre: arousal and valence proxies, a 3-D timbre position; with
  the `full` profile, semantic axes from pairs of descriptions of your own,
  tags, and a 3-D semantic position.
- Lyrics: lines and words from a lyrics file with times, or recognised on a
  vocal stem with the `full` profile.

## The format

[schemas/xas2.md](../schemas/xas2.md) specifies XAS version 2 and the operations
a reader provides. `sonosthesia_audio_pipeline/reader.py` is a reference
reader in Python:

```python
from sonosthesia_audio_pipeline.reader import XasFile

x = XasFile("Track.xas")
x.sample("mix.loudness", 12.5)                       # value at a time
x.normalised("drums.band.sub", 12.5)                 # 0..1 through the stored range
x.events_in("mix.onsets", 12.0, 13.0, channel="low") # events in a range
x.window("mix.loudness", 12.5, "2 s", alignment="centred", shape="gaussian")
x.until_next("drums.onsets", 12.5)                   # seconds to the next event
x.until_next("bar.bars", 12.5, unit="beat")          # beats to the next bar line
x.window("mix.loudness", 12.5, "2 bars", alignment="centred")
```

Engine readers for version 2 are not written yet.

## Viewer

`sonosthesia-audio-view` shows an XAS file against its audio: every
signal and event on one time axis, with playback and a playhead over
everything drawn. It is the way to check by eye and by ear that a bar
line, a chord or a kick sits where the music puts it.

It is a second package, in [viewer/python/](../viewer/python/), with its own version and
its own dependencies (PySide6, pyqtgraph and sounddevice). The pipeline
does not depend on it. From a clone:

```
pip install -e pipeline -e viewer/python
sonosthesia-audio-view Track.mp3              # finds Track.xas beside it
sonosthesia-audio-view Track.xas              # finds the audio named in the file
```

- An overview page, a page per sector of the analysis (signal, onsets,
  musical time, layers, drums, pitch, structure, harmony, direction,
  mood, lyrics, baked responses), and a page where any stream of the
  file can be ticked.
- A constant-Q spectrogram, whose rows are pitches, under the notes and
  the pitch curves.
- Playback of the mix with seek and scrubbing. The playhead follows what
  the audio device says is being heard.
- The window reloads when `bake` or `analyse` rewrites the file, and
  keeps the page and the range on view.

The viewer only reads: it writes no file and runs no analysis. See
[docs/Viewer.md](../docs/Viewer.md).

This viewer is slow to move on a real track. What a viewer does is now
written down without reference to Python or Qt, in
[viewer/spec/](../viewer/spec/README.md), and a web version and a Rust
version are planned from it: see [viewer/](../viewer/README.md).

## Development

```
python -m venv .venv
.venv/bin/pip install -e "pipeline[all]"        # .venv\Scripts\pip on Windows
.venv/bin/python -m unittest discover -s pipeline/tests
```

Tests that need a model (Beat This!, CLAP, Whisper) are skipped when its
package is missing; those for CLAP and Whisper (`whisper-tiny`) also when
the model is not yet in the local Hugging Face cache, so that running the
tests never downloads them.

Analysers are classes registered under a capability (`registry.py`,
`analysers/`). A third-party package can add one through the entry-point
group `sonosthesia_audio_pipeline.analysers`; an analyser declares its
licence class, and the licence mode decides whether it may run.

The viewer has its own tests, which need no audio device, screen or
model:

```
.venv/bin/pip install -e viewer/python
.venv/bin/python -m unittest discover -s viewer/python/tests
```

## Releasing

Pushing a tag publishes to PyPI. Each package has its own tag, and the
workflow checks the tag against the version of that package before it
builds.

| Package | Tag | Workflow | Version read from |
| --- | --- | --- | --- |
| Pipeline 3.x, on `dev` | `pipeline-v<version>` | `.github/workflows/publish.yml` | `pipeline/pyproject.toml` |
| Pipeline 2.2.x, on `release/2.2` | `v<version>` | The older workflow file of that branch | `pyproject.toml`, at the root on that branch |
| Viewer | `viewer-v<version>` | `.github/workflows/publish-viewer.yml` | `viewer/python/pyproject.toml` |

- On `dev` a tag named `v3.0.0` starts nothing and reports nothing. The
  pipeline tag is `pipeline-v3.0.0`.
- The viewer needs pipeline 3.x, which is not on PyPI yet. The first
  `viewer-v*` tag comes after the first 3.x release of the pipeline (a
  pre-release is enough).
- The PyPI project `sonosthesia-audio-viewer` needs a trusted publisher
  entry naming `publish-viewer.yml` before that first tag. It is set up
  once, by hand, by the owner of the PyPI account.
