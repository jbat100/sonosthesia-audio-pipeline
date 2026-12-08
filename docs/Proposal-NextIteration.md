# Sonosthesia Audio Pipeline: Next Iteration Proposal

Status: proposal, 2026-12-08. Nothing here is implemented.

This document proposes what `sonosthesia_audio_pipeline` should extract
next, how to extract it with open-source Python tools, how the `.xas`
format must change to carry it, and how engines consume it. It ends with a
phased roadmap and the decisions that are yours to make.

## Contents

1. [Summary](#1-summary)
2. [Where the system is today](#2-where-the-system-is-today)
3. [What real-time control needs from analysis](#3-what-real-time-control-needs-from-analysis)
4. [Catalogue of musical information](#4-catalogue-of-musical-information)
5. [Pipeline architecture](#5-pipeline-architecture)
6. [Framework choices](#6-framework-choices)
7. [XAS version 2](#7-xas-version-2)
8. [Engine consumption](#8-engine-consumption)
9. [Validation](#9-validation)
10. [Roadmap](#10-roadmap)
11. [Risks](#11-risks)
12. [Decisions needed](#12-decisions-needed)
13. [Appendix A: signal vocabulary](#appendix-a-signal-vocabulary)
14. [Appendix B: sources](#appendix-b-sources)

## 1. Summary

The pipeline today produces five continuous values and four channels of
onset peaks. That is enough to make geometry pulse, but it says nothing
about where the music is in the bar, what is playing, or where the song is
going.

The proposal has six parts.

1. **Musical time becomes a coordinate.** Beats, downbeats, tempo and bar
   positions let visuals be authored in beats and bars, not seconds. This
   is the largest gain for the least risk and comes first.
2. **Stems become the unit of meaning.** Source separation already exists
   in the tool. Analysing stems turns "energy at 60 Hz" into "kick", "bass
   note", "vocal present". Simple DSP on a stem often beats a complex model
   on the mix.
3. **Offline analysis exploits what live analysis cannot.** A baked file
   knows the future. It can say "the chorus starts in two bars", smooth
   without lag, and rank the ten most important moments of a track. These
   derived "director" signals are the differentiator.
4. **A stable, normalised vocabulary.** Signals get canonical names,
   declared ranges and confidence, so a control graph written for one
   track works on another.
5. **A two-stage, tiered pipeline.** Expensive analysers write cached
   artifacts; a cheap bake step merges them with human corrections and
   writes `.xas`. Every capability has a permissively licensed baseline;
   heavier or non-commercially licensed models are opt-in.
6. **XAS version 2.** The container (header, chunks, index) stays. Streams
   become descriptor-driven instead of two hard-coded layouts, with three
   stream semantics: continuous, event and segment.

The recommended core stack is librosa, scipy, Demucs (already used), Beat
This! for beats and downbeats, and ONNX Runtime for small pitch and note
models. Essentia and madmom are not recommended as dependencies; section 6
explains why.

## 2. Where the system is today

### 2.1 What exists

| Area | Current state |
| --- | --- |
| Analysis | `analysis.py`: RMS (dB) for the full signal and three bands, spectral centroid, onset peaks for four channels. Hop of 512 samples at the file's sample rate |
| Separation | `separation.py`: Demucs `mdx_extra` through its command line, stems written as MP3 |
| Pipeline | `pipeline.py`: separates, then analyses the mix and each stem into separate files |
| Output | `.xas` version 1 (chunked, indexed, seekable), plus legacy `.xaa` (MessagePack) and `.json` |
| Unity | `com.sonosthesia.xas` reads the file; `com.sonosthesia.signals.xas` exposes 5 continuous signals and 12 peak signals to the control graph through a Timeline track |

The container design of XAS v1 is sound and this proposal keeps it. The
limits are in the content and in how tightly the two stream layouts are
fixed.

### 2.2 Issues worth fixing regardless of new features

These come from reading `analysis.py` and the spec. Each one affects the
quality of the data already shipped.

1. **Band filters delay the bands.** Bands use a causal fifth-order
   Butterworth filter (`sosfilt`). A causal filter delays its output. For
   the 30-100 Hz band I estimate about 15 ms at the centre and more near
   the edges (from the filter design, not measured). Low-band peaks
   therefore land about a frame late relative to the main channel. Computing
   bands from one STFT removes the delay and is cheaper.
2. **The bands have gaps.** 30-100 Hz, 500-2000 Hz and 4-16 kHz leave
   100-500 Hz and 2-4 kHz unanalysed. That is where the body of snares,
   bass harmonics and vocal fundamentals sit.
3. **Reported ranges are artefacts.** `amplitude_to_db` clips at 80 dB
   below the maximum by default, so `magnitude.lower` in `info` is always
   `upper - 80`. A single loud transient sets the whole range. Robust
   percentiles would describe the track better.
4. **Peak strength is relative to one outlier.** The onset envelope is
   normalised by its minimum and maximum over the file. One very strong
   onset compresses every other strength towards zero.
5. **Peak duration is rise time.** `duration` runs from the preceding
   envelope minimum to the onset peak, so it is the attack, typically a
   few frames. It does not say how long the sound lasts.
6. **Stereo is discarded.** `librosa.load` mixes to mono. Width and
   balance are cheap to compute and map naturally to space.
7. **Stems go through MP3.** Separation writes MP3 and analysis decodes it
   again. This costs quality and risks a small timing offset from codec
   delay between a stem's analysis and the mix. Keeping stems in memory or
   as lossless files avoids both.
8. **One file per stem.** Each stem becomes its own `.xas` with its own
   normalisation. A consumer needs five assets and five clips to use one
   song.
9. **The frame rate follows the sample rate.** A hop of 512 samples is
   86 Hz at 44.1 kHz and 94 Hz at 48 kHz. This is harmless, but analysis
   parameters expressed in frames behave differently across files.
10. **Both ends hard-code the schema.** The Python reader and the Unity
    reader reject any stream other than ids 0 and 1 with the two v1
    encodings. No new data can be added without changing the format.

## 3. What real-time control needs from analysis

Eight principles drive the rest of the proposal.

**P1. Musical time is a coordinate, not an event list.** A visual artist
thinks "one rotation per bar" or "open over the last four bars". That needs
a continuous musical position (beat, bar, phrase), not just beat triggers.

**P2. Use the future.** A live analyser reacts after the fact. A baked
analysis can anticipate: time to the next downbeat, a ramp into the next
section, an envelope whose attack ends exactly on the hit. Any signal
that needs foresight should be baked by the pipeline, because the engine
frame only looks backwards.

**P3. Smooth without lag.** Offline filters can be zero-phase. A slow
"energy" curve computed with a centred window follows the music without
the delay that a real-time smoother adds. The pipeline should ship a few
timescales of each key envelope.

**P4. Portability across tracks.** A control graph should not need
retuning per song. That requires canonical names, declared units and
ranges, and normalised values (section 7.4). Raw values stay available.

**P5. Roles before frequencies.** "Kick", "bass", "vocal" and "chorus" are
what authors want to bind. Frequency bands are the fallback when roles are
unknown.

**P6. Continuous, event and segment are three different things.** The
control graph already separates continuous values from events. Sections,
chords and keys are a third kind: a state that holds over an interval,
with a label, a progress and a next state.

**P7. Estimates carry confidence, and humans can overrule them.** Beat
trackers pick the wrong tempo octave; section labellers confuse verse and
bridge. Every high-level result carries a confidence, and a correction
file lets the author fix what matters (section 5.4).

**P8. Stability beats resolution.** A chord label that flickers every
100 ms is worse than none. Categorical results are smoothed offline with a
minimum duration, and snapped to the beat grid where that makes sense.

## 4. Catalogue of musical information

The catalogue is organised in seven layers, from signal to meaning. Each
entry says what it is, why it is useful for control, and how to obtain
it. "Reliability" is my judgement of how often the result is right on
produced music with a clear beat; it is lower on rubato, ambient or dense
orchestral material.

### 4.1 Layer 0: signal descriptors

Continuous, cheap, always available. All computed from one STFT per
signal (mix and each stem).

| Descriptor | Use in control | Method |
| --- | --- | --- |
| Loudness, momentary and short-term (LUFS) | Perceptual level; better than RMS for intensity | K-weighting filter and 400 ms / 3 s windows per ITU-R BS.1770. `pyloudnorm` supplies the filter and integrated loudness |
| Envelope at three timescales (about 20 ms, 250 ms, 4 s) | Fast for flicker, medium for pulse, slow for scene intensity | Zero-phase smoothing of the loudness envelope |
| Band energies, contiguous (sub, bass, low-mid, mid, high-mid, presence, air) | Frequency-to-space mapping | Sum STFT power per band; no filters, no delay |
| Mel spectrum, 16-32 bands | Spectrum bars, textures for shaders | `librosa.feature.melspectrogram`, quantised to 8 bits |
| Brightness (centroid), spread, rolloff | Colour temperature, sharpness | `librosa.feature.spectral_*` |
| Flatness / noisiness | Grain, roughness, dissolve amount | `spectral_flatness` |
| Spectral flux | Rate of timbre change | Onset strength envelope |
| Percussive / harmonic ratio | Blend between rhythmic and sustained visual behaviour | Median-filter separation (`librosa.decompose.hpss`) |
| Stereo width, balance, per-band balance | Spatial placement and spread | Mid/side energy ratio; left/right difference |
| Roughness (sensory dissonance) | Tension, distortion amount | Pairwise spectral peak model (Plomp-Levelt / Sethares); own implementation |
| Onset density | Busyness; drives particle rates | Onsets per second in a sliding window |
| Dynamic range / crest | Punch versus wall of sound | Peak over RMS in a window |

Reliability: high. These are measurements, not inferences.

### 4.2 Layer 1: events

| Event | Attributes | Method |
| --- | --- | --- |
| Onsets, per band and per stem | Strength (absolute and normalised), attack time, decay time, brightness at onset | SuperFlux-style onset strength (`librosa.onset.onset_strength` with `lag` and `max_size`), per band from the shared STFT |
| Drum hits | Class (kick, snare, hat, tom, cymbal), velocity | Tier A: band-limited onsets on the drum stem (kick below 120 Hz, snare 150-250 Hz with broadband noise, hats above 7 kHz). Tier B: a transcription model (section 6) |
| Bass notes | Pitch, duration, velocity | Monophonic pitch tracking on the bass stem, then note segmentation |
| Vocal melody | Continuous pitch and voicing; note events | Pitch tracker on the vocal stem |
| Polyphonic notes | Pitch, duration, velocity | Basic Pitch on the "other" stem (and guitar or piano stems with a six-stem model) |
| Layer entrances and exits | Which stem, in or out | Activity gate per stem with hysteresis |

Decay time fixes issue 5: an event's duration becomes "until the
envelope falls 20 dB below its peak or the next onset arrives", which is
what a visual sustain wants.

Layer entrances are an arrangement-level signal that authors rarely get:
"the bass comes in" is a natural moment to add an object or a light.

Reliability: onsets high; drum hits high for kick and snare on a clean
drum stem, lower for hats and toms; bass and vocal pitch good on stems;
polyphonic notes moderate, best used as texture and not as a score.

### 4.3 Layer 2: metre and rhythm

This layer is the first priority.

| Item | Form | Notes |
| --- | --- | --- |
| Beats | Events: beat index, position in bar, bar index, confidence | Beat This! (section 6) |
| Downbeats | Events, and the bar index on each beat | Same model |
| Tempo | Segment stream (stable tempo regions) and continuous BPM | Derived from beat intervals |
| Beats per bar | Segment stream | Mode of beats between downbeats, per region |
| Beat position, bar position | Continuous, monotonic (see below) | Interpolated from beat times |
| Phrase position | Continuous; phrases of 4, 8 or 16 bars | Bars grouped from section starts (layer 4) |
| Subdivision feel | Per region: straight, swung, triplet; swing ratio | Histogram of onset positions within the beat |
| Onset metrical position | Attribute on every onset and drum hit: sixteenth index in bar, metrical weight | Quantise onset time against the grid |
| Bar pattern | Per bar, a 16-step pattern per drum class | From drum hits and the grid |
| Fill and variation | Events: a bar whose pattern departs from the running pattern | Pattern distance; fills cluster before section boundaries |
| Syncopation, rhythmic density | Continuous per bar | From the bar pattern |

Three design points.

**Positions are stored monotonic.** `beat.position` counts beats from the
first downbeat as a rising float (0, 0.5, 1, 1.5, ...). Phase is its
fractional part, taken by the reader. A stored sawtooth phase would
interpolate wrongly across each wrap; a monotonic position interpolates
correctly with the linear interpolation the format already has.

**Fit a rigid grid when the music has one.** Most electronic and
click-tracked music has a constant tempo. Raw tracker output is quantised
to the tracker's frame rate and can jitter by 10-20 ms per beat, which is
visible in beat-locked motion. If a
least-squares constant-tempo grid fits the detected beats within a small
residual, the pipeline should emit the fitted grid and record the
residual. Tempo-varying music keeps the tracked beats.

**Report "beats per bar", not a full time signature.** Audio cannot
reliably tell 6/8 from 3/4 or from 4/4 with triplets. The pipeline
reports beats per bar plus the subdivision feel, and the correction file
can state a notated time signature for display.

Metrical weight gives every event a level: any onset (0), on a beat (1),
on a downbeat (2), phrase start (3), section start (4). A consumer can
then ask for "events of level 2 and above" without building that logic
in a graph.

Reliability: beats high on music with drums; downbeats good in 4/4 and
weaker elsewhere; tempo octave (half or double) is the classic failure and
the main reason for the correction file.

### 4.4 Layer 3: harmony and melody

| Item | Form | Method |
| --- | --- | --- |
| Chroma (12 pitch classes) | Continuous vector, beat-synchronous variant | `librosa.feature.chroma_cqt` on the harmonic part, tuned with `estimate_tuning` |
| Global key and mode | Descriptor metadata | Key-profile correlation on averaged chroma; optional model |
| Local key | Segment stream | Windowed key profiles with HMM smoothing |
| Chords | Segment stream: root, quality, bass, confidence | Tier A: chroma templates with Viterbi smoothing (major, minor, no chord). Tier B: a large-vocabulary model |
| Harmonic change | Events at chord boundaries; continuous harmonic rhythm | From the chord stream |
| Tonal position | Continuous: angle on the circle of fifths; 6-D tonal centroid | `librosa.feature.tonnetz`; angle from chord root or key |
| Harmonic tension | Continuous | Distance of the current chord from the key centre in tonal space, plus roughness |
| Majorness | Continuous, -1 (minor) to 1 (major) | Difference of major and minor profile correlations |

The circle-of-fifths angle is the most directly useful harmonic control.
Mapped to hue, harmonically close chords get close colours and a
modulation becomes a visible colour shift. It is an angular value, so the
format needs a wrap-aware interpolation mode (section 7.3).

Reliability: chroma high; global key good; simple chords good on pop and
rock, weaker on jazz and dense electronic textures; local key and tension
moderate. Treat tension as an expressive control, not a measurement.

### 4.5 Layer 4: structure

| Item | Form | Method |
| --- | --- | --- |
| Section boundaries | Segment stream | Novelty and clustering on beat-synchronous features |
| Repetition label | Label on each section (A, B, C, ...) | Clustering of section content |
| Functional label | Label on each section (intro, verse, chorus, bridge, break, build, drop, solo, outro) | Tier A: heuristics on repetition, energy and stem activity. Tier B: a structure model |
| Section intensity | Value on each section, 0 to 1 | Rank of mean loudness among sections |
| Phrases | Segment stream | Bars grouped in 4s or 8s from each section start |
| Novelty | Continuous | Checkerboard-kernel novelty on the self-similarity matrix |
| Build and drop | Segments and events | Rising brightness and onset density with thinning low end, then a jump in low-band loudness |

The repetition label is more robust than the functional label and often
more useful. "This is the third occurrence of section B" lets a visual
return to the same look each time the chorus comes back, whether or not
the model called it a chorus. Both are exported.

Build and drop detection matters for electronic music, where "verse" and
"chorus" mean little. It is heuristic and should be validated on the
music you actually use.

Reliability: boundaries good (within a bar, once snapped to downbeats);
repetition labels good; functional labels moderate; builds and drops good
on EDM, meaningless elsewhere.

### 4.6 Layer 5: semantics and affect

This layer is the most speculative. Section 11 covers the risk.

| Item | Form | Method |
| --- | --- | --- |
| Arousal (energy) | Continuous, slow (about 2 Hz) | Tier A: weighted loudness, onset density, brightness and tempo. Tier B: a regression model |
| Valence (positive or negative) | Continuous, slow | Tier A: majorness, consonance, brightness. Tier B: a model |
| Custom semantic axes | Continuous, slow | Text-audio embedding similarity between a sliding window and two text prompts, such as "calm" versus "aggressive" |
| Tags (genre, mood, instruments) | Descriptor metadata, optionally per section | Zero-shot tagging with the same embedding model |
| Timbre trajectory | Continuous Vector3 | Sliding-window embeddings reduced to 3 dimensions per track |
| Vocal presence | Continuous gate | Activity on the vocal stem |
| Lyrics | Word events and line segments | Speech recognition on the vocal stem; forced alignment when the lyrics are supplied |
| Lyric sentiment | Value per line | Text sentiment model on each line |

Arousal is predictable from audio and the tier A proxy is credible.
Valence is hard: published models predict it markedly less well than
arousal. The proposal therefore treats valence as
experimental and names the proxy components (majorness, consonance)
separately, so an author can use them directly.

Custom semantic axes are the most interesting idea in this layer. A
contrastive text-audio model (CLAP family) embeds audio and text in one
space. The author writes a pair of prompts per axis in the pipeline
configuration, and the pipeline outputs one slow continuous signal per
axis. This gives a project its own vocabulary ("organic to synthetic",
"intimate to vast") without training anything. Its resolution is several
seconds, which suits mood.

The timbre trajectory gives each moment a position in a 3-D space where
similar-sounding passages sit near each other. It is a ready-made
`Vector3` control: a camera or an attractor can travel through "timbre
space" and return to the same place when the music does.

Word-level lyrics enable kinetic typography. Phoneme or vowel events
could drive mouth shapes on imported models; that is a later extension.

### 4.7 Layer 6: director signals

These are derived from the layers above and exist only because the
analysis is offline. They are the reason to bake.

| Signal | Form | Definition |
| --- | --- | --- |
| Time to next | Continuous, seconds and beats | Time until the next beat, downbeat, phrase and section |
| Approach ramps | Continuous 0 to 1 | Rises over the last N beats or bars before a boundary; one per boundary type |
| Section progress | Continuous 0 to 1 | Position within the current section and phrase |
| Energy arc | Continuous, very slow | Track-normalised intensity with a 10-20 s centred window |
| Climax | Events, ranked | The few largest sustained rises in the energy arc |
| Accent | Events with a level 0 to 5 | Onsets ranked by metrical weight and strength; level 5 is a handful per track |
| Tension and release | Continuous | Combination of harmonic tension, rising brightness, onset density and loudness trend; release at drops and cadences |
| Layer count | Continuous | Number of active stems |
| Anticipated envelopes | Continuous | An attack-decay envelope per event class whose peak, not its start, coincides with the event |

Anticipated envelopes solve a real problem. In the control graph, events
are stamped at or before the frame time, so an envelope can only start
when the hit arrives. A motion that should *arrive* on the downbeat must
start earlier. The pipeline can bake a ramp that ends on the event, which
needs no change to the event contract in the engine.

## 5. Pipeline architecture

### 5.1 Stages

```mermaid
flowchart LR
    A[Audio file] --> B[Decode<br/>stereo, native rate, hash]
    B --> C[Separation<br/>optional, cached]
    B --> D[Analysers]
    C --> D
    U[User inputs<br/>stems, MIDI, lyrics] --> D
    D --> E[Artifact cache<br/>one per analyser]
    E --> F[Derivation<br/>grid, normalisation,<br/>director signals]
    O[Corrections file] --> F
    F --> G[Writers<br/>.xas, .json, .mid, labels]
```

The split between analysis and bake is the key structural change.

- **Analyse** is slow, may need a GPU, and is cached per analyser. An
  artifact is keyed by the audio hash, the analyser version and its
  parameters. Rerunning after a parameter change recomputes only what
  depends on it.
- **Bake** is fast and deterministic. It reads artifacts and the
  corrections file, derives layer 6 and writes outputs. Changing a
  section label and rebaking takes seconds.

### 5.2 Analysers

Each analyser declares what it needs and what it provides. The runner
orders them and skips those whose optional dependency is not installed.

```python
class Analyser(Protocol):
    name: str            # "beats.beat_this"
    version: str         # bump to invalidate cached artifacts
    requires: set[str]   # {"audio.mix"} or {"stem.drums", "grid"}
    provides: set[str]   # {"beats", "downbeats"}

    def available(self) -> bool: ...          # optional dependency present?
    def run(self, ctx: Context) -> list[Track]: ...
```

Several analysers can provide the same capability. Configuration picks
one, with a fallback order, for example `beats: [beat_this, librosa]`.

### 5.3 Internal track model

Analysers return tracks, held as NumPy arrays. Writers serialise them;
nothing else knows the file format.

| Track | Contents |
| --- | --- |
| `ContinuousTrack` | Name, period, `values[frames, components]`, unit, range, interpolation |
| `EventTrack` | Name, field list, `start`, `duration`, attribute columns |
| `SegmentTrack` | An `EventTrack` whose items do not overlap, with a label table |
| `Metadata` | Named scalars, strings and small arrays for the descriptor |

This replaces the lists of dictionaries built frame by frame in
`run_audio_analysis`.

### 5.4 Corrections and ground truth

Analysis will be wrong sometimes. Two mechanisms keep the author in
control.

**A corrections file** sits beside the audio (`Track.xan.toml`) and is
applied at bake time:

```toml
[tempo]
scale = 0.5              # tracker found double time
downbeat_shift = 1       # bar starts one beat later
beats_per_bar = 4
time_signature = "4/4"   # display only

[[section]]              # replace or relabel
start_bar = 17
label = "chorus"

[[cue]]                  # author-defined events
bar = 33
name = "lights_out"

[axes]                   # custom semantic axes (layer 5)
warmth = ["cold, sterile, digital", "warm, organic, analog"]
```

Corrections are expressed in bars and beats where possible, so they stay
valid when the beat grid is refined.

**Ground truth replaces estimation.** If the author has the project, the
pipeline should accept:

- stems, skipping separation (your playground already loads a drums
  stem);
- a MIDI file, taking tempo map, time signature, markers and notes
  directly;
- a lyrics text file, switching from recognition to forced alignment;
- a stated BPM and first-downbeat time.

A MIDI tempo map is exact where a beat tracker is approximate. For music
you produce yourself this path will give the best results of anything in
this document.

### 5.5 Profiles, packaging and provenance

- **Profiles** select analysers: `fast` (layer 0 and onsets, seconds per
  track, no models), `standard` (stems, beats, harmony, structure) and
  `full` (adds semantics and lyrics). A TOML file can define others.
- **Extras** keep the base install light. Today `demucs` and `matplotlib`
  are hard dependencies. Proposed: a core of `numpy`, `scipy`, `librosa`
  and `soundfile`, with extras `[separation]`, `[beats]`, `[notes]`,
  `[semantic]`, `[lyrics]`, `[plot]` and `[all]`.
- **Provenance** goes in the descriptor: tool version, each analyser's
  name and version, model identifiers and licences, parameters, and the
  audio hash. The engine can then warn when a `.xas` no longer matches
  its audio, and a project can audit which models produced its data.
- **Model files** download on first use to a cache directory, pinned by
  revision and checksum.

### 5.6 Command line

```text
sonosthesia-audio analyse Track.wav --profile standard
sonosthesia-audio bake Track.wav                 # after editing corrections
sonosthesia-audio inspect Track.xas              # list streams, ranges, counts
sonosthesia-audio export Track.xas --midi --labels --json
sonosthesia-audio audition Track.wav             # clicks and notes mixed over the audio
```

`audition` renders beats as clicks and notes as tones over the original
audio. Listening is the fastest way to check a beat grid.

## 6. Framework choices

Your environment is Python 3.14 with torch 2.15, numpy 2.5, librosa 1.0
and Demucs 4.1 on a laptop RTX 3060 (6 GB). That rules out anything tied
to TensorFlow, old NumPy or unmaintained C extensions, and favours
PyTorch and ONNX Runtime. Each model below needs a short install spike on
3.14 before it is adopted.

Licences below come from the project pages or model cards I could reach.
Where I mark one "reported", it came from a secondary source and needs a
check against the repository before you rely on it.

### 6.1 Recommended stack

| Task | Recommended | Licence | Fallback or alternative |
| --- | --- | --- | --- |
| DSP features, chroma, onsets | librosa 1.0, scipy | ISC, BSD | None needed |
| Loudness | `pyloudnorm`, plus sliding windows | MIT | Own K-weighting filter |
| Separation | Demucs 4.1 `htdemucs` through `demucs.api.Separator` (present in your install) | MIT | `htdemucs_6s` for guitar and piano stems; RoFormer models through `audio-separator` (higher quality reported; weight licences vary by model) |
| Beats and downbeats | Beat This! (`beat-this`, PyTorch) | MIT (reported) | `librosa.beat.beat_track` (beats only) |
| Bass and vocal pitch | FCPE or RMVPE through ONNX Runtime | MIT (per the ONNX model cards) | `librosa.pyin` (no model, slower); `torchcrepe` |
| Polyphonic notes | Basic Pitch ONNX model run directly with `onnxruntime` | Apache 2.0 | Skip; notes are optional |
| Drum hits | Own band-onset classifier on the drum stem | n/a | ADTOF (CC BY-NC-SA, opt-in) |
| Key | Own key-profile estimator on chroma | n/a | S-KEY (code MIT, weights research-only) |
| Chords | Own template and Viterbi baseline; then the MIT port of the ISMIR 2019 large-vocabulary model | MIT | `lv-chordia` |
| Structure | Own spectral-clustering segmenter on beat-synchronous features (after McFee and Ellis), with heuristic labels | n/a | SongFormer (CC BY 4.0, opt-in); `allin1` (opt-in) |
| Semantic axes, tags | LAION-CLAP music checkpoint | Unconfirmed: I recall CC0 for the code and found no official statement for the checkpoints | MuQ-MuLan (weights CC BY-NC) |
| Arousal and valence | Feature proxy | n/a | Music2Emo, Essentia models (non-commercial, opt-in) |
| Lyrics | `faster-whisper` or WhisperX on the vocal stem | MIT, BSD | Forced alignment when lyrics are supplied |
| Evaluation | `mir_eval` | MIT | |

### 6.2 Notes on specific choices

**Beat This!** (ISMIR 2024) reports state-of-the-art beat and downbeat
accuracy without the dynamic Bayesian network post-processing that earlier
trackers needed. It installs with pip on top of PyTorch, its checkpoints
are about 78 MB, and ONNX ports exist. It is the single most valuable
addition.

**Demucs** remains the pragmatic choice. The original Meta repository was
archived in January 2025, but the author's repository has a 4.1.0 release
with modern packaging, which is what you have installed. Use the Python
API and keep stems as arrays (issue 7). The pipeline currently defaults to
`mdx_extra`; `htdemucs` is the current default model family and worth
comparing.

**Basic Pitch.** The official package lists support only up to Python
3.11 and its default backend is TensorFlow. The model itself is tiny and
is published as ONNX. Running that file with `onnxruntime` and
reimplementing the note-creation step (a few hundred lines of NumPy)
avoids the dependency problem.

**Structure.** `allin1` produces beats, downbeats and functional sections
in one call and would be the obvious choice, but it depends on madmom and
on NATTEN, both of which are hard to install on Windows and recent
Python. SongFormer (2025) reports better results and its code is CC BY
4.0. As far as I recall it builds on self-supervised encoders including
MuQ, whose weights are CC BY-NC; confirm before adopting it. The
recommended start is an own implementation of the classic approach, which
gives boundaries and repetition labels with only librosa, and to add a
model later behind the same interface.

### 6.3 Not recommended as dependencies

**Essentia.** Your notes list it for deeper analysis and its algorithm
collection is the broadest available. Three things argue against making
it a dependency: the library is AGPL v3, which conflicts with distributing
this tool under MIT; its pre-trained models are CC BY-NC-SA; and, as far
as I know, Windows wheels have not been published. Most of what it offers
at the
signal level is reachable with librosa. It could be an optional analyser
plugin for users who accept the terms.

**madmom.** Its last release dates from 2017, it needs patching to import
with current NumPy, and its models are under a non-commercial licence.
Beat This! supersedes it for this purpose.

### 6.4 Licence posture

Three classes of terms appear above:

1. permissive code and weights (MIT, BSD, ISC, Apache, CC BY, CC0);
2. permissive code with non-commercial weights (S-KEY, MuQ, ADTOF,
   Essentia models, MERT-based emotion models);
3. copyleft code (Essentia, AGPL).

Whether data produced by a non-commercially licensed model may be used in
a commercial work is not settled, and I am not able to advise on it. The
design keeps the question out of the default path: every capability has a
class 1 baseline, class 2 and 3 analysers are opt-in extras, and the
descriptor records which models produced each stream.

## 7. XAS version 2

### 7.1 What stays

The 64-byte header, 8-byte-aligned chunks with CRC-32C, the tail index,
tick-based time and the sequential-read path all stay. A reader's file
handling and chunk cache do not change.

### 7.2 What changes

Version 1 fixes two stream ids and two record layouts, and both readers
reject anything else. Adding streams therefore breaks every existing
reader whatever the version number says. I recommend a clean major
version (`XAS2`), with readers supporting both and the writer keeping a
`--xas-version 1` option during the transition.

In version 2 the descriptor defines every stream. A reader needs two
decoders: frames and records.

### 7.3 Stream kinds

**Continuous.** A descriptor entry lists components. Several continuous
streams can coexist at different rates.

```json
{
  "id": 3, "kind": "continuous", "name": "mix.features",
  "periodTicks": 512, "encoding": "frame-v2",
  "components": [
    {"name": "mix.loudness", "unit": "LUFS", "codec": "float32",
     "range": [-38.2, -7.9], "interpolation": "linear"},
    {"name": "beat.position", "unit": "beats", "codec": "float32",
     "interpolation": "linear", "monotonic": true},
    {"name": "harmony.fifths", "unit": "turns", "codec": "uint16",
     "interpolation": "wrap", "period": 1.0}
  ]
}
```

New over version 1: per-component `range`, a choice of codec (`float32`,
`uint16`, `uint8`, the integer codecs scaled to `range`), and an
interpolation mode (`linear`, `step` for indices and labels, `wrap` for
angles). A component may also declare `dimension` greater than 1 for
vectors such as chroma or a mel spectrum.

**Event.** A fixed prefix followed by float attributes named in the
descriptor.

```c
struct EventRecordV2          // 12 + 4 * attributeCount bytes
{
    uint32  startDeltaTicks;
    uint32  durationTicks;
    uint16  channel;          // drum class, band, voice
    uint16  label;            // index into the stream's label table
    float32 attributes[];     // named in the descriptor
};
```

```json
{
  "id": 7, "kind": "event", "name": "drums.hits", "encoding": "record-v2",
  "semantics": "point",
  "channels": ["kick", "snare", "hat", "tom", "cymbal"],
  "attributes": ["velocity", "confidence", "sixteenth", "weight"]
}
```

Query semantics are unchanged from version 1 (overlap tests against
`firstTick` and `lastTick`).

**Segment.** The same record layout with `"semantics": "segment"`: within
a channel, segments do not overlap. The descriptor carries a label table.

```json
{
  "id": 9, "kind": "event", "name": "structure.sections",
  "encoding": "record-v2", "semantics": "segment",
  "labels": ["intro", "verse", "chorus", "bridge", "break", "build",
             "drop", "solo", "outro"],
  "attributes": ["cluster", "occurrence", "intensity", "confidence"]
}
```

A reader evaluates a segment stream at time `t` as: the active record,
progress through it (0 to 1), time since its start, time to its end, and
the next record. Everything in section 8 about sections, chords and keys
follows from that one query.

**Text** (later). Lyrics need strings per event. A string-table chunk
kind, referenced by `label`, keeps the descriptor small. This can wait
for the lyrics phase.

### 7.4 Normalisation contract

Each continuous component declares its unit and a `range`. The pipeline
sets `range` to robust percentiles (1st and 99th) of the track, except
for components with a natural range (positions, phases, 0-to-1 values),
which declare that. Readers expose both the raw value and the value
mapped to 0-1 through `range`.

Two normalisation scopes are useful and both should be recorded:

- **track**: relative to this file. Portable graphs want this.
- **absolute**: fixed reference (LUFS, Hz). Comparing tracks in a set
  wants this.

With stems in one file, stem loudness should be normalised against the
mix, not against the stem itself, so a quiet stem stays quiet.

### 7.5 One file per track

All stems and layers go in one `.xas`, with namespaced names (`mix.`,
`drums.`, `bass.`, `vocals.`, `other.`, `beat.`, `harmony.`,
`structure.`, `mood.`). A reader opens only the streams that something
binds, so unused streams cost index entries and nothing else.

### 7.6 Size

Order-of-magnitude figures for a five-minute track at 48 kHz, with a hop
of 512 samples (94 frames per second):

| Stream | Layout | Size |
| --- | --- | --- |
| Mix features, 24 float components | 96 bytes per frame | 2.7 MB |
| Four stems, 8 components each as `uint16` | 16 bytes per frame per stem | 1.8 MB |
| Mel spectrum, 24 bands as `uint8` | 24 bytes per frame | 0.7 MB |
| Slow streams (mood, axes) at 2 Hz | negligible | under 0.1 MB |
| All event and segment streams | 20-30 bytes per record | under 0.5 MB |

About 6 MB in total, comparable to the compressed audio. Resident memory stays
bounded by the chunk cache: two 32 KiB chunks per open stream.

A low-rate overview stream (for example minimum and maximum loudness at
10 Hz) would let editors draw clip previews without scanning the file, as
`XasAnalysisScanner` does today.

## 8. Engine consumption

### 8.1 Unity (ReactiveGeometry control signals)

The existing contracts fit the new data with few changes.

**Schema from the descriptor.** `XasControlSignals` hard-codes 17
signals. In version 2 the schema is built from the descriptor at scan
time and stored on `XasAnalysisAsset`. Names resolve to handles at bind
time, as invariant 5 requires. A single "XAS Signal" input node with a
name picker replaces one node class per signal; preset nodes remain for
the standard vocabulary.

**Mapping stream kinds to graph kinds.**

| XAS | Control graph |
| --- | --- |
| Continuous component | Continuous `float`; `Vector3` for 3-component vectors |
| Point event | Event with `float` payload (strength), or `Vector2` (pitch, velocity) for notes |
| Segment stream | Derived signals: `<name>.progress`, `<name>.index`, `<name>.is.<label>` (continuous 0 or 1), `<name>.start` (event, payload = label index), plus one continuous signal per attribute |
| Vector component (chroma, mel) | Outside the graph type system; delivered to a texture or array slot directly |

Deriving `structure.sections.is.chorus` in the reader means a graph can
gate on "chorus" with no new operation.

**Musical clock operations.** With `beat.position` and `bar.position` as
inputs, tempo-locked oscillators become a small addition to the graph: a
phase node (position times a rate such as 1/4, 1, 4 bars, then fraction)
feeding the existing shaping operations. Because the position is an
absolute function of timeline time, this stays deterministic under seek
and reverse scrub (invariant 3 is not involved; no integration happens).

**Anticipation.** Events remain stamped at or before the frame time
(invariant 4). Foresight comes from baked signals (`*.approach`,
`*.time_to_next`, anticipated envelopes), not from future events.

**Authoring aids.** The Timeline clip preview can draw the beat grid and
section labels. Generating Timeline markers at section and phrase starts
would let authors snap clips to the music; snapping to bars is the
natural next step.

**Stale analysis.** The audio hash in the descriptor lets the asset
Inspector warn when the `.xas` and the audio clip no longer match.

### 8.2 Unreal and Godot

The format is engine-neutral, and the three query types (sample a
component, events in a range, segment at a time) map to any timeline
system: a Sequencer track or a component driven by the audio clock in
Unreal, an `AnimationPlayer`-driven node or a custom `Resource` in Godot.

Two things lower the cost of each new reader:

- **Conformance fixtures.** The pipeline repository should publish a few
  small golden `.xas` files with a JSON file of queries and expected
  answers. Each reader runs them as tests. This is the practical
  definition of the format.
- **Interchange exports.** For engines and tools without a reader:
  a MIDI file (tempo map, markers for sections, notes for drum hits and
  pitched events) and JSON. Most engines and every DAW import MIDI.

### 8.3 Live sources

The Unity overview plans live audio as a provider. A subset of the
vocabulary can be computed causally (loudness, bands, brightness, onsets,
and beats with some latency). Marking each signal in the vocabulary as
live-capable or offline-only keeps graphs portable between a baked source
and a live one. No pipeline work is required for this beyond the marking.

## 9. Validation

| Method | Purpose |
| --- | --- |
| `audition` (clicks and tones over the audio) | Fast human check of beats, downbeats and notes |
| Exports to Sonic Visualiser labels and MIDI | Inspect results against the waveform or in a DAW |
| A small annotated set (10-20 tracks you care about) scored with `mir_eval` | Track beat, downbeat, chord and boundary accuracy across changes |
| Golden-file tests | The bake is deterministic; a change in output is deliberate |
| Reader conformance fixtures | Python and C# readers agree |
| Timing test with a synthetic click track | Proves end-to-end timing accuracy, including the band-delay fix |
| Unity demo scene per phase | One representative scene using the phase's signals |

The annotated set should come from your own material and genres. Public
benchmark figures say little about how a model behaves on the music you
will actually visualise.

## 10. Roadmap

Each phase delivers Python analysis, format support, Unity consumption
and a demo, so that every phase ends with something usable.

**Phase 0: foundations.** No new models.

- Refactor into analysers, tracks and writers; add the artifact cache.
- Fix section 2.2: STFT-based contiguous bands, robust ranges, stereo,
  decay-time event durations, stems in memory.
- Layer 0 descriptors and the three envelope timescales.
- XAS v2 with generic streams; generic schema in the Unity reader.
- Conformance fixtures.

**Phase 1: musical time.**

- Beats, downbeats, tempo and beats per bar; rigid-grid fit.
- `beat.position`, `bar.position`, time-to-next and approach ramps for
  beats and bars.
- Metrical position and weight on onsets.
- Corrections file (tempo scale, downbeat shift) and `audition`.
- Unity: musical clock nodes, beat grid in clip previews.

**Phase 2: stems and instruments.**

- One file per track with all stems; per-stem features and activity.
- Drum hits (tier A), bar patterns, fills.
- Bass notes and vocal pitch.
- Layer entrances and layer count.
- User-supplied stems and MIDI import.

**Phase 3: harmony.**

- Chroma, global and local key, majorness.
- Chords (tier A, then the large-vocabulary model).
- Circle-of-fifths angle, tonal centroid, tension.

**Phase 4: structure and direction.**

- Sections, repetition labels, phrases, novelty.
- Heuristic functional labels; builds and drops.
- Section progress, energy arc, climax and accent levels, tension and
  release.
- Unity: Timeline markers and section labels in previews.

**Phase 5: semantics.**

- Arousal and valence proxies.
- CLAP-based custom axes, tags and timbre trajectory.
- Lyrics with word timing; text chunk in the format.

Phases 0 and 1 are low-risk and deliver most of the practical value.
Phases 2 to 4 are independent of each other once phase 1 exists and could
be reordered to follow your creative priorities. Phase 5 is exploratory.

## 11. Risks

| Risk | Mitigation |
| --- | --- |
| Model installs fail on Python 3.14 or Windows | A spike per model before adoption; ONNX Runtime where possible; every capability has a model-free baseline |
| Wrong tempo octave or downbeat phase | Confidence values; corrections file; `audition` |
| Results vary by genre (rubato, ambient, odd metres) | Beat confidence as a signal; "no grid" regions; validate on your own material |
| Non-commercial model terms | Opt-in extras; provenance in the descriptor; permissive default path |
| Valence and functional labels are unreliable | Labelled experimental; named component signals offered alongside |
| Signal count overwhelms authors | Namespaced vocabulary; preset nodes for a core set; profiles that omit layers |
| Format churn across phases | The v2 descriptor is generic, so new signals add streams without format changes |
| Analysis time grows | Artifact cache; `fast` profile; separation dominates and runs once |
| Upstream projects go unmaintained | Models sit behind the analyser interface with a fallback order |

## 12. Decisions needed

These change the plan and are yours to make.

1. **Licence posture.** Must everything in the default path be usable
   commercially, with non-commercial models strictly opt-in (my
   assumption), or is this primarily a research and personal tool where
   convenience wins?
2. **Break with XAS v1.** A new major version with readers supporting
   both (my recommendation), or try to extend v1 in place?
3. **One file per track** containing all stems (my recommendation), or
   keep a file per stem?
4. **Target material.** Mostly produced music with a steady beat, or also
   rubato and acoustic material? This decides how much effort goes into
   tempo-varying grids.
5. **Ground-truth workflow.** How often will you have stems or a MIDI
   export of the project? If often, MIDI import should move into phase 1.
6. **First creative priority after phase 1.** Stems, harmony or
   structure.

## Appendix A: signal vocabulary

A first draft of canonical names. `C` is continuous, `E` event, `S`
segment. "Live" marks signals that a causal analyser could also provide.
`<stem>` is one of `mix`, `drums`, `bass`, `vocals`, `other`.

| Name | Kind | Unit or range | Phase | Live |
| --- | --- | --- | --- | --- |
| `<stem>.loudness` | C | LUFS | 0 | yes |
| `<stem>.envelope.fast`, `.medium`, `.slow` | C | 0-1 | 0 | partly |
| `<stem>.band.<name>` | C | dB | 0 | yes |
| `<stem>.brightness` | C | Hz | 0 | yes |
| `<stem>.noisiness` | C | 0-1 | 0 | yes |
| `<stem>.flux` | C | 0-1 | 0 | yes |
| `mix.percussiveness` | C | 0-1 | 0 | no |
| `mix.width`, `mix.balance` | C | 0-1, -1 to 1 | 0 | yes |
| `mix.roughness` | C | 0-1 | 0 | yes |
| `mix.onset_density` | C | per second | 0 | yes |
| `mix.spectrum` | C, vector | dB per band | 0 | yes |
| `<stem>.onsets` | E | strength, attack, decay, brightness, weight | 0 | yes |
| `beat.position`, `bar.position`, `phrase.position` | C | beats, bars, phrases | 1 | with latency |
| `beat.beats` | E | beat in bar, bar index, confidence | 1 | with latency |
| `beat.tempo` | C and S | BPM | 1 | with latency |
| `beat.meter` | S | beats per bar | 1 | no |
| `beat.confidence` | C | 0-1 | 1 | no |
| `beat.time_to_next`, `bar.time_to_next` | C | seconds | 1 | no |
| `beat.approach`, `bar.approach` | C | 0-1 | 1 | no |
| `<stem>.active` | C | 0 or 1 | 2 | yes |
| `layers.count` | C | count | 2 | no |
| `layers.changes` | E | stem, in or out | 2 | no |
| `drums.hits` | E | class, velocity, sixteenth, weight | 2 | partly |
| `drums.fills` | E | strength | 2 | no |
| `drums.syncopation`, `drums.density` | C | 0-1 | 2 | no |
| `bass.notes`, `vocals.notes`, `other.notes` | E | pitch, velocity, confidence | 2 | no |
| `bass.pitch`, `vocals.pitch` | C | MIDI note, with voicing | 2 | yes |
| `harmony.chroma` | C, vector | 0-1 per pitch class | 3 | yes |
| `harmony.key` | S | tonic, mode | 3 | no |
| `harmony.chords` | S | root, quality, bass, confidence | 3 | no |
| `harmony.fifths` | C | turns, wrapping | 3 | no |
| `harmony.majorness` | C | -1 to 1 | 3 | no |
| `harmony.tension` | C | 0-1 | 3 | no |
| `structure.sections` | S | label, cluster, occurrence, intensity | 4 | no |
| `structure.phrases` | S | index in section | 4 | no |
| `structure.novelty` | C | 0-1 | 4 | no |
| `structure.section.approach`, `.time_to_next` | C | 0-1, seconds | 4 | no |
| `structure.builds`, `structure.drops` | S, E | strength | 4 | no |
| `director.energy` | C | 0-1 | 4 | no |
| `director.tension` | C | 0-1 | 4 | no |
| `director.accents` | E | level 0-5, strength | 4 | no |
| `director.climaxes` | E | rank | 4 | no |
| `mood.arousal`, `mood.valence` | C | -1 to 1 | 5 | no |
| `mood.axis.<name>` | C | -1 to 1 | 5 | no |
| `timbre.position` | C, Vector3 | unit cube | 5 | no |
| `vocals.words`, `vocals.lines` | E, S | text reference, confidence | 5 | no |

## Appendix B: sources

Checked on 2026-12-08. Licence statements marked "reported" in section 6
came from secondary pages in this list.

- Beat This!: [PyPI](https://pypi.org/project/beat-this/),
  [paper](https://arxiv.org/html/2407.21658v1),
  [ONNX port](https://huggingface.co/musetric/beat-this-onnx)
- Demucs: [author's repository](https://github.com/adefossez/demucs),
  [archived Meta repository](https://github.com/facebookresearch/demucs)
- All-In-One: [repository](https://github.com/mir-aidj/all-in-one),
  [PyPI](https://pypi.org/project/allin1)
- SongFormer: [repository](https://github.com/aslp-lab/songformer),
  [paper](https://arxiv.org/html/2510.02797v2)
- madmom: [PyPI](https://pypi.org/pypi/madmom/)
- Essentia: [models and licences](https://essentia.upf.edu/models.html)
- Basic Pitch: [repository](https://github.com/spotify/basic-pitch),
  [PyPI](https://pypi.org/project/basic-pitch)
- Chords: [MIT port of the ISMIR 2019 model](https://codeberg.org/zopieux/chord_recognition),
  [lv-chordia](https://pypi.org/project/lv-chordia/)
- Drums: [ADTOF](https://github.com/MZehren/ADTOF)
- Key: [S-KEY paper](https://arxiv.org/abs/2501.12907v2)
- Pitch: [FCPE paper](https://arxiv.org/html/2509.15140v1),
  [RMVPE ONNX](https://huggingface.co/Scicom-intl/rmvpe-onnx),
  [FCPE ONNX](https://huggingface.co/Scicom-intl/fcpe-onnx)
- Emotion: [Music2Emo](https://huggingface.co/amaai-lab/music2emo),
  [survey](https://arxiv.org/html/2406.08809v3)
- Text-audio embeddings: [LAION-CLAP](https://github.com/LAION-AI/CLAP),
  [MuQ](https://www.github.com/tencent-ailab/MuQ)
- Lyrics: [separation for lyrics transcription with Whisper](https://arxiv.org/html/2506.15514v1),
  [WhisperX](https://arxiv.org/pdf/2303.00747)
