# Sonosthesia Audio Pipeline: Phase 1, Analysis and XAS Version 2

Status: design, revised 2026-12-09 with the decisions in
[section 12](#12-decisions). Version 2.2.0 (the XAS v1 line) was
published on 2026-12-09 and is parked on `release/2.2`; this work happens
on `dev`.

This document was the proposal for the next iteration
(`Proposal-NextIteration.md`). Its roadmap (section 10) is divided into
stages 0 to 5. The Python side of those stages is on `dev`, in the
commits named "Phase 0" to "Phase 5", which predate the word "stage".
The engine readers, the resolution pyramid and the conformance fixtures
are not written. Where this design and the code differ, the
[README](../pipeline/README.md), [Signals.md](Signals.md) and
[schemas/xas2.md](../schemas/xas2.md) describe what was built.

Phase 2, a viewer for XAS files, is planned in [Phase2.md](Phase2.md).

This document sets out what `sonosthesia_audio_pipeline` should extract
next, how to extract it with open-source Python tools, how the `.xas`
format must change to carry it, and how engines consume it. It ends with a
staged roadmap, the risks and the decisions taken.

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
12. [Decisions](#12-decisions)
13. [Appendix A: signal vocabulary](#appendix-a-signal-vocabulary)
14. [Appendix B: sources](#appendix-b-sources)

## 1. Summary

The pipeline today produces five continuous values and four channels of
onset peaks. That is enough to make geometry pulse, but it says nothing
about where the music is in the bar, what is playing, or where the song is
going.

The design has seven parts.

1. **Musical time becomes a coordinate.** Pulses, beats, bars and tempo
   let visuals be authored in musical time, not seconds. It must work
   for steady electronic music and for music whose metre changes from bar
   to bar (progressive rock, mathcore, technical death metal). Metre is
   therefore a property of each bar, and the design degrades through
   levels: when bars are uncertain the pulse is still usable. This comes
   first.
2. **Scores guide or replace estimation when they exist.** A MIDI file
   gives exact bars, time signatures and notes, but its timing rarely
   matches the audio exactly. Its bar and tempo sequence is useful even
   when misaligned: the score supplies the counting and the audio
   supplies the timing. Notes and hits are transferred only where a tight
   alignment holds (section 5.5).
3. **Stems become the unit of meaning.** Source separation already exists
   in the tool. Analysing stems turns "energy at 60 Hz" into "kick", "bass
   note", "vocal present". Simple DSP on a stem often beats a complex model
   on the mix.
4. **Offline analysis exploits what live analysis cannot.** A baked file
   knows the future. It can say "the chorus starts in two bars", let a
   consumer smooth without lag, and rank the ten most important moments
   of a track. These "director" signals are the differentiator.
   By default the file stores facts only. Smoothing, envelopes, ramps
   and anticipation are applied by the consumer with its own parameters,
   so one signal can drive several targets through different shaping.
   The same responses can also be baked into the file, opt-in and
   configured at analysis time, so that a simple reader needs none of
   that machinery (sections 5.6 and 7.5).
5. **A stable, normalised vocabulary.** Signals get canonical names,
   declared ranges and confidence, so a control graph written for one
   track works on another.
6. **A two-stage, tiered pipeline with two licence modes.** Expensive
   analysers write cached artifacts; a cheap bake step merges them with
   human corrections and writes `.xas`. The default mode uses only
   commercially usable code and models. One switch enables every model
   (section 6.4).
7. **XAS version 2, one file per track.** The container (header, chunks,
   index) stays. Streams become descriptor-driven instead of two
   hard-coded layouts, with three stream semantics: continuous, event and
   segment. The mix and all stems share one file.

The recommended core stack is librosa, scipy, Demucs (already used), Beat
This! for beats and downbeats, `synctoolbox` or librosa for score
alignment, and ONNX Runtime for small pitch and note models. Essentia and
madmom are not recommended as dependencies; section 6 explains why.

After foundations and musical time, the order of work is stems, then
structure, then harmony, then semantics.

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

Ten principles drive the rest of the design.

**P1. Musical time is a coordinate, not an event list.** A visual artist
thinks "one rotation per bar" or "open over the last four bars". That needs
a continuous musical position (pulse, beat, bar, phrase), not just beat
triggers.

**P2. Use the future.** A live analyser reacts after the fact. A baked
file contains what happens next, so a consumer can know the time to the
next downbeat, start a ramp before a section change, or make an attack
end exactly on a hit. The file supplies the facts (when the next event
is); the consumer supplies the shape (P10).

**P3. Smooth without lag.** A real-time smoother delays what it smooths.
A reader of a seekable file can average over a window centred on the
playhead, which follows the music with no delay. This is a capability of
the reader, with the window chosen by the consumer. The file ships
smoothed copies only when asked to (P10).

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
This concerns the correctness of labels. It is not response shaping, so
it does not conflict with P10.

**P9. Degrade by level, not all at once.** Musical time has levels: pulse,
beat, bar, phrase. In a 4/4 dance track all four are easy. In a mathcore
track the pulse is still clear when the bar is not. Each level carries its
own confidence, a graph can bind to the deepest level it trusts, and no
level assumes a fixed metre.

**P10. The file stores facts; responses are the author's, wherever they
are computed.** How fast a light fades after a kick, how long a camera
eases into a chorus, and how heavily a loudness curve is smoothed are
artistic choices. They differ per target: the same kick may flash one
object sharply and swell another slowly. So the analysis never chooses
envelope, smoothing or ramp parameters on its own. The file holds
measurements and detections at analysis resolution, and there are two
ways to shape them, which can be mixed:

- **In the consumer**, with full control: each signal passes through the
  consumer's own configurable envelopes and filters, as many times as it
  has targets (section 8.1).
- **Baked into the file, opt-in**: the author lists the responses wanted
  as recipes with explicit parameters, and the pipeline writes them as
  extra signals beside the facts. A reader then only has to sample them
  (sections 5.6 and 7.5).

Both use one definition of each operation, so a baked response equals
what a full reader would compute from the facts with the same
parameters.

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
| Loudness per frame | Perceptual level; better than RMS for intensity. The consumer picks the timescale: short for flicker, a beat for pulse, seconds for scene intensity | K-weighted mean square per analysis frame (the weighting of ITU-R BS.1770), with no further windowing. Integrated loudness goes in the descriptor. `pyloudnorm` supplies the filter |
| Peak level per frame | With loudness, gives crest (punch versus wall of sound) at any timescale | Maximum absolute sample per frame |
| Band energies, contiguous (sub, bass, low-mid, mid, high-mid, presence, air) | Frequency-to-space mapping | Sum STFT power per band; no filters, no delay |
| Mel spectrum, 16-32 bands | Spectrum bars, textures for shaders | `librosa.feature.melspectrogram`, quantised to 8 bits |
| Brightness (centroid), spread, rolloff | Colour temperature, sharpness | `librosa.feature.spectral_*` |
| Flatness / noisiness | Grain, roughness, dissolve amount | `spectral_flatness` |
| Spectral flux | Rate of timbre change | Onset strength envelope |
| Percussive / harmonic ratio | Blend between rhythmic and sustained visual behaviour | Median-filter separation (`librosa.decompose.hpss`) |
| Stereo width, balance, per-band balance | Spatial placement and spread | Mid/side energy ratio; left/right difference |
| Roughness (sensory dissonance) | Tension, distortion amount | Pairwise spectral peak model (Plomp-Levelt / Sethares); own implementation |

Every value here is per analysis frame, unsmoothed (P10). Quantities that
only exist over a window are computed by the consumer or baked on
request (section 5.6): onset density is a rate taken over the onset
events, crest is peak over loudness, and a slow "energy" curve is
loudness through a wide centred window.

Reliability: high. These are measurements, not inferences.

### 4.2 Layer 1: events

| Event | Attributes | Method |
| --- | --- | --- |
| Onsets, per band and per stem | Strength (absolute and normalised), attack time, decay time, brightness at onset | SuperFlux-style onset strength (`librosa.onset.onset_strength` with `lag` and `max_size`), per band from the shared STFT |
| Drum hits | Class (kick, snare, hat, tom, cymbal), velocity | Tier A: band-limited onsets on the drum stem (kick below 120 Hz, snare 150-250 Hz with broadband noise, hats above 7 kHz). Tier B: a transcription model (section 6) |
| Kick rate, blast state | Continuous hits per second; segment state for blast beats | Instantaneous rate, the inverse of the interval between neighbouring hits, with no window; alternating kick and snare at pulse rate |
| Bass notes | Pitch, duration, velocity | Monophonic pitch tracking on the bass stem, then note segmentation |
| Vocal melody | Continuous pitch and voicing; note events | Pitch tracker on the vocal stem |
| Polyphonic notes | Pitch, duration, velocity | Basic Pitch on the "other" stem (and guitar or piano stems with a six-stem model) |
| Layer entrances and exits | Which stem, in or out | Activity gate per stem with hysteresis |

Decay time fixes issue 5: an event's duration becomes "until the
envelope falls 20 dB below its peak or the next onset arrives", which is
how long the sound lasted. Attack and decay times are measurements of the
sound. They do not prescribe an envelope: a consumer may use them to
scale its own envelope, or ignore them (P10).

Layer entrances are an arrangement-level signal that authors rarely get:
"the bass comes in" is a natural moment to add an object or a light.

When an aligned score exists (section 5.5), its notes and drum hits
replace these estimates and the estimates serve as a cross-check.

Reliability: onsets high; drum hits high for kick and snare on a clean
drum stem, lower for hats and toms; bass and vocal pitch good on stems;
polyphonic notes moderate, best used as texture and not as a score.
Everything stem-based is only as good as the separation, which I expect to
be weaker on dense, heavily distorted mixes than on the pop and electronic
material these models are usually judged on. That needs measuring on your
music (section 9).

### 4.3 Layer 2: metre and rhythm

This layer is the first priority. It has two very different targets:
electronic music with one tempo and one metre for the whole track, and
progressive rock, mathcore and technical death metal, where the metre can
change every bar, tempos jump, and the kick drum may play sixteen notes a
second.

#### The model: pulse, beat, bar

| Level | Meaning | Example: 7/8 |
| --- | --- | --- |
| Pulse | The fastest regular subdivision that the metre counts | Each eighth note |
| Beat | What a listener taps; a group of pulses, not always of equal length | Three beats grouped 2+2+3 |
| Bar | One metrical cycle | 7 pulses |
| Phrase | A group of bars | Four bars |

Three consequences follow.

- **Metre belongs to the bar.** There is no track-level or region-level
  time signature. Each bar record states its own pulse count, pulse unit
  and grouping. A metre change is two consecutive bars with different
  values. A track in constant 4/4 is the special case where all bars are
  equal.
- **Beats may be unequal.** In 7/8 grouped 2+2+3 the third beat is
  longer. Nothing in the format or the readers assumes equal beats.
- **The pulse is the level to trust.** In odd metres the choice of beat
  is partly interpretation, while the pulse is usually unambiguous.
  Pulse-synchronous features (patterns, chroma, self-similarity) are
  therefore the basis of the later layers.

#### What is exported

| Item | Form | Notes |
| --- | --- | --- |
| Bars | Segment stream: pulse count, pulse unit, grouping, tempo, index in phrase, confidence | One record per bar. This is the metre map |
| Beats | Events: index in bar, length in pulses, bar index, confidence | |
| `pulse.position`, `beat.position`, `bar.position` | Continuous, monotonic | See below |
| `phrase.position` | Continuous, monotonic | From structure (layer 4) |
| Tempo | Continuous, in pulses and in beats per minute; segment stream of stable regions | |
| Feel | Segment stream: normal, half-time, double-time | The tapped level relative to the pulse. A breakdown is often half-time at an unchanged tempo |
| Confidence | Continuous, one per level | P9 |
| Subdivision feel | Per region: straight, swung, triplet; swing ratio | Histogram of onset positions within the beat |
| Metrical position | Attribute on every onset and drum hit: pulse index in bar, metrical weight | |
| Bar pattern | Per bar and drum class, one step per pulse subdivision | Needs drum hits (layer 1) |
| Fill and variation | Events: a bar whose pattern departs from the running pattern | Fills cluster before section boundaries |
| Syncopation, rhythmic density | Continuous per bar | From the bar pattern |
| Cycle position per stem | Continuous, monotonic | Exploratory; see "polymetre" |

**Positions are stored monotonic and piecewise linear.** `bar.position`
rises by exactly 1 over each bar, whatever its length or metre.
`beat.position` rises by 1 over each beat and `pulse.position` by 1 over
each pulse. Phase is the fractional part, taken by the reader. A stored
sawtooth would interpolate wrongly across each wrap; a monotonic position
interpolates correctly with the linear interpolation the format already
has. Because each position is defined by the event times of its own
level, "one rotation per bar" stays correct through a bar of 4/4 followed
by a bar of 11/8.

**Metrical weight** gives every event a level: any onset (0), on a pulse
(1), on a beat (2), on a downbeat (3), phrase start (4), section start
(5). A consumer can ask for "events of level 3 and above" without
building that logic in a graph.

#### Sources of the metre map, in order of trust

1. **A score**: MIDI with time-signature and tempo events (section 5.5).
   The score gives the counting (how many pulses in each bar, where the
   tempo changes) and the audio gives the timing. This works even when
   the file is misaligned with the audio, or contains no notes.
2. **The corrections file** (section 5.4): a metre map written by hand,
   or patches to an estimated one. It is applied the same way: counting
   from the file, timing from the audio.
3. **Estimation from audio**, described next. Its pulse and tempo steps
   also serve sources 1 and 2.

For the extreme genres, expect to need source 1 or 2 for a trustworthy
bar level. I know of no open model that tracks downbeats reliably through
bar-by-bar metre changes. Estimation should still give a good pulse and
tempo there, and a bar level whose confidence is honest.

#### Estimation from audio

1. **Beat and downbeat activations** from Beat This! (section 6), run on
   the mix and on the drum stem, keeping both.
2. **Pulse.** Find the pulse period from onset positions between tracked
   beats, on the drum stem where there is one. This also shows which
   metrical level the tracker locked onto, which is the half-time or
   double-time error.
3. **Tempo regions.** Detect change points in the pulse period. Tempo is
   piecewise: constant within a region, free to jump between regions.
4. **Grid fit per region.** Raw tracker output is quantised to the
   tracker's frame rate and can jitter by 10-20 ms per beat, which is
   visible in beat-locked motion. Where the pulses of a region fit a
   constant-tempo line within a small residual, the fitted times replace
   the tracked ones and the residual is recorded. A whole electronic
   track is usually one region and gets one rigid grid. A played or
   tempo-ramped passage keeps its tracked times.
5. **Bars from downbeats.** Count pulses between consecutive downbeats.
   This gives a per-bar pulse count with no assumption about which counts
   are allowed.
6. **Bars from repetition** (exploratory). In riff-based music the bar is
   defined by what repeats. The repetition period, measured in pulses on
   pulse-synchronous features of the drum pattern and of the guitar and
   bass chroma, gives the cycle length even when it is 7, 11 or 23
   pulses. Change points in that period mark metre changes. This is my
   own proposal for these genres, not an established method, and needs a
   prototype before anything depends on it.
7. **Reconcile and score.** Combine steps 5 and 6 with accent cues (crash
   cymbal and kick on the first pulse, chord changes). Smooth the result
   so that an isolated odd bar needs evidence. Write a confidence per
   bar.

**Grouping and notation.** Audio gives the pulse count of a bar and, from
accents, a plausible grouping. It cannot reliably tell 6/8 from 3/4, or
7/8 from 7/4. The pipeline reports pulse count and grouping. The notated
time signature comes from a score or the corrections file and is used for
display.

**Polymetre.** Some of this music layers cycles: a guitar figure 23
sixteenths long over drums that mark 4/4. One bar level cannot represent
both. Step 6, run per stem, yields a cycle length for each stem, and a
per-stem `cycle.position` gives each layer its own clock. One visual can
then follow the riff while another follows the cymbals. This is
exploratory and depends on the quality of the stems.

**Extreme tempi.** Blast beats and double-kick runs place onsets 40-60 ms
apart. Onset detection on the drum stem needs a shorter hop (256 samples
or less) and narrower peak-picking windows than the defaults. At these
rates the rate matters more than the individual hit, which is why layer 1
exports `drums.kick.rate` and a blast state.

Reliability: pulse and tempo high whenever there are drums. Beats high in
simple metres and partly interpretation in odd ones. Bars good in steady
4/4, and weak under frequent metre changes unless a score or corrections
are supplied.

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

**Distorted, downtuned and atonal music.** Chord recognition assumes
clear triads. On heavily distorted or atonal riffs its labels mean
little. For that material the useful harmonic signals are the bass-stem
pitch (the root motion of the riff), chroma, roughness, and a
`harmony.clarity` value: how strongly any key or chord fits at that
moment. Clarity tells a graph when the other harmonic signals can be
trusted. Pitch trackers need their lower limit set for low tunings, to
about 30 Hz or below for bass.

Reliability: chroma high; global key good; simple chords good on pop and
rock, weaker on jazz and dense electronic textures, poor on extreme
metal; local key and tension moderate. Treat tension as an expressive
control, not a measurement.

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

**Label sets follow the genre.** The profile selects which functional
labels are attempted:

| Set | Labels | Main cues |
| --- | --- | --- |
| Song | intro, verse, chorus, bridge, solo, outro | Repetition, vocal activity, energy |
| Electronic | intro, build, drop, breakdown, outro | Rising brightness and onset density with a thinning low end, then a jump in low-band loudness |
| Riff-based (progressive, extreme metal) | Repetition labels plus states: breakdown, blast section, clean or ambient interlude, solo | Half-time feel and sparse low-register hits; blast state; low roughness; a sustained high-register lead line |

In riff-based music a change of metre or tempo is itself a strong
boundary cue, so the metre map (layer 2) feeds the boundary detector.
Sections there are often short and many; the repetition label and the
section intensity carry most of the value.

All of these heuristics should be validated on the music you actually
use.

Reliability: boundaries good (within a bar, once snapped to downbeats);
repetition labels good; functional labels moderate; builds and drops good
on EDM; the riff-based states are untested proposals.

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

These exist only because the analysis is offline. Following P10 they come
in three groups. The first is always stored. The second and third are
computed by a full reader, and can be baked into the file on request for
readers that do not compute them (section 5.6).

**Always stored: detections that need the whole track.**

| Signal | Form | Definition |
| --- | --- | --- |
| Accent | Events with a level 0 to 5 | Onsets ranked by metrical weight and strength; level 5 is a handful per track |
| Climax | Events, ranked | The few largest sustained rises in loudness over the track |
| Section intensity | Attribute on each section | Rank of the section's mean loudness among sections |
| Bar and phrase statistics | Attributes on bar and phrase records | Mean and peak loudness over the unit. The window is the musical unit, not a chosen time constant |
| Layer count | Continuous, stepped | Number of active stems |
| Tension | Continuous, per frame | Combination of harmonic tension, brightness and roughness. Its components are also available separately |

**Proximity: parameter-free facts about what is near.** A full reader
computes these on demand from the event and segment streams, for every
such stream. They can be baked for chosen streams.

| Signal | Form | Definition |
| --- | --- | --- |
| Time since previous, time until next | Continuous, in seconds and in pulses, beats or bars | For any event stream or segment boundary: beats, downbeats, kicks, sections |
| Previous and next record | Attributes and label | Strength of the next kick; label of the next section |
| Progress | Continuous 0 to 1 | Position within the current segment: section, phrase, chord |

**Responses: everything with a parameter.** The author sets the
parameters, either in the consumer or in a bake recipe.

| Response | Built from | Recipe operation |
| --- | --- | --- |
| Smoothing at any timescale, causal or zero-lag | A continuous signal through a window | `window` |
| Energy arc | Loudness through a wide centred window | `window` |
| Onset density | Events counted over a window | `rate` |
| Crest | Peak minus loudness, each through a window | `window`, `difference` |
| Attack and decay envelopes | Events through an envelope | `envelope` |
| Approach ramp into a boundary | Time until next, through a curve of a chosen length | `approach` |
| Anticipated envelope, peaking on the hit | An envelope whose attack is placed before the event | `envelope` with a lead |
| Build-up and release | Slope of tension or loudness over a window | `window` with the slope statistic |

Anticipation solves a real problem. In the control graph, events are
stamped at or before the frame time, so an envelope can only start when
the hit arrives. A motion that should *arrive* on the downbeat must start
earlier. "Time until the next downbeat" is a fact; the author decides
that the motion starts 300 ms before, or one beat before, and with what
curve. Two targets can use different lead times from the same events,
whether the two responses are computed in the consumer or baked as two
signals.

## 5. Pipeline architecture

### 5.1 Stages

```mermaid
flowchart LR
    A[Audio file] --> B[Decode<br/>stereo, native rate, hash]
    B --> C[Separation<br/>optional, cached]
    B --> D[Analysers]
    C --> D
    U[User inputs<br/>stems, MIDI, lyrics] --> D
    U --> AL[Score alignment<br/>score time to audio time]
    B --> AL
    AL --> E
    D --> E[Artifact cache<br/>one per analyser]
    E --> F[Derivation<br/>grid, normalisation,<br/>director signals]
    O[Corrections file] --> F
    R[Response recipes<br/>optional] --> F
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
    licence: str         # "permissive", "noncommercial" or "copyleft"

    def available(self) -> bool: ...          # optional dependency present?
    def run(self, ctx: Context) -> list[Track]: ...
```

Several analysers can provide the same capability. Configuration picks
one, with a fallback order, for example `beats: [beat_this, librosa]`.
The licence mode (section 6.4) filters the list before the order is
applied.

Analysers are discovered through Python entry points, so one can live in
a separate package. That is how code under a copyleft licence stays out
of this MIT package.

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

### 5.4 Corrections

Analysis will be wrong sometimes. A corrections file sits beside the
audio (`Track.xan.toml`) and is applied at bake time:

```toml
[tempo]
scale = 0.5              # tracker found double time
downbeat_shift = 1       # bars start one pulse later

[[meter]]                # a metre map, or a patch to the estimated one
from_bar = 1
pattern = "4/4"          # repeats until the next entry

[[meter]]
from_bar = 33
pattern = "7/8 7/8 7/8 4/4"
grouping = { "7/8" = "2+2+3" }

[[anchor]]               # pin a bar to a time where the grid drifts
bar = 33
time = 71.482

[[section]]              # replace or relabel
start_bar = 17
label = "chorus"

[[cue]]                  # author-defined events
bar = 49
name = "lights_out"

[axes]                   # custom semantic axes (layer 5)
warmth = ["cold, sterile, digital", "warm, organic, analog"]
```

Corrections are expressed in bars where possible, so they stay valid when
the grid is refined. The `corrections` command writes the estimated metre
map and sections in this form, so correcting a track means editing a
draft.

### 5.5 Scores and alignment

When a MIDI file exists it is better than any estimate. Tempo and
time-signature events give exact bars, note tracks give exact notes and
drum hits, and markers give sections. You expect to have one often, but
without a guarantee that its start, end or tempo match the audio. The
pipeline therefore never trusts MIDI time directly.

A score carries two kinds of content, and they need very different
alignment quality:

| Content | Examples | Alignment needed |
| --- | --- | --- |
| Counting | The sequence of bars and their time signatures; where tempo changes and by what ratio; nominal tempo; bar numbers of markers | Loose. Order matters, exact times do not |
| Timing | Note onsets, drum hits, lyric events | Tight, to within a few tens of milliseconds |

The counting is the part estimation finds hardest, and it survives a
misaligned file. So the pipeline uses a score in two ways. It always
tries to use the counting (score-guided metre, below). It transfers the
timing only where a tight alignment holds (the three levels after that).

#### Score-guided metre

The audio supplies the timing, as estimated pulses (section 4.3, steps
1-4). The score supplies the counting. Combining them does not need the
two to line up precisely.

1. **Resolve the pulse level.** The score's nominal tempo says which
   audio periodicity is the pulse, which removes the half-time or
   double-time error.
2. **Guide tempo regions.** The score says a tempo change is expected
   near bar 33 and by what ratio. The change-point detector searches
   around that place for that ratio. The actual tempo still comes from
   the audio, since a played recording rarely matches the nominal value.
3. **Lay the bar sequence onto the pulses.** Express the score as a list
   of bar lengths in pulses (8, 8, 7, 7, 7, 8, ...). Fit that list to the
   audio pulse sequence by dynamic programming over pulse counts. The
   cost at each candidate bar line comes from the downbeat activation and
   accent cues. A small penalty allows a skipped or repeated bar where
   the recording departs from the score.
4. **Report.** Bars placed this way are marked `score-guided`, with a
   confidence from the fit.

Step 3 matches order, not time, so it tolerates an offset, a tempo that
is a few percent off, and drift that would defeat a direct transfer of
bar times. A rough alignment (within about half a bar) is enough to seed
it, and a known first downbeat is enough without one. These tolerances
are design intentions; the synthetic tests in section 9 measure them.

This is also the only route for a MIDI file that holds a tempo and
time-signature track and no notes. Such a file gives note-based alignment
nothing to work with, yet it contains exactly the information needed
here.

#### Tight alignment for timing content

The pipeline computes a map from score time to audio time, measures how
well the map holds, and transfers notes, hits and events through it.

**Three alignment levels, tried in order.** Each is accepted only if its
residual is small.

| Level | Assumes | Method | Typical case |
| --- | --- | --- | --- |
| Offset | Same tempo map, unknown start | Cross-correlate the MIDI onset pattern with the audio onset envelope | MIDI exported from the project that produced the audio, with different leading silence |
| Offset and scale | Same performance, slightly different speed | Fit an offset and a tempo factor, globally or per tempo region | Rendering differences; a tab entered at a nominal tempo |
| Warp | Same notes, different timing | Dynamic time warping between audio chroma and chroma computed from the MIDI notes, refined with onset features | A transcription or tab of a played recording |

The third level is the general music-synchronisation problem.
`synctoolbox` (MIT) implements a memory-efficient multi-resolution DTW
for it and documents audio-to-score synchronisation.
`librosa.sequence.dtw` is the fallback with no new dependency. Chroma for
the MIDI side is computed from the note list, so no synthesis is needed.

**Stems sharpen the alignment.** The MIDI drum track against drum-stem
onsets gives timing. The MIDI bass track against bass-stem pitch gives a
check on pitch. Aligning per stem also exposes MIDI tracks that
correspond to nothing in the audio.

**Refinement.** After alignment, each score pulse is snapped to the
nearest strong audio onset within a tolerance of about 30 ms. This
removes the residual of the warp and makes the final times as precise as
the audio allows.

**Mismatched structure.** A score may lack a repeat, an intro or an
ending, or contain bars the recording does not. Subsequence DTW handles
extra material at either end. A jump in the middle shows up as a stretch
of high alignment cost. The pipeline does not try to repair it: it marks
the span as unaligned and reports it. Notes and hits there come from
audio estimation. The metre map does not fall back, because score-guided
metre does not depend on the tight alignment.

**Outputs.**

- A warp map from score pulses to audio ticks, cached as an artifact.
- An `alignment.confidence` continuous signal, and an alignment report in
  `inspect`: level reached, residual, unaligned spans.
- Everything the score carries, in audio time: the metre map and tempo;
  notes per track, mapped to stems by track name, channel 10 and General
  MIDI programme; drum hits by General MIDI note; markers as sections or
  cues; lyric events.
- A source recorded per stream: `score-aligned` (timing transferred
  through a tight alignment), `score-guided` (counting from the score,
  timing from the audio) or `estimated`.

**A partial score is enough.** A MIDI file with only tempo and
time-signature events fixes the metre map through score-guided metre.
Adding one drum track makes a tight alignment possible. Guitar Pro tabs
are common for
progressive and extreme metal and carry exact metre; the supported route
at first is to export them to MIDI from the tab editor.

**Other ground truth.** The pipeline also accepts stems (skipping
separation), a lyrics text file (switching from recognition to forced
alignment), and a stated tempo and first-downbeat time.

### 5.6 Baked responses

Baking responses is opt-in. Without configuration the file contains facts
only. With it, the bake stage evaluates a list of recipes and writes each
result as an extra continuous signal. Baking never changes or removes a
fact. The bake stage is fast, so recipes can be edited and the file
rebuilt in seconds without rerunning any analyser.

Recipes live in a project file shared by all tracks, so that baked names
are the same on every track (P4). A track's corrections file can add to
them.

```toml
[bake]
preset = "standard"            # optional; described below

[[bake.signal]]                # slow intensity with no lag
name = "baked.energy"
op = "window"
source = "mix.loudness"
width = "8 s"
alignment = "centred"
shape = "gaussian"

[[bake.signal]]                # sharp flash on every kick
name = "baked.kick.flash"
op = "envelope"
source = "drums.hits"
channel = "kick"
attack = "0 ms"
decay = "120 ms"
scale_by = "velocity"

[[bake.signal]]                # slow swell from the same kicks,
name = "baked.kick.swell"      # peaking on the hit
op = "envelope"
source = "drums.hits"
channel = "kick"
attack = "1/2 beat"
lead = "attack"                # the attack ends on the event
decay = "1 beat"
curve = "ease_in_out"
combine = "max"

[[bake.signal]]                # ramp over the two bars before a drop
name = "baked.drop.approach"
op = "approach"
source = "structure.sections"
label = "drop"
length = "2 bars"
curve = "ease_in"

[[bake.signal]]                # for a reader with no proximity query
name = "baked.bar.until_next"
op = "proximity"
source = "bar.bars"
measure = "until_next"
unit = "seconds"
```

The two kick recipes show the point of P10 in baked form: one source, two
responses, each with its own parameters.

| Operation | Source | Parameters |
| --- | --- | --- |
| `window` | Continuous signal | Width, alignment (trailing, centred, leading), shape, offset, statistic (mean, maximum, minimum, slope) |
| `rate` | Event stream | Width, alignment |
| `envelope` | Event stream | Attack, hold, decay, curve, lead, scaling attribute, combination of overlapping events (maximum or sum) |
| `approach` | Event or segment stream | Length, curve, optional release after the boundary |
| `proximity` | Event or segment stream | Measure (since previous, until next, progress), unit |
| `difference`, `ratio` | Two signals, facts or baked | None |

- **Durations** are in seconds or in pulses, beats or bars. Musical
  durations are evaluated against the metre map, so "2 bars" is correct
  through a metre change.
- **Filters** select which records of a source count: by channel (kick),
  by label (drop, chorus), or by metrical weight or accent level.
- **Storage.** A baked signal is an ordinary continuous component,
  flagged as baked, with its recipe in the descriptor. The writer picks
  its rate from the recipe: a signal smoothed over seconds does not need
  94 frames a second.

**The `standard` preset** restores, in one line of configuration, the
derived signals that an earlier draft of this design always wrote:

| Preset signal | Recipe |
| --- | --- |
| `baked.<stem>.loudness.fast`, `.medium`, `.slow` | Centred windows of about 30 ms, 250 ms and 4 s |
| `baked.energy` | Mix loudness, centred window of about 15 s |
| `baked.mix.onset_density`, `baked.mix.crest` | Rate over 1 s; peak minus loudness over 250 ms |
| `baked.<level>.since_previous`, `.until_next` for beat and bar | Proximity, in seconds |
| `baked.section.progress`, `baked.section.until_next` | Proximity |
| `baked.beat.approach`, `baked.bar.approach`, `baked.section.approach` | Approach over one beat, one bar and two bars |
| `baked.<class>.envelope` for kick and snare | Envelope with instant attack and a decay of one pulse |
| `baked.bar.arrive`, `baked.section.arrive` | Envelope whose attack ends on the downbeat or section start |

A preset is a recipe list shipped with the tool. `recipes --preset
standard` prints it as TOML to copy and edit. Its values are starting
points; none of them is privileged.

**One definition.** The bake stage evaluates recipes with the same
reference functions that define the reader operations in section 7.5. A
conformance fixture checks that a baked signal matches what a full reader
computes from the facts with the same parameters, within quantisation.

### 5.7 Profiles, packaging and provenance

- **Profiles** select analysers: `fast` (layer 0 and onsets, seconds per
  track, no models), `standard` (stems, beats, harmony, structure) and
  `full` (adds semantics and lyrics). A TOML file can define others.
- **Extras** keep the base install light. Today `demucs` and `matplotlib`
  are hard dependencies. Proposed: a core of `numpy`, `scipy`, `librosa`
  and `soundfile`, with extras `[separation]`, `[beats]`, `[score]`,
  `[notes]`, `[semantic]`, `[lyrics]`, `[plot]` and `[all]`. `[all]`
  contains only permissive analysers; `[any]` adds the others
  (section 6.4).
- **Provenance** goes in the descriptor: tool version, each analyser's
  name and version, model identifiers and licences, parameters, and the
  audio hash. The engine can then warn when a `.xas` no longer matches
  its audio, and a project can audit which models produced its data.
- **Model files** download on first use to a cache directory, pinned by
  revision and checksum.

### 5.8 Command line

```text
sonosthesia-audio analyse Track.wav --profile standard
sonosthesia-audio analyse Track.wav --score Track.mid --licence any
sonosthesia-audio corrections Track.wav          # write a draft corrections file
sonosthesia-audio bake Track.wav                 # after editing corrections or recipes
sonosthesia-audio bake Track.wav --responses standard   # add the preset responses
sonosthesia-audio recipes --preset standard      # print the preset as TOML
sonosthesia-audio inspect Track.xas              # streams, ranges, alignment, licences
sonosthesia-audio check Track.xas --licence commercial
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
| Loudness | `pyloudnorm` for the K-weighting filter and integrated loudness | MIT | Own K-weighting filter |
| Separation | Demucs 4.1 `htdemucs` through `demucs.api.Separator` (present in your install) | MIT | `htdemucs_6s` for guitar and piano stems; RoFormer models through `audio-separator` (higher quality reported; weight licences vary by model) |
| Beats and downbeats | Beat This! (`beat-this`, PyTorch), on the mix and the drum stem | MIT (reported) | `librosa.beat.beat_track` (beats only) |
| Score alignment | `synctoolbox` (multi-resolution DTW) | MIT | `librosa.sequence.dtw` |
| MIDI reading | `mido` or `pretty_midi` | MIT | |
| Bass and vocal pitch | FCPE or RMVPE through ONNX Runtime | MIT (per the ONNX model cards) | `librosa.pyin` (no model, slower); `torchcrepe` |
| Polyphonic notes | Basic Pitch ONNX model run directly with `onnxruntime` | Apache 2.0 | Skip; notes are optional |
| Drum hits | Own band-onset classifier on the drum stem | n/a | ADTOF (CC BY-NC-SA, `any` mode) |
| Key | Own key-profile estimator on chroma | n/a | S-KEY (code MIT, weights research-only, `any` mode) |
| Chords | Own template and Viterbi baseline; then the MIT port of the ISMIR 2019 large-vocabulary model | MIT | `lv-chordia` |
| Structure | Own spectral-clustering segmenter on beat-synchronous features (after McFee and Ellis), with heuristic labels | n/a | SongFormer (CC BY 4.0, opt-in); `allin1` (opt-in) |
| Semantic axes, tags | LAION-CLAP music checkpoint | Unconfirmed: I recall CC0 for the code and found no official statement for the checkpoints | MuQ-MuLan (weights CC BY-NC) |
| Arousal and valence | Feature proxy | n/a | Music2Emo, Essentia models (non-commercial, `any` mode) |
| Lyrics | `faster-whisper` or WhisperX on the vocal stem | MIT, BSD | Forced alignment when lyrics are supplied |
| Evaluation | `mir_eval` | MIT | |

### 6.2 Notes on specific choices

**Beat This!** (ISMIR 2024) reports state-of-the-art beat and downbeat
accuracy without the dynamic Bayesian network post-processing that earlier
trackers needed. It installs with pip on top of PyTorch, its checkpoints
are about 78 MB, and ONNX ports exist. It is the single most valuable
addition.

It also suits the odd-metre target better than its predecessors. The
authors removed the DBN because it assumes 3 or 4 beats per bar and a
tempo between 55 and 215 BPM, and trained on data that includes
time-signature changes. They also state that it still fails on difficult,
under-represented genres and is weaker on continuity. Mathcore and
technical death metal are exactly such genres, so section 4.3 treats its
output as evidence to reconcile, not as the answer.

**Score alignment.** `synctoolbox` comes from the group that wrote much
of the music-synchronisation literature and documents audio-to-score
synchronisation. It depends on numba; whether it installs on Python 3.14
needs the same spike as the models. The offset and offset-and-scale
levels of section 5.5 need only NumPy.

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

### 6.4 Licence modes

The default must be commercially usable, with an easy switch that allows
any model (decision 1).

Every analyser declares a licence class covering its code and its
weights:

| Class | Meaning | Examples |
| --- | --- | --- |
| `permissive` | Usable commercially: MIT, BSD, ISC, Apache, CC BY, CC0 | librosa, Demucs, Beat This!, Basic Pitch, FCPE |
| `noncommercial` | Weights or code under a non-commercial licence | S-KEY weights, MuQ weights, ADTOF, Essentia models, MERT-based emotion models |
| `copyleft` | Code under AGPL or GPL | The Essentia library |

Two modes select among them:

| Mode | Uses | How it is set |
| --- | --- | --- |
| `commercial` (default) | `permissive` analysers only | Nothing to do |
| `any` | The best available analyser for each capability, whatever its class | `--licence any` on the command line, `licence = "any"` in the project configuration, or `SONOSTHESIA_LICENCE=any` in the environment |

Each capability has a preference order per mode. In `any` mode the
strongest model comes first, for example
`drums: [adtof, band_onsets]`; in `commercial` mode the same list is
filtered to `[band_onsets]`. An analyser runs only if its dependencies
are installed. `pip install "sonosthesia_audio_pipeline[any]"` installs
those that can ship as extras; copyleft analysers come from separate
plugin packages (section 5.2).

Safeguards, so that the easy switch does not become an accident:

- The descriptor records the mode, and for each stream the analyser, the
  model and its licence class.
- `inspect` prints a licence summary. `check --licence commercial` fails
  if any stream in a file came from a non-permissive analyser, which
  suits a build script.
- The artifact cache is keyed by analyser, so switching mode never mixes
  results silently.
- An engine can show the class on the asset. The Unity Inspector should.

Whether data produced by a non-commercially licensed model may be used in
a commercial work is not settled, and I am not able to advise on it. The
design keeps the default mode clear of the question and makes the other
mode an explicit, recorded choice.

## 7. XAS version 2

### 7.1 What stays

The 64-byte header, 8-byte-aligned chunks with CRC-32C, the tail index,
tick-based time and the sequential-read path all stay. A reader's file
handling and chunk cache do not change.

### 7.2 What changes

Version 1 fixes two stream ids and two record layouts, and both readers
reject anything else. Adding streams therefore breaks every existing
reader whatever the version number says. Version 2 is therefore a clean
major version (`XAS2`, decision 2). Readers support both versions.

The two lines are kept apart in the repository:

| Line | Branch | Package versions | Changes accepted |
| --- | --- | --- | --- |
| XAS v1 | `release/2.2` | 2.2.0, published 2026-12-09; later 2.2.x | Fixes only |
| XAS v2 | `dev`, merged to `main` on release | 3.0.0 onwards (proposed) | This design |

A user who needs v1 files pins `sonosthesia_audio_pipeline<3`. The v2
writer does not need a v1 output mode.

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
  "attributes": ["velocity", "confidence", "pulseIndex", "weight"]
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

The metre map is a segment stream too. The label names the metre and
grouping, so a track in constant 4/4 has one label and a mathcore track
has several:

```json
{
  "id": 5, "kind": "event", "name": "bar.bars",
  "encoding": "record-v2", "semantics": "segment",
  "labels": ["4/4", "7/8:2+2+3", "5/8:3+2", "11/8:3+3+3+2"],
  "attributes": ["pulses", "pulseUnit", "tempo", "phraseIndex",
                 "confidence"]
}
```

A reader evaluates a segment stream at time `t` as: the active record,
progress through it (0 to 1), time since its start, time to its end, and
the next record. Everything in section 8 about sections, chords and keys
follows from that one query.

**Text** (later). Lyrics need strings per event. A string-table chunk
kind, referenced by `label`, keeps the descriptor small. This can wait
for the lyrics stage.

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

### 7.5 Facts by default, responses on request

Decision 7 and principle P10. The file stores what the analysis measured
or detected. How a consumer should respond is not decided by the
analysis. Responses are computed by the consumer, or baked into the file
when the author asks for them with explicit parameters (section 5.6).

**Never in the file unless a recipe asks for it:**

- smoothed or multi-timescale copies of a signal;
- attack, hold, decay or release envelopes around events;
- ramps into or out of boundaries;
- any value whose definition includes a time constant chosen for effect.

**Baked responses, when present:**

- are separate components, named under `baked.` and flagged
  `"baked": true`, so they cannot be mistaken for facts;
- carry their recipe in the descriptor, so a consumer can see exactly how
  each was made and reproduce or vary it:

  ```json
  {"name": "baked.kick.swell", "codec": "uint16", "range": [0, 1],
   "baked": true,
   "recipe": {"op": "envelope", "source": "drums.hits",
              "channel": "kick", "attack": "1/2 beat",
              "lead": "attack", "decay": "1 beat",
              "curve": "ease_in_out", "combine": "max"}}
  ```

- sit in their own streams, which a reader that does not bind them never
  opens;
- never replace their source, which stays in the file at full
  resolution.

**Rules for the facts:**

- Continuous components are stored at the analysis frame rate with no
  smoothing beyond the analysis frame.
- Some descriptors cannot be defined without a longer window: novelty,
  mood, embedding similarity. Those components declare it, for example
  `"window": 6.0, "alignment": "centred"`, and the pipeline uses the
  shortest window that gives a stable value. A consumer can then see that
  a signal is already slow.
- Event attributes such as attack time and decay time are measurements of
  the sound.
- Label stability (P8) and normalisation ranges (section 7.4) are part of
  the analysis, not responses.

**Two reader levels.** Baking exists so that a reader can be simple.

| Level | Implements | Gets responses from |
| --- | --- | --- |
| Basic | Sample a component, events in a range, segment at a time | Baked signals only |
| Full | Basic, plus proximity queries and windowed sampling | Its own computation, with any parameters, and baked signals where present |

A basic reader with the `standard` preset is enough for a first
integration in a new engine. The Unity reader is a full reader. A project
can mix the two: bake the responses that are settled and compute the ones
still being tuned.

**What a full reader computes.** Two things, both on demand.

*Proximity queries*, with no parameters: for any event or segment stream,
the time since the previous record and until the next one, in seconds and
in pulses, beats or bars; the attributes and label of those records;
progress through the current segment.

*Windowed sampling*, with parameters set by the consumer for each use:

| Parameter | Values | Effect |
| --- | --- | --- |
| Width | Seconds, or pulses, beats or bars | Timescale of the smoothing |
| Alignment | Trailing, centred, leading | Trailing is what a live smoother gives. Centred has no lag. Leading looks ahead |
| Shape | Box, triangular, Gaussian | Character of the smoothing |
| Offset | Seconds or musical units | Reads the signal earlier or later |
| Statistic | Mean, maximum, minimum, slope | Slope gives a trend; maximum gives a peak-hold |

Windowed sampling is a pure function of the file and the playhead time.
It has no state, so it gives the same value after a seek, in reverse and
at any frame rate.

**Resolution pyramid (optional).** A wide window over a base-rate stream
touches many frames and several chunks. A writer may add reduced copies
of a continuous stream, each a fixed factor coarser and holding the mean,
minimum and maximum of the frames it covers. A reader then serves a wide
window from a coarse level at a bounded cost. This is a mip chain: it
contains no choice of timescale and can be ignored by a simple reader.
It adds about a third to the size of a stream at a factor of 4. It also
replaces the scan that `XasAnalysisScanner` performs to draw clip
previews.

### 7.6 One file per track

Decision 3. All stems and layers go in one `.xas`, with namespaced names
(`mix.`, `drums.`, `bass.`, `vocals.`, `other.`, `beat.`, `harmony.`,
`structure.`, `mood.`). A reader opens only the streams that something
binds, so unused streams cost index entries and nothing else.

### 7.7 Size

Order-of-magnitude figures for a five-minute track at 48 kHz, with a hop
of 512 samples (94 frames per second):

| Stream | Layout | Size |
| --- | --- | --- |
| Mix features, 24 float components | 96 bytes per frame | 2.7 MB |
| Four stems, 8 components each as `uint16` | 16 bytes per frame per stem | 1.8 MB |
| Mel spectrum, 24 bands as `uint8` | 24 bytes per frame | 0.7 MB |
| Slow streams (mood, axes) at 2 Hz | negligible | under 0.1 MB |
| All event and segment streams | 20-30 bytes per record | under 0.5 MB |

About 6 MB in total, comparable to the compressed audio, or about 8 MB
with resolution pyramids on the frame-rate streams. A baked response at
the full frame rate as `uint16` adds about 56 KB; the whole `standard`
preset (about thirty signals) adds between 1 and 2 MB at full rate, and
less once slow signals are stored at reduced rates. Resident memory stays
bounded by the chunk cache: two 32 KiB chunks per open stream, plus the
chunks a wide window spans when no pyramid is present.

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

**Musical clock operations.** With `pulse.position`, `beat.position` and
`bar.position` as inputs, tempo-locked oscillators become a small
addition to the graph: a phase node (position times a rate such as 1/4,
1, 4 bars, then fraction) feeding the existing shaping operations. The
author chooses the level: a rate in bars completes one cycle per bar
through any metre change, a rate in pulses keeps an even speed through
it. Each level's confidence signal lets a graph fall back from bars to
pulses. Because the position is an
absolute function of timeline time, this stays deterministic under seek
and reverse scrub (invariant 3 is not involved; no integration happens).

**Shaping in the consumer** (P10, section 7.5). The Unity reader is a
full reader, so every response can be computed here with fine-grained
control. There are two places for it, and one analysis signal can pass
through either as many times as there are targets.

- *In the graph*, for anything causal. The existing smoothing,
  attack/release, envelope, decay and delay operations already do this,
  each node with its own parameters. Two branches from one `drums.hits`
  input give one target a sharp flash and another a slow swell. Nothing
  changes here.
- *At the input*, for anything that needs the future. A graph cannot look
  ahead, but the XAS source can, because it reads a file. The "XAS
  Signal" input node therefore carries sampling options: window width,
  alignment, shape, offset and statistic for a continuous signal; and for
  an event or segment stream a choice of derived signal (the events
  themselves, time since previous, time until next, progress). Each
  distinct combination is a separate input in the schema, so the same
  `mix.loudness` can enter the graph once per frame and once as a
  four-second centred average.

An anticipated envelope is then ordinary graph work:
`bar.bars.until_next` through a remap or curve node whose length and shape the author sets.

Sampled inputs are stateless functions of timeline time, so they are
deterministic under seek and reverse scrub without the reset rules that
stateful graph operations need. Events remain stamped at or before the
frame time (invariant 4); foresight arrives as continuous signals, not as
future events. Width, offset and the other options resolve at bind time,
and evaluation must not allocate (invariant 2), which the pyramid or a
bounded window buffer makes straightforward.

**Baked responses** need nothing special. They appear in the schema as
ordinary continuous signals and can be bound like any other. The asset
Inspector should mark them as baked and show the recipe, so an author can
tell a fact from a response and reproduce a baked response in the graph
when it needs tuning.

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

Three things lower the cost of each new reader:

- **Reader levels and baked responses.** A basic reader implements only
  the three query types and takes smoothing, envelopes, ramps and
  anticipation from baked signals (sections 5.6 and 7.5). Proximity
  queries and windowed sampling can be added later without changing the
  files.
- **Conformance fixtures.** The pipeline repository should publish a few
  small golden `.xas` files with a JSON file of queries and expected
  answers, grouped by reader level. Each reader runs them as tests. This
  is the practical definition of the format.
- **Interchange exports.** For engines and tools without a reader:
  a MIDI file (tempo map, markers for sections, notes for drum hits and
  pitched events) and JSON. Most engines and every DAW import MIDI.

### 8.3 Live sources

The Unity overview plans live audio as a provider. A subset of the
vocabulary can be computed causally (loudness, bands, brightness, onsets,
and beats with some latency). Marking each signal in the vocabulary as
live-capable or offline-only keeps graphs portable between a baked source
and a live one. No pipeline work is required for this beyond the marking.

Input sampling options that need the future (centred or leading windows,
time until next) have no live equivalent. A live source should fall back
to a trailing window and report the substitution, not fail.

## 9. Validation

| Method | Purpose |
| --- | --- |
| `audition` (clicks and tones over the audio) | Fast human check of beats, downbeats and notes |
| Exports to Sonic Visualiser labels and MIDI | Inspect results against the waveform or in a DAW |
| A small annotated set (10-20 tracks you care about) scored with `mir_eval` | Track beat, downbeat, chord and boundary accuracy across changes |
| Golden-file tests | The bake is deterministic; a change in output is deliberate |
| Reader conformance fixtures | Python and C# readers agree |
| Baked-versus-computed fixture | A baked response matches what a full reader computes from the facts with the same recipe, within quantisation |
| Timing test with a synthetic click track | Proves end-to-end timing accuracy, including the band-delay fix |
| Synthetic tracks with metre and tempo changes, rendered from MIDI | Known ground truth for the metre map; the same MIDI, shifted, scaled and warped, tests score-guided metre and each alignment level, and shows how much misalignment each tolerates |
| Tracks with an aligned score | Once alignment is trusted, a score gives bar and note ground truth for scoring estimation on real odd-metre music |
| Separation check on dense, distorted mixes | Measures how far stem-based analysis can be trusted in the extreme genres |
| Unity demo scene per stage | One representative scene using the stage's signals |

The annotated set should come from your own material and genres. Public
benchmark figures say little about how a model behaves on the music you
will actually visualise.

## 10. Roadmap

Each stage delivers Python analysis, format support, Unity consumption
and a demo, so that every stage ends with something usable. The order
after stage 1 follows decision 6: stems, structure, harmony.

**Stage 0: foundations.** No new models.

- Refactor into analysers, tracks and writers; add the artifact cache.
- Licence class on analysers, the two modes, provenance in the
  descriptor.
- Fix section 2.2: STFT-based contiguous bands, robust ranges, stereo,
  decay-time event durations.
- Separation through the Demucs API with stems in memory.
- Layer 0 descriptors per frame, unsmoothed, for the mix and each stem.
- XAS v2 with generic streams, one file per track, optional resolution
  pyramid; generic schema in the Unity reader.
- Reference functions for proximity queries and windowed sampling, used
  by both the bake stage and the Python reader (section 7.5).
- Response recipes with the `window`, `rate`, `difference` and `ratio`
  operations; baked flag and recipe in the descriptor (section 5.6).
- Unity: full reader, sampling options on the input node, baked signals
  marked in the Inspector.
- Conformance fixtures.

**Stage 1: musical time.** Two halves that can proceed in parallel.

*Estimation.*

- Beat and downbeat activations on the mix and the drum stem.
- Pulse, tempo regions and per-region grid fit.
- Bars with per-bar metre from downbeats; confidence per level.
- `pulse.position`, `beat.position`, `bar.position`. Time since previous
  and until next come from the reader, in seconds and musical units.
- Recipe operations that need events and the metre map: `envelope`,
  `approach`, `proximity`, and durations in musical units. The `standard`
  preset.
- Metrical position and weight on onsets.
- Corrections file with metre map and anchors; `audition`.

*Scores.*

- MIDI reading: tempo, time signatures, markers, notes.
- Score-guided metre: pulse level, tempo-region hints and the bar
  sequence laid onto audio pulses. This comes first, because it needs
  only the estimation half and a loosely matching file.
- The three alignment levels, onset refinement and the alignment report.
- Transfer of notes, drum hits and markers to audio time.
- Synthetic test tracks with metre changes rendered from MIDI.

*Unity.* Musical clock nodes; pulse, beat and bar grid in clip previews.

**Stage 2: stems and instruments.**

- Per-stem activity, layer entrances and layer count.
- Drum hits (tier A), kick rate, blast state.
- Bar patterns, fills, feel (half-time, double-time).
- Bars from repetition and per-stem cycles (exploratory; a prototype
  first).
- Bass notes and vocal pitch.
- User-supplied stems.

**Stage 3: structure and direction.**

- Sections, repetition labels, phrases, novelty; metre and tempo changes
  as boundary cues.
- Label sets: song, electronic, riff-based.
- Section intensity, bar and phrase statistics, climax and accent levels.
- Tension, without its harmonic component until stage 4.
- A demo that builds an energy arc, approach ramps and anticipated
  envelopes twice: in the consumer from the facts, and from baked
  signals.
- Unity: Timeline markers and section labels in previews.

**Stage 4: harmony.**

- Chroma, global and local key, majorness, clarity.
- Chords (tier A, then the large-vocabulary model).
- Circle-of-fifths angle, tonal centroid, tension.
- Harmonic component added to tension.

**Stage 5: semantics.**

- Arousal and valence proxies.
- CLAP-based custom axes, tags and timbre trajectory.
- Lyrics with word timing; text chunk in the format.

Stage 0 and the estimation half of stage 1 are low-risk for steady-beat
music. The risk in stage 1 lies in bars under metre changes, which is why
score alignment sits in the same stage: it is the dependable route for
that material. Stage 5 is exploratory.

## 11. Risks

| Risk | Mitigation |
| --- | --- |
| Model installs fail on Python 3.14 or Windows | A spike per model before adoption; ONNX Runtime where possible; every capability has a model-free baseline |
| Wrong tempo octave or downbeat phase | Confidence values; corrections file; `audition` |
| Bars cannot be estimated reliably under frequent metre changes | Per-level confidence so the pulse stays usable; aligned scores and the corrections metre map as the dependable routes; repetition-based estimation prototyped before it is relied on |
| A score does not match the recording (offset, drift, missing repeats, different arrangement) | Score-guided metre uses only the bar and tempo sequence and tolerates misalignment; three alignment levels with residual checks for notes; unaligned spans marked; alignment report |
| Separation degrades on dense, distorted mixes | Measure it first; run key analysers on the mix as well as on stems; user-supplied stems |
| Results vary by genre (rubato, ambient) | Confidence as a signal; "no grid" regions; validate on your own material |
| Non-commercial model terms | Two licence modes; class recorded per stream; `check --licence commercial` |
| Valence and functional labels are unreliable | Labelled experimental; named component signals offered alongside |
| A baked response and the same response computed in a consumer drift apart | One reference definition of each operation; the baked-versus-computed fixture; the recipe stored beside every baked signal |
| Signal count overwhelms authors | Namespaced vocabulary; preset nodes for a core set; profiles that omit layers |
| Format churn across stages | The v2 descriptor is generic, so new signals add streams without format changes |
| Analysis time grows | Artifact cache; `fast` profile; separation dominates and runs once |
| Upstream projects go unmaintained | Models sit behind the analyser interface with a fallback order |

## 12. Decisions

Taken on 2026-12-09.

| # | Question | Decision | Where it lands |
| --- | --- | --- | --- |
| 1 | Licence posture | Commercially usable by default, with a more permissive mode that allows any model and is easy to activate | Section 6.4; analyser licence class in 5.2 |
| 2 | Break with XAS v1 | Yes, a new major version. The current state was published as 2.2.0 and parked on `release/2.2`; work continues on `dev` | Section 7.2 |
| 3 | Files per track | One file containing the mix and all stems | Section 7.6 |
| 4 | Target material | Steady-beat electronic music, and music with frequent metre changes: progressive rock, mathcore, technical death metal and other extreme genres | Sections 4.3 (rewritten), 4.2, 4.4, 4.5; principle P9 |
| 5 | Ground truth | MIDI files will often exist, but their start, end and tempo may not match the audio. A slightly misaligned file must still be usable for tempo changes and time signatures | Section 5.5 (score-guided metre, then tight alignment); stage 1 |
| 6 | Order after musical time | Stems, then structure, then harmony | Section 10 |
| 7 | Envelopes, filters, ramps and anticipation | The analysis must not determine their parameters. Consumers can do all of it client-side with fine-grained control, and one signal may drive several targets through different shaping. The same responses can also be baked into the file, opt-in and configured at analysis time, so that reader code can be simpler (amended the same day: first decided as never baked) | Principle P10; sections 5.6, 7.5, 4.7, 4.1, 8.1, 8.2 |

### Open points

Smaller questions that do not block stage 0.

1. **Version number for `dev`.** A new file format major suggests package
   version 3.0.0. The bump can happen with the first XAS v2 commit.
2. **Analysis frame rate.** Keep a hop of 512 samples at the file's rate
   (issue 9), or fix the frame rate in hertz across files.
3. **Guitar Pro input.** Read tab files directly later, or rely on MIDI
   export from the tab editor.
4. **Validation set.** Which tracks, and for which of them a score
   exists. The odd-metre work cannot be judged without it.
5. **Averaging domain.** Loudness and band values are stored in decibels.
   A windowed mean of decibel values differs from the decibel value of
   the mean power. The reader and the pyramid must agree on one; storing
   power and converting on output is the cleaner option.

## Appendix A: signal vocabulary

A first draft of canonical names. `C` is continuous, `E` event, `S`
segment. "Live" marks signals that a causal analyser could also provide.
`<stem>` is one of `mix`, `drums`, `bass`, `vocals`, `other`. `<level>`
is one of `pulse`, `beat`, `bar`. Stages are those of section 10.

The table lists the facts, which are always stored. Nothing in it is
smoothed, enveloped or ramped (section 7.5). For every event and segment
stream `X` a full reader also derives, without storing them,
`X.since_previous`, `X.until_next` and, for segments, `X.progress`.
Baked responses are extra signals under `baked.`, present only when
recipes ask for them; section 5.6 lists those of the `standard` preset.

| Name | Kind | Unit or range | Stage | Live |
| --- | --- | --- | --- | --- |
| `<stem>.loudness` | C | K-weighted dB, per frame | 0 | yes |
| `<stem>.peak` | C | dB, per frame | 0 | yes |
| `<stem>.band.<name>` | C | dB | 0 | yes |
| `<stem>.brightness` | C | Hz | 0 | yes |
| `<stem>.noisiness` | C | 0-1 | 0 | yes |
| `<stem>.flux` | C | 0-1 | 0 | yes |
| `mix.percussiveness` | C | 0-1 | 0 | no |
| `mix.width`, `mix.balance` | C | 0-1, -1 to 1 | 0 | yes |
| `mix.roughness` | C | 0-1 | 0 | yes |
| `mix.spectrum` | C, vector | dB per band | 0 | yes |
| `<stem>.onsets` | E | strength, attack, decay, brightness, weight | 0 | yes |
| `<level>.position` | C | pulses, beats, bars; monotonic | 1 | with latency |
| `<level>.confidence` | C | 0-1 | 1 | no |
| `bar.bars` | S | metre label; pulse count, pulse unit, tempo, index in phrase, confidence | 1 | no |
| `beat.beats` | E | index in bar, length in pulses, confidence | 1 | with latency |
| `beat.tempo` | C and S | BPM | 1 | with latency |
| `alignment.confidence` | C | 0-1; present when a score was aligned | 1 | no |
| `beat.feel` | S | normal, half-time, double-time | 2 | no |
| `<stem>.active` | C | 0 or 1 | 2 | yes |
| `layers.count` | C | count | 2 | no |
| `layers.changes` | E | stem, in or out | 2 | no |
| `drums.hits` | E | class, velocity, pulse index, weight | 2 | partly |
| `drums.kick.rate` | C | hits per second | 2 | yes |
| `drums.blast` | S | strength | 2 | no |
| `drums.fills` | E | strength | 2 | no |
| `drums.syncopation`, `drums.density` | C | 0-1 | 2 | no |
| `<stem>.cycle.position` | C | cycles; monotonic; exploratory | 2 | no |
| `bass.notes`, `vocals.notes`, `other.notes` | E | pitch, velocity, confidence | 2 | no |
| `bass.pitch`, `vocals.pitch` | C | MIDI note, with voicing | 2 | yes |
| `structure.sections` | S | label, cluster, occurrence, intensity | 3 | no |
| `structure.phrases` | S | index in section | 3 | no |
| `phrase.position` | C | phrases; monotonic | 3 | no |
| `structure.novelty` | C | 0-1 | 3 | no |
| `structure.builds`, `structure.drops` | S, E | strength | 3 | no |
| `director.tension` | C | 0-1, per frame | 3, refined in 4 | no |
| `director.accents` | E | level 0-5, strength | 3 | no |
| `director.climaxes` | E | rank | 3 | no |
| `harmony.chroma` | C, vector | 0-1 per pitch class | 4 | yes |
| `harmony.key` | S | tonic, mode | 4 | no |
| `harmony.chords` | S | root, quality, bass, confidence | 4 | no |
| `harmony.fifths` | C | turns, wrapping | 4 | no |
| `harmony.majorness` | C | -1 to 1 | 4 | no |
| `harmony.clarity` | C | 0-1 | 4 | no |
| `harmony.tension` | C | 0-1 | 4 | no |
| `mood.arousal`, `mood.valence` | C | -1 to 1 | 5 | no |
| `mood.axis.<name>` | C | -1 to 1 | 5 | no |
| `timbre.position` | C, Vector3 | unit cube | 5 | no |
| `vocals.words`, `vocals.lines` | E, S | text reference, confidence | 5 | no |

## Appendix B: sources

Checked on 2026-12-08. Licence statements marked "reported" in section 6
came from secondary pages in this list.

- Score alignment: [synctoolbox](https://github.com/groupmm/synctoolbox),
  [paper](https://joss.theoj.org/papers/10.21105/joss.03434.pdf)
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
