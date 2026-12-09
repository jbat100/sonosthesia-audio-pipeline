# Signals

What an XAS v2 file can contain. Names are what a consumer asks a reader for.
Run `sonosthesia-audio inspect <file> -v` to see what a given file holds.

Two rules apply throughout:

- **Facts are stored as measured.** Continuous signals have one value per
  analysis frame (hop 512 samples, about 11 ms) with no smoothing, unless a
  window is declared for them. Smoothing, envelopes and anticipation are
  applied by the reader, or baked on request ([Recipes](Recipes.md)).
- **Stems are namespaces.** `mix.` is the full track. Each stem has the same
  signals under its own name (`drums.`, `bass.`, …). Stem names come from the
  supplied stem files, or are `drums`, `bass`, `other`, `vocals` when the
  pipeline separates the track itself.

In the tables, *live* says whether the value could also be computed from a
live input (`yes`), or needs the whole track or the future (`no`).

## Signal descriptors

Stream `<stem>.features`, one frame per hop. For stems the values are stored
as `uint16`; loudness, peak and band levels of a stem are normalised with the
range of the mix so that stems compare with each other.

| Signal | Unit | Meaning | Live |
| --- | --- | --- | --- |
| `<stem>.loudness` | LUFS | K-weighted loudness of the frame (ITU-R BS.1770 weighting, 46 ms window). Floor −70. | yes |
| `<stem>.peak` | dB | Highest sample magnitude in the frame. | yes |
| `<stem>.band.sub` | dB | Level in 20–60 Hz. | yes |
| `<stem>.band.bass` | dB | 60–250 Hz. | yes |
| `<stem>.band.lowmid` | dB | 250–500 Hz. | yes |
| `<stem>.band.mid` | dB | 500–2000 Hz. | yes |
| `<stem>.band.highmid` | dB | 2–4 kHz. | yes |
| `<stem>.band.presence` | dB | 4–6 kHz. | yes |
| `<stem>.band.air` | dB | 6–20 kHz. | yes |
| `<stem>.brightness` | Hz | Spectral centroid. 0 in silence. | yes |
| `<stem>.spread` | Hz | Spectral spread around the centroid. | yes |
| `<stem>.rolloff` | Hz | Frequency below which 85 % of the energy lies. | yes |
| `<stem>.noisiness` | 0–1 | Spectral flatness: 0 for a pure tone, towards 1 for noise. | yes |
| `<stem>.flux` | dB | Mean rise of the log-mel spectrum since the previous frame. | yes |
| `mix.percussiveness` | 0–1 | Share of percussive energy (median-filter separation, window 31 frames, centred). | no |
| `mix.width` | 0–1 | Stereo width: side energy over total. 0 for mono. | yes |
| `mix.balance` | −1–1 | Left (−1) to right (+1) energy balance. | yes |
| `mix.roughness` | 0–1 | Sensory dissonance between the strongest spectral peaks. | yes |
| `mix.spectrum` | dB | 24 mel bands from 30 Hz to 16 kHz, as one vector component (`uint8`). | yes |

The bands are contiguous and all come from one STFT, so they share one time
base and carry no filter delay.

Descriptor metadata: `integratedLoudness` (LUFS, whole track),
`stemLoudness` (per stem), `bands` (the band edges).

## Onsets

Event stream `<stem>.onsets`, point events. `mix.onsets` has four channels:
`full`, `low` (below 200 Hz), `mid` (200 Hz to 4 kHz) and `high` (above
4 kHz), detected independently. Stems have the `full` channel only.

| Field | Meaning |
| --- | --- |
| start | Onset time. Refined below one frame and corrected for the analysis window; on synthetic material the error is within 4 ms. |
| duration | Time until the level has fallen 20 dB from the onset's peak, or until the next onset. |
| `strength` | Size of the spectral rise, relative to the strongest onsets of the stream (about 1 for those). |
| `level` | Peak level of the onset in dB (uncalibrated; compare within a stream). |
| `attack` | Rise time in seconds. |
| `brightness` | Spectral centroid at the peak, in Hz. |
| `weight` | Metrical weight of the onset: 3 on a bar line, 2 on a beat, 1 on a pulse, 0 between pulses. Present when the file has a metre map. |
| `pulse` | Where in the bar the onset is, in pulses: 0 on the bar line, 2.5 half-way between the third and fourth pulse. |

Detection is relative to the level of the track: sound more than 60 dB below
the loudest content of the mix does not produce onsets. A file that starts
with sound does not get an onset at time 0.

## Musical time

Produced by the `standard` and `full` profiles. Three levels are kept apart:

- the **pulse** is the smallest regular count of the track: the quarter note
  of a track in 4/4, the eighth note of a track that moves between 7/8 and
  4/4;
- a **beat** is a group of pulses, as the bar is felt: 7/8 counted 2+2+3 has
  three beats of unequal length. In a track of plain quarter-note bars beats
  and pulses are the same;
- a **bar** is a group of beats.

The metre map comes from one of three sources, recorded as the `source` of
each stream and in the descriptor:

| Source | Meaning |
| --- | --- |
| `estimated` | From the audio alone. Bar lengths are a count of pulses (`4`, `3`, `7`); a metre is not named. |
| `score-guided` | Tempo level, time signatures and their order from a MIDI file; timing from the audio. |
| `corrected` | Counting or anchors from the corrections file. |

See [Corrections](Corrections.md) for the last two.

Where the tempo is steady the pulses lie on an exact grid: one tempo per
region, fitted to the onsets, with no jitter from one pulse to the next. A
region ends where the tempo changes or the grid slips. Regions that do not
hold a steady tempo keep the pulses as tracked (`rigid` is 0 for them).

### Positions and tempo

Stream `metre.position`, one frame per hop, `float32`:

| Signal | Meaning | Live |
| --- | --- | --- |
| `bar.position` | Bars since the first bar line, rising by exactly 1 over each bar whatever its length. The fraction is the phase within the bar. Negative before the first bar line. | latency |
| `beat.position` | The same in beats. | latency |
| `pulse.position` | The same in pulses. | latency |

Positions never decrease. A musical duration (`"2 bars"`) is turned into
seconds through them, so it follows tempo and metre changes.

Stream `metre.tempo`, one frame per 16 hops:

| Signal | Unit | Meaning |
| --- | --- | --- |
| `pulse.tempo` | per minute | Pulse rate. |
| `beat.tempo` | per minute | Beats of the current bar over its length. |
| `pulse.confidence` | 0–1 | Local mean over nine pulses of: 1 for a pulse with an onset on it, otherwise the beat tracker's activation there. |
| `beat.confidence` | 0–1 | The same for beats. |
| `bar.confidence` | 0–1 | How clearly the bar line stands out as a downbeat. 0.3 throughout when no downbeat tracker ran. |

### Bars, beats, pulses

| Stream | Kind | Label | Attributes |
| --- | --- | --- | --- |
| `bar.bars` | segments | The bar's metre: `4` (estimated), `4/4`, `7/8 2+2+3` | `number` (from 1), `pulses`, `beats`, `numerator`, `denominator` (0 when estimated), `unit` (note value of the pulse, 4 or 8, 0 when unknown), `tempo` (pulses per minute), `length` (seconds), `confidence` |
| `beat.beats` | point events with duration | | `index` in the bar (0 first), `pulses` in the beat, `bar` number, `weight` (3 on a bar line, else 2), `confidence` |
| `pulse.pulses` | point events with duration | | `index` in the bar, `weight` (3, 2 or 1), `confidence` |
| `tempo.regions` | segments | | `tempo` (pulses per minute), `residual` (seconds, spread of the onsets around the grid), `rigid` (1 for an exact grid) |
| `beat.feel` | segments | `normal`, `half-time`, `double-time`, `quarter-time`, `quadruple-time` | `ratio` of the felt tempo to the pulse |

The first and last bars are cut at the ends of the file; `length` is the full
length of the bar.

`beat.feel` records where the beat tracker followed the music at half or
double the pulse of the rest of the track. The pulse itself stays at one
level throughout.

Descriptor metadata `metre`: `source`, `tempo` (median pulses per minute),
`main` (the most common metre), `metres` (bars of each metre), `bars`,
`unit`, `rigid` (one exact grid throughout), `regions`, `scoreEdits`.

## Score

When a MIDI file of the track is given (`--score`, or `score = "Track.mid"`
in the corrections file) its content is placed on the time of the audio.
The file does not have to match the recording in tempo, start or length.
Alignment is tried at four levels, and the first that holds is used:

| Level | The score differs from the audio by |
| --- | --- |
| `offset` | a shift in time |
| `scale` | a shift and a constant tempo ratio |
| `bars` | its tempo map: each bar of the score is mapped to the bar found in the audio |
| `warp` | anything else: a free alignment of harmony and onsets |

A level holds when at least 60 % of the note onsets of the score have an
onset of the audio within 30 ms. Spans where the alignment does not hold are
listed as `unaligned`, and no score events are written inside them.

| Stream | Kind | Channel / label | Attributes |
| --- | --- | --- | --- |
| `score.notes` | events with duration | channel = track of the score | `pitch` (MIDI note), `velocity` (0–1) |
| `score.hits` | point events | label = `kick`, `snare`, `clap`, `hat`, `hat_open`, `tom`, `ride`, `crash`, `perc`, `other` (General MIDI drum notes) | `velocity`, `pitch` |
| `score.markers` | point events | label = marker text | |
| `score.lyrics` | point events | label = syllable | |
| `alignment.confidence` | continuous, 0–1 | | Share of score onsets matched around each time. |

These streams have the source `score-aligned`, and carry `weight` and `pulse`
like onsets. Descriptor metadata `alignment`: `level`, `matched`, `residual`
(seconds), `unaligned`, and the levels tried.

The time signatures and tempo level of a score are used for the metre map
even when it has no notes, and whatever the alignment level.
