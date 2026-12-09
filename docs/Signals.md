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
| `bar.bars` | segments | The bar's metre: `4` (estimated), `4/4`, `7/8 2+2+3` | `number` (from 1), `pulses`, `beats`, `numerator`, `denominator` (0 when estimated), `unit` (note value of the pulse, 4 or 8, 0 when unknown), `tempo` (pulses per minute), `length` (seconds), `confidence`, `loudness` (LUFS over the bar), `peak` (dB, highest in the bar) |
| `beat.beats` | point events with duration | | `index` in the bar (0 first), `pulses` in the beat, `bar` number, `weight` (3 on a bar line, else 2), `confidence` |
| `pulse.pulses` | point events with duration | | `index` in the bar, `weight` (3, 2 or 1), `confidence` |
| `tempo.regions` | segments | | `tempo` (pulses per minute), `residual` (seconds, spread of the onsets around the grid), `rigid` (1 for an exact grid) |
| `beat.feel` | segments | `normal`, `half-time`, `double-time` | `ratio` of the felt tempo to the pulse |

The first and last bars are cut at the ends of the file; `length` is the full
length of the bar.

`beat.feel` says how the pulse is felt, while the pulse itself stays at one
level throughout. With drum hits it is read from the snare, bar by bar:
`normal` with the snare on the second and fourth quarter of the bar,
`half-time` with one snare in the middle, `double-time` with a snare between
every two pulses. Bars that do not say (no snare, or a bar that does not
divide in four) keep the feel before them. Without drum hits it records
where the beat tracker followed the music at half or double the pulse
(then also `quarter-time` and `quadruple-time`).

Descriptor metadata `metre`: `source`, `tempo` (median pulses per minute),
`main` (the most common metre), `metres` (bars of each metre), `bars`,
`unit`, `rigid` (one exact grid throughout), `regions`, `scoreEdits`.

## Stems and layers

Needs stems (supplied or separated). Stream `layers.activity`, one frame per
hop:

| Signal | Meaning | Live |
| --- | --- | --- |
| `<stem>.active` | 1 while the stem sounds, else 0. The stem sounds when its loudness is within 30 dB of its own loud passages (95th percentile) and above −55 LUFS, with 6 dB of hysteresis. Gaps shorter than two pulses (0.5 to 2 s) are bridged, so a drum stem is active through a groove and not only on each hit. | latency |
| `layers.count` | Number of stems present. | no |

*Present* is the arrangement view of *active*: a stem that rests for less
than two bars has not left, and one that sounds for less than a bar has not
arrived.

Event stream `layers.changes`: a point event where a stem becomes present or
stops being present. Channel = the stem, label = `in` or `out`.

| Attribute | Meaning |
| --- | --- |
| `count` | Stems present after the change. |
| `gap` | For `in`: seconds the stem was absent before. For `out`: seconds until it returns (or to the end). |

A stem that is present from the first frame has no `in` event.

Descriptor metadata `layers`: share of the track in which each stem is
present.

## Drums

Needs a drum stem: a stem whose name contains `drum`, `perc` or `kit`. On a
full mix the method is not reliable enough to be offered (the bass and other
instruments rise in the same bands), so a file made without stems has no
drum streams.

### Hits

Event stream `drums.hits`, point events, label = class:

| Class | Found as |
| --- | --- |
| `kick` | A rise below 110 Hz that reaches the level of the kicks of the track. |
| `snare` | Noise at 1.5–6 kHz that lasts at least 45 ms, over a body at 150–400 Hz. |
| `hat` | A rise above 7 kHz without snare noise. |
| `cymbal` | The same, ringing for more than 0.3 s. |
| `tom` | Body without sub or noise. |

A kick and a hat struck together give two events at one time. A hat under a
snare is not reported.

| Attribute | Meaning |
| --- | --- |
| `velocity` | 0–1 from the level the stroke reaches in its band: 1 at the level of the loud strokes of its class in the track (90th percentile), 0.5 at 15 dB below. |
| `weight`, `pulse` | Metrical weight and position in the bar, as for onsets. |

Levels are relative to the track, so the classes follow the kit and the mix.
Kick and snare are dependable on a clean drum stem; hats close to a ringing
cymbal are missed; toms and cymbals are approximate. With an aligned score
that has a drum part, the hits come from the score instead (source
`score-aligned`).

### Rates and blast beats

Stream `drums.rates`, one frame per hop:

| Signal | Unit | Meaning |
| --- | --- | --- |
| `drums.kick.rate` | per second | The inverse of the interval between the neighbouring kicks, with no window: it changes at each kick. 0 across intervals longer than 2 s. |
| `drums.snare.rate` | per second | The same for the snare. |

Segment stream `drums.blast`: passages of at least a second in which kick and
snare both run faster than 5 per second. Attribute `rate` (hits per second,
kick and snare together).

### Patterns and fills

Need drum hits and a metre map. Each bar is laid on a grid of four cells per
pulse (two when the pulse is faster than 200 per minute), with a row each for
kick, snare, hat or cymbal, and tom.

| Stream | Kind | Label | Attributes |
| --- | --- | --- | --- |
| `drums.patterns` | segments | The pattern: `A`, `B`, … in order of first appearance, `none` for bars without drums. A loop of several bars is named by its bars: `AB`, `CCCD`. | `bars` (length of the segment), `period` (bars in one repeat: 1, 2 or 4), `density`, `syncopation` |
| `drums.fills` | segments | | `strength` (0–1, how far the bar is from the pattern), `bar` (number) |

Two bars have the same pattern when the cosine similarity of their grids is
at least 0.8 (hats count a quarter). A fill is a single bar that leaves an
established pattern with at least two more snare or tom strokes, and does
not come back within four bars; the segment runs from the pulse where the bar
departs to the bar line. A fill does not end the pattern segment around it.

Stream `drums.rhythm`, one frame per 16 hops, constant over each bar:

| Signal | Meaning |
| --- | --- |
| `drums.density` | 0–1: share of the cells of the bar in which a drum is struck. |
| `drums.syncopation` | 0–1: share of the kick, snare and tom strokes (by velocity) that fall on a weak position with nothing on the stronger position that follows. |

## Pitch and notes

For the bass stem (name contains `bass`) and a monophonic lead stem (name
contains `voc`, `vox`, `melod`, `lead` or `sing`). Pitch is tracked with
probabilistic YIN: 30–400 Hz for the bass, 80–1600 Hz for the lead, in steps
of 20 cents.

Stream `<stem>.pitch`, one frame per hop:

| Signal | Unit | Meaning |
| --- | --- | --- |
| `<stem>.pitch` | MIDI note | Pitch (69 = A 440 Hz), with fractions. Holds its last value while the stem is unvoiced, so it can be followed without jumps to zero. |
| `<stem>.voicing` | 0–1 | Probability that the frame is pitched; 0 where the stem is silent. |

Event stream `<stem>.notes`, events with duration. A note ends where the
voice stops, where the pitch settles on another semitone for 45 ms, or where
the stem is struck again (an onset of strength 0.3 or more). Notes shorter
than 55 ms are dropped.

| Attribute | Meaning |
| --- | --- |
| `pitch` | MIDI note, rounded to the semitone. |
| `velocity` | 0–1 from the loudest frame of the note, over the 30 dB below the loud passages of the stem. |
| `confidence` | Mean voicing probability. |
| `weight`, `pulse` | Metrical weight and position in the bar of the note start. |

A chordal stem (`other`, `instruments`) has no notes yet. On a stem that is
not monophonic the tracker follows the strongest voice and the notes are a
texture, not a transcription.

## Structure

Needs a metre map; everything here lies on bar lines. Each bar is described
by its timbre, harmony, loudness, onset density, rhythm (where in the bar
the low, mid and high onsets fall) and, with stems, the loudness of each
stem. Sections start where the bars before a bar line differ from the bars
after it more than each side differs within itself.

| Stream | Kind | Label | Attributes |
| --- | --- | --- | --- |
| `structure.sections` | segments | Repetition letter: `A`, `B`, … in order of first appearance. Sections with the same letter are the same material. | `cluster` (index of the letter), `occurrence` (1 for the first time the letter appears), `intensity` (rank of the section's loudness among the sections, 0 quietest to 1 loudest), `level` (the same on a dB scale, 0–1), `loudness` (LUFS), `bars`, `bar` (number of its first bar) |
| `structure.roles` | segments | `intro`, `main`, `peak`, `break`, `build`, `outro` | |
| `structure.phrases` | segments | | `index` in the section (0 first), `bars`, `loudness`, `peak` |
| `structure.drops` | point events | | `strength` 0–1, `bar` |
| `structure.builds` | segments | | `strength` 0–1, `bars` |

Sections are at least 4 bars long. A change of metre or tempo starts a
section. A section longer than 32 bars is split at its clearest bar line.

Roles come from loudness and place only: `intro` and `outro` are a first or
last section well below the loudest; `peak` is the loudest tier; `break` a
quiet section inside the track; `build` a short rising section that leads
into a louder one; `main` the rest. The option `labels` of
`structure.novelty` renames them: `song` gives verse, chorus and bridge for
main, peak and break; `electronic` gives drop and breakdown for peak and
break. They are a rough guide; the letters are the dependable part.

Phrases divide each section from its start: eight bars when the section is
at least 16 bars and divides evenly, otherwise four, with a short remainder
at the end.

A drop is a bar line where the low end comes in: the level below 250 Hz over
the next two bars is at least 6 dB above that of the two bars before, and
the mix at least 2 dB. A build is the stretch of 2 to 16 bars before a drop
over which brightness and onset density rise the most while the low end
stays below where it lands.

Stream `structure.position`, one frame per hop:

| Signal | Meaning |
| --- | --- |
| `phrase.position` | Phrases since the start, rising by exactly 1 over each phrase. |
| `section.position` | The same for sections. |

`"1 phrase"` and `"1 section"` are valid durations wherever a musical
duration is.

`structure.novelty` (one frame per 16 hops, constant around each bar line):
how much the music changes at the nearest bar line, 0–1, where 0.5 is the
level at which a bar line starts a section.

Descriptor metadata `structure`: `form` (the letters in order), `sections`,
`phrases`, `drops`, `builds`, `source`.

## Harmony

Harmony is read from a chromagram: the energy of each of the twelve pitch
classes, from the peaks of a long-window spectrum between 55 Hz and 2 kHz
(window about 0.35 s), tuned to the track. With stems, the drum stem is left
out. Keys come from correlation with the Krumhansl key profiles, chords from
the 24 major and minor triads, each smoothed so that a single odd beat or
bar does not change it.

The metadata entry `harmony` has the key of the whole track (`key`, `tonic`
0–11 with C = 0, `mode`), the next best guess (`alternative`) and how far
ahead the key is of it (`keyConfidence`, a difference of correlations),
`tuning` in fractions of a semitone, the mean `clarity`, and the number of
keys and chords. Whether a key is major or minor is often a close call
(relative and parallel keys share most of their notes): look at
`keyConfidence`, and set the key in the [corrections](Corrections.md) file
when you know it.

Stream `harmony.chroma`, one frame per hop: 12 values, C first, each frame
scaled so that its strongest pitch class is 1. Zero in silence. *Live: yes.*

Stream `harmony.state`:

| Signal | Range | Step | Meaning |
| --- | --- | --- | --- |
| `harmony.fifths` | 0–1 turns, wraps | frame | Where the sounding notes sit on the circle of fifths (C = 0, G = 1/12, D = 2/12 … F = 11/12): the angle of their centre. Moves a little with each chord, a lot with a change of key. Interpolation `wrap`. Holds its value in silence. |
| `harmony.clarity` | 0–1 | beat | How much better the best triad fits than no pitch structure at all. Low on noise, clusters, dense distortion and unpitched passages; chords, keys and tension mean little there. |
| `harmony.majorness` | −1–1 | beat | Major (positive) against minor (negative): the difference between the best major and the best minor key correlation over five beats. |
| `harmony.tension` | 0–1 | beat | 0.6 × the share of the energy on notes foreign to the local key (full at 40 %) + 0.4 × the distance of the chord from the key on the circle of fifths. 0 on the chords of the key, high on foreign chords and on atonal material. |
| `harmony.rate` | changes/bar | bar | Chord changes in the bar: the harmonic rhythm. |

Event stream `harmony.key`, segments that cover the track: the local key.
For each bar the eight bars on each side are considered, and the key of the
whole track is preferred when it fits nearly as well. Label = the key
(`C major`, `F# minor`).

| Attribute | Meaning |
| --- | --- |
| `tonic` | 0–11, C = 0. |
| `major` | 1 major, 0 minor. |
| `fifths` | Place on the circle of fifths in turns; a minor key sits with its relative major. |
| `confidence` | Mean correlation with the key profile over the segment. |

Event stream `harmony.chords`, segments that cover the track, a chord
decision per beat. Label = the chord (`C`, `F#m`, `N` for no chord).

| Attribute | Meaning |
| --- | --- |
| `root` | 0–11, C = 0; −1 for no chord. |
| `major` | 1 major, 0 minor; −1 for no chord. |
| `bass` | Pitch class of the bass under the chord: from the pitch of the bass stem where there is one, else the strongest class below 260 Hz, which is rough. −1 if unknown. |
| `fifths` | Place of the chord on the circle of fifths in turns. |
| `confidence` | Mean clarity over the chord. |

Only triads are named: a seventh or a suspended chord gets the nearest
triad, and a power chord, which fits major and minor alike, takes the one
that belongs to the key. The start of each segment is a chord change, so
envelopes and "time since" work on it as on any event.

Where no pulse was found (there is no metre map) the beat is taken as half a
second and the bar as two seconds.

## Direction

Detections that need the whole track. None of them is smoothed or shaped.

Event stream `director.accents`: every onset of the mix (channel `full`),
ranked over the track.

| Attribute | Meaning |
| --- | --- |
| `level` | 0 to 5. Level 5 is a handful per track (one per 30 s, at least 4); level 4 the next 3 % of the onsets, level 3 the next 10 %, level 2 the next 25 %, level 1 the next 30 %. |
| `score` | What the rank is made from: onset strength × (1 + half the metrical weight), plus 1 on the start of a section, 1 on a drop and 0.5 on the start of a phrase. |
| `strength`, `weight`, `pulse` | As for onsets. |

Filter by level to choose how often something happens: `min_level = 4` in a
recipe, or the same test in a reader.

Event stream `director.climaxes`: up to three bar lines where the four bars
that follow are louder than the eight before by the most (at least 3 dB).
`rank` (1 = the largest), `rise` (dB).

`director.tension` (one frame per hop, 0–1): the mean of brightness and
roughness, each normalised between its 1st and 99th percentile over the
sounding part of the track, and of `harmony.tension`. The metadata entry
`director` lists the parts used under `tension`.

## Mood and timbre

Slow signals (one frame per 16 hops) that describe a passage, not a moment.
Each looks at a window of some seconds around its frame, declared in the
descriptor, and each is a proxy or a model's reading: useful to steer a
scene, not a measurement.

Stream `mood.affect`, window 8 s:

| Signal | Range | Meaning |
| --- | --- | --- |
| `mood.arousal` | −1–1 | Energy of the passage: 0.4 × loudness (0 at 24 dB under the loud passages of the track, 1 at their level) + 0.25 × onset density (1 at 8 onsets per second) + 0.15 × brightness (centroid from 500 Hz to 4 kHz, logarithmic) + 0.2 × tempo (60 to 180 beats per minute), rescaled to −1–1. −1 in silence. |
| `mood.valence` | −1–1 | Experimental. Positive against negative: 0.45 × majorness (weighted by harmonic clarity) + 0.25 × consonance (1 − harmonic tension) + 0.15 × brightness + 0.15 × tempo, rescaled to −1–1. Mode and consonance are weak evidence of how music feels; use `harmony.majorness` or `harmony.tension` directly if one of them is what you mean. |

A part that is missing (no metre map: no tempo) is left out and the other
weights keep their ratios. The metadata entry `mood` lists the parts and
weights used, and the mean of each signal over the track.

Stream `timbre.position`, window 4 s: a 3-D position in the unit cube. The
24-band spectrum of each passage, with its level taken out, is reduced to
the three directions in which the timbre of this track varies most.
Passages that sound alike sit together, and the position returns to the
same place when the music does. Each axis is scaled to fill 0–1, with the
mean of the track in the middle; the axes are different for each track and
have no names. The metadata entry `timbre` has the share of the variance on
each axis (`explained`) and its `reach` in dB: `(position − 0.5) × 2 ×
reach` gives back true distances. Holds its value in silence.

### Semantic axes and tags

In the `full` profile, with the `semantic` extra installed. A text-audio
model (CLAP) places ten seconds of audio and a line of text in one space.

Stream `mood.axes`, one frame per 2 s, window 10 s: one signal
`mood.axis.<name>` (−1–1) per axis. An axis is a pair of descriptions; the
value is `tanh(4 × (similarity to the second − similarity to the first))`.
The built-in axes are `calm_aggressive`, `dark_bright`, `organic_synthetic`
and `sparse_dense`. Your own, in `sonosthesia.toml` or in the corrections
file of a track, replace them:

```toml
[axes]
intimate_vast = ["a small, dry, intimate room", "a vast, reverberant space"]
```

Where the middle of an axis falls depends on the wording, so compare
passages on an axis and not axes with each other. The metadata entry
`semantic` has the mean of each axis over the track.

Stream `semantic.position`: as `timbre.position`, from the embeddings of
the model in place of the spectrum, so that it also follows what is played
and not only how it sounds.

The metadata entry `semantic` also has `tags`: for each group (`genre`,
`mood`, `instrument`) the three best of a list of words, with shares that
sum to 1 over the list. A `[tags]` table replaces a list (`genre =
["gabber", "breakcore"]`), adds a group, or switches one off (`mood = []`).
The tags are the guess of a general model.

The embeddings are kept in the cache, so changing axes or tags is quick.

## Lyrics

Event streams `vocals.lines` and `vocals.words`: segments whose label is
the text. Lines have `index` and `words` (the number of timed words), words
have `line` and `index` (their place in the line). The metadata entry
`lyrics` has the `source` and the whole `text`.

From a lyrics file with times, `<Track>.lrc` beside the audio (or the file
named in the [corrections](Corrections.md) file), in any profile but
`fast`:

```
[00:12.00]Silver rivers running
[00:15.50]<00:15.50>under <00:15.90>the <00:16.10>frozen <00:16.60>city
```

A line lasts until the next (10 s at most); a time with no text ends the
line before it. Words are written for lines that time them, as in the
second line above.

Otherwise, in the `full` profile with the `lyrics` extra installed, from
speech recognition (Whisper) on a vocal stem (a stem with `voc`, `vox` or
`sing` in its name). Words are trimmed to where the stem sounds, and words
placed where it is silent are dropped; a new line starts after the end of a
sentence, a pause of 0.7 s, or 12 words. Recognition of singing makes
mistakes, more so with the small default model: treat the result as a
draft, and prefer a lyrics file when the words matter.

## Cues

Event stream `cues`: the `[[cue]]` entries of the corrections file, label =
the cue name. See [Corrections](Corrections.md).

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
