# The track and its data

Part of the [XAS viewer specification](README.md). What is loaded, in
what order, what is checked, and what the panels show. Drawing is in
[drawing.md](drawing.md); audio in [audio.md](audio.md).

## 1. Pairing

A track is an audio file, an XAS file, or one of each. A viewer is given
one or two files (on the command line, in an open dialog, or dropped).

**Kinds.** A file is an XAS file when its extension is `.xas`, and an
audio file when its extension is one of `.wav`, `.flac`, `.mp3`, `.ogg`,
`.aif`, `.aiff`, `.m4a`. Extensions are compared without regard to case.

**Refusals.** Each is a message, and nothing is loaded:

| Given | Message |
| --- | --- |
| More than two files | `give an audio file, an XAS file, or one of each` |
| Two XAS files | `two XAS files given; the viewer shows one` |
| Two audio files | `two audio files given; the viewer plays one` |
| A file of neither kind | `<name>: neither an XAS file nor a known audio format` |
| A file that does not exist | `not found: <path>` |

**Finding the other side.** With one file given:

- Given the audio `Track.<ext>`, the XAS file is `Track.xas` in the same
  folder. When there is none the audio is shown alone, with the note
  `No Track.xas beside the audio. Open the XAS file of this track.`
- Given the XAS file, the audio is the file its descriptor names
  (`source.file`, its last path component only) in the folder of the XAS
  file. Failing that, a file with the name of the XAS file and an audio
  extension, tried in the order of the list above. When there is none
  the XAS file is shown alone, with the note `The audio <source.file> is
  not beside the XAS file. Open it to hear the track and see its
  waveform.` (`of this file` stands for the name when the descriptor has
  none.)
- When the descriptor cannot be read to find the audio, the pairing goes
  on without it; the reader's error is reported by the load.

**Completing a track.** One file given while the track on view lacks
that kind (audio given and the track has only an XAS file, or the
reverse) completes the track on view: the pair is the new file with the
one already shown. Any other open replaces the track.

In the browser host, "the same folder" means what the user handed over:
see [window.md](window.md), section 9.

## 2. Loading

A load runs off the thread that draws, in this order. Each part is
shown as soon as it is ready:

1. **The XAS file**, without verifying checksums: header, descriptor,
   index, and every stream decoded. The pages are listed and drawn from
   this alone. The file is then closed: a viewer holds no handle on it,
   so that `bake` can rewrite it.
2. **The audio**: decoded ([audio.md](audio.md)), hashed (SHA-256 of
   the file's bytes), and its waveform levels built
   ([derived-data.md](derived-data.md), section 1). Playback becomes
   possible, the navigator takes the waveform, and the checks of
   section 4 are run.
3. **The spectrogram** ([derived-data.md](derived-data.md), section 3).
4. **The checksums** of the XAS file, every one of them, reported as
   the fourth check.

- Every result carries the number of the load it belongs to. A result
  of a load that has since been replaced is dropped.
- While a part is awaited, a lane that needs it says so in its top left
  corner: `decoding the audio…`, `computing the spectrogram…`, or
  `no audio` (or the error) when there is none to wait for.
- A failure of one part stops none of the others. An XAS file the reader
  refuses is reported with the reader's own message, as
  `<file name>: <message>`, and the audio is still shown and played. An
  audio file that cannot be decoded is reported the same way, and the
  XAS side is still shown.
- The status bar shows `Loading…` until the load is done.
- The window title is `<stem of the audio, or of the XAS file> –
  Sonosthesia Audio Viewer`.

The duration of the track is that of the XAS file
(`durationTicks / ticksPerSecond`) when there is one, else that of the
decoded audio. The same holds for the sample rate.

## 3. Signals

A lane draws **signals**. They are listed from the descriptor, in the
order of its `streams`:

- Each component of a continuous stream is a signal, named by the
  component's `name`. Its values are one number per frame, or
  `dimension` numbers per frame. Frame `i` is at
  `(firstTick + i * periodTicks) / ticksPerSecond` seconds.
- Each event stream is a signal, named by the stream's `name`. Its kind
  is `segment` when the stream's `semantics` is `segment`, else `point`.

| Property of a signal | From |
| --- | --- |
| `kind` | `continuous`, `point` or `segment` |
| `stream` | Name of the stream it belongs to |
| `source` | The stream's `source` |
| `badge` | `baked` when the component has `"baked": true`, else the source |
| `dimension`, `interpolation`, `monotonic`, `unit`, `period` | The component's properties, with the defaults 1, `linear`, false, empty and 1.0 |
| `range` | The component's `range`, or `[0, 1]` when it has none |
| `count` | Frames of a continuous signal, records of an event signal |

**Values.** A value that is not a number (NaN) is drawn as 0. Integer
codecs are decoded through `quant` as the format says.

**Stems.** The stems of a file are `stems.names` of the descriptor,
followed by every prefix `P` for which a signal `P.loudness` exists and
which is neither in the list, nor `mix`, nor `baked`. The mix is not a
stem; `mix` is the name used for it where a stem is chosen.

**Tuning.** `metadata.harmony.tuning`, a fraction of a semitone, or 0
when it is absent or not a number.

## 4. Checks

Run when both sides are loaded. Each has a result and a message. A
failed check is shown in the banner ([window.md](window.md), section 5)
and on the Checks tab (section 10), and stops nothing.

| Key | Passes when | Message when it passes | Message when it fails |
| --- | --- | --- | --- |
| `hash` | The SHA-256 of the audio file equals `source.sha256`. Skipped when the descriptor has none | `The audio is the file that was analysed.` | `The analysis was made from another version of this audio.` |
| `rate` | The decoded sample rate equals `sampleRate` | `Sample rate <r> Hz, as analysed.` | `The analysis used another sample rate (<x> Hz, the audio decodes at <r> Hz); the file is shown but times cannot be trusted.` |
| `length` | The decoded length in samples equals `durationTicks` | `<n> samples, as analysed.` | `The audio decodes to a different length here than where it was analysed (<n> samples against <ticks>).` |
| `alignment` | The alignment check of [audio.md](audio.md), section 3, finds an offset of 0. Skipped when it cannot be run | `Sample 0 of the audio is tick 0 of the file.` | See [audio.md](audio.md), section 3.3 |
| `checksums` | Every CRC of the XAS file is right | `Every checksum of the XAS file is right.` | `The XAS file is damaged: <the reader's message>.` |

`alignment` is new in this specification; the Qt viewer does not have
it, because it decodes with the pipeline's own function.

## 5. Reload on change

The loop this serves: edit `<Track>.xan.toml` or the recipes, run
`sonosthesia-audio bake`, look at the result. It can be switched off
(`--no-watch` on the desktop).

**Noticing.** A file has changed when its time of modification or its
size differs from those seen at the last load. A viewer must look at
least once a second, whatever else it listens to: not every system
reports a file rewritten in place.

**Waiting.** The pipeline writes the header last, so a file still being
written is refused by the reader.

| Step | Value |
| --- | --- |
| From the change to the first try | 0.3 s |
| Between tries, while the reader refuses the file | 0.25 s |
| Giving up, counted from the change | 10 s |

After giving up, the status bar says `The file changed and could not be
read again: <the reader's message>` and the track on view stays as it
is.

**What is replaced.** With `old` the file on view and `new` the one just
read:

- When both have a `source.sha256` and the two are equal, **only the XAS
  side** is replaced. Kept: the audio, the waveform levels, the
  spectrogram, the range on view, the playhead, the page, the stem
  chosen on each page, the height attribute chosen on each lane, and the
  ticks of the "All" page (less the streams the new file no longer has).
  Playback is not interrupted. The selection is cleared, the checks are
  run again, and the checksums are verified again.
- Otherwise **everything** is loaded again, keeping the page, the range
  and the position of the playhead.

The status bar then shows `reloaded at <HH:MM:SS>`, local time, until
the next reload.

**By hand.** *Reload* (F5) loads both files again from the start and
keeps the page, the range, the playhead and the ticks.

## 6. Musical time

From `bar.bars`, `beat.beats` and `pulse.pulses`, each used only when
the file has it with at least one record. There is a metre map when
there are bars.

**Position at `t`.** With `e = 1e-6` seconds:

1. `k` is the last bar with `start <= t + e`. With none, there is no
   position (before the first bar line).
2. The bar number is the `number` attribute of bar `k`, rounded, or
   `k + 1` when the stream has no such attribute.
3. With beats: `j` is the last beat with `start <= t + e`, and `first`
   the first beat with `start >= barStart - e`. When `j >= first` the
   beat is `j - first + 1`; otherwise there is no beat.
4. With pulses: counted from `since`, which is the start of beat `j`
   when a beat was found and the start of the bar otherwise. The pulse
   is the number of pulses with `since - e <= start <= t + e`, when that
   is at least 1; otherwise there is no pulse.

The text is the parts that exist, joined with full stops: `12.3.2`,
`12.3` or `12`.

**Tempo at `t`.** The value of `pulse.tempo` sampled at `t` (pulses per
minute), when the file has that signal.

**Clock text.** `mm:ss.mmm`: minutes in at least two digits, seconds in
two digits with three decimals. Negative times show as zero.

Expected values for the conformance file are in
`fixtures/viewer/time.json`.

## 7. The Now panel

What the reader answers at the playhead, refreshed ten times a second.
One row per stream of this list that the file has **as a segment
stream** with at least one record, in this order:

| Row | Stream | Text |
| --- | --- | --- |
| `section` | `structure.sections` | The label |
| `role` | `structure.roles` | The label |
| `phrase` | `structure.phrases` | `<n>  (<progress>%)`, with `n` the `index` attribute plus 1 (the place of the record in the stream plus 1 when there is no such attribute) and the progress as a whole percentage |
| `key` | `harmony.key` | The label |
| `chord` | `harmony.chords` | The label |
| `bar` | `bar.bars` | `<number>  <label>`, the number without decimals; the label alone when there is no `number` attribute |
| `feel` | `beat.feel` | The label |
| `pattern` | `drums.patterns` | The label |
| `line` | `vocals.lines` | The label |

- The record is the segment at `t` over all records of the stream
  (`schemas/xas2.md`, section 6.3). When no segment is active the row is
  shown with an empty text.
- A record without a label text shows the place of the record in the
  stream plus 1.
- A last row `layers` is added when the file has at least one
  **continuous** signal whose name ends in `.active`: the names, without
  `.active`, of those whose value at `t` is at least 0.5, separated by
  commas, or `none`.

## 8. Values under the pointer

The Cursor panel shows the time under the pointer as `<t> s` with three
decimals, then one row per signal of every lane of the page, in the
order of the lanes and their layers:

| Signal | Value column | 0–1 column |
| --- | --- | --- |
| Continuous, one value | The sampled value with four significant digits, then the unit | The normalised value with two decimals |
| Continuous, several values | The first three values with two decimals, separated by commas, then `…` when there are more, then the unit | Empty |
| Segment stream | The label of the segment at `t`, or `#<place + 1>` when it has no label text; empty when none is active | The progress as a whole percentage |
| Point stream | No row | |

A segment stream with more than one channel has a row per channel,
named `<stream> <channel>`. Sampling and normalising are the reader's
(`schemas/xas2.md`, sections 6.1 and 6.2). The panel need not be
refreshed more than 30 times a second.

## 9. The Selection panel

A click in a lane selects a record, or the stream when no record is
under the pointer ([drawing.md](drawing.md), section 9). The panel
shows rows of a name and a value.

**A record** of an event stream:

| Row | Value |
| --- | --- |
| `stream` | Name of the stream |
| `record` | `<place + 1> of <count>` |
| `start` | `<seconds, four decimals> s  (<clock text>)` |
| `tick` | The start in ticks |
| `duration` | `<seconds, four decimals> s`, when it is above 0 |
| `channel` | Name of the channel, when the stream has channels |
| `label` | The label, when the stream has labels |
| One row per attribute | The value with five significant digits |
| `source` | The badge |

**A stream** (and always, for a continuous signal): `stream`, `signal`,
`kind`, `source` (the badge), `analyser`; then

- for a continuous signal: `frames` as `<count>, one every <period in
  ms, two decimals> ms`; each of `unit`, `range`, `codec`,
  `interpolation`, `period`, `dimension`, `monotonic`, `window`,
  `alignment`, `live` that the component has; and, when it has a
  `recipe`, the recipe as indented JSON, one row named `recipe` per
  line, without the outer braces and trailing commas;
- for an event stream: `records` with the count; each of `channels`,
  `labels`, `attributes`, `live` that the stream has, lists joined with
  commas and cut to 200 characters.

## 10. The summary

Shown under the lanes of the overview page, in four tabs. Expected rows
for the conformance file are in `fixtures/viewer/summary.json`.

**File.** Rows of a label and a value:

| Label | Value |
| --- | --- |
| `File` | Name of the XAS file |
| `Format` | `XAS <major>.<minor>` |
| `Duration` | `<seconds, two decimals> s` |
| `Sample rate` | `<rate> Hz` |
| `Streams` | `<streams> in <chunks> chunks, <size of the file in KiB, no decimals> KiB` |
| `Tool` | `<tool.name> <tool.version>` |
| `Profile` | `profile` |
| `Licence mode` | `licenceMode` |
| `Stems` | `<stems.mode>[, <stems.model>]: <names joined with commas>`, when the descriptor has `stems` |
| `Audio analysed` | `<source.file>[ from <start> s][ for <duration> s]`, when it has `source.file`; the part in brackets when a start or a duration is set |
| `Subset` | `<subset.kept.signals> of <subset.of.signals> signals of <subset.of.file>`, when the descriptor has `subset` ([export.md](export.md), section 3.2) |

Then one row per entry of `metadata`. The entries `metre`, `structure`,
`harmony`, `mood`, `semantic`, `lyrics` and `alignment` come first, in
that order, worded as `sonosthesia-audio inspect` words them:

| Entry | Text |
| --- | --- |
| `metre` | `<main> (<source>)  <tempo> pulses/min  <bars> bars  <regions> tempo region(s)`, then two spaces and the list `metres` when it has two or more. No row when `source` is `none` |
| `structure` | `<form> (<source>)  <phrases> phrases  <drops> drop(s)  <builds> build(s)` |
| `harmony` | `<key> (<source>, or <alternative>)  <chords> chord(s)  clarity <clarity, two decimals>  tuning <tuning, signed, two decimals>` |
| `mood` | `arousal <signed, two decimals>`, then `  valence <signed, two decimals>` when present |
| `semantic` | For each axis `<name> <mean, signed, two decimals>`, joined with two spaces; then a line per tag group, `<group>: <tag> <share %>, …` |
| `lyrics` | `<lines> line(s), <words> timed word(s) (<source>)` |
| `alignment` | With `matched`: `<level>  matched <matched %>  residual <residual in ms, one decimal> ms  unaligned spans <list>`. Without: `<level>  <reason>` |

An entry that lacks a field its wording needs, and every other entry, is
shown as its JSON on one line, cut to 400 characters. A text of several
lines takes a row per line, the label on the first only. The last row is
`Read`, with the local time the file was read.

Without an XAS file the tab has `XAS file` (the error, or `none`) and,
with audio, `Audio`, `Duration` and `Sample rate`.

**Analysers.** A row per entry of `analysers`: capability, name,
`v<version>`, licence, model.

**Streams.** A row per stream: name; kind (`continuous`, `point` or
`segment`); content; size (the payload sizes of its chunks, without
their headers and padding, in KiB with
one decimal); source. The content is `<n> component(s), a frame every
<periodTicks> ticks (<period in ms, one decimal> ms)` for a continuous
stream, and `<count> events` or `<count> segments`, then `, channels
<names>` when it has channels, for an event stream.

**Checks.** A row per check of section 4: the key, then `ok: ` or
`FAILED: ` and the message. While there is an XAS file and no audio, a
first row `audio` says why: the error, `being decoded`, or `not loaded`.
The tab is titled `Checks (<n> failed)` when any failed.
