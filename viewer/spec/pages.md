# Pages

Part of the [XAS viewer specification](README.md). A page is a name and
a list of lanes. The pages are data: [pages.json](pages.json) is the
table, and this document says what its fields mean and how the table is
resolved against a file.

A viewer knows no signal by name outside this table and the lists of
[data.md](data.md), sections 6 and 7. A file it has never heard of is
still drawn: every stream can be ticked on the "All" page, with a
renderer chosen from its descriptor.

## 1. The table

```json
{
 "version": 1,
 "pages": [
  {"name": "Signal", "perStem": true, "lanes": [
    {"title": "loudness and peak", "height": 90,
     "layers": [{"pattern": "<stem>.loudness"}, {"pattern": "<stem>.peak"}]},
    {"title": "brightness, spread, rolloff", "height": 220,
     "layers": [{"pattern": "@spectrogram", "options": {"mix_only": true}},
                {"pattern": "<stem>.brightness", "options": {"on_pitch": true}}]}
  ]}
 ]
}
```

| Field | Of | Meaning |
| --- | --- | --- |
| `name` | Page | Shown in the page list |
| `perStem` | Page | The page has a stem selector (section 3) |
| `lanes` | Page | In order, from the top |
| `title` | Lane | Shown in the caption. `<stem>` is replaced |
| `height` | Lane | Pixels of the plot, 80 when absent |
| `layers` | Lane | In order. The first is drawn first |
| `options` | Lane | [drawing.md](drawing.md), section 5 |
| `eachStem` | Lane | A lane per stem of the file (section 3) |
| `split` | Lane | A lane per stream matched by the first layer (section 3) |
| `pattern` | Layer | The streams drawn (section 2), or `@waveform`, or `@spectrogram` |
| `renderer` | Layer | A renderer to use in place of the rule of section 2 |
| `options` | Layer | [drawing.md](drawing.md), section 5 |

Lists in options are JSON arrays: `"filter": ["level", 4.0]`,
`"pitch_range": [33.0, 95.0]`.

The file is generated from the Qt viewer's table
(`fixtures/generate.py pages`) for as long as that viewer is kept.
The web and Rust viewers read the JSON, at build time or at start.

## 2. Patterns and renderers

**Patterns.** `<stem>` in a pattern is replaced by the stem in hand.
A pattern with `*`, `?` or `[…]` matches names as a shell pattern does,
with regard to case, `*` matching any characters including full stops;
the matches are taken in the order of the file. A pattern without them
matches the signal of exactly that name, when the file has it.

**The renderer by rule**, for a signal that the table gives none:

| Signal | Renderer |
| --- | --- |
| Continuous, more than 3 values | `heatmap` |
| Continuous, 2 or 3 values | `trajectory` |
| Continuous, `monotonic` | `position` |
| Continuous, `interpolation` is `step` | `step` |
| Continuous, `interpolation` is `wrap` | `wrap` |
| Any other continuous signal | `curve` |
| Segment stream that reads as text | `text` |
| Any other segment stream | `bands` |
| Point stream with a `pitch` attribute and no labels | `pianoroll` |
| Any other point stream | `markers` |

The continuous rules are tried in the order given. A segment stream
**reads as text** when it has labels and, with `used` the number of
different labels its records use and `count` its records:
`used >= 8`, `2 * used >= count`, and the labels are at least 4
characters long on average. That is lyrics: about one label per record.

`gates` is never chosen by rule; the table asks for it.

## 3. Resolving a page

**A lane** of the table, for a stem:

1. Each layer in turn. A layer with `mix_only` is left out unless the
   stem is `mix`. `@waveform` and `@spectrogram` give a layer each.
   Any other pattern gives a layer per signal matched, with the
   layer's renderer or the one of the rule, and its options.
2. A lane none of whose layers has a signal is left out, unless the
   table gives it audio layers only.
3. A lane with the option `choice` gives the height attribute chosen
   for it ([window.md](window.md), section 4) to its marker layers.
4. Its height is the larger of the table's and the height of its rows
   (section 4).

**Its key** is `<page>/<place of the lane in the table, from 0>`,
followed by `/<stem>` for a lane of `eachStem` and `/<stream>` for a
lane of `split`. The key is what a viewer keeps choices under over a
reload.

- **`eachStem`**: one lane for each stem of the file
  ([data.md](data.md), section 3), in their order, the stem replacing
  `<stem>`. The mix is not one of them.
- **`split`**: one lane for each signal matched by the pattern of the
  first layer, titled with the name of the signal.

**A page:**

- A page that is not `perStem` is resolved for the stem `mix`.
- For a `perStem` page, the stems offered are `mix` and then the stems
  of the file, each kept only when resolving the page for it leaves at
  least one lane with a signal. With none, the page is not listed. The
  stem in hand is the one chosen on that page before, when it is still
  offered, else the first.
- A page is listed when at least one of its lanes has a signal. The
  first page, `Overview`, is always listed.
- A page with a layer that has the option `toggle` shows the tick box
  *Spectrogram under the notes* in its header.

**The pages listed** are those of the table, in order, then `Baked`
when it has lanes, then `All` (section 6). The page on view is kept
when it is still listed, else the first is shown.

**Without an XAS file** there is one page, `Overview`, with a waveform
lane 90 tall and a spectrogram lane 260 tall, and the summary.

Expected pages, lanes, layers, heights and kinds for the conformance
file are in `fixtures/viewer/pages.json`.

## 4. Height of rows

A lane with rows ([drawing.md](drawing.md), section 4.2) is at least
`14 + 22 * R` pixels tall, with `R` the sum over its layers of: twice
the number of marker rows for `markers`; the number of channels, at
least 1, for `bands`, `text` and `gates`. Other layers add nothing, and
a lane without rows has no such minimum.

## 5. Marker rows

How the events of a point stream are spread over rows:

1. With the option `rows` naming an attribute the stream has: a row for
   each different value of the attribute, rounded to a whole number,
   the highest first, named `<attribute> <value>`. An event is in the
   row of its rounded value.
2. Otherwise, with more than 1 and at most 16 labels: a row per label,
   in the order of the labels.
3. Otherwise, with more than one channel: a row per channel.
4. Otherwise one row for every event, named by the stream.

## 6. The generated pages

**Baked.** A lane for each continuous signal that is baked, in the
order of the file: key `Baked/<name>`, titled with the name, at least
70 tall. It draws the response over what it was made from:

- first, the source of its recipe, with the options `fit` and `dim`,
  when the file has that signal, it is not the response itself, and its
  renderer by rule is neither `heatmap` nor `pianoroll`;
- then the response, with `fit` and `strong`.

The source of a recipe is the recipe itself when it is a name;
otherwise the first found by looking, in this order, in its `source`,
`a` and `b`, each of which may again be a name or a recipe.

**All.** A tree of every stream with a tick box each, beside the lanes.
What is ticked is drawn, a lane per signal, in the order of the tree
(the resolving itself keeps the order of the list it is given):
key `All/<name>`, titled with the name, with the renderer by rule and a
height of 110 for a heat map, 240 for a piano roll, 100 for a
trajectory and 70 otherwise (and at least the height of its rows).

- The tree has a node per stream. A continuous stream holds its
  components and shows their number; ticking it ticks them all. An
  event stream is a single line.
- Each line shows the renderer by rule beside the name.
- A tick for a stream the file no longer has is dropped.

## 7. The table as it stands

A summary for the reader; [pages.json](pages.json) is what counts.
`<s>` stands for `<stem>`.

| Page | Lanes |
| --- | --- |
| **Overview** | Waveform; spectrogram; `mix.loudness`; `structure.sections` and `structure.roles`; `bar.bars` labelled with the bar number, under `pulse.tempo`; `harmony.key` and `harmony.chords`; `*.active` as gates; `director.accents` of level 4 and above with `director.climaxes` and `structure.drops`; `vocals.lines` as text; `cues`. The summary below |
| **Signal** (per stem) | `<s>.loudness` and `<s>.peak`; `<s>.band.*`; `<s>.brightness`, `<s>.spread` and `<s>.rolloff` on the pitch axis, over the spectrogram for the mix; `<s>.noisiness`; `<s>.flux`; `<s>.percussiveness`, `<s>.width`, `<s>.roughness`; `<s>.balance` with a line at 0; `<s>.spectrum` |
| **Onsets** (per stem) | Waveform; `<s>.flux`; `<s>.onsets`, with a choice of the height attribute |
| **Time** | Waveform; `pulse.pulses` and `beat.beats` with height from `weight`, and `bar.bars`; `bar.position`, `beat.position`, `pulse.position`; `pulse.tempo`, `beat.tempo`; the three confidences; `tempo.regions`; `beat.feel` |
| **Layers** | For each stem, `<s>.loudness` under `<s>.active` as a step, both fitted; `layers.count`; `layers.changes` |
| **Drums** | Waveform; `drums.hits`; `drums.kick.rate`, `drums.snare.rate`; `drums.blast`; `drums.patterns`; `drums.fills`; `drums.density`, `drums.syncopation` |
| **Pitch** (per stem) | The spectrogram (which can be switched off), `<s>.notes` as a piano roll and `<s>.pitch` where `<s>.voicing` says it is voiced; `<s>.voicing` |
| **Structure** | `structure.sections`; `structure.roles`; `structure.phrases`; `structure.novelty` with a line at 0.5; `structure.builds`, `structure.drops`; `section.position`, `phrase.position` |
| **Harmony** | The spectrogram from MIDI 33 to 95 (55 Hz to 2 kHz); `harmony.chroma`; `harmony.key`; `harmony.chords`; `harmony.fifths`; `harmony.clarity`; `harmony.majorness` with a line at 0; `harmony.tension`; `harmony.rate` |
| **Direction** | `director.accents`, a row per `level`, height from `strength`; `director.climaxes`; `director.tension` |
| **Mood** | `mood.arousal`, `mood.valence`; a lane per `mood.axis.*` with a line at 0; `timbre.position`; `semantic.position` |
| **Lyrics** | `vocals.lines` and `vocals.words` as text; `score.notes` as a piano roll; `score.hits`; `score.markers`; `score.lyrics`; `alignment.confidence` with the unaligned spans of the metadata |
