# Drawing

Part of the [XAS viewer specification](README.md). How a lane is drawn:
the renderers, the vertical axis of each kind of lane, colours, the
ruler, the grid, the playhead and what a click selects. Which lanes a
page has is in [pages.md](pages.md).

Sizes are in logical pixels. They are those of the Qt viewer and are
recommendations; what a size is for is a requirement.

## 1. A lane

```text
+------------+--------------------------------------------------+
|            | caption: title  ■ name (unit)  ■ name   [badges] |  17
+  axis      +--------------------------------------------------+
|  104 wide  | plot, on the range on view                       |  height of the lane
+------------+--------------------------------------------------+
```

- Every lane of a page has the same left axis width, so that the time
  axes line up, and all lanes share the range on view.
- Lanes are stacked with 2 pixels between them. A lane is as tall as
  its height ([pages.md](pages.md), section 4) plus its caption. When
  the page is shorter than the window the lanes grow in proportion to
  their heights; when it is taller the page scrolls vertically.
- Only the lanes of the page on view exist. Nothing is built for the
  other pages.

**The caption** names what the lane draws:

1. The title of the lane, in the main ink.
2. A coloured square and the name of each signal drawn with a colour of
   its own, with its unit in brackets. Left out when the only such
   signal has the name of the lane; its unit is then shown alone.
3. Notes of the renderers (`height: strength`), each once.
4. The badges of the lane's signals in square brackets, each once, in
   the secondary ink: `[estimated, baked]`.

## 2. Colours

One dark surface.

| Name | Value | Used for |
| --- | --- | --- |
| Surface | `#191919` | The window, and the background of a plot |
| Plane | `#0b0b0b` | Behind the lanes, and the background of tables |
| Ink | `#efefef` | Text, the playhead, labels of segments |
| Secondary ink | `#9c9c9c` | Axis labels, captions, badges |
| Axis | `#474747` | Axis lines, ticks, reference lines |
| Warning | `#fbb315` | The banner, the playhead under the pointer, unaligned spans |

**Series.** Eight colours in a fixed order. Index `i` takes colour
`i mod 8`:

```text
#338ced  #e76624  #00a888  #d28e05  #e24d8b  #0aac23  #9887ef  #eb6263
```

A label, a channel and a row take their colour from their index, so
section `B` or the `kick` row has the same colour on every page. Past
the eighth the list starts again, and the name drawn beside the mark
tells them apart.

**Sequential map.** For heat maps and the spectrogram: 256 colours
interpolated linearly between six stops at equal distances, value 0
first:

```text
#191919  #0e3d7e  #1b64be  #338ced  #84b9f3  #cce3fd
```

**Cyclic map.** For a value that wraps: 256 colours, colour `i` having
hue `i / 256`, lightness 0.55 and saturation 0.7 (HLS), so that the two
ends meet.

## 3. Kinds of lane

The vertical axis of a lane follows from its layers. The first rule
that applies gives the kind:

| Kind | When | Vertical axis |
| --- | --- | --- |
| `pitch` | A layer is the spectrogram or a piano roll, or has the option `on_pitch` | MIDI pitch |
| `rows` | A layer is drawn as markers, bands, text or gates | Rows of equal height, the first at the top |
| `heat` | A layer is a heat map | One row per value of the component, the first at the bottom |
| `wave` | Every layer is the waveform | −1 to 1 |
| `value` | Otherwise | The values of the signals, in their unit or from 0 to 1 |

## 4. Renderers

The renderer of a layer is named by the page table or chosen by rule
([pages.md](pages.md), section 2). A value that is not a number is
drawn as 0.

### 4.1 Lines: curve, step, position, wrap, trajectory

For continuous signals. In a lane of kind `value`:

- **Fitted or not.** A layer is *fitted* when it has the option `fit`,
  when every layer of the lane has it, or when the window is in
  normalised mode ([window.md](window.md), section 2). A fitted layer is
  mapped through its own span onto the height of the lane; a layer that
  is not fitted is drawn at its values.
- **The axis.** From 0 to 1 when every layer is fitted. Otherwise from
  the lowest low to the highest high of the spans of the layers that do
  not have `fit`; from `low` to `low + 1` when that is empty or flat.
  The plot shows 6% more at each end. When the lane has a colour strip
  (below), it shows 20% more at the bottom in place of 6%.
- **The span of a signal** is its `range`, except `position` (0 to 1)
  and `wrap` (0 to its `period`).
- **Colour.** The layer's place among the lane's layers that have a
  signal gives its series colour, with a line one pixel wide. The option
  `dim` draws it in the secondary ink at 0.6 opacity; `strong` draws it
  two pixels wide in the first series colour.

| Renderer | Drawn as |
| --- | --- |
| `curve` | A line through the frames |
| `step` | Each value held until the next frame that differs; the last value is held for one period past the last frame. When the `range` is exactly 0 to 1 (a gate), the area under the line is filled at 0.25 opacity, down to the bottom of the span when fitted, else to 0 |
| `position` | The fractional part of the value, a sawtooth from 0 to 1: the phase a consumer would take. The line is broken wherever the phase falls by more than 0.5 from one frame to the next |
| `wrap` | A line through the values, broken wherever two frames differ by more than half the `period`. Under it, a colour strip of the value through the cyclic map |
| `trajectory` | A line per value of the component, value `d` in series colour `d`. When there are three values, a colour strip under them with the normalised values as red, green and blue |

**Colour strips** are drawn in lanes of kind `value`: an image with a
column per frame ([derived-data.md](derived-data.md), section 2.1), from
16% to 4% of the span below the low end of the axis.

**Reference line.** A layer with the option `line` has a dashed
horizontal line in the axis colour at that value, mapped as the layer
is.

**Spans.** A lane with the option `spans: [key, field]` shades each
pair `[t0, t1]` of the list `metadata[key][field]` in the warning
colour at 0.18 opacity, over its whole height.

In a lane of kind `rows`, a continuous layer is drawn fitted over the
whole height of the lane, without strips.

### 4.2 Rows: bands, text, gates, markers

**Rows.** Each layer takes rows, in the order of the layers, the first
row at the top:

| Renderer | Rows |
| --- | --- |
| `markers` | The marker rows of [pages.md](pages.md), section 5 |
| `bands`, `text` | A row per channel when the stream has more than one channel, named by the channel. Otherwise one row, named by the name of the stream after its first full stop |
| `gates` | One row, named by the signal without its last part (`drums.active` gives `drums`) |

The left axis has the name of each row at its middle, cut to 15
characters with an ellipsis.

**Bands and text.** A rectangle per segment, from its start to its end.

- It is inset by 2 pixels at the top and the bottom of its row, and by
  half a pixel on each side so that neighbours are told apart, and is
  never narrower than one pixel.
- **Colour of a band.** With labels in the stream: the series colour of
  the label's index. Without: the series colour of the layer's place in
  the lane, every other segment at 0.7 of the opacity. The opacity is
  0.62, or 0.22 with the option `dim`.
- **Colour in text mode.** `#383838` and `#2c2c2c` in turn.
- **The label** is the label of the segment, or the result of the
  option `label` (section 5). A row whose labels are all empty has none.
- A label is drawn inside its rectangle, in the ink, starting 3 pixels
  from the left edge of the rectangle or of the view, whichever is
  further right: **it stays on view while its segment is**.
- A label needs 12 pixels of visible width, and a row at least as tall
  as the text. A label wider than what is visible, less 6 pixels, is
  left out by `bands`, and cut with an ellipsis by `text`.

**Gates.** A continuous signal drawn as segments: one from each frame
where the value rises to 0.5 or more to the frame where it falls below,
or to one period past the last frame. The colour is the series colour
of the gate's place among the gates of the lane, at 0.62 opacity. No
labels.

**Markers.** A vertical stem per point event, at its start.

- **Filter.** With the option `filter: [attribute, value]`, only the
  events whose attribute is at least the value are drawn.
- **Height.** The attribute that sets the height is the option `height`
  when it names one; none when it is `none`; otherwise the first of
  `strength`, `velocity`, `level` that the stream has. With `v` the
  attribute of an event, `lo` the lowest and `hi` the highest among the
  events drawn, and `lo` taken as 0 when it is not negative:
  `h = 0.15 + 0.85 * clamp((v - lo) / (hi - lo), 0, 1)`. Without an
  attribute, `h = 1`.
- The stem rises from 6% above the bottom of its row by `0.88 * h` of
  the row.
- **Length.** An event with a duration has a horizontal line of that
  length from the top of its stem. A row of more than 6000 events is
  drawn without them.
- **Colour.** The series colour of the label or channel of the row, or
  of the layer's place in the lane for rows of another kind.
- The caption notes the attribute: `height: strength`.

### 4.3 Piano roll

For events with a `pitch` attribute, in a lane of kind `pitch`. A
rectangle per note from its start to its end, 0.84 of a semitone tall,
centred on its pitch rounded to a whole number. The colour is the third
series colour, at an opacity that follows the `velocity` attribute:
`level = clamp(round(3 * velocity), 0, 3)` gives 0.4, 0.6, 0.8 or 1.0.
Without the attribute the opacity is 1.0.

### 4.4 Lanes of kind `pitch`

- **The spectrogram** fills the pitches it covers
  ([derived-data.md](derived-data.md), section 3.1), under everything
  else. A layer with the option `toggle` is left out when *Spectrogram
  under the notes* is off.
- **A continuous layer** is drawn as a line on the pitch axis: a signal
  whose unit is `Hz` is converted, `69 + 12 * log2(hz / 440)`; any other
  is taken as MIDI pitch. The line is broken where the value is 0 or
  less, and, with the option `voiced` naming a signal of the same
  length, where that signal is under 0.5. Colours start at the second
  series colour; a layer with `voiced` is drawn in the ink at 0.9
  opacity.
- **The range shown.** The option `pitch_range` of the lane; failing
  that, 6 semitones either side of the notes of the lane, kept within
  23.5 to 131.5; failing that, 23.5 to 131.5, replaced by the pitches
  the spectrogram covers once it is there.
- **The axis** has a tick at each C, labelled with the note and its
  frequency: `C4  262`.

### 4.5 Heat map

For a component of more than three values. An image with a column per
frame and a row per value, value 0 at the bottom, each cell the
normalised value through the sequential map. The axis names the twelve
pitch classes (`C`, `C#`, … `B`) when there are twelve rows; otherwise
it numbers rows from 1, about six labels in all.

### 4.6 Waveform and spectrogram

The two lanes that come from the audio, both of the mix.

- **Waveform.** The area between the lowest and the highest sample of
  each pixel ([derived-data.md](derived-data.md), section 1), in the
  first series colour at 0.9 opacity, on an axis from −1 to 1 with ticks
  at −1, 0 and 1.
- **Spectrogram.** Section 4.4.

While its data is awaited or missing, the lane says so in its top left
corner ([data.md](data.md), section 2).

## 5. Options

Options of a layer:

| Option | Effect |
| --- | --- |
| `fit` | Section 4.1 |
| `dim`, `strong` | Section 4.1; `dim` also section 4.2 |
| `line` | A reference line at a value (section 4.1) |
| `label` | A pattern for the labels of segments (below) |
| `filter` | `[attribute, value]`: markers at or above the value only |
| `height` | The attribute that sets the height of markers, or `none` |
| `rows` | The attribute that spreads markers over rows ([pages.md](pages.md), section 5) |
| `on_pitch` | A continuous layer drawn on the pitch axis; makes the lane of kind `pitch` |
| `voiced` | The signal that says where a pitch curve is voiced. `<stem>` in it is replaced as in patterns |
| `toggle` | A spectrogram that *Spectrogram under the notes* switches |
| `mix_only` | The layer is present only when the stem chosen is the mix |

Options of a lane:

| Option | Effect |
| --- | --- |
| `pitch_range` | `[low, high]` in MIDI pitch (section 4.4) |
| `spans` | `[key, field]` (section 4.1) |
| `choice` | The header of the page offers a choice of the height attribute of the lane's markers ([window.md](window.md), section 4) |

**Label patterns.** A pattern is text with placeholders in braces. A
placeholder is a name, optionally followed by `:.<digits>f` for a fixed
number of decimals: `{number:.0f}  {label}`, `{tempo:.2f} /min`. The
name `label` stands for the label of the segment; any other name is an
attribute of the record. When a pattern names something the record does
not have, the plain label is used.

## 6. The ruler

Above the lanes, on the same range and with the same left margin, 46
pixels tall. It does not scroll with the lanes.

- **Time.** Ticks at round steps, labelled as minutes and seconds:
  `m:ss` when the ticks are a second or more apart, `m:ss.s` from a
  tenth of a second, `m:ss.sss` below.
- **Bars**, when the file has a metre map: a tick at each bar line on
  view, and the bar number at every `step`-th, where `step` is the
  smallest of 1, 2, 4, 8, … that puts numbered bars at least 38 pixels
  apart. The bars numbered are those with `number mod step = 1 mod
  step`. A numbered bar has a tick of 7 pixels, the others 3.
- A click in the ruler seeks.

## 7. Grid and playhead

**Grid** (*Bar lines*, key B), when the file has a metre map: over every
lane, above its content, a vertical line at each bar in the ink at 0.28
opacity, and at each beat at 0.12. Bar lines are drawn while the bars on
view are at least 4 pixels apart (the median spacing), beat lines while
the beats are at least 9 pixels apart.

**Playhead.** A vertical line one pixel wide in the ink, over the ruler
and every lane, above everything else. Under the pointer it is two
pixels wide in the warning colour, and it can be dragged
([audio.md](audio.md), section 4). Moving it must cost nothing for
what is under it: see [performance.md](performance.md), section 4.

## 8. The navigator

The whole track at all times, 76 pixels tall, with the left margin of
the lanes. Its time axis runs from 2% of the duration before 0 to 2%
after the end.

- **The waveform** of section 4.6, or, with no audio, the normalised
  `mix.loudness` mirrored about the middle, in the first series colour
  at 0.6 opacity.
- **The sections** (`structure.sections`) as bands with their labels
  (section 4.2), in a strip above the waveform taking about a quarter
  of the height.
- **A frame** for the range on view: a region in the ink at 0.10
  opacity (0.16 under the pointer) with edges in the secondary ink.
  Dragging the frame moves the view; dragging an edge zooms it.
- **The playhead**, which cannot be dragged here.
- A click seeks.

## 9. What a click selects

A click in a lane selects, in this order:

1. **A point event** of a marker row: the click is in the row, and the
   event whose start is nearest in time is within 6 pixels.
2. **A segment**: the click is in its row and between its start and its
   end.
3. **A note**: the click is between its start and its end and within
   half a semitone of its pitch.
4. Otherwise **the stream** of the lane: its first signal, or its last
   on the Baked page (the response, not what it was made from).

The selection is shown in the Selection panel ([data.md](data.md),
section 9).

**The records of a lane**, for stepping with the Left and Right keys
([window.md](window.md), section 7), are the starts of every event it
draws: markers after their filter, segments and notes.
