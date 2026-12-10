# Exporting a subset

Part of the [XAS viewer specification](README.md). Choosing some of the
signals of a file and writing them to a second, lighter XAS file.

A file from the `standard` profile holds about fifty streams. A piece
that reads it in an engine uses a handful. The viewer is where the
analysis is looked at, so it is where what is needed gets chosen: the
user ticks signals and the viewer writes a file that holds those and
nothing else, for the engine to load in place of the full one.

This is the one thing a viewer writes. It never changes the file on
view.

Words: the **source** is the file on view; the **selection** is what is
chosen; the **subset** is the file written. The bytes of a file are
those of [schemas/xas2.md](../../schemas/xas2.md), which this document
does not repeat.

## 1. What is kept and what is not

- **The unit is the signal** ([data.md](data.md), section 3): a
  component of a continuous stream, or an event stream whole.
- **Nothing is changed.** A kept signal has, in the subset, the stored
  values it had in the source, bit for bit, at the same ticks, with the
  same properties. Any reader gives the same answer from either file.
- **Everything about the track is kept**: its duration, its sample
  rate, the audio it was made from, the analysers that ran and their
  licences, the stems, the metadata.
- **A subset is an ordinary file.** A reader of XAS version 2 opens it
  without knowing it is one. It pairs with the audio as the source does
  ([data.md](data.md), section 1), and can itself be the source of a
  further subset.

Not in this version: making a signal coarser (fewer bits, a lower
rate), keeping only part of the track, or keeping only some channels,
labels or attributes of an event stream. See the open points of the
[README](README.md).

## 2. The selection

### 2.1 As data

A selection is a JSON document, kept in a file so that the same choice
can be applied to every track of a project and again after a file is
rewritten. The suggested extension is `.xsel.json`.

```json
{
  "format": "sonosthesia-xas-selection",
  "version": 1,
  "keep": ["mix.loudness", "drums.hits", "structure.*", "baked.*"],
  "drop": ["*.mfcc"],
  "musicalTime": true,
  "note": "The streams the title sequence uses"
}
```

| Property | Meaning | When absent |
| --- | --- | --- |
| `format` | `sonosthesia-xas-selection`. Anything else is refused | Refused |
| `version` | `1`. A higher number is refused | Refused |
| `keep` | Patterns of the names of signals to keep | Every signal |
| `drop` | Patterns of the names of signals to leave out | None |
| `musicalTime` | Whether the signals of section 2.3 are kept as well | `true` |
| `note` | Text for people | |

- A pattern is that of [pages.md](pages.md), section 2, without
  `<stem>`: a name, or a shell pattern with `*`, `?` or `[…]`, with
  regard to case, `*` matching full stops too.
- Names are those of **signals**: `mix.loudness`, not the stream
  `mix.features` that holds it.
- Other properties are ignored.
- Refusals: `<name>: not a selection file` and `<name>: this selection
  is version <v>; this viewer reads version 1`.

A selection names no file. It is resolved against whichever file it is
applied to.

### 2.2 Resolving

Against a file, in this order:

1. The signals matching at least one pattern of `keep`, or all of them
   when there is no `keep`.
2. With `musicalTime`, the signals of section 2.3 that the file has.
3. Less the signals matching a pattern of `drop`. **`drop` wins** over
   both of the above.

The result is the kept signals in the order of the file, and the list
of patterns of `keep` and `drop` that matched nothing.

A selection that keeps nothing cannot be exported: `Nothing is
selected.`

### 2.3 Musical time

A reader turns a duration in beats or bars into seconds with the
position signals of the file, and a viewer shows the bar and the beat
from the bar, beat and pulse streams. A piece that asks for "half a
beat before each kick" needs `beat.position` without ever naming it.
So these are kept by default, whatever `keep` says:

```text
bar.bars       beat.beats      pulse.pulses      pulse.tempo       beat.tempo
pulse.position beat.position   bar.position      phrase.position   section.position
```

They are small. `"musicalTime": false` leaves the choice to `keep`
alone.

### 2.4 Notes

Resolving also says what the choice costs. A note stops nothing.

| When | Note |
| --- | --- |
| A pattern matched nothing | `<pattern> matches no signal of this file.` |
| A baked signal is kept and a signal named in its recipe is not | `<name> is kept without <sources>, which it was made from.` |
| The file has position signals of section 2.3 that are not kept | `Not kept: <names>. A reader cannot use durations in those units.` |
| The file has `mix.peak` and it is not kept | `mix.peak is not kept: a viewer cannot check that the audio lines up with this file.` |

The signals named in a recipe are every name found in its `source`, `a`
and `b`, each of which may be a name or again a recipe. A baked signal
is complete without them ([schemas/xas2.md](../../schemas/xas2.md),
section 7): the note is for whoever meant to compute the response
again with other parameters.

## 3. The file written

### 3.1 Streams

- An event stream is kept when it is selected. Its chunks are copied
  as they are: header, payload and padding.
- A continuous stream is kept when at least one of its components is.
  - With every component kept, its chunks are copied as they are.
  - Otherwise each chunk is written again with the same `recordCount`,
    `firstTick` and `lastTick`. Its payload is, for each frame in
    order, the bytes of the kept components in the order of the
    descriptor. `payloadSize` and `payloadCrc32` are those of the new
    payload.
- **Ids are kept.** A stream has in the subset the `id` it had in the
  source, so the ids of a subset have gaps. A reader must not take ids
  to be consecutive.
- Chunks are written in the order they have in the source.

### 3.2 The descriptor

The descriptor of the source, with these changes and no other:

| Property | In the subset |
| --- | --- |
| `streams` | The kept streams, in order. A continuous stream has its kept `components` only, and `frameSize` is their sum |
| `baked` | The names it had that are still in the file |
| `subset` | Added: below |
| Everything else, properties this document does not know included | As in the source |

```json
"subset": {
  "of": {"file": "Track.xas", "fileSize": 1909760, "descriptorCrc32": "9f3a01c2",
         "streams": 47, "signals": 213},
  "kept": {"streams": 9, "signals": 14},
  "selection": {"keep": ["…"], "drop": [], "musicalTime": true},
  "tool": {"name": "<the program that wrote the subset>", "version": "<its version>"}
}
```

- `of` describes the full analysis: the name of the file, its size in
  bytes, the `descriptorCrc32` of its header as eight hexadecimal
  digits in lower case, and what it held. **When the source is itself a
  subset, `of` is copied from it**, so that it always names the file
  the pipeline wrote.
- `selection` is the selection that was applied to the source, without
  `format`, `version` and `note`.
- `tool` at the top of the descriptor stays that of the pipeline: it
  made the values.
- Nothing in the descriptor says when the subset was written. The same
  source and selection give the same file from the same program.

**Numbers** are written so that each reads back as the same 64-bit
value it had. White space and the order of properties are free: two
implementations need not write the same bytes for a descriptor, only
the same JSON.

### 3.3 Layout

The header, the padding, the index and the checksums are those of any
file ([schemas/xas2.md](../../schemas/xas2.md), section 2).
`ticksPerSecond` and `durationTicks` are those of the source, and both
flags are set.

The file is written so that a reader never sees half of it: on the
desktop, under another name in the folder of the target and renamed
when complete.

### 3.4 Size

Before writing, the size is known but for the descriptor:

```text
size = 64 + pad8(descriptor bytes)
     + sum over the chunks written of (48 + pad8(payloadSize))
     + 32 + 48 * (chunks written)
```

where `pad8` rounds up to a multiple of 8, and the payload of a
rewritten chunk is `recordCount` times the new `frameSize`. A viewer
shows this figure while the selection is being made, taking the
descriptor of the source for the size of the new one, and the true
size once the file is written.

## 4. In the window

### 4.1 The export panel

*File > Export subset…* (Ctrl+E) opens a panel over the window. It is
offered when an XAS file is on view. Playback goes on behind it.

- **A tree of the file**, as that of the "All" page
  ([pages.md](pages.md), section 6): a node per stream, a continuous
  stream holding its components. Each line has a tick box, the name,
  the kind, and the size it takes in the file: for a stream the stored
  size of its chunks, for a component its frames times its width. A box
  above the tree filters the lines by a pattern of section 2.1.
- **Buttons**: *All*, *None*, *As ticked on the "All" page*, *The
  signals of this page* (those the page on view draws, stems chosen
  included), *Load a selection…*, *Save the selection…*.
- **Keep musical time**, ticked by default. While it is ticked the
  signals of section 2.3 are shown ticked and cannot be unticked.
- **The total**: `<n> of <m> signals, <size> of <size> KiB (<p>%)`.
- **The notes** of section 2.4, each begun with `⚠`.
- *Export…* and *Close*.

The ticks are the selection. *Save the selection…* writes them as a
`keep` list of names in the order of the file, with no `drop`, and
`musicalTime` as ticked. *Load a selection…* resolves a file of
section 2.1 against the track and sets the ticks; patterns that
matched nothing are among the notes.

### 4.2 Exporting

*Export…* asks where to write. The name offered is `<name of the
source without its extension>.subset.xas`, in the folder of the source.

- The source itself is refused as the target: `The export would
  overwrite the file on view. Choose another name.`
- The file is written off the thread that draws, from the bytes of the
  source, which is read again for this. When the source has changed on
  disk since it was loaded, the reload of [data.md](data.md), section
  5, is done first: what is exported is what is shown.
- The status bar then says `Exported <name>: <n> signals, <size> KiB
  (<p>% of <source>)`, or `Could not write <name>: <reason>`.
- The track on view does not change. The subset is opened like any
  other file when the user wants to look at it.

### 4.3 Exporting again

*File > Export again* (Ctrl+Shift+E) writes the same target with the
same selection, without the panel. It is there for the loop of
[data.md](data.md), section 5: bake, look, export.

- What is remembered is the selection as data, not the ticks: after a
  reload it is resolved again, so a pattern such as `baked.*` takes in
  a response baked since.
- The selection and the target are kept for as long as the track is on
  view, reloads included, and not between runs.
- It is not offered before a first export.

### 4.4 A subset on view

A file whose descriptor has `subset` is shown like any file. The
summary says what it is ([data.md](data.md), section 10), and pages
whose streams it lacks are not listed, as for any file without them.

## 5. Hosts

| Subject | Desktop | Browser |
| --- | --- | --- |
| Where the subset goes | A save dialog | A save dialog where the browser has one; otherwise a download under the name offered |
| The selection file | Open and save dialogs | The same means as for the subset |
| The check against overwriting the source | By path | By name, when the target is in the folder that was granted; the browser's own dialog warns otherwise |

## 6. What an implementation is tested on

C15 of [conformance.md](conformance.md): a selection applied to the
conformance file must give the streams, the descriptor and the chunks,
byte for byte, that the reference gives.
