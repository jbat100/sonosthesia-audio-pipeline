# Corrections and scores

Analysis is sometimes wrong, and some things cannot be known from the audio:
whether a bar of seven pulses is 7/8 or 7/4, where bar 1 is, how a section
of changing metres is counted, what a section is called. Two inputs supply that: a corrections file,
written by hand, and a MIDI file of the track.

## The corrections file

`<Track>.xan.toml` beside the audio (or `--corrections file.toml`). Start
from a draft of what the analysis found:

```
sonosthesia-audio corrections Track.mp3
```

```toml
[tempo]
# pulse_bpm = 132.00          # pulses per minute, as found
# first_downbeat = 1.596      # seconds; bar 1 was put here
# scale = 0.5                 # if the pulse was found at double speed
# downbeat_shift = 1          # if bars start one pulse later

[[meter]]
from_bar = 1
pattern = "4/4"

[[meter]]
from_bar = 20
pattern = "5/4"
```

Delete what is right and edit what is wrong, then run `analyse` again. Only
the metre step and what depends on it are recomputed.

### `[tempo]`

| Key | Meaning |
| --- | --- |
| `pulse_bpm` | The pulse rate to look for. The pulse is found at the level nearest to it (half, double, 3:2 of what was tracked). Use it to make the pulse an eighth note for odd metres. |
| `scale` | Multiply the tracked pulse rate: `2` doubles it, `0.5` halves it. |
| `first_downbeat` | A time, in seconds, that is a bar line. |
| `downbeat_shift` | Move every bar line this many pulses later (negative: earlier). |

### `[[meter]]`

The counting from a bar onwards. Bars are numbered from 1.

| Key | Meaning |
| --- | --- |
| `from_bar` | First bar it applies to. It applies until the next entry. |
| `pattern` | One or more time signatures, repeated in order: `"7/8"`, `"7/8 7/8 4/4"`. |
| `grouping` | How the pulses of each bar group into beats: `"2+2+3"`. One per signature of the pattern, separated by spaces. Default: twos with a three last for odd counts, threes for 6, 9 and 12. |

With `[[meter]]` entries the bar lines are fitted to that counting. The
audio may still leave out a bar or play one twice where the evidence is
clear; the descriptor counts such edits.

### `[[anchor]]`

```toml
[[anchor]]
bar = 33
time = 71.482
```

pins the start of a bar to a time (the nearest pulse).

### `[[section]]`

```toml
[[section]]
start_bar = 1
label = "intro"

[[section]]
start_bar = 17
label = "chorus"
```

When the file lists sections, they replace the estimated ones: each starts
at its bar and runs to the next, and the first starts where the track
starts. Sections with the same label are the same material (`occurrence`
counts them). The draft lists the sections as found, with their letters:
move a start, rename, or delete an entry to merge it into the one before.
Phrases, roles and section responses follow.

### `[[cue]]`

```toml
[[cue]]
name = "lights_out"
bar = 49            # or: time = 71.5
```

An event of your own, written to the `cues` stream with the name as its
label. Cues are applied when the file is written, so `bake` is enough after
editing them.

### `[harmony]`

```toml
[harmony]
key = "D minor"     # or "F# major", "Bb minor", "Am"
```

The key of the track, when you know it. It is then the only key (no local
keys are looked for), and chords and harmonic tension are read against it.
The draft shows the key as found and the next best guess.

### `[lyrics]`

```toml
[lyrics]
file = "Track-final.lrc"    # a lyrics file with times; default <Track>.lrc
language = "en"             # for recognition, when it should not be detected
```

See [Signals](Signals.md#lyrics).

### `[axes]` and `[tags]`

```toml
[axes]
intimate_vast = ["a small, dry, intimate room", "a vast, reverberant space"]

[tags]
genre = ["gabber", "breakcore", "ambient"]
```

Semantic axes and tag lists for this track, in place of those of the
project file or the built-in ones ([Signals](Signals.md#semantic-axes-and-tags)).
`full` profile only.

### Other entries

`score = "Track.mid"` names a MIDI file, relative to the audio.
`[bake]` holds recipes for this track ([Recipes](Recipes.md)).

## Checking by ear

```
sonosthesia-audio audition Track.mp3
```

writes `Track.audition.wav`: the track with a quiet click on every pulse, a
louder one on beats and a higher one on bar lines.

## A MIDI file of the track

```
sonosthesia-audio analyse Track.mp3 --score Track.mid
```

needs the `score` extra. The file is used in two ways, independently:

- **For the metre.** Its time signatures, their order and its tempo level
  guide the metre map (source `score-guided`). This needs no notes and no
  agreement in timing: a file exported at another tempo, starting at another
  point, or with a tempo map the recording does not follow still gives the
  counting. Bars the recording leaves out or repeats are bridged.
- **For its notes.** Notes, drum hits, markers and lyrics are aligned to the
  audio and written as `score.*` streams ([Signals](Signals.md#score)), where
  the alignment holds.

`inspect` shows the alignment level reached and the share of notes matched.
`[[meter]]` and `[[anchor]]` entries of the corrections file take precedence
over the score.
