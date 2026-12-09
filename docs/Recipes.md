# Baked responses

An XAS file stores facts: loudness per frame, onsets, and so on. How a visual
*responds* to them (how much smoothing, how long an envelope, how early a
ramp starts) is a creative choice. There are two ways to make it:

- **In the consumer.** A full reader applies windows, envelopes and proximity
  queries with parameters set per binding. One signal can drive many targets
  with different responses.
- **At analysis time.** A recipe bakes a response into the file as an ordinary
  signal. Any basic reader can then use it by name.

Both give the same values: recipes are evaluated with the operations that
[the format](../schemas/xas2.md) defines for readers. Baking is opt-in; with
no recipes a file holds facts only.

## Asking for baked responses

```
sonosthesia-audio analyse track.mp3 --responses standard
sonosthesia-audio analyse track.mp3 --recipes my-recipes.toml
```

`--responses standard` bakes a preset. To see and edit it:

```
sonosthesia-audio recipes --preset standard --stems drums,bass > my-recipes.toml
```

Recipes are also read from the project file (`sonosthesia.toml`, for every
track below it) and from the track's corrections file (`<Track>.xan.toml`).
A recipe replaces an earlier one of the same name, so a track can override
one signal of a preset:

```toml
[bake]
preset = "standard"

[[bake.signal]]
name = "baked.energy"
op = "window"
source = "mix.loudness"
width = "8 bars"
alignment = "centred"
```

After editing recipes, `sonosthesia-audio bake track.mp3` rewrites the file
from the cached analysis in about a second.

## Recipes

Every recipe has a `name` (by convention starting with `baked.`) and an `op`.
A recipe whose source does not exist in a track is skipped with a note, so
one list serves every track.

Durations are written as `"120 ms"`, `"8 s"`, or in musical time as
`"1/2 beat"`, `"2 bars"`, `"3 pulses"`, `"1 phrase"`, `"1 section"`. Musical durations follow the tempo
and metre of the track where they are applied, and need a file with a metre
map.

Optional for every recipe: `range = [low, high]` fixes the normalisation
range, `range_from = "<signal>"` takes the range of another signal, `codec`
(`uint16` by default, or `float32`, `uint8`).

### `window`

A windowed statistic of a continuous signal.

| Parameter | Values | Default |
| --- | --- | --- |
| `source` | signal name, or an inline recipe | required |
| `width` | duration | `1 s` |
| `alignment` | `trailing` (past only), `centred` (no lag), `leading` (anticipates) | `trailing` |
| `shape` | `box`, `triangular`, `gaussian` | `box` |
| `statistic` | `mean`, `maximum`, `minimum`, `slope` | `mean` |
| `offset` | seconds; positive reads later | `0` |

A wide mean is stored at a lower frame rate, since it changes slowly.

### `rate`

Events per second in a window.

| Parameter | Values | Default |
| --- | --- | --- |
| `source` | event stream | required |
| `width`, `alignment` | as above | `1 s`, `trailing` |
| `channel`, `label` | keep these channels or labels (a name or a list) | all |
| `min_level`, `min_weight` | keep events whose `level` or `weight` attribute is at least this (accent level, metrical weight) | none |

### `envelope`

One attack, hold and decay per event of a stream. Envelopes are placed with
knowledge of the whole track, so an attack can end exactly on its event.

| Parameter | Values | Default |
| --- | --- | --- |
| `source` | event stream | required |
| `attack`, `hold`, `decay` | durations | `0`, `0`, `200 ms` |
| `lead` | how long before the event the envelope starts; `"attack"` makes the peak land on the event | `0` |
| `attack_curve`, `decay_curve` (or `curve` for both) | `linear`, `ease_in`, `ease_out`, `ease_in_out`, `exponential` | `linear` |
| `scale_by` | an attribute of the events that scales each envelope | none (1) |
| `scale_range` | the attribute values mapped to 0 and 1 | `[0, 1]` |
| `combine` | `maximum` or `sum` where envelopes overlap | `maximum` |
| `channel`, `label`, `min_level`, `min_weight` | as for `rate` | all |

The result is in 0–1 (above 1 with `sum`).

### `approach`

A ramp from 0 to 1 that arrives on each event: anticipation.

| Parameter | Values | Default |
| --- | --- | --- |
| `source` | event or segment stream | required |
| `length` | duration of the ramp | `1 bar` |
| `curve` | as above | `linear` |
| `release`, `release_curve` | fall back to 0 after the event | `0` (drops at once) |
| `channel`, `label`, `min_level`, `min_weight` | as for `rate` | all |

### `proximity`

Distance to the events or segments of a stream.

| Parameter | Values | Default |
| --- | --- | --- |
| `source` | event or segment stream | required |
| `measure` | `since_previous`, `until_next`, `progress` (0 to 1 through the current segment) | `until_next` |
| `unit` | `seconds`, `pulse`, `beat`, `bar` | `seconds` |
| `clamp` | largest value kept | none |
| `channel`, `label`, `min_level`, `min_weight` | as for `rate` | all |

### `difference`, `ratio`

`a - b` and `a / b` of two signals or inline recipes. The crest of the
preset is the difference of a windowed maximum of peak level and a windowed
mean of loudness.

## The `standard` preset

| Signal | Recipe |
| --- | --- |
| `baked.<stem>.loudness.fast` | gaussian mean of loudness, 30 ms, centred |
| `baked.<stem>.loudness.medium` | the same over 250 ms |
| `baked.<stem>.loudness.slow` | the same over 4 s |
| `baked.energy` | gaussian mean of mix loudness, 15 s, centred |
| `baked.mix.onset_density` | onsets per second, 1 s, centred |
| `baked.mix.crest` | peak level over loudness, 250 ms |
| `baked.beat.since_previous`, `baked.bar.since_previous` | seconds since the last beat or bar line |
| `baked.beat.until_next`, `baked.bar.until_next` | seconds to the next one |
| `baked.beat.approach`, `baked.bar.approach` | ramp over one beat or one bar that arrives on the next, `ease_in` |
| `baked.bar.arrive` | envelope that peaks on each bar line: one beat up, one beat down |
| `baked.drums.kick` | envelope on each kick, scaled by velocity, exponential decay over 150 ms |
| `baked.drums.snare` | the same on each snare, 200 ms |
| `baked.section.progress`, `baked.phrase.progress` | 0 to 1 through the current section or phrase |
| `baked.section.until_next` | seconds to the next section |
| `baked.section.approach` | ramp over two bars that arrives on the next section, `ease_in` |
| `baked.section.arrive` | envelope that peaks on each section start: one bar up, one bar down |
| `baked.accent` | envelope on each accent of level 4 or 5, exponential decay over one beat |
| `baked.chord.change` | envelope on each chord change, exponential decay over one beat |
| `baked.harmony.tension` | gaussian mean of harmonic tension, 2 s, centred |

The beat, bar, section, accent and harmony rows need a metre map (not
`--profile fast`), the drum rows a drum stem. Recipes whose source is missing are
skipped.

Stem loudness responses share the range of the mix response, so they compare.
