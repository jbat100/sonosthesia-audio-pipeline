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
`"1/2 beat"`, `"2 bars"`, `"3 pulses"`. Musical durations follow the tempo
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
| `min_level`, `min_weight` | keep events at or above this attribute value | none |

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

Stem loudness responses share the range of the mix response, so they compare.
