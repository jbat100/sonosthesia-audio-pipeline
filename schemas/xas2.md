# XAS version 2

Sonosthesia Streaming Audio Analysis format, version 2. File extension `.xas`.

This document specifies the bytes of a file and what a reader must compute
from them. The Python reference is `pipeline/sonosthesia_audio_pipeline/xas.py`
(container), `ops.py` (reader operations) and `reader.py` (a whole reader).
The signals a file can carry are listed in [docs/Signals.md](../docs/Signals.md);
the format itself does not know them.

Version 1 is specified in [xas1.md](xas1.md). The two versions share the
container. Version 2 differs in three ways:

1. A file holds any number of streams. The descriptor declares them.
2. Continuous streams have one codec per component (`float32`, `uint16` or
   `uint8`) and components may be vectors.
3. Event streams have one general record layout, used for point events and for
   segments.

A version 1 reader must reject a version 2 file (magic and major version
differ) and the reverse.

## 1. Conventions

All integers and floats are little-endian. Structures have no padding other
than what this document states.

Time is in unsigned 64-bit **ticks**. `ticksPerSecond` in the file header
equals the sample rate of the analysed audio, so `seconds = tick / ticksPerSecond`.
Tick 0 is the first sample of the audio that was analysed.

CRC is CRC-32C: reflected Castagnoli polynomial `0x82F63B78`, initial value
`0xFFFFFFFF`, final XOR `0xFFFFFFFF`. The check value of the ASCII string
`123456789` is `0xE3069283`.

## 2. File layout

```text
+--------------------------+
| File header, 64 bytes    |
| UTF-8 JSON descriptor    |
| zero padding to 8 bytes  |
| Chunk, padding           |   chunks of all streams, in order of firstTick
| Chunk, padding           |
| ...                      |
| Index                    |
+--------------------------+
```

Chunks of different streams are interleaved in order of `firstTick` (ties in
order of stream id). A reader playing forward therefore reads forward.

### 2.1 File header (64 bytes)

| Offset | Size | Type | Field | Value |
| ---: | ---: | --- | --- | --- |
| 0 | 4 | bytes | `magic` | ASCII `XAS2` |
| 4 | 2 | `uint16` | `majorVersion` | `2` |
| 6 | 2 | `uint16` | `minorVersion` | `0` |
| 8 | 2 | `uint16` | `headerSize` | `64` |
| 10 | 2 | `uint16` | `flags` | bit 0 `HAS_INDEX`, bit 1 `FINALIZED`, others zero |
| 12 | 4 | `uint32` | `ticksPerSecond` | audio sample rate |
| 16 | 8 | `uint64` | `durationTicks` | length of the analysed audio |
| 24 | 4 | `uint32` | `descriptorOffset` | `64` |
| 28 | 4 | `uint32` | `descriptorSize` | bytes of JSON |
| 32 | 8 | `uint64` | `indexOffset` | absolute offset of the index |
| 40 | 4 | `uint32` | `chunkCount` | number of chunks |
| 44 | 4 | `uint32` | `reserved` | zero |
| 48 | 8 | `uint64` | `fileSize` | size of the whole file |
| 56 | 4 | `uint32` | `descriptorCrc32` | CRC-32C of the descriptor bytes |
| 60 | 4 | `uint32` | `headerCrc32` | CRC-32C of bytes 0 to 59 |

The pipeline writes finalized files only: both flags are set.

### 2.2 Chunk (48-byte header, payload, zero padding to 8 bytes)

| Offset | Size | Type | Field | Value |
| ---: | ---: | --- | --- | --- |
| 0 | 4 | bytes | `magic` | ASCII `XASK` |
| 4 | 1 | `uint8` | `kind` | `1` continuous, `2` event |
| 5 | 1 | `uint8` | `codec` | `1` for `frame-v2`, `2` for `record-v2` |
| 6 | 2 | `uint16` | `flags` | zero |
| 8 | 4 | `uint32` | `streamId` | `id` of the stream in the descriptor |
| 12 | 2 | `uint16` | `headerSize` | `48` |
| 14 | 2 | `uint16` | `reserved0` | zero |
| 16 | 4 | `uint32` | `payloadSize` | payload bytes, without padding |
| 20 | 4 | `uint32` | `recordCount` | frames or records in the payload |
| 24 | 4 | `uint32` | `reserved1` | zero |
| 28 | 8 | `uint64` | `firstTick` | tick of the first frame, or start of the first record |
| 36 | 8 | `uint64` | `lastTick` | tick of the last frame, or the latest end of a record |
| 44 | 4 | `uint32` | `payloadCrc32` | CRC-32C of the payload |

`payloadSize` equals `recordCount` times the stream's `frameSize` or
`recordSize`. The pipeline aims for payloads of 32 KiB.

### 2.3 Index

At `indexOffset`: a 32-byte header followed by `chunkCount` 48-byte entries
in file order.

| Offset | Size | Type | Field | Value |
| ---: | ---: | --- | --- | --- |
| 0 | 4 | bytes | `magic` | ASCII `XASI` |
| 4 | 2 | `uint16` | `majorVersion` | `2` |
| 6 | 2 | `uint16` | `headerSize` | `32` |
| 8 | 2 | `uint16` | `entrySize` | `48` |
| 10 | 2 | `uint16` | `flags` | zero |
| 12 | 4 | `uint32` | `entryCount` | equals `chunkCount` |
| 16 | 8 | `uint64` | `firstEntryOffset` | `indexOffset + 32` |
| 24 | 4 | `uint32` | `indexCrc32` | CRC-32C of all entries |
| 28 | 4 | `uint32` | `reserved` | zero |

| Offset | Size | Type | Field |
| ---: | ---: | --- | --- |
| 0 | 1 | `uint8` | `kind` |
| 1 | 1 | `uint8` | `codec` |
| 2 | 2 | `uint16` | `flags` |
| 4 | 4 | `uint32` | `streamId` |
| 8 | 8 | `uint64` | `chunkOffset` (absolute, of the chunk header) |
| 16 | 4 | `uint32` | `storedSize` (header, payload and padding) |
| 20 | 4 | `uint32` | `recordCount` |
| 24 | 8 | `uint64` | `firstTick` |
| 32 | 8 | `uint64` | `lastTick` |
| 40 | 4 | `uint32` | `payloadSize` |
| 44 | 4 | `uint32` | `reserved` |

A reader builds one sorted array of entries per stream. To find the chunk of
a continuous stream at tick `t`, search for the last entry with
`firstTick <= t`. To find the records of an event stream that overlap a
range, take every entry with `firstTick <= rangeEnd` and `lastTick >= rangeStart`.

## 3. Descriptor

A UTF-8 JSON object of at most 1 MiB. Unknown properties must be ignored.

```json
{
  "format": "sonosthesia-streaming-audio-analysis",
  "version": 2,
  "sampleRate": 48000,
  "duration": 186.48,
  "analysisHop": 512,
  "tool": {"name": "sonosthesia_audio_pipeline", "version": "3.0.0"},
  "source": {"file": "track.mp3", "sha256": "…", "start": 0.0, "duration": null},
  "profile": "standard",
  "licenceMode": "commercial",
  "stems": {"mode": "supplied", "names": ["bass", "drums"]},
  "analysers": [
    {"capability": "features", "name": "features.stft", "version": "2",
     "licence": "permissive", "model": null, "params": {}}
  ],
  "metadata": {"integratedLoudness": -9.4},
  "baked": ["baked.energy"],
  "streams": []
}
```

`sampleRate` equals the header's `ticksPerSecond`. `analysers` records what
produced the file, with the licence class of each analyser. `metadata` holds
whole-track facts (scalars, strings, small lists). `baked` lists the names of
the response streams (section 7).

### 3.1 Continuous stream

```json
{
  "id": 1,
  "kind": "continuous",
  "name": "mix.features",
  "encoding": "frame-v2",
  "firstTick": 0,
  "periodTicks": 512,
  "frameSize": 72,
  "source": "estimated",
  "analyser": "features.stft",
  "components": [
    {"name": "mix.loudness", "codec": "float32", "interpolation": "linear",
     "unit": "LUFS", "range": [-26.3, -2.3], "live": "yes"},
    {"name": "bar.phase", "codec": "uint16", "interpolation": "wrap",
     "period": 1.0, "quant": [0.0, 1.0], "range": [0.0, 1.0]},
    {"name": "mix.spectrum", "codec": "uint8", "interpolation": "linear",
     "dimension": 24, "quant": [-80.0, 4.2], "range": [-80.0, 4.2]}
  ]
}
```

A frame is the components in order, each `dimension` values (default 1) of
its codec, with no padding. `frameSize` is the sum. Frame `i` of the stream
is at tick `firstTick + i * periodTicks`. Streams have different periods:
slow signals are stored at a lower rate.

Component properties:

| Property | Meaning |
| --- | --- |
| `name` | Unique in the file. This is what consumers ask for. |
| `codec` | `float32`, `uint16` or `uint8`. |
| `quant` | `[min, max]`, present for integer codecs: `value = min + stored / M * (max - min)`, with `M` 65535 or 255. |
| `interpolation` | `linear`, `step` (hold the earlier frame) or `wrap` (section 6.1). |
| `period` | Wrap period for `wrap`. |
| `dimension` | Number of values per frame; default 1. |
| `unit` | Physical unit, for display. |
| `range` | `[low, high]` for normalisation (section 6.2). |
| `monotonic` | `true` when the value never decreases (positions). |
| `window`, `alignment` | Analysis window in seconds that is inherent to the value, and where it sits. Absent for per-frame values. |
| `live` | Whether the value could be computed from a live input: `yes`, `partly`, `latency` or `no`. |
| `baked`, `recipe` | A baked response and the recipe that made it (section 7). |

### 3.2 Event stream

```json
{
  "id": 7,
  "kind": "event",
  "name": "mix.onsets",
  "encoding": "record-v2",
  "semantics": "point",
  "recordSize": 28,
  "channels": ["full", "low", "mid", "high"],
  "labels": [],
  "attributes": ["strength", "level", "attack", "brightness"],
  "count": 3310,
  "source": "estimated",
  "analyser": "onsets.flux"
}
```

A record is:

| Offset | Size | Type | Field |
| ---: | ---: | --- | --- |
| 0 | 4 | `uint32` | `startDelta`: start tick minus the chunk's `firstTick` |
| 4 | 4 | `uint32` | `duration` in ticks |
| 8 | 2 | `uint16` | `channel`: index into `channels` (0 when the list is empty) |
| 10 | 2 | `uint16` | `label`: index into `labels` (0 when the list is empty) |
| 12 | 4 × n | `float32` | one value per name in `attributes` |

`recordSize` is `12 + 4 * n`. Records are sorted by start within a stream and
across its chunks.

`semantics` is `point` or `segment`. Segments of one channel do not overlap,
so at any time at most one segment per channel is active: a segment stream
answers "what is true now" (the section, the chord, the key). Point events
may overlap; their duration is how long the event sounds.

`source` is `estimated`, `score` or `corrected` for both kinds of stream, or
`baked` for responses.

## 4. Decoding rules

A reader must reject a file whose magic, major version, header size or flags
it does not know, a stream whose `encoding` it does not know, and a chunk
whose header disagrees with its index entry. CRC verification may be skipped
during playback but must be available.

Integer codecs lose precision by design: `uint16` gives 65 535 steps over the
range of values present in the file.

## 5. Reader levels

**Basic.** Sample a component at a time (6.1), normalise it (6.2), list the
events in a time range, find the segment active at a time (6.3). A basic
reader is enough to use every signal in a file, including baked responses.

**Full.** A basic reader plus proximity queries (6.4), windowed sampling
(6.5) and envelopes over events (6.6). A full reader computes responses from
the facts with parameters chosen per binding, so one signal can drive many
targets in different ways.

## 6. Reader operations

Definitions are exact: a baked response must equal what a full reader
computes from the same facts with the same parameters, up to quantisation.

### 6.1 Sample

For time `t` in seconds, `p = clamp((t - start) / period, 0, frames - 1)`,
`i = floor(p)`, `f = p - i`, `a = value[i]`, `b = value[min(i + 1, frames - 1)]`.

- `linear`: `a + (b - a) * f`
- `step`: `a`
- `wrap` with period `w`: `d = ((b - a + w/2) mod w) - w/2`; result `(a + d * f) mod w`

Times outside the stream clamp to its first or last frame.

### 6.2 Normalise

`clamp((value - low) / (high - low), 0, 1)` with the component's `range`.
For measured signals the range is the 1st to 99th percentile of the track.
The components of a stem that have a counterpart in the mix (loudness, peak
level, band levels) take the range of the mix, so stems are comparable with
each other.

### 6.3 Events and segments

- Events in `[t0, t1]`: records with `start <= t1` and `start + duration >= t0`.
- Segment at `t`: the last record of the channel with `start <= t`, if
  `t < start + duration`. `progress = (t - start) / duration`.

### 6.4 Proximity

Over the records of a stream, optionally filtered by channel and label:

- `since_previous(t)`: `t - start` of the last record with `start <= t`.
- `until_next(t)`: `start - t` of the first record with `start > t`.

Both can be asked in seconds or in pulses, beats, bars, phrases or sections:
the difference of the position signal (`pulse.position`, `beat.position`,
`bar.position`, `phrase.position`, `section.position`) between the two
times. When there is no such record the result is the length of the track in
the unit asked.

### 6.5 Windowed sampling

Parameters: `width`, `alignment` (`trailing`, `centred`, `leading`), `shape`
(`box`, `triangular`, `gaussian`), `statistic` (`mean`, `maximum`, `minimum`,
`slope`), `offset`.

The windowed series is defined at each frame `i` of the stream and sampled
linearly between frames. With `n = max(1, round(width / period))`, the window
covers these frame offsets `k`:

- `trailing`: `-(n - 1) … 0`
- `leading`: `0 … n - 1`
- `centred`: `-h … h` with `h = floor(n / 2)`

Frames outside the stream are left out (the window is truncated, and the
weights renormalised). Weights, with `s = max|k| + 1`:

- `box`: `1`
- `triangular`: `1 - |k| / s`
- `gaussian`: `exp(-0.5 * (|k| / σ)²)` with `σ = max(s / 3, 0.5)`

Statistics:

- `mean`: weighted mean.
- `maximum`, `minimum`: over the covered frames; the shape is ignored.
- `slope`: weighted least-squares slope of value against time, in units per
  second; 0 when fewer than two frames are covered.

`offset` (seconds, rounded to whole frames) reads the series later (positive)
or earlier (negative).

A width in pulses, beats or bars is converted to seconds at each frame with
the position signal: the time span that covers that many units before
(`trailing`), after (`leading`) or around (`centred`) the frame.

A trailing window uses the past only, as a live analysis would. Centred and
leading windows use the future, which a file allows: a centred window smooths
without lag, and a leading window rises before the event it anticipates.

### 6.6 Envelopes over events

Each event at time `e` with strength `g` contributes an envelope that starts
at `e - lead`, rises from 0 to `g` over `attack`, holds for `hold` and falls
to 0 over `decay`. Contributions combine by `maximum` (default) or `sum`.
Curves, for `u` from 0 to 1:

| Curve | Rise | Fall |
| --- | --- | --- |
| `linear` | `u` | `1 - u` |
| `ease_in` | `u²` | `1 - u²` |
| `ease_out` | `1 - (1 - u)²` | `(1 - u)²` |
| `ease_in_out` | `u²(3 - 2u)` | `1 - u²(3 - 2u)` |
| `exponential` | `(e^(4u) - 1) / (e⁴ - 1)` | `(e^(-5u) - e⁻⁵) / (1 - e⁻⁵)` |

### 6.7 Rate

Events per second in a window: the number of records with start in
`(t - width, t]` (`trailing`), `(t - width/2, t + width/2]` (`centred`) or
`(t, t + width]` (`leading`), divided by `width`.

### 6.8 Approach

A ramp from 0 to 1 over `length` before each event, with an optional
`release` back to 0 after it: the envelope of 6.6 with `attack = lead =
length`, `hold = 0`, `decay = release`, strength 1 and `maximum`.

### 6.9 Musical durations

A duration in pulses, beats, bars, phrases or sections is converted to
seconds where it is applied, with the position signal `p` of that unit
(`pulse.position`, `beat.position`, `bar.position`, `phrase.position`,
`section.position`; monotonic, sampled linearly). With
`T(x)` the time at which `p` reaches `x` (linear between frames, clamped to
the stream), a duration of `d` units at time `t` is:

- before `t` (attack, lead, approach length, trailing window): `t - T(p(t) - d)`
- after `t` (hold, decay, release, leading window): `T(p(t) + d) - t`
- around `t` (centred window): `T(p(t) + d/2) - T(p(t) - d/2)`

For envelopes the durations are evaluated at the time of each event. A file
without position signals does not support musical durations.

## 7. Baked responses

A file stores facts. Responses (smoothing, envelopes, anticipation ramps) are
the choice of whoever uses the file, and a full reader computes them. As an
option chosen at analysis time, responses are also baked into the file so
that a basic reader can use them.

A baked response is an ordinary continuous stream of one component. Its name
begins with `baked.`, its component has `"baked": true` and a `recipe` object
holding the operation and parameters that made it, and the stream's `source`
is `baked`. Recipes are described in [docs/Recipes.md](../docs/Recipes.md).
Removing every baked stream from a file loses no information.

## 8. Conformance

`sonosthesia-audio conformance -o <folder>` writes two files for testing a
reader:

- `conformance.xas`: a small synthetic file with every codec and
  interpolation, vector components, a stream that starts after tick 0, a
  change of metre and tempo, point and segment streams with channels, labels
  and attributes, and a baked response of every recipe operation. Every
  event lies on a whole tick.
- `conformance.expected.json`: the results of the reference reader for a
  list of queries. Each case has an `op` (`sample`, `normalised`,
  `events_in`, `segment_at`, `since_previous`, `until_next`, `window`,
  `span`, `envelope`, `approach`, `rate`), its arguments, the query times as
  `t` (seconds) or `ticks` (exact: seconds = tick / sample rate), and
  `expected`.

A basic reader passes the `sample`, `normalised`, `events_in` and
`segment_at` cases. A full reader passes all of them, and the responses it
computes from the `recipe` of each baked stream equal the stored stream, up
to the quantisation of the stream and of the recipe's sources.

Both files are the same on every run of one pipeline version; the fixture
records the commit in `metadata.conformance.pipelineCommit`. A copy of the two
files is committed in `fixtures/xas2/`, for readers tested from this
repository ([fixtures/README.md](../fixtures/README.md)).
