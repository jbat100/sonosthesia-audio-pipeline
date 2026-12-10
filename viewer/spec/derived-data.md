# Derived data

Part of the [XAS viewer specification](README.md). What a viewer
computes from the audio and from the streams before it draws: the levels
of the waveform, the levels of curves and images, and the spectrogram.

Everything here exists for one reason: **the cost of drawing a frame
must not grow with the length of the track.**

## 1. Waveform levels

Built once, when the audio is decoded, from the two channels played
([audio.md](audio.md), section 1).

- For each sample `n`, `lo[n]` is the lower and `hi[n]` the higher of
  the two channels.
- **Level 0** has a block per 16 samples: the lowest `lo` and the
  highest `hi` of the block. The last block may be short.
- **Level `k`** has a block per 4 blocks of level `k - 1`, so its block
  is `16 * 4^k` samples. The last block may be short.
- A level is the last one when the next would have fewer than 256
  blocks: levels are added while `floor(blocks / 4) >= 256`.

**A view.** To draw samples `first` to `last` on `pixels` pixels:

- The level used is the coarsest whose block is no larger than
  `(last - first) / pixels` samples. When even level 0 is larger, the
  samples themselves are used.
- From a level with blocks of `size`, the blocks are `floor(first /
  size)` up to, not including, `ceil(last / size)`. Block `b` is drawn
  at time `(b + 0.5) * size / rate`.
- From the samples, sample `n` is drawn at `n / rate` with `lo[n]` and
  `hi[n]`.

The waveform is the area between the low and the high values
([drawing.md](drawing.md), section 4.6). The navigator draws the whole
track the same way.

Expected block sizes, block counts and values for a signal made from
integers are in `fixtures/viewer/waveform.json`.

## 2. Levels for curves and images

### 2.1 Images

A heat map, the spectrogram and the colour strips are images with a
column per frame. Each has coarser copies:

- A copy halves the columns of the one before. Copies are made while
  the result has at least 2048 columns.
- A column of a copy is made of a pair of columns: for heat maps and
  the spectrogram the larger value of each cell, so that a short event
  stays visible; for the colour strips (hue, and red-green-blue) the
  first of the pair. An odd last column is kept as it is.
- A view uses the finest copy that puts no more than two columns on a
  pixel.
- Column `c` of the original is centred on `start + c * period`. A
  column of a copy made of `step` original columns, the first of them
  `a`, covers the time from `start + (a - 0.5) * period` for `step *
  period` seconds.

An implementation that draws images on a graphics processor may use the
processor's own means for the same result (a texture per tile, with
coarser levels made by the larger-of-pair rule). Columns must not be
blended with their neighbours when magnified: a frame is drawn as a
rectangle with hard edges.

### 2.2 Curves

A curve of `n` frames drawn on `p` pixels with `n` much larger than `p`
must cost about `p`, not `n`. The Qt viewer leaves this to pyqtgraph
(`peak` downsampling), which works per redraw and is why its centred
follow is slow.

- An implementation should keep, for each continuous signal it draws,
  levels of the lowest and the highest value over blocks of frames, as
  section 1 does for samples.
- When a pixel covers more than two frames, the curve is drawn as the
  span from the lowest to the highest value of that pixel, joined to its
  neighbours. When it covers fewer, the frames are drawn and joined as
  [drawing.md](drawing.md) says for the renderer.
- The breaks of a curve (a wrap, an unvoiced stretch) are kept at every
  level: a block that holds a break is not joined across it.

An implementation that can draw every frame of every lane within the
budget of [performance.md](performance.md) may do that instead, for
tracks up to the length at which it still can.

## 3. The spectrogram

A constant-Q spectrogram of the mono signal ([audio.md](audio.md),
section 1). Its rows are pitches, so a note is a horizontal line at its
own height, and its columns are the analysis frames, so column `c` sits
at the time of frame `c` of every frame-rate stream.

### 3.1 The grid

With `rate` the sample rate, `hop` 512 and `tuning` from the file
([data.md](data.md), section 3):

| Quantity | Value |
| --- | --- |
| Rows per octave | 36, three per semitone |
| Pitch of row 0 | `lowMidi = 24 + tuning - 1/3` in MIDI numbers: a third of a semitone under C1, so that the middle row of each semitone is the pitch the harmony analysis used |
| Frequency of row `k` | `f[k] = 440 * 2^((lowMidi + k/3 - 69) / 12)` Hz |
| Rows | `max(36, min(324, floor(36 * log2(0.45 * rate / f[0]))))`: nine octaves, or as many rows as stay under 0.45 of the sample rate |
| Columns | `1 + floor(samples / hop)` |
| Column `c` | Centred on sample `c * hop` |

A pitch `p` is at row `3 * (p - lowMidi)`. The image covers the pitches
from `lowMidi - 1/6` to `lowMidi + (rows - 1)/3 + 1/6`.

### 3.2 The transform

With `r = 2^(1/36)` and `Q = (r² + 1) / (r² - 1)`, about 51.94:

```text
N[k]   = Q * rate / f[k]                      window length of row k, in samples
h      = floor(N[k] / 2)
w[j]   = 0.5 - 0.5 * cos(2 * pi * j / (2h))   for j = 0 … 2h - 1, then divided by its sum
X[k,c] = sqrt(N[k]) * | sum over m = -h … h-1 of
                        x[c*hop + m] * w[m + h] * exp(-2 * pi * i * f[k] * m / rate) |
```

`x` is 0 outside the audio. A steady sine of amplitude `A` at `f[k]`
gives `X = A * sqrt(N[k]) / 2`.

### 3.3 The values kept

With `peak` the largest `X` of the whole grid:

```text
dB[k,c]    = 20 * log10(max(X[k,c], peak * 10^-4) / peak)        from -80 to 0
value[k,c] = round(255 * (dB[k,c] + 80) / 80)                    8 bits
```

A silent track is all zeros. The image is drawn through the sequential
colour map ([drawing.md](drawing.md), section 2), with the coarser
copies of section 2.1. Five minutes at 48 kHz is about 9 MB.

### 3.4 What an implementation may change

The sum of section 3.2 costs too much as written: the lowest row has a
window of about 1.6 s. An implementation may use any faster method,
such as the usual one of working down an octave at a time (halving the
sample rate and the hop between octaves, and taking the 36 rows of an
octave from one FFT per column), as long as it meets the tolerance.

**Tolerance.** `fixtures/viewer/spectrogram.json` defines a signal of
gated sines and a click, and `spectrogram.u8` holds the grid of this
section for it, computed as written. Of the cells whose reference value
is at least 128 (within 40 dB of the loudest), at least 98% must be
within 8 of the reference (2.5 dB). The weak cells are not held to
anything: they are where methods differ, and they are dark. The Qt
viewer, which uses `librosa.cqt`, has 99.9% within 8 and none further
than 9.

**Two things to know about the picture.** They follow from the
definition and are the same in the Qt viewer:

- A low row answers slowly: its window is long, so a bass note begins
  and ends over about a second.
- A row whose window is shorter than the hop (above about 4.9 kHz at
  48 kHz) does not see the samples between two windows. A click that
  falls between two frames is missing from those rows. This is open
  point 1 of the [README](README.md).
