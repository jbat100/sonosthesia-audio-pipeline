# Performance

Part of the [XAS viewer specification](README.md). The Qt viewer does
what the rest of this specification says and is too slow to use
comfortably. This document says how fast a viewer has to be, and how
that is measured.

## 1. Where the Qt viewer stands

Measured on 2026-12-09 on the machine it was built on (Windows 11,
Python 3.14), with a real track of 3.1 minutes at 48 kHz analysed with
the `standard` profile ([docs/Phase2.md](../../docs/Phase2.md), section
13.1):

| What | Qt viewer |
| --- | --- |
| Whole load, cold | About 20 s |
| of which: importing the libraries | 7 to 25 s on the first spectrogram of a process |
| of which: decoding the MP3 and hashing it | About 11 s the first time in a process |
| Waveform levels | 1.2 s |
| Spectrogram, once the libraries are loaded | 2.1 s |
| Reading the XAS file | 0.07 s, and 1.73 s with the checksums |
| A frame with the playhead moving | 3 to 12 ms |
| A frame in centred follow | 20 to 50 ms on the pages of a sector, about 180 ms on the Baked page of 35 lanes |
| A frame while panning or zooming | Not measured. It redraws every curve, as centred follow does |

The cause is not the amount of data: that track has about 17,000 frames
per stream. Each curve is drawn again on the processor, from Python,
whenever the view moves.

## 2. The reference load

Budgets are stated for:

- **The reference track**: 5 minutes at 48 kHz, an MP3, analysed with
  the `standard` profile with stems and the standard baked responses
  (about 50 streams).
- **The long track**: 45 minutes, the longest the viewer loads.
- A window of 1500 by 950 pixels at the scale of the display, on the
  machine in use, with its built-in graphics.

A real track that fits is named in the plan of each implementation and
is not committed to this repository.

## 3. Budgets

Proposed on 2026-12-10 (decision 7 of the [README](README.md)); the
first milestone of each plan measures against them, and they are
confirmed or changed then.

**Frames.** A frame is everything done between two refreshes of the
display: placing the playhead, moving the view, drawing, updating the
text of the transport and the panels.

| # | Measure | Budget |
| --- | --- | --- |
| P1 | Frame time while playing, playhead moving, follow off, on every page | 95th percentile at most 8 ms; no frame over 16 ms |
| P2 | The same in centred follow, on every page, the Baked page included | As P1 |
| P3 | Frame time while the view is dragged or zoomed | As P1 |
| P4 | P1 to P3 on the long track | As P1 |
| P5 | From choosing a page to its first frame | At most 100 ms |
| P6 | Drop-outs of the audio caused by drawing, loading or a reload | None |

**Loading**, for the reference track. Nothing here may block drawing or
input for longer than a frame.

| # | Measure | Budget |
| --- | --- | --- |
| P7 | From start to an empty window (desktop, cold) | At most 1 s |
| P8 | From opening a track to its first page drawn from the XAS file | At most 0.3 s |
| P9 | To the audio decoded, hashed and playable, with its waveform | At most 2 s |
| P10 | To the spectrogram drawn | At most 4 s |
| P11 | To the checksums verified | At most 1 s |
| P12 | From a rewritten file being complete to the new XAS side on view | At most 0.5 s, of which 0.3 s is the wait of [data.md](data.md), section 5 |
| P13 | Memory for the reference track | At most 400 MB |
| P15 | Writing a subset of the reference file ([export.md](export.md)), from *Export* to the file complete | At most 1 s, with no frame over P1 and no drop-out |

**Synchrony.**

| # | Measure | Budget |
| --- | --- | --- |
| P14 | The playhead against the sound, on a click track, with the latency offset at 0 on a wired output | Within 10 ms, checked by ear and by eye |

## 4. Rules that follow

These are requirements. They are what makes the budgets reachable, and
each is where the Qt viewer loses time.

1. **Moving the playhead costs the playhead.** Nothing under it is
   computed again. An implementation that redraws the lanes on every
   frame from data already on the graphics processor meets this, as
   long as it stays within P1.
2. **Moving the view costs what is on view.** The cost of a frame is
   bounded by the pixels and the visible records, not by the length of
   the track ([derived-data.md](derived-data.md)).
3. **Data goes to the graphics processor once.** A change of the view
   changes a transform, not the data. Where the implementation draws on
   the processor, it keeps what it drew and reuses it.
4. **Text is prepared once.** The labels of segments, axes and captions
   are measured and rasterised when they change, not on each frame.
5. **Only the page on view is built**, and a page is built within P5.
6. **Loading is off the thread that draws**, in the order of
   [data.md](data.md), section 2, and each part is shown when ready.
7. **Nothing is allocated per frame in proportion to the content**,
   where the platform collects garbage.
8. **The audio does not wait for the window.** Playback runs on the
   platform's audio thread and shares only single values with the rest.

## 5. Measuring

Every implementation has a **bench mode** (a command-line switch on the
desktop, a parameter of the URL in the browser) that needs no hands:

1. It loads a pair and records the times P8 to P11.
2. On each page listed, and for each stem of a per-stem page, it plays
   for 5 seconds with follow off, then 5 seconds in centred follow, then
   zooms in and out about the middle for 3 seconds without playing.
3. For each of those it records the frame times: the wall time between
   frames, and the time spent in the implementation's own work for the
   frame.
4. It writes one JSON document: the machine, the display, the track,
   the load times, and per page and mode the median, the 95th
   percentile and the largest frame time, with the number of frames.

The results of each implementation are kept in its plan, dated, with the
commit they were measured at. A frame time is not taken from a debug
build, nor with developer tools open.

P6 and P14 are checked by a person, on a click track
(`viewer/python/tests/fixtures.py` makes one; any track with sharp
onsets will do).

## 6. A technique that meets the rules

Not a requirement: one way that both plans start from, written here
once so that the two implementations can be compared.

- **Continuous signals from data kept on the processor.** The frames
  of a signal, and its levels of lowest and highest value
  ([derived-data.md](derived-data.md), section 2.2), are uploaded once:
  as a float texture laid out in rows so that no side exceeds the limit
  of the processor, or as a buffer the shaders can index. A layer is
  drawn as one instance per pixel column. The vertex shader finds the
  frames its column covers. When they are more than two, it reads the
  level that holds them in a few look-ups and makes a rectangle from the
  lowest to the highest value, one pixel thick at least and reaching the
  frame on either side so that columns join. When they are fewer, it
  takes the values at the two edges of the column as the renderer says
  (linearly, as a step, or with a break at a wrap) and joins those. The
  cost is the width of the lane in pixels, whatever the zoom, and a
  change of the view changes a few numbers given to the shader. The
  waveform is the same shader on the levels of its two values. (Doing
  the same in a fragment shader over one rectangle per layer costs the
  area of the lane instead of its width.)
- **Positions as whole numbers.** A time held as a 32-bit float is good
  to a fraction of a millisecond at the end of a long track, which is
  many pixels at the closest zoom. Ticks and frame numbers are given to
  the shaders as integers, the left edge of the view as an integer and
  a fraction, and only the difference is made a float.
- **Events as instances.** The records of an event stream are uploaded
  once, sorted by start, as one instance each: start, duration, row,
  height, colour. A frame draws the instances between two indices found
  by a binary search on the range on view. Bands, gates, notes and the
  stems of markers are all rectangles.
- **Images as tiles.** A heat map or the spectrogram is cut into tiles
  no wider than the texture limit, each with its coarser copies made by
  the larger-of-pair rule, sampled without blending, and coloured
  through a 256-texel map.
- **Text from a cache.** Each different label is laid out and
  rasterised once, and drawn as a rectangle clipped to its segment.
- **The playhead on top.** A line that is moved, over a picture that
  is kept.
