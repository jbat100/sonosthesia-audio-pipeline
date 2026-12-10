# Conformance

Part of the [XAS viewer specification](README.md). The tests an
implementation passes, and the shared files they use.

The files are in [fixtures/](../../fixtures/) and are made from the
Python reference by `fixtures/generate.py`. A test in another language
reads the files; it never runs Python. Each test below is automatic and
needs no screen and no audio device, except C13 and C14.

## 1. The files

| File | Holds |
| --- | --- |
| `xas2/conformance.xas` | The reader fixture of [schemas/xas2.md](../../schemas/xas2.md), section 8: every codec and interpolation, vector components, a change of metre and tempo, point and segment streams, a baked response of every recipe operation. 46 streams, 60 signals, 41.5 s |
| `xas2/conformance.expected.json` | What the reference reader answers for 387 queries on it |
| `audio/clicks-<rate>.<ext>` | A second of stereo with three clicks, at 44.1 and 48 kHz, as WAV, FLAC, Ogg Vorbis and MP3; and one mono WAV |
| `audio/audio.expected.json` | What the reference decoder returns for each: rate, channels, length, the samples of the clicks, the SHA-256 of the file |
| `track/drums.mp3`, `track/drums.xas` | 14 seconds of a synthetic drum pattern and its analysis with the `fast` profile |
| `track/track.expected.json` | The checks of that pair, and the results of the alignment measure |
| `viewer/pages.json` | Signals, stems, tree, and the resolved pages of the conformance file |
| `viewer/time.json` | Musical time, the Now panel and sampled values at a list of times |
| `viewer/summary.json` | The rows of the summary |
| `viewer/waveform.json` | The waveform levels of a signal defined by a formula |
| `viewer/spectrogram.json`, `viewer/spectrogram.u8` | A signal defined by a formula, and its reference spectrogram |
| `export/selection.xsel.json`, `export/subset.xas`, `export/export.expected.json` | **Not made yet.** A selection, the subset of the conformance file it gives, and what resolving it answers. They are made when the pipeline has the reference ([docs/Phase3.md](../../docs/Phase3.md)) |

Numbers in the JSON files are rounded to six decimals.

## 2. The tests

| # | Test | Against | Passes when |
| --- | --- | --- | --- |
| C1 | **Reader, basic level** | `xas2/` | Every case of `conformance.expected.json` whose `op` is `sample`, `normalised`, `events_in` or `segment_at` gives the expected result, to `1e-5` in absolute value or `1e-5` of the value, whichever is larger. The other operations are not needed by a viewer |
| C2 | **Reader, refusals** | `xas2/conformance.xas`, altered by the test | A changed magic, a major version of 3, a file cut short, a header whose checksum is wrong and a header without the `FINALIZED` flag (its checksum made right again) are each refused with a message. With verification on, one byte changed in a payload is reported as a checksum error; with it off, the file opens |
| C3 | **Signals** | `viewer/pages.json`: `signals`, `stems`, `tree` | The signals in order, each with its kind, stream, badge and renderer by rule; the stems; the tree ([data.md](data.md), section 3; [pages.md](pages.md), sections 2 and 6) |
| C4 | **Pages** | `viewer/pages.json`: `default`, `ticked`, `withoutXas` | The pages listed, and for each lane its key, title, height, kind and options, and for each layer its renderer, signal, options and marker rows ([pages.md](pages.md)). `ticked` is the "All" page with the streams of `tickedStreams` ticked; one of them is not in the file |
| C5 | **Musical time** | `viewer/time.json` | For each case: the clock text, the position, its text, the tempo and the rows of the Now panel; and the sampled and normalised values of `values` ([data.md](data.md), sections 6 to 8) |
| C6 | **Summary** | `viewer/summary.json` | The rows of the four parts ([data.md](data.md), section 10) |
| C7 | **Waveform levels** | `viewer/waveform.json` | The block size and the number of blocks of each level, the values of the blocks listed to `1e-6`, and for each query the level chosen, the number of points, the first and last times and the extremes ([derived-data.md](derived-data.md), section 1) |
| C8 | **Spectrogram** | `viewer/spectrogram.json`, `viewer/spectrogram.u8` | The grid has the rows and columns stated; the tolerance of [derived-data.md](derived-data.md), section 3.4, is met; and in the middle of each tone the strongest row within two rows of `expectedRows` is that row |
| C9 | **Decoding** | `audio/` | For each file: the rate, the channels and the length; each click within `clickTolerance` samples; the SHA-256 ([audio.md](audio.md), sections 1 and 2). The mono file is played on both channels |
| C10 | **Checks and alignment** | `track/` | The three checks pass with the messages given. `match` at the offsets listed is as given to `0.01`, or to `0.04` where the MP3 decoder clips at full scale, as the browsers' do (the reference keeps the peaks of `drums.mp3` above it, up to +1.5 dB, and frames whose peak is there cannot agree). The search finds an offset of 0. With `shifted.samples` zeros put before the decoded audio it finds that offset. With `audio/clicks-48000.wav` in place of the audio, `hash`, `rate` and `length` fail and the offset is not trusted ([data.md](data.md), section 4; [audio.md](audio.md), section 3) |
| C11 | **Pairing** | `track/`, and files made by the test | Each row of the tables of [data.md](data.md), section 1: the refusals with their messages; `drums.xas` found from `drums.mp3` and the reverse; the audio found by the name of the XAS file when `source.file` is not there; the two notes; a single file completing the track on view |
| C12 | **Reload** | A clock of the test's own | The waits of [data.md](data.md), section 5: no try before 0.3 s; a refused file tried again every 0.25 s; giving up at 10 s with the reader's message; only the XAS side replaced when `source.sha256` is unchanged, everything otherwise; what is kept in each case |
| C13 | **Playback** | The engine, driven by the test without a device where the platform allows | The table of [audio.md](audio.md), section 4: the fades, a seek while playing and while paused, the end of the track, play at the end, a grain per move of a drag and none at rest, the gain. The playhead of section 5: never before the start of the run, the cursor exactly while paused, the target after a seek |
| C14 | **Performance** | A real track | The bench mode of [performance.md](performance.md), section 5, with its results against P1 to P13 recorded in the plan |
| C15 | **Export** | `export/`, with `xas2/conformance.xas` as the source | Resolving the selection gives the kept signals, the unmatched patterns and the notes of `export.expected.json`. The subset written opens in the implementation's own reader with every checksum right. Its descriptor equals that of `subset.xas` as JSON, `subset.tool` apart. Its chunks are those of `subset.xas` in number and order, each equal byte for byte in header and payload. The cases of C1 that ask for a kept signal give the same results on the subset. The refusals of [export.md](export.md), sections 2.1, 2.2 and 4.2, are made with their messages. A subset of the subset has the `subset.of` of the first |

## 3. What the tests do not cover

- **The look of a lane.** No picture is compared. An implementation is
  looked at beside the Qt viewer on the same file, page by page, and
  the differences are settled against [drawing.md](drawing.md).
- **The `text` and `gates` renderers and per-stem pages** do not occur
  in the conformance file. They are tested by cases the implementation
  writes from [pages.md](pages.md) and [drawing.md](drawing.md), and
  seen on a real `standard` file with stems.
- **Synchrony** (P14) and **drop-outs** (P6), which need ears.
- **The export panel.** C15 tests what is written, not how it is
  chosen. Until `fixtures/export/` exists, an implementation tests its
  writer against its own reader: every kept signal must read back with
  the values it had.

## 4. Keeping the fixtures

- Run `fixtures/generate.py` after a change to the format, the reader
  operations, the decoder, or a rule of this specification that a
  fixture records, and commit the result with the change.
- The conformance file carries the commit of the pipeline that made it
  (`metadata.conformance.pipelineCommit`), so it differs after every
  commit even when nothing else has changed. Regenerate it when the
  format or the operations change, not otherwise.
- The Unity reader in `shader-ai-playground` keeps its own copy of the
  conformance fixture. The two are regenerated together.
- When a fixture and this specification disagree, one of them is wrong.
  Find out which before changing either: the fixtures come from the Qt
  viewer, which has had bugs of its own.
