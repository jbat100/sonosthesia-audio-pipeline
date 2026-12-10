# sonosthesia-audio-viewer

A desktop viewer for `.xas` files written by
[sonosthesia-audio-pipeline](https://github.com/jbat100/sonosthesia-audio-pipeline).
It loads a music file with its analysis, draws every signal and event of
the file against the audio on one time axis, and plays the audio with a
playhead moving over everything drawn. It is the tool for checking, by
eye and by ear, that a bar line, a chord or a kick sits where the music
puts it.

It reads XAS version 2 files (pipeline 3.x). It only reads: it writes no
file and runs no analysis.

## Install

Python 3.11 or later. Until both packages are on PyPI, install from a
clone of the pipeline repository, at its root:

```
pip install -e pipeline -e viewer/python
```

The viewer adds PySide6 (the `PySide6-Essentials` wheel), pyqtgraph and
sounddevice to what the pipeline installs.

## Use

```
sonosthesia-audio-view Track.mp3              # finds Track.xas beside it
sonosthesia-audio-view Track.xas              # finds the audio named in the file
sonosthesia-audio-view Track.mp3 Other.xas    # an explicit pair
sonosthesia-audio-view                        # empty window: open or drop a file
```

| Option | Effect |
| --- | --- |
| `--device <number or name>` | Output device, as listed by `--list-devices` |
| `--list-devices` | List the output devices and stop |
| `--no-watch` | Do not reload when the XAS file is rewritten |

An audio file without an XAS file is shown as waveform and spectrogram.
An XAS file without its audio is shown without sound. Dropping the
missing file on the window completes the track.

## What you see

- **Transport**: start, play or pause, stop; the position as time and as
  bar, beat and pulse; the tempo; volume; follow mode; raw or normalised
  values; bar and beat lines.
- **Navigator**: the whole track, with its sections, a frame for the
  range on view and the playhead.
- **Pages**: an overview with a summary of the file, a page per sector
  of the analysis (signal, onsets, musical time, layers, drums, pitch,
  structure, harmony, direction, mood, lyrics and score, baked
  responses), and "All", where any stream of the file can be ticked. A
  page is listed only when the file has streams for it.
- **Side panel**: what the reader answers at the playhead (section,
  chord, key, bar), the values under the mouse, raw and normalised, and
  the record or stream that was clicked.

The spectrogram is a constant-Q one: its rows are pitches, three per
semitone, so notes and pitch curves are drawn over it at their own
height.

## Mouse and keys

| Input | Effect |
| --- | --- |
| Wheel | Zoom around the pointer |
| Drag in a lane | Pan |
| Click in the ruler or the navigator | Seek |
| Drag the playhead | Scrub |
| Click in a lane | Show the record or the stream in the Selection panel |
| Drag the frame of the navigator, or its edges | Move or zoom the view |
| Space | Play or pause |
| Home | Back to the start |
| Left, Right | Previous and next record of the lane under the pointer (bar lines when it has none) |
| N | Raw or normalised values |
| B | Bar and beat lines |
| F | Next follow mode: off, page, centred |
| Ctrl+0, Ctrl+=, Ctrl+- | The whole track, zoom in, zoom out |
| F5 | Load the files again |
| Ctrl+O | Open |
| F1 | This list |

## Playback

The viewer plays the samples that were analysed, decoded by the function
the pipeline used, and places the playhead from the time at which the
audio device says each block is heard. A device that reports its latency
wrongly (Bluetooth does) is corrected with *Playback > Latency offset*.
The output device is chosen in *Playback > Output device* or with
`--device`.

## Reload

When `sonosthesia-audio bake` or `analyse` rewrites the XAS file, the
window loads it again and keeps the page, the range on view, the
playhead and the choices made on the pages. Playback is not interrupted.
The status bar says when the file was last reloaded.

## More

The full description is in
[docs/Viewer.md](https://github.com/jbat100/sonosthesia-audio-pipeline/blob/dev/docs/Viewer.md).

## Development

```
python -m unittest discover -s viewer/python/tests
```

The tests make their XAS files with the pipeline from synthetic audio.
They need no audio device, no screen and no model.
