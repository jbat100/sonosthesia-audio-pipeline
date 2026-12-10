# XAS viewer for the browser

A viewer of `.xas` files that runs in a web browser, with nothing to
install. It loads a music file with its `.xas` analysis, draws the
analysis against the audio on one time axis, and plays the audio with
a playhead over everything drawn: the way to check by eye and by ear
that a bar line, a chord or a kick sits where the music puts it.

It does what [the specification](../spec/README.md) says, which it
shares with the Qt viewer ([docs/Viewer.md](../../docs/Viewer.md)) and
the Rust viewer to come. It needs no Python.

## Starting it

The viewer is a folder of static files, `dist/`, made by
`npm run build` (see *Building and testing* below). Put that folder on
any web server, in any folder of it, and open its address in a
browser. Opening `index.html` straight from the disk does not work:
browsers do not run the viewer's modules and workers from `file://`.

On your own machine, from this folder, after a build:

```
npx vite preview         # the viewer on http://localhost:4173/
```

Nothing is sent anywhere: the files you open are read by the page in
your browser and stay on your machine.

## Opening a track

- **Open…** (Ctrl+O), or drop files on the window: an `.xas` file and
  its audio (MP3, WAV, FLAC or Ogg Vorbis; AIFF and M4A where the
  browser decodes them). Given one of the two, the
  viewer looks for the other among the files handed over and, where the
  browser has been given the folder, beside it. When one side is
  missing the window shows the other and says what it looked for;
  opening or dropping the missing file completes the track.
- **Open folder…** (Chrome and Edge), or drop a folder: the tracks in
  it (to three folders deep) are listed by name, to choose from. Chrome
  and Edge remember the folder for the next visit (*File*, *Tracks in …*).
- **F5** reads both files again, keeping the page, the view and the
  playhead.

The XAS side is shown first, within a fraction of a second. The audio
becomes playable, then its waveform and its spectrogram appear, within
about three seconds for a track of four minutes. The four checks of the
pair (lengths, rate, alignment, checksums) are in the summary, and a
problem is shown in the banner at the top.

## Using the window

Pages are listed on the left; a per-stem page has a choice of stem in
its header. F1 lists every key and mouse action. The ones used most:

| Key or mouse | Does |
| --- | --- |
| Space | Play or pause |
| Wheel over a lane | Zoom about the time under the pointer |
| Drag in a lane | Pan |
| Click in the ruler or the navigator | Seek |
| Drag the playhead | Scrub while paused, seek while playing |
| Click in a lane | Select the record or the stream; the side panel shows it |
| F | Follow the playhead: off, page by page, centred |
| N, B | Normalised curves; bar and beat lines |
| Ctrl+0 | The whole track |
| Ctrl+E, Ctrl+Shift+E | Export a subset of the signals, export again |

Settings (volume, follow mode, latency offset, output device, sizes)
are kept between visits by the browser.

**Reload on change.** In Chrome and Edge, a track opened with *Open…*
or from a folder is watched: when `bake` (or the pipeline) rewrites the
`.xas` file, the new analysis is shown within about half a second, and
playback goes on if the audio is unchanged.

**Export.** *Export subset…* writes a smaller `.xas` file holding only
the signals ticked, byte for byte as they were, with a total of its
size; a selection can be saved and loaded as a `.xsel.json` file.

## Browsers

| | Chrome, Edge | Firefox |
| --- | --- | --- |
| Opening files, dropping files and folders, every page, playback | Yes | Yes |
| Open folder…; looking beside a file for the other side; remembering a folder | Yes | Within a folder dropped |
| Watching a file as it is rewritten | Yes | No: F5 reads it again |
| Saving | A save dialog | A download |

Safari has not been tried. A desktop machine with its built-in graphics
is enough: a frame takes the viewer under a millisecond of work (the
measurements are in [PLAN.md](PLAN.md), section 9).

**Limits.** The audio is held decoded in memory, so audio over 45
minutes is not decoded (the XAS side is still shown). A track of four
minutes takes 650 to 850 MB of the browser's memory in all, the more
as more pages have been shown.

## Building and testing

Node.js is needed to build and test; a built viewer needs only a
browser. How it is built, in what order, and what has been measured is
in [PLAN.md](PLAN.md).

```
npm install
npx playwright install chromium firefox   # once, for the tests in a browser
npm run dev              # the viewer on http://localhost:5173/, rebuilt on every change
npm test                 # tests that need no browser
npm run test:browser     # those that need one, in Chromium and Firefox
npm run check            # types and lint
npm run build            # the static folder, dist/, with relative paths
npm run bench -- <audio> <xas> --vsync    # frame, loading and memory measurements
```

The bench mode: `?bench&xas=<url>&audio=<url>` opens the pair in the
viewer, plays, follows and zooms on every page and writes the
measurements as JSON; `&long=45` plays the XAS file again to 45
minutes. Pages of W0: `?bench&synthetic=<minutes>[&layout=dense]`
draws a synthetic track and measures frames, `?clock` plays a click
track under a playhead to judge synchrony by eye and ear.

`SHOTS=<folder> npx playwright test viewer` saves a picture of every
page of the test files, whole and zoomed in, for comparing with the Qt
viewer; `TIMES=1` prints the time to build each page, and with
`npx playwright test playback` the time to decode and check the audio
of the real tracks.
