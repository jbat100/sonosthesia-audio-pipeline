# XAS viewer for the browser

Being built. This folder will hold a viewer of `.xas` files that
runs in a web browser: TypeScript, WebGL2 for the lanes, Web Audio for
playback, and nothing to install. Milestones W0 (measurements), W1
(the reader and the model, tested against the shared fixtures), W2
(drawing a file), W3 (the window), W4 (audio), W5 (the waveform and
the spectrogram), W6 (files), W7 (export) and W8 (performance) are
done (PLAN.md, sections 9 and 10): it opens an `.xas` file and its audio, or a
folder of tracks, shows the pages, panels and summary, checks the pair,
plays it, draws its waveform and spectrogram, reloads the file when
`bake` rewrites it, and exports a subset of its signals. C15 waits
for `fixtures/export/`.

- **What it does** is in [the specification](../spec/README.md), which
  it shares with the other viewers.
- **How it is to be built**, in what order, and what has been measured
  so far, is in [PLAN.md](PLAN.md). Start there.

```
npm install
npx playwright install chromium firefox   # once, for the tests in a browser
npm run dev              # the viewer on http://localhost: Open… or drop an .xas file and its audio, or a folder
npm test                 # tests that need no browser
npm run test:browser     # those that need one, in Chromium and Firefox
npm run check            # types and lint
npm run build            # a static folder, dist/
npm run bench -- <audio> <xas> --vsync    # frame, loading and memory measurements
```

The bench mode (W8): `?bench&xas=<url>&audio=<url>` opens the pair in
the viewer, plays, follows and zooms on every page and writes the
measurements as JSON; `&long=45` plays the XAS file again to 45
minutes. Pages of W0: `?bench&synthetic=<minutes>[&layout=dense]` draws a
synthetic track and measures frames, `?clock` plays a click track under
a playhead to judge synchrony by eye and ear.

`SHOTS=<folder> npx playwright test viewer` saves a picture of every page
of the test files, whole and zoomed in, for comparing with the Qt viewer;
`TIMES=1` prints the time to build each page, and with
`npx playwright test playback` the time to decode and check the audio
of the real tracks.

Node.js is needed to build and test. A built viewer needs only a
browser; Chrome or Edge for watching a file as `bake` rewrites it.
