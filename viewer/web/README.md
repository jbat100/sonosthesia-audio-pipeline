# XAS viewer for the browser

Being built. This folder will hold a viewer of `.xas` files that
runs in a web browser: TypeScript, WebGL2 for the lanes, Web Audio for
playback, and nothing to install. Milestones W0 (measurements) and W1
(the reader and the model, tested against the shared fixtures) are
done (PLAN.md, sections 9 and 10). There is no viewer to use yet.

- **What it does** is in [the specification](../spec/README.md), which
  it shares with the other viewers.
- **How it is to be built**, in what order, and what has been measured
  so far, is in [PLAN.md](PLAN.md). Start there.

```
npm install
npx playwright install chromium firefox   # once, for the tests in a browser
npm run dev              # on http://localhost: links to the bench and the clock page
npm test                 # tests that need no browser
npm run test:browser     # those that need one, in Chromium and Firefox
npm run check            # types and lint
npm run build            # a static folder, dist/
npm run bench -- [audio] [xas] --vsync    # frame, loading and memory measurements
```

Pages of W0: `?bench&synthetic=<minutes>[&layout=dense]` draws a
synthetic track and measures frames, `?clock` plays a click track under
a playhead to judge synchrony by eye and ear.

Node.js is needed to build and test. A built viewer needs only a
browser; Chrome or Edge for watching a file as `bake` rewrites it.
