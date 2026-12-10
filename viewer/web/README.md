# XAS viewer for the browser

Planned, not built. This folder will hold a viewer of `.xas` files that
runs in a web browser: TypeScript, WebGL2 for the lanes, Web Audio for
playback, and nothing to install.

- **What it does** is in [the specification](../spec/README.md), which
  it shares with the other viewers.
- **How it is to be built**, in what order, and what has been measured
  so far, is in [PLAN.md](PLAN.md). Start there.

Nothing here can be run yet. The commands below are the ones the plan
sets up in its first milestone:

```
npm install
npm run dev              # the viewer on http://localhost
npm test                 # conformance tests that need no browser
npm run test:browser     # those that need one
npm run build            # a static folder, dist/
```

Node.js is needed to build and test. A built viewer needs only a
browser; Chrome or Edge for watching a file as `bake` rewrites it.
