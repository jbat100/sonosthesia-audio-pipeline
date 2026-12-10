// The derive worker (PLAN.md, section 4.2): takes the audio played in pieces
// (the main thread copies each with copyFromChannel and transfers it), builds
// the waveform levels a piece at a time and the mono signal, then hands the
// signals of the spectrogram's groups to the transform workers one by one,
// each as soon as it is made, keeping only the one the next is halved from.
//
// Held at most: level 0 of the waveform (a pair per 16 samples), the mono
// signal, and one halved signal at a time.

import { workerScope } from "./scope";
import { WaveformBuilder, type Levels } from "../derived/levels";
import { halve, halvingFilter, spectrogramGrid } from "../derived/cqt";

export type DeriveRequest =
  | { type: "begin"; load: number; samples: number; rate: number; tuning: number }
  /** `right` null for a mono file, played on both channels. */
  | { type: "piece"; load: number; at: number; left: Float32Array; right: Float32Array | null }
  | { type: "end"; load: number };

export type DeriveReply =
  | { type: "levels"; load: number; ms: number; levels: Levels }
  | { type: "group"; load: number; g: number; signal: Float32Array; ms: number };

const scope = workerScope<DeriveRequest>();
let cur: { load: number; rate: number; tuning: number; wave: WaveformBuilder; mono: Float32Array; t0: number } | null = null;

scope.onmessage = (e: MessageEvent<DeriveRequest>) => {
  const m = e.data;
  if (m.type === "begin") {
    cur = {
      load: m.load,
      rate: m.rate,
      tuning: m.tuning,
      wave: new WaveformBuilder(m.samples),
      mono: new Float32Array(m.samples),
      t0: performance.now(),
    };
    return;
  }
  if (!cur || m.load !== cur.load) return;
  if (m.type === "piece") {
    cur.wave.add(m.at, m.left, m.right);
    const mono = cur.mono;
    const l = m.left;
    const r = m.right;
    if (r) for (let i = 0, n = m.at; i < l.length; i++, n++) mono[n] = 0.5 * (l[i] + r[i]);
    else mono.set(l, m.at);
    return;
  }
  // end: the levels first (the waveform is part of P9), then the groups
  const c = cur;
  cur = null;
  const levels = c.wave.finish();
  scope.postMessage({ type: "levels", load: c.load, ms: performance.now() - c.t0, levels } satisfies DeriveReply, [levels.data.buffer]);
  const grid = spectrogramGrid(c.rate, c.mono.length, c.tuning);
  const filter = halvingFilter(grid.freqs[grid.rows - 1] / grid.rate);
  let signal: Float32Array | null = c.mono;
  for (let g = 0; g < grid.groups && signal; g++) {
    const next: Float32Array | null = g + 1 < grid.groups ? halve(signal, filter) : null;
    scope.postMessage({ type: "group", load: c.load, g, signal, ms: performance.now() - c.t0 } satisfies DeriveReply, [signal.buffer]);
    signal = next;
  }
};
