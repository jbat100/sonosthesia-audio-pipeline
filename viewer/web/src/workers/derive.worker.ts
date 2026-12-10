// The derive worker (PLAN.md, section 4.2): takes the decoded audio in pieces
// of about a million samples (the main thread copies each with
// copyFromChannel and transfers it), and builds the waveform levels, the mono
// signal and the halved signals of the spectrogram's groups, which it hands
// back one by one, as each is ready, for the transform workers.

import { workerScope } from "./scope";
import { waveformLevels, type Levels } from "../derived/levels";
import { groupSignals, spectrogramGrid } from "../derived/cqt";

export type DeriveRequest =
  | { type: "begin"; load: number; samples: number; rate: number; tuning: number }
  | { type: "piece"; load: number; at: number; left: Float32Array; right: Float32Array }
  | { type: "end"; load: number };

export type DeriveReply =
  | { type: "levels"; load: number; ms: number; levels: Levels }
  | { type: "group"; load: number; g: number; signal: Float32Array; ms: number };

const scope = workerScope<DeriveRequest>();
let cur: { load: number; rate: number; tuning: number; lo: Float32Array; hi: Float32Array; mono: Float32Array; t0: number } | null = null;

scope.onmessage = (e: MessageEvent<DeriveRequest>) => {
  const m = e.data;
  if (m.type === "begin") {
    cur = {
      load: m.load,
      rate: m.rate,
      tuning: m.tuning,
      lo: new Float32Array(m.samples),
      hi: new Float32Array(m.samples),
      mono: new Float32Array(m.samples),
      t0: performance.now(),
    };
    return;
  }
  if (!cur || m.load !== cur.load) return;
  if (m.type === "piece") {
    const { lo, hi, mono } = cur;
    const l = m.left;
    const r = m.right;
    for (let i = 0, n = m.at; i < l.length; i++, n++) {
      const a = l[i];
      const b = r[i];
      lo[n] = a < b ? a : b;
      hi[n] = a < b ? b : a;
      mono[n] = 0.5 * (a + b);
    }
    return;
  }
  // end: levels first (the waveform is part of P9), then the groups
  const c = cur;
  const levels = waveformLevels(c.lo, c.hi);
  scope.postMessage({ type: "levels", load: c.load, ms: performance.now() - c.t0, levels } satisfies DeriveReply, [levels.data.buffer]);
  const grid = spectrogramGrid(c.rate, c.mono.length, c.tuning);
  const signals = groupSignals(grid, c.mono);
  signals.forEach((signal, g) => {
    scope.postMessage({ type: "group", load: c.load, g, signal, ms: performance.now() - c.t0 } satisfies DeriveReply, [signal.buffer]);
  });
  cur = null;
};
