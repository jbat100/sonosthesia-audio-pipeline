// A transform worker (PLAN.md, section 4.8): computes the rows of one group
// of the spectrogram from its signal, returns its peak, then makes its rows
// 8-bit against the peak of the whole grid when told it.

import { workerScope } from "./scope";
import { computeGroup, quantiseInto, spectrogramGrid, DB_RANGE } from "../derived/cqt";

export type TransformRequest =
  | { type: "group"; load: number; rate: number; samples: number; tuning: number; g: number; signal: Float32Array }
  | { type: "quantise"; load: number; peak: number };

export type TransformReply =
  | { type: "peak"; load: number; g: number; peak: number; ms: number }
  | { type: "values"; load: number; g: number; values: Uint8Array };

const scope = workerScope<TransformRequest>();
let held: { load: number; g: number; x: Float32Array } | null = null;

scope.onmessage = (e: MessageEvent<TransformRequest>) => {
  const m = e.data;
  if (m.type === "group") {
    const t = performance.now();
    const grid = spectrogramGrid(m.rate, m.samples, m.tuning);
    const x = computeGroup(grid, m.g, m.signal);
    let peak = 0;
    for (let i = 0; i < x.length; i++) if (x[i] > peak) peak = x[i];
    held = { load: m.load, g: m.g, x };
    scope.postMessage({ type: "peak", load: m.load, g: m.g, peak, ms: performance.now() - t } satisfies TransformReply);
  } else if (held && held.load === m.load) {
    const values = new Uint8Array(held.x.length);
    if (m.peak > 0) quantiseInto(held.x, m.peak, m.peak * 10 ** (-DB_RANGE / 20), values, 0);
    const g = held.g;
    held = null;
    scope.postMessage({ type: "values", load: m.load, g, values } satisfies TransformReply, [values.buffer]);
  }
};
