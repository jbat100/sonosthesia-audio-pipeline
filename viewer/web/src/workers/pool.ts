// The spectrogram on the transform workers (PLAN.md, section 4.8): one
// worker per group of rows, each given its signal by transfer as soon as the
// derive worker has made it. When every group has its peak, each is made
// 8-bit against the peak of the whole grid. The workers are ended once the
// grid is made (endTransform), so that none holds memory while idle.

import { groupRows, spectrogramGrid, type Grid } from "../derived/cqt";
import type { TransformReply, TransformRequest } from "./transform.worker";

const workers: Worker[] = [];

function worker(i: number): Worker {
  while (workers.length <= i) {
    workers.push(new Worker(new URL("./transform.worker.ts", import.meta.url), { type: "module" }));
  }
  return workers[i];
}

export interface TransformRun {
  grid: Grid;
  add(g: number, signal: Float32Array): void;
  /** The grid's values, rows by columns, row 0 first; and the time of each group. */
  result: Promise<{ values: Uint8Array; groupMs: number[] }>;
}

export function startTransform(load: number, rate: number, samples: number, tuning: number): TransformRun {
  const grid = spectrogramGrid(rate, samples, tuning);
  const peaks: number[] = [];
  const groupMs: number[] = [];
  let got = 0;
  let quantised = 0;
  const values = new Uint8Array(grid.rows * grid.columns);
  let resolve!: (v: { values: Uint8Array; groupMs: number[] }) => void;
  const result = new Promise<{ values: Uint8Array; groupMs: number[] }>((r) => (resolve = r));

  for (let g = 0; g < grid.groups; g++) {
    const w = worker(g);
    w.onmessage = (e: MessageEvent<TransformReply>) => {
      const m = e.data;
      if (m.load !== load) return;
      if (m.type === "peak") {
        peaks[m.g] = m.peak;
        groupMs[m.g] = Math.round(m.ms);
        if (++got === grid.groups) {
          const peak = Math.max(...peaks);
          for (let k = 0; k < grid.groups; k++) worker(k).postMessage({ type: "quantise", load, peak } satisfies TransformRequest);
        }
      } else {
        const [first] = groupRows(grid, m.g);
        values.set(m.values, first * grid.columns);
        if (++quantised === grid.groups) resolve({ values, groupMs });
      }
    };
  }
  return {
    grid,
    add(g, signal) {
      worker(g).postMessage({ type: "group", load, rate, samples, tuning, g, signal } satisfies TransformRequest, [signal.buffer]);
    },
    result,
  };
}

/** Ends the transform workers: once a spectrogram is made, or when its load is replaced. */
export function endTransform(): void {
  for (const w of workers) w.terminate();
  workers.length = 0;
}
