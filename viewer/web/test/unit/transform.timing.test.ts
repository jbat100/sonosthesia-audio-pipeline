// W0: how long the transform of PLAN.md, section 4.8, takes on five minutes
// of noise at 48 kHz, in Node, group by group. Run with TIMING=1; skipped
// otherwise, since it measures and checks nothing.
import { describe, it } from "vitest";
import { computeGroup, groupSignals, spectrogramGrid } from "../../src/derived/cqt";

describe.skipIf(!process.env.TIMING)("W0 transform timing", () => {
  it("five minutes of noise at 48 kHz", () => {
    const rate = 48000;
    const n = rate * 300;
    const x = new Float32Array(n);
    let s = 12345;
    for (let i = 0; i < n; i++) {
      s = (s * 1103515245 + 12345) >>> 0;
      x[i] = s / 2 ** 31 - 1;
    }
    const grid = spectrogramGrid(rate, n);
    let t = performance.now();
    const signals = groupSignals(grid, x);
    const halving = performance.now() - t;
    const times: number[] = [];
    for (let g = 0; g < grid.groups; g++) {
      t = performance.now();
      computeGroup(grid, g, signals[g]);
      times.push(performance.now() - t);
    }
    const total = times.reduce((a, b) => a + b, 0);
    console.log(JSON.stringify({ rows: grid.rows, columns: grid.columns, halvingMs: Math.round(halving),
      groupMs: times.map(Math.round), sumMs: Math.round(total), slowestGroupMs: Math.round(Math.max(...times)) }));
  });
});
