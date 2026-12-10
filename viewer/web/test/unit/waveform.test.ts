// C7, waveform levels (derived-data.md, section 1), on the signal of
// fixtures/viewer/waveform.json: the block sizes and counts, the values of
// the blocks listed to 1e-6, and for each query the level, the points, the
// first and last times and the extremes. The levels are built both whole and
// a piece at a time, as the derive worker builds them.
import { describe, expect, it } from "vitest";
import { WaveformBuilder, waveformLevels, waveView, type Levels } from "../../src/derived/levels";
import { fixtureJson } from "./fixtures";

interface Fixture {
  sampleRate: number;
  samples: number;
  levels: { blockSize: number; blocks: number; samples: { block: number; low: number; high: number }[] }[];
  queries: { first: number; last: number; pixels: number; level: number; points: number; firstTime: number; lastTime: number; lowest: number; highest: number }[];
}

const f = fixtureJson<Fixture>("viewer/waveform.json");
const n = f.samples;
const left = new Float32Array(n);
const right = new Float32Array(n);
for (let i = 0; i < n; i++) {
  left[i] = (((i % 1009) - 504) / 504) * (i / (n - 1));
  right[i] = ((i % 37) - 18) / 36;
}
const lo = new Float32Array(n);
const hi = new Float32Array(n);
for (let i = 0; i < n; i++) {
  lo[i] = Math.min(left[i], right[i]);
  hi[i] = Math.max(left[i], right[i]);
}

function pieces(): Levels {
  const b = new WaveformBuilder(n);
  const PIECE = 1 << 18;
  for (let at = 0; at < n; at += PIECE) b.add(at, left.subarray(at, at + PIECE), right.subarray(at, at + PIECE));
  return b.finish();
}

describe("C7: waveform levels", () => {
  const built: [string, Levels][] = [["whole", waveformLevels(lo, hi)], ["in pieces", pieces()]];
  for (const [how, levels] of built) {
    it(`the levels and their blocks (${how})`, () => {
      expect(levels.sizes).toEqual(f.levels.map((l) => l.blockSize));
      expect(levels.counts).toEqual(f.levels.map((l) => l.blocks));
      f.levels.forEach((l, k) => {
        for (const s of l.samples) {
          const at = 2 * (levels.offsets[k] + s.block);
          expect(Math.abs(levels.data[at] - s.low), `level ${k} block ${s.block} low`).toBeLessThanOrEqual(1e-6);
          expect(Math.abs(levels.data[at + 1] - s.high), `level ${k} block ${s.block} high`).toBeLessThanOrEqual(1e-6);
        }
      });
    });
  }

  it("the queries", () => {
    const levels = built[1][1];
    const rate = f.sampleRate;
    for (const q of f.queries) {
      const v = waveView(levels, n, q.first, q.last, q.pixels);
      const what = `${q.first}..${q.last} on ${q.pixels}`;
      expect(v.level, what).toBe(q.level);
      expect(v.end - v.first, what).toBe(q.points);
      let lowest = Infinity;
      let highest = -Infinity;
      for (let b = v.first; b < v.end; b++) {
        const [l, h] = v.level < 0 ? [lo[b], hi[b]] : [levels.data[2 * (levels.offsets[v.level] + b)], levels.data[2 * (levels.offsets[v.level] + b) + 1]];
        lowest = Math.min(lowest, l);
        highest = Math.max(highest, h);
      }
      const time = (b: number) => (v.level < 0 ? b / rate : ((b + 0.5) * v.size) / rate);
      expect(time(v.first), what).toBeCloseTo(q.firstTime, 6);
      expect(time(v.end - 1), what).toBeCloseTo(q.lastTime, 6);
      expect(Math.abs(lowest - q.lowest), what).toBeLessThanOrEqual(1e-6);
      expect(Math.abs(highest - q.highest), what).toBeLessThanOrEqual(1e-6);
    }
  });
});
