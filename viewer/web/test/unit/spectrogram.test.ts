import { describe, expect, it } from "vitest";
import { spectrogram } from "../../src/derived/cqt";
import { fixtureBytes, fixtureJson } from "./fixtures";

interface Fixture {
  sampleRate: number;
  samples: number;
  tuning: number;
  tones: { hz: number; amplitude: number; first: number; end: number }[];
  clicks: { sample: number; amplitude: number }[];
  rows: number;
  columns: number;
  lowMidi: number;
  expectedRows: { hz: number; row: number }[];
  tolerance: { strong: number; steps: number; share: number };
}

function signal(f: Fixture): Float32Array {
  const y = new Float64Array(f.samples);
  for (const t of f.tones) {
    for (let i = t.first; i < t.end; i++) y[i] += t.amplitude * Math.sin((2 * Math.PI * t.hz * i) / f.sampleRate);
  }
  for (const c of f.clicks) y[c.sample] += c.amplitude;
  return Float32Array.from(y);
}

describe("C8 spectrogram", () => {
  const f = fixtureJson<Fixture>("viewer/spectrogram.json");
  const reference = fixtureBytes("viewer/spectrogram.u8");
  const started = performance.now();
  const { grid, values } = spectrogram(signal(f), f.sampleRate, f.tuning);
  const elapsed = performance.now() - started;

  it("has the grid stated", () => {
    expect(grid.rows).toBe(f.rows);
    expect(grid.columns).toBe(f.columns);
    expect(grid.lowMidi).toBeCloseTo(f.lowMidi, 5);
    expect(values.length).toBe(reference.length);
  });

  it("meets the tolerance of derived-data.md, section 3.4", () => {
    let strong = 0;
    let within = 0;
    let worst = 0;
    for (let i = 0; i < reference.length; i++) {
      if (reference[i] >= f.tolerance.strong) {
        strong++;
        const d = Math.abs(values[i] - reference[i]);
        if (d <= f.tolerance.steps) within++;
        worst = Math.max(worst, d);
      }
    }
    console.log(`C8: ${within}/${strong} strong cells within ${f.tolerance.steps} (${((100 * within) / strong).toFixed(2)}%), worst ${worst}; ${elapsed.toFixed(0)} ms`);
    expect(within / strong).toBeGreaterThanOrEqual(f.tolerance.share);
  });

  it("puts each tone on its row", () => {
    for (const e of f.expectedRows) {
      const tone = f.tones.find((t) => t.hz === e.hz)!;
      const c = Math.round((tone.first + tone.end) / 2 / 512);
      let best = -1;
      let bestRow = -1;
      for (let r = e.row - 2; r <= e.row + 2; r++) {
        const v = values[r * grid.columns + c];
        if (v > best) {
          best = v;
          bestRow = r;
        }
      }
      expect(bestRow, `${e.hz} Hz`).toBe(e.row);
    }
  });
});
