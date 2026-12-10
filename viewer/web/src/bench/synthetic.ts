// The synthetic track of PLAN.md, section 5, made in the page when no file is
// given (`?bench&synthetic=<minutes>`): fifty continuous signals of noise and
// sines at the frame rate, two thousand labelled segments (sections), rows of
// lyrics-like text dense enough to put about 300 labels on a view of 30 s,
// twenty thousand point events, thirty thousand notes and a spectrogram of
// noise. It measures frames on a long track without analysing one.
//
// Imports nothing of the browser.

export const RATE = 48000;
export const HOP = 512;

export interface Segments {
  start: Float64Array;
  end: Float64Array;
  row: Float32Array;
  texts: string[];
  rows: number;
}

export interface Synthetic {
  minutes: number;
  durationTicks: number;
  frames: number;
  signals: Float32Array[];
  sections: Segments;
  /** One per text lane, 3 rows each. */
  lyrics: Segments[];
  points: { start: Float64Array; row: Float32Array; strength: Float32Array; rows: number };
  notes: { start: Float64Array; end: Float64Array; pitch: Float32Array };
  spectrogram: { rows: number; columns: number; values: Uint8Array };
}

class Random {
  private s: number;
  constructor(seed: number) {
    this.s = seed >>> 0 || 1;
  }
  next(): number {
    // xorshift32
    let x = this.s;
    x ^= x << 13;
    x ^= x >>> 17;
    x ^= x << 5;
    this.s = x >>> 0;
    return this.s / 4294967296;
  }
}

const WORDS = (() => {
  const syll = ["la", "mo", "ri", "ka", "zen", "tor", "vel", "sa", "nu", "pe", "dra", "lis", "quo", "bex", "ty", "orn", "shi", "gal"];
  const r = new Random(7);
  const out: string[] = [];
  for (let i = 0; i < 600; i++) {
    const n = 1 + Math.floor(r.next() * 3);
    let w = "";
    for (let k = 0; k < n; k++) w += syll[Math.floor(r.next() * syll.length)];
    out.push(w);
  }
  return out;
})();

function segments(r: Random, durationTicks: number, rows: number, meanSeconds: number, label: (i: number) => string): Segments {
  const start: number[] = [];
  const end: number[] = [];
  const row: number[] = [];
  const texts: string[] = [];
  for (let k = 0; k < rows; k++) {
    let t = r.next() * meanSeconds * RATE;
    while (t < durationTicks) {
      const len = (0.5 + r.next()) * meanSeconds * RATE;
      const e = Math.min(durationTicks, t + len);
      start.push(Math.round(t));
      end.push(Math.round(e));
      row.push(k);
      texts.push(label(start.length));
      t = e;
    }
  }
  // Sort by start across rows, as a stream is.
  const order = start.map((_, i) => i).sort((a, b) => start[a] - start[b]);
  return {
    start: Float64Array.from(order, (i) => start[i]),
    end: Float64Array.from(order, (i) => end[i]),
    row: Float32Array.from(order, (i) => row[i]),
    texts: order.map((i) => texts[i]),
    rows,
  };
}

export function makeSynthetic(minutes: number, seed = 1): Synthetic {
  const r = new Random(seed);
  const durationTicks = Math.round(minutes * 60 * RATE);
  const frames = 1 + Math.floor(durationTicks / HOP);
  const fps = RATE / HOP;

  const signals: Float32Array[] = [];
  for (let s = 0; s < 50; s++) {
    const a = new Float32Array(frames);
    if (s % 2 === 0) {
      // smoothed noise
      let v = 0;
      const k = 0.05 + 0.3 * r.next();
      for (let i = 0; i < frames; i++) {
        v += k * (r.next() * 2 - 1 - v);
        a[i] = v;
      }
    } else {
      const hz = 0.05 + 3 * r.next();
      const ph = r.next() * 6.28;
      for (let i = 0; i < frames; i++) a[i] = Math.sin((6.283185307 * hz * i) / fps + ph) + 0.1 * (r.next() - 0.5);
    }
    signals.push(a);
  }

  // Two thousand labelled segments over the track, in four rows.
  const sections = segments(r, durationTicks, 4, (minutes * 60 * 4) / 2000, (i) => `section ${String.fromCharCode(65 + (i % 26))}${i % 7}`);
  // Four text lanes of three rows: about 25 labels a row on 30 s.
  const lyrics: Segments[] = [];
  for (let l = 0; l < 4; l++) lyrics.push(segments(r, durationTicks, 3, 1.2, () => WORDS[Math.floor(r.next() * WORDS.length)]));

  const nPoints = 20000;
  const pStart = new Float64Array(nPoints);
  for (let i = 0; i < nPoints; i++) pStart[i] = Math.floor(r.next() * durationTicks);
  pStart.sort();
  const pRow = Float32Array.from(pStart, () => Math.floor(r.next() * 4));
  const pStrength = Float32Array.from(pStart, () => r.next());

  const nNotes = 30000;
  const nStart = new Float64Array(nNotes);
  for (let i = 0; i < nNotes; i++) nStart[i] = Math.floor(r.next() * durationTicks);
  nStart.sort();
  const nEnd = Float64Array.from(nStart, (s) => Math.min(durationTicks, s + Math.round((0.1 + 0.9 * r.next()) * RATE)));
  const nPitch = Float32Array.from(nStart, () => 36 + Math.floor(r.next() * 60));

  const rows = 324;
  const columns = frames;
  const values = new Uint8Array(rows * columns);
  for (let i = 0; i < values.length; i += 4) {
    const x = Math.floor(r.next() * 4294967296);
    values[i] = x & 255;
    values[i + 1] = (x >>> 8) & 255;
    values[i + 2] = (x >>> 16) & 255;
    values[i + 3] = x >>> 24;
  }

  return {
    minutes,
    durationTicks,
    frames,
    signals,
    sections,
    lyrics,
    points: { start: pStart, row: pRow, strength: pStrength, rows: 4 },
    notes: { start: nStart, end: nEnd, pitch: nPitch },
    spectrogram: { rows, columns, values },
  };
}
