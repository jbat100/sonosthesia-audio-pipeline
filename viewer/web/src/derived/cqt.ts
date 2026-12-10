// The spectrogram of viewer/spec/derived-data.md, section 3, by the method of
// viewer/web/PLAN.md, section 4.8:
//
// 1. Rows are taken 36 at a time from the top. The top group is computed on
//    the signal as it is; each group below on the signal halved in rate once
//    more (a symmetric low-pass filter, then every other sample), with the
//    hop halved too.
// 2. For a group, one FFT per column gives all its rows: each row is the
//    product of the spectrum with the transform of its window, kept as a
//    short list of bins. Two columns share one complex FFT.
// 3. Column c stays centred on sample c * hop: the filter is symmetric and
//    sample j of a halved signal is centred on sample 2j of the one before.
// 4. Values are scaled as section 3.2 has them, then made 8-bit with the
//    peak of the whole grid (section 3.3).
//
// Imports nothing of the browser.

import { FFT } from "./fft";

export const BINS_PER_OCTAVE = 36;
export const OCTAVES = 9;
export const HOP = 512;
export const DB_RANGE = 80;

export interface Grid {
  rate: number;
  samples: number;
  rows: number;
  columns: number;
  lowMidi: number;
  /** Frequency of each row, in Hz. */
  freqs: Float64Array;
  /** Number of groups of rows (the last, lowest one may be short). */
  groups: number;
  /** Q of section 3.2. */
  q: number;
}

export function spectrogramGrid(rate: number, samples: number, tuning = 0): Grid {
  const lowMidi = 24 + tuning - 1 / 3;
  const f0 = 440 * 2 ** ((lowMidi - 69) / 12);
  const room = Math.floor(BINS_PER_OCTAVE * Math.log2((0.45 * rate) / f0));
  const rows = Math.max(BINS_PER_OCTAVE, Math.min(OCTAVES * BINS_PER_OCTAVE, room));
  const freqs = new Float64Array(rows);
  for (let k = 0; k < rows; k++) freqs[k] = f0 * 2 ** (k / BINS_PER_OCTAVE);
  const r = 2 ** (1 / BINS_PER_OCTAVE);
  return {
    rate,
    samples,
    rows,
    columns: 1 + Math.floor(samples / HOP),
    lowMidi,
    freqs,
    groups: Math.ceil(rows / BINS_PER_OCTAVE),
    q: (r * r + 1) / (r * r - 1),
  };
}

/** Rows of group g (0 is the top): [first, end). */
export function groupRows(grid: Grid, g: number): [number, number] {
  const end = grid.rows - BINS_PER_OCTAVE * g;
  return [Math.max(0, end - BINS_PER_OCTAVE), end];
}

// ---------------------------------------------------------------- halving

function besselI0(x: number): number {
  let sum = 1;
  let term = 1;
  for (let k = 1; k < 50; k++) {
    term *= (x / (2 * k)) * (x / (2 * k));
    sum += term;
    if (term < 1e-12 * sum) break;
  }
  return sum;
}

/**
 * The low-pass filter used before halving the rate, as taps h[-M..M] (index
 * i + M). A Kaiser-windowed sinc cut at a quarter of the rate, with a
 * transition wide enough to keep the rows of the next group clean: they
 * reach `ratio` of their rate (the top row's frequency over the rate) plus the
 * main lobe of their window.
 */
export function halvingFilter(ratio: number, attenuation = 90): Float64Array {
  const pass = Math.min(0.24, (ratio * (1 + 2 / 51.94)) / 2); // in units of the rate before halving
  const width = 0.5 - 2 * pass;
  const beta = 0.1102 * (attenuation - 8.7);
  let taps = Math.ceil((attenuation - 8) / (2.285 * 2 * Math.PI * width)) + 1;
  if (taps % 2 === 0) taps++;
  const m = (taps - 1) / 2;
  const h = new Float64Array(taps);
  const i0b = besselI0(beta);
  let sum = 0;
  for (let i = -m; i <= m; i++) {
    const s = i === 0 ? 0.5 : Math.sin(Math.PI * 0.5 * i) / (Math.PI * i);
    const r = i / (m + 1);
    const w = besselI0(beta * Math.sqrt(1 - r * r)) / i0b;
    h[i + m] = s * w;
    sum += s * w;
  }
  for (let i = 0; i < taps; i++) h[i] /= sum;
  return h;
}

/** Halves the rate: y[j] = sum of h[i] x[2j + i], x 0 outside. */
export function halve(x: Float32Array, h: Float64Array): Float32Array {
  const n = x.length;
  const m = (h.length - 1) / 2;
  const out = new Float32Array(Math.ceil(n / 2));
  // The filter is symmetric, and a half-band filter is zero at even
  // distances from the centre: keep the distances d > 0 whose tap is not
  // zero, and fold the two sides, h[d] * (x[c - d] + x[c + d]).
  const h0 = h[m];
  const dist: number[] = [];
  const val: number[] = [];
  for (let d = 1; d <= m; d++) {
    if (Math.abs(h[m + d]) > 1e-12) {
      dist.push(d);
      val.push(h[m + d]);
    }
  }
  const taps = dist.length;
  const td = Int32Array.from(dist);
  const tv = Float64Array.from(val);
  for (let j = 0; j < out.length; j++) {
    const c = 2 * j;
    let acc = h0 * x[c];
    if (c - m >= 0 && c + m < n) {
      for (let t = 0; t < taps; t++) acc += tv[t] * (x[c - td[t]] + x[c + td[t]]);
    } else {
      for (let t = 0; t < taps; t++) {
        const a = c - td[t];
        const b = c + td[t];
        acc += tv[t] * ((a >= 0 ? x[a] : 0) + (b < n ? x[b] : 0));
      }
    }
    out[j] = acc;
  }
  return out;
}

/** The signals of every group: [mono, halved once, halved twice, …]. */
export function groupSignals(grid: Grid, mono: Float32Array): Float32Array[] {
  const ratio = grid.freqs[grid.rows - 1] / grid.rate;
  const h = halvingFilter(ratio);
  const out = [mono];
  for (let g = 1; g < grid.groups; g++) out.push(halve(out[g - 1], h));
  return out;
}

// ---------------------------------------------------------------- a group

interface RowKernel {
  bins: Int32Array;
  /** G[j] / N, real and imaginary, for each bin kept. */
  re: Float64Array;
  im: Float64Array;
  /** sqrt of the window length at the original rate. */
  scale: number;
}

function fftSizeFor(grid: Grid, g: number): number {
  const [first] = groupRows(grid, g);
  const longest = (grid.q * grid.rate) / grid.freqs[first] / 2 ** g;
  let n = 64;
  while (n < longest + 2) n *= 2;
  return n;
}

function rowKernels(grid: Grid, g: number, fft: FFT, threshold: number): RowKernel[] {
  const n = fft.size;
  const rateG = grid.rate / 2 ** g;
  const [first, end] = groupRows(grid, g);
  const re = new Float64Array(n);
  const im = new Float64Array(n);
  const kernels: RowKernel[] = [];
  for (let k = first; k < end; k++) {
    const f = grid.freqs[k];
    const length = (grid.q * grid.rate) / f; // N[k] at the original rate
    const h = Math.max(1, Math.floor(length / 2 ** g / 2));
    re.fill(0);
    im.fill(0);
    let sum = 0;
    for (let j = 0; j < 2 * h; j++) sum += 0.5 - 0.5 * Math.cos((2 * Math.PI * j) / (2 * h));
    // conj(K): K[n] = w e^{-i phi}, placed with its centre at n / 2
    for (let j = 0; j < 2 * h; j++) {
      const m = j - h;
      const w = (0.5 - 0.5 * Math.cos((2 * Math.PI * j) / (2 * h))) / sum;
      const phi = (2 * Math.PI * f * m) / rateG;
      const p = n / 2 + m;
      re[p] = w * Math.cos(phi);
      im[p] = w * Math.sin(phi); // conj of e^{-i phi}
    }
    fft.forward(re, im);
    // G = conj(FFT(conj K)); sum_n seg[n] K[n] = (1/N) sum_j SEG[j] G[j]
    let peak = 0;
    for (let j = 0; j < n; j++) peak = Math.max(peak, Math.hypot(re[j], im[j]));
    const bins: number[] = [];
    const gr: number[] = [];
    const gi: number[] = [];
    for (let j = 0; j < n; j++) {
      if (Math.hypot(re[j], im[j]) >= threshold * peak) {
        bins.push(j);
        gr.push(re[j] / n);
        gi.push(-im[j] / n);
      }
    }
    kernels.push({
      bins: Int32Array.from(bins),
      re: Float64Array.from(gr),
      im: Float64Array.from(gi),
      scale: Math.sqrt(length),
    });
  }
  return kernels;
}

/**
 * The magnitudes X of the rows of group g, from its signal: rows of the
 * group (lowest first) by columns, as section 3.2 scales them.
 */
export function computeGroup(grid: Grid, g: number, signal: Float32Array, threshold = 3e-4): Float32Array {
  const n = fftSizeFor(grid, g);
  const fft = new FFT(n);
  const kernels = rowKernels(grid, g, fft, threshold);
  const rowsHere = kernels.length;
  const cols = grid.columns;
  const hop = HOP / 2 ** g;
  const out = new Float32Array(rowsHere * cols);
  const re = new Float64Array(n);
  const im = new Float64Array(n);
  const len = signal.length;
  const halfN = n / 2;

  const fill = (buf: Float64Array, c: number) => {
    const a = c * hop - halfN;
    if (a >= 0 && a + n <= len) {
      for (let i = 0; i < n; i++) buf[i] = signal[a + i];
    } else {
      for (let i = 0; i < n; i++) {
        const s = a + i;
        buf[i] = s >= 0 && s < len ? signal[s] : 0;
      }
    }
  };

  for (let c = 0; c < cols; c += 2) {
    fill(re, c);
    const pair = c + 1 < cols;
    if (pair) fill(im, c + 1);
    else im.fill(0);
    fft.forward(re, im);
    // Z = X1 + i X2: X1[j] = (Z[j] + conj Z[N-j]) / 2, X2[j] = (Z[j] - conj Z[N-j]) / 2i
    for (let r = 0; r < rowsHere; r++) {
      const kern = kernels[r];
      const bins = kern.bins;
      const gr = kern.re;
      const gi = kern.im;
      let s1r = 0;
      let s1i = 0;
      let s2r = 0;
      let s2i = 0;
      for (let b = 0; b < bins.length; b++) {
        const j = bins[b];
        const jj = j === 0 ? 0 : n - j;
        const zr = re[j];
        const zi = im[j];
        const wr = re[jj];
        const wi = -im[jj]; // conj Z[N-j]
        const x1r = 0.5 * (zr + wr);
        const x1i = 0.5 * (zi + wi);
        // (Z - conjZ') / 2i = (dr + i di) / 2i = (di - i dr) / 2
        const x2r = 0.5 * (zi - wi);
        const x2i = -0.5 * (zr - wr);
        s1r += x1r * gr[b] - x1i * gi[b];
        s1i += x1r * gi[b] + x1i * gr[b];
        s2r += x2r * gr[b] - x2i * gi[b];
        s2i += x2r * gi[b] + x2i * gr[b];
      }
      out[r * cols + c] = kern.scale * Math.sqrt(s1r * s1r + s1i * s1i);
      if (pair) out[r * cols + c + 1] = kern.scale * Math.sqrt(s2r * s2r + s2i * s2i);
    }
  }
  return out;
}

/** The largest value of an array. */
export function peakOf(values: Float32Array): number {
  let p = 0;
  for (let i = 0; i < values.length; i++) if (values[i] > p) p = values[i];
  return p;
}

/**
 * The 8-bit grid of section 3.3 from the magnitudes of every group (group 0
 * first, as computeGroup returns them): rows by columns, row 0 (the lowest
 * pitch) first.
 */
export function quantise(grid: Grid, groups: Float32Array[]): Uint8Array {
  const out = new Uint8Array(grid.rows * grid.columns);
  let peak = 0;
  for (const g of groups) peak = Math.max(peak, peakOf(g));
  if (!(peak > 0)) return out;
  const floor = peak * 10 ** (-DB_RANGE / 20);
  const cols = grid.columns;
  for (let g = 0; g < groups.length; g++) {
    const [first] = groupRows(grid, g);
    quantiseInto(groups[g], peak, floor, out, first * cols);
  }
  return out;
}

/** Makes magnitudes 8-bit against a peak, written into `out` from `at`. */
export function quantiseInto(values: Float32Array, peak: number, floor: number, out: Uint8Array, at: number): void {
  const k = 255 / DB_RANGE;
  for (let i = 0; i < values.length; i++) {
    const db = 20 * Math.log10(Math.max(values[i], floor) / peak);
    out[at + i] = Math.round((db + DB_RANGE) * k);
  }
}

/** The whole spectrogram on one thread: for tests and for Node. */
export function spectrogram(mono: Float32Array, rate: number, tuning = 0): { grid: Grid; values: Uint8Array } {
  const grid = spectrogramGrid(rate, mono.length, tuning);
  const signals = groupSignals(grid, mono);
  const groups = signals.map((s, g) => computeGroup(grid, g, s));
  return { grid, values: quantise(grid, groups) };
}
