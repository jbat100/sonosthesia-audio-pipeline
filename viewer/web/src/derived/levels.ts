// Levels of lowest and highest value (viewer/spec/derived-data.md, sections 1
// and 2.2), packed for the graphics processor: one Float32Array of
// (lowest, highest) pairs holding every level one after the other.
//
// Level 0 is the values themselves (lowest = highest = value) for curves, or
// blocks of `base` samples for the waveform. Each level after has a block per
// `factor` blocks of the one before. An empty block is stored as lowest 3e38,
// highest -3e38 (no NaN or infinity reaches a texture).

export const EMPTY_LO = 3e38;
export const EMPTY_HI = -3e38;

export interface Levels {
  /** (lowest, highest) pairs, level 0 first. */
  data: Float32Array;
  /** Offset of each level, in pairs. */
  offsets: number[];
  /** Number of blocks of each level. */
  counts: number[];
  /** Block size of each level, in values of the source. */
  sizes: number[];
}

/**
 * Builds levels from `lo` and `hi` (the same array for a curve).
 * Level 0 has a block per `base` values; levels are added while the next
 * would have at least `minBlocks` blocks.
 */
export function buildLevels(
  lo: Float32Array,
  hi: Float32Array,
  base: number,
  factor: number,
  minBlocks: number,
): Levels {
  const n = lo.length;
  const { data, offsets, counts, sizes } = layout(Math.ceil(n / base), base, factor, minBlocks);

  // Level 0
  if (base === 1) {
    // A value that is not a number is an empty frame: a break of the line.
    for (let i = 0; i < n; i++) {
      const l = lo[i];
      const h = hi[i];
      data[2 * i] = l === l ? l : EMPTY_LO;
      data[2 * i + 1] = h === h ? h : EMPTY_HI;
    }
  } else {
    for (let b = 0; b < counts[0]; b++) {
      let l = EMPTY_LO;
      let h = EMPTY_HI;
      const end = Math.min(n, (b + 1) * base);
      for (let i = b * base; i < end; i++) {
        if (lo[i] < l) l = lo[i];
        if (hi[i] > h) h = hi[i];
      }
      data[2 * b] = l;
      data[2 * b + 1] = h;
    }
  }
  fillLevels(data, offsets, counts, factor);
  return { data, offsets, counts, sizes };
}

/** The place of every level, level 0 having `blocks` blocks of `base`. */
function layout(blocks: number, base: number, factor: number, minBlocks: number): Levels {
  const counts: number[] = [blocks];
  const sizes: number[] = [base];
  while (Math.floor(counts[counts.length - 1] / factor) >= minBlocks) {
    counts.push(Math.ceil(counts[counts.length - 1] / factor));
    sizes.push(sizes[sizes.length - 1] * factor);
  }
  const offsets: number[] = [];
  let total = 0;
  for (const c of counts) {
    offsets.push(total);
    total += c;
  }
  return { data: new Float32Array(total * 2), offsets, counts, sizes };
}

/** Each level from the one before, level 0 being in place. */
function fillLevels(data: Float32Array, offsets: number[], counts: number[], factor: number): void {
  for (let k = 1; k < counts.length; k++) {
    const src = offsets[k - 1];
    const srcCount = counts[k - 1];
    const dst = offsets[k];
    for (let b = 0; b < counts[k]; b++) {
      let l = EMPTY_LO;
      let h = EMPTY_HI;
      const end = Math.min(srcCount, (b + 1) * factor);
      for (let i = b * factor; i < end; i++) {
        const a = 2 * (src + i);
        if (data[a] < l) l = data[a];
        if (data[a + 1] > h) h = data[a + 1];
      }
      data[2 * (dst + b)] = l;
      data[2 * (dst + b) + 1] = h;
    }
  }
}

/** Levels of a curve: level 0 is its values, a factor of 4, down to 4 blocks. */
export function curveLevels(values: Float32Array): Levels {
  return buildLevels(values, values, 1, 4, 4);
}

/** Waveform levels of derived-data.md, section 1: blocks of 16, factor 4,
 * while the next level has at least 256 blocks. */
export function waveformLevels(lo: Float32Array, hi: Float32Array): Levels {
  return buildLevels(lo, hi, 16, 4, 256);
}

/** Waveform levels (derived-data.md, section 1). */
export const WAVE_BLOCK = 16;
export const WAVE_FACTOR = 4;
export const WAVE_MIN_BLOCKS = 256;

/**
 * Waveform levels built from the audio a piece at a time, so that nothing
 * the length of the track is held but level 0 (a pair per 16 samples).
 * Every piece but the last starts on a multiple of 16 samples.
 */
export class WaveformBuilder {
  readonly levels: Levels;

  constructor(readonly samples: number) {
    this.levels = layout(Math.ceil(samples / WAVE_BLOCK), WAVE_BLOCK, WAVE_FACTOR, WAVE_MIN_BLOCKS);
    const d = this.levels.data;
    for (let i = 0; i < this.levels.counts[0]; i++) {
      d[2 * i] = EMPTY_LO;
      d[2 * i + 1] = EMPTY_HI;
    }
  }

  /** Samples from `at` of the two channels played; `right` null for a mono file. */
  add(at: number, left: Float32Array, right: Float32Array | null): void {
    const d = this.levels.data;
    const r = right ?? left;
    for (let i = 0; i < left.length; i++) {
      const a = left[i];
      const b = r[i];
      const k = 2 * Math.floor((at + i) / WAVE_BLOCK);
      const lo = a < b ? a : b;
      const hi = a < b ? b : a;
      if (lo < d[k]) d[k] = lo;
      if (hi > d[k + 1]) d[k + 1] = hi;
    }
  }

  /** The levels above 0, once every piece is in. */
  finish(): Levels {
    fillLevels(this.levels.data, this.levels.offsets, this.levels.counts, WAVE_FACTOR);
    return this.levels;
  }
}

/** What a view of the waveform draws (derived-data.md, section 1). */
export interface WaveView {
  /** The level, or -1 for the samples. */
  level: number;
  /** Samples per point: the block size, or 1. */
  size: number;
  /** Blocks (or samples) drawn: [first, end). */
  first: number;
  end: number;
}

/**
 * Samples `first` to `last` drawn on `pixels` pixels: the coarsest level
 * whose block is no larger than `(last - first) / pixels`, or the samples
 * when even level 0 is larger. The range is kept within the audio first.
 */
export function waveView(levels: Levels, samples: number, first: number, last: number, pixels: number): WaveView {
  const a = Math.max(0, first);
  const b = Math.min(samples, last);
  const per = (b - a) / Math.max(1, pixels);
  let level = -1;
  for (let k = 0; k < levels.sizes.length; k++) if (levels.sizes[k] <= per) level = k;
  if (level < 0) return { level, size: 1, first: Math.floor(a), end: Math.ceil(b) };
  const size = levels.sizes[level];
  return { level, size, first: Math.floor(a / size), end: Math.min(levels.counts[level], Math.ceil(b / size)) };
}
