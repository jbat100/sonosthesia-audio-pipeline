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
  const counts: number[] = [Math.ceil(n / base)];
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
  const data = new Float32Array(total * 2);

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
  // Each level from the one before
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
  return { data, offsets, counts, sizes };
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
