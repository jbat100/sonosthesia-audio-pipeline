// The arithmetic of the ruler and the grid (drawing.md, sections 6 and 7),
// without the graphics processor. Times are in seconds, distances in
// logical pixels.

import { roundHalfEven } from "./pages";
import { fixed } from "./pyfmt";

/** Round steps of the time ticks, in seconds. */
export const TIME_STEPS = [
  0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10, 15, 30, 60, 120, 300, 600, 900, 1800, 3600,
];

/** Time labels are at least this far apart, in logical pixels. */
export const TIME_LABEL_SPACING = 72;

/** Numbered bars are at least this far apart (section 6). */
export const BAR_LABEL_SPACING = 38;

/** The step of the time ticks for `pxPerSecond` logical pixels a second. */
export function timeStep(pxPerSecond: number): number {
  for (const s of TIME_STEPS) if (s * pxPerSecond >= TIME_LABEL_SPACING) return s;
  return TIME_STEPS[TIME_STEPS.length - 1];
}

/**
 * A time as the ruler writes it: `m:ss` when the ticks are a second or
 * more apart, `m:ss.s` from a tenth of a second, `m:ss.sss` below (the Qt
 * viewer's TimeAxis, rounding as Python does).
 */
export function timeText(v: number, step: number): string {
  const sign = v < 0 ? "-" : "";
  v = Math.abs(v);
  const minutes = Math.floor(v / 60);
  const seconds = v - 60 * minutes;
  if (step >= 1) return `${sign}${minutes}:${String(roundHalfEven(seconds)).padStart(2, "0")}`;
  if (step >= 0.1) return `${sign}${minutes}:${fixed(seconds, 1).padStart(4, "0")}`;
  return `${sign}${minutes}:${fixed(seconds, 3).padStart(6, "0")}`;
}

/** The first tick of a step at or after `t0`, as a whole number of steps. */
export function firstTick(t0: number, step: number): number {
  return Math.ceil(t0 / step - 1e-9);
}

/**
 * The step of the numbered bars: the smallest of 1, 2, 4, 8, … that puts
 * them at least 38 pixels apart, the bars on view being `spacing` apart on
 * average.
 */
export function barStep(spacing: number): number {
  let step = 1;
  while (spacing * step < BAR_LABEL_SPACING && step < 1 << 20) step *= 2;
  return step;
}

/** A bar is numbered when `number mod step = 1 mod step` (Python's mod). */
export function numbered(n: number, step: number): boolean {
  const mod = (a: number) => ((a % step) + step) % step;
  return mod(n) === mod(1);
}

/** The first index whose value is at or after `t` in a sorted array. */
export function lower(a: ArrayLike<number>, t: number, lo = 0, hi = a.length): number {
  while (lo < hi) {
    const mid = (lo + hi) >>> 1;
    if (a[mid] < t) lo = mid + 1;
    else hi = mid;
  }
  return lo;
}

/** The first index whose value is after `t` in a sorted array. */
export function upper(a: ArrayLike<number>, t: number, lo = 0, hi = a.length): number {
  while (lo < hi) {
    const mid = (lo + hi) >>> 1;
    if (a[mid] <= t) lo = mid + 1;
    else hi = mid;
  }
  return lo;
}

/**
 * The median spacing of the times on view [i0, i1) and the one before, as
 * the Qt viewer's grid takes it; `scratch` is reused between frames and
 * grows when needed. Null when there are fewer than two times.
 */
export class MedianSpacing {
  private scratch = new Float64Array(256);

  of(times: ArrayLike<number>, i0: number, i1: number): number | null {
    const a = Math.max(0, i0 - 1);
    const b = Math.min(times.length, i1 + 1);
    const n = b - a - 1;
    if (n < 1) return null;
    if (this.scratch.length < n) this.scratch = new Float64Array(2 * n);
    const d = this.scratch;
    for (let i = 0; i < n; i++) d[i] = times[a + i + 1] - times[a + i];
    const hi = select(d, n, n >> 1);
    if (n % 2) return hi;
    // the largest of the lower half, which select() left below n / 2
    let lo = d[0];
    for (let i = 1; i < n >> 1; i++) if (d[i] > lo) lo = d[i];
    return (lo + hi) / 2;
  }
}

/** The k-th smallest of a[0..n), in place (Hoare's selection). */
function select(a: Float64Array, n: number, k: number): number {
  let lo = 0;
  let hi = n - 1;
  while (lo < hi) {
    const pivot = a[(lo + hi) >>> 1];
    let i = lo;
    let j = hi;
    while (i <= j) {
      while (a[i] < pivot) i++;
      while (a[j] > pivot) j--;
      if (i <= j) {
        const t = a[i];
        a[i] = a[j];
        a[j] = t;
        i++;
        j--;
      }
    }
    if (k <= j) hi = j;
    else if (k >= i) lo = i;
    else break;
  }
  return a[k];
}
