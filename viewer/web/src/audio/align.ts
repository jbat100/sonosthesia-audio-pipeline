// The alignment check (viewer/spec/audio.md, section 3): the offset by which
// the decoded audio is late against the analysis, found from `mix.peak`.
// Pure: tested in Node on synthetic audio and in the browser on
// fixtures/track (C10).
//
// For each frame used, the sliding maximum of the magnitude over `hop`
// samples is computed once over the whole span of offsets searched (van Herk
// and Gil-Werman: two passes, no branch per offset), then each offset is a
// comparison. The comparison is made on magnitudes, not in dB: `|20 log10 M
// - S| <= 0.05` is `10^((S-0.05)/20) <= M <= 10^((S+0.05)/20)`, and the
// floor of -80 dB never matters since only frames above -60 dB are used.

import { fixed, percent } from "../model/pyfmt";
import type { XasModel } from "../model/signals";
import type { Check } from "../model/summary";

export const PEAK_SIGNAL = "mix.peak";
export const PEAK_TOLERANCE = 0.05;
export const PEAK_FLOOR = -60;
/** Fewer frames above the floor than this and the check is skipped. */
export const MIN_FRAMES = 200;
/** Frames used at most, spread evenly over the track. */
export const MAX_FRAMES = 2000;
/** The search runs over this share of the rate on each side of 0. */
export const SEARCH = 0.1;
/** A match at or above this is trusted. */
export const TRUSTED = 0.9;

/** What the check needs of the XAS file: the hop and the stored peaks, in dB. */
export interface Peaks {
  hop: number;
  values: Float32Array;
}

/** `mix.peak` and the hop, or why the check is skipped. */
export function peaksOf(model: XasModel): Peaks | string {
  const s = model.get(PEAK_SIGNAL);
  if (!s?.component || s.data.kind !== "continuous") return `no ${PEAK_SIGNAL}`;
  const hop = (model.descriptor as { analysisHop?: unknown }).analysisHop;
  if (typeof hop !== "number" || !(hop > 0) || s.data.descriptor.periodTicks !== hop) return `the period of ${PEAK_SIGNAL} is not the hop`;
  const values = s.component.data.values;
  let above = 0;
  for (let i = 0; i < values.length; i++) if (values[i] > PEAK_FLOOR) above++;
  if (above < MIN_FRAMES) return `fewer than ${MIN_FRAMES} frames above ${PEAK_FLOOR} dB`;
  return { hop, values };
}

/** The frames used: those above the floor, at most `max`, spread evenly. */
export function framesUsed(values: Float32Array, max = MAX_FRAMES): Int32Array {
  const above: number[] = [];
  for (let i = 0; i < values.length; i++) if (values[i] > PEAK_FLOOR) above.push(i);
  if (above.length <= max) return Int32Array.from(above);
  const out = new Int32Array(max);
  for (let j = 0; j < max; j++) out[j] = above[Math.floor((j * above.length) / max)];
  return out;
}

/**
 * match(d) for every whole d in [lo, hi], computed a slice of frames at a
 * time so that a caller can spread it over frames of the display.
 * `channels` is every channel of the audio kept (audio.md, section 1).
 */
export class PeakMatcher {
  readonly counts: Int32Array;
  private readonly frames: Int32Array;
  private next = 0;
  private readonly m: Float32Array;
  private readonly g: Float32Array;
  private readonly h: Float32Array;
  private readonly length: number;

  constructor(
    private readonly channels: Float32Array[],
    private readonly peaks: Peaks,
    readonly lo: number,
    readonly hi: number,
    frames?: Int32Array,
  ) {
    this.frames = frames ?? framesUsed(peaks.values);
    this.counts = new Int32Array(hi - lo + 1);
    this.length = channels.length ? channels[0].length : 0;
    const span = hi - lo + peaks.hop;
    this.m = new Float32Array(span);
    this.g = new Float32Array(span);
    this.h = new Float32Array(span);
  }

  get used(): number {
    return this.frames.length;
  }

  get done(): boolean {
    return this.next >= this.frames.length;
  }

  /** Works until `deadline` (performance.now() time) or the end; returns whether done. */
  work(deadline = Infinity, now: () => number = () => performance.now()): boolean {
    const hop = this.peaks.hop;
    const half = Math.floor(hop / 2);
    const { m, g, h, channels, length, counts, lo } = this;
    const span = m.length;
    const offsets = counts.length;
    while (this.next < this.frames.length) {
      const i = this.frames[this.next++];
      const s = this.peaks.values[i];
      const low = 10 ** ((s - PEAK_TOLERANCE) / 20);
      const high = 10 ** ((s + PEAK_TOLERANCE) / 20);
      // m over [a + lo, a + hi + hop): the largest magnitude of any channel, 0 outside
      const first = i * hop - half + lo;
      for (let k = 0; k < span; k++) {
        const n = first + k;
        let v = 0;
        if (n >= 0 && n < length) {
          for (let c = 0; c < channels.length; c++) {
            const x = Math.abs(channels[c][n]);
            if (x > v) v = x;
          }
        }
        m[k] = v;
      }
      // g: running maximum from the start of each block of hop; h: from its end
      for (let b = 0; b < span; b += hop) {
        const e = Math.min(span, b + hop);
        let run = 0;
        for (let k = b; k < e; k++) {
          if (m[k] > run) run = m[k];
          g[k] = run;
        }
        run = 0;
        for (let k = e - 1; k >= b; k--) {
          if (m[k] > run) run = m[k];
          h[k] = run;
        }
      }
      // the maximum over [k, k + hop) is max(h[k], g[k + hop - 1])
      for (let j = 0; j < offsets; j++) {
        const a = h[j];
        const b = g[j + hop - 1];
        const top = a > b ? a : b;
        if (top >= low && top <= high) counts[j]++;
      }
      if ((this.next & 15) === 0 && now() >= deadline) break;
    }
    return this.done;
  }

  match(d: number): number {
    return this.frames.length ? this.counts[d - this.lo] / this.frames.length : 0;
  }

  /** d*: the highest match; of equal ones, the smallest in magnitude. */
  best(): { offset: number; match: number } {
    let offset = 0;
    let top = -1;
    for (let j = 0; j < this.counts.length; j++) {
      const d = this.lo + j;
      const c = this.counts[j];
      if (c > top || (c === top && Math.abs(d) < Math.abs(offset))) {
        top = c;
        offset = d;
      }
    }
    return { offset, match: this.match(offset) };
  }
}

export interface Alignment {
  offset: number;
  match: number;
  trusted: boolean;
}

/** The search of section 3.2, done at once (for tests and short tracks). */
export function align(channels: Float32Array[], peaks: Peaks, rate: number): Alignment {
  const reach = Math.trunc(SEARCH * rate);
  const matcher = new PeakMatcher(channels, peaks, -reach, reach);
  matcher.work();
  return result(matcher);
}

export function result(matcher: PeakMatcher): Alignment {
  const { offset, match } = matcher.best();
  return { offset, match, trusted: match >= TRUSTED };
}

/** The check of section 3.3. */
export function alignmentCheck(a: Alignment, rate: number): Check {
  if (!a.trusted) {
    return {
      key: "alignment", ok: false,
      message: `The audio does not line up with the analysis (${percent(a.match, 0)} of the frames agree at best); times cannot be trusted.`,
    };
  }
  if (a.offset === 0) return { key: "alignment", ok: true, message: "Sample 0 of the audio is tick 0 of the file." };
  const way = a.offset > 0 ? "later" : "earlier";
  const n = Math.abs(a.offset);
  return {
    key: "alignment", ok: false,
    message: `This decoder places the audio ${n} samples (${fixed((n / rate) * 1000, 1)} ms) ${way} than the analysis did; the viewer has moved it to match.`,
  };
}
