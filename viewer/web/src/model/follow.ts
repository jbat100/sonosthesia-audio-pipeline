// Follow modes (window.md, section 6) and the targets of the Left and Right
// keys (window.md, section 7), in seconds.

export type FollowMode = "off" | "page" | "centred";
export const FOLLOW_MODES: readonly FollowMode[] = ["off", "page", "centred"];

export function nextFollow(mode: FollowMode): FollowMode {
  return FOLLOW_MODES[(FOLLOW_MODES.indexOf(mode) + 1) % FOLLOW_MODES.length];
}

/** The range a follow mode asks for with the playhead at `p`, or null to keep it. */
export function followRange(mode: FollowMode, t0: number, t1: number, p: number): [number, number] | null {
  const w = t1 - t0;
  if (mode === "page") return p < t0 || p >= t1 ? [p, p + w] : null;
  if (mode === "centred") return [p - w / 2, p + w / 2];
  return null;
}

/** Times within this of the playhead are not a target. */
export const STEP_EPSILON = 0.0001;
/** The move when there is no target. */
export const STEP_FALLBACK = 5;

/**
 * Where Left (`dir` -1) or Right (+1) moves the playhead `t`: the last time
 * before `t - 0.0001` or the first after `t + 0.0001` among `times` (each
 * array sorted, in seconds); else 5 seconds back or on. Kept between 0 and
 * `duration`.
 */
export function stepTarget(times: ArrayLike<number>[], t: number, dir: -1 | 1, duration: number): number {
  let best: number | null = null;
  for (const a of times) {
    if (dir < 0) {
      const i = upperBound(a, t - STEP_EPSILON - 1e-12) - 1;
      // the last strictly before t - eps
      let k = i;
      while (k >= 0 && !(a[k] < t - STEP_EPSILON)) k--;
      if (k >= 0 && (best === null || a[k] > best)) best = a[k];
    } else {
      let k = upperBound(a, t + STEP_EPSILON);
      while (k < a.length && !(a[k] > t + STEP_EPSILON)) k++;
      if (k < a.length && (best === null || a[k] < best)) best = a[k];
    }
  }
  const to = best ?? t + dir * STEP_FALLBACK;
  return Math.min(Math.max(to, 0), duration);
}

function upperBound(a: ArrayLike<number>, t: number): number {
  let lo = 0;
  let hi = a.length;
  while (lo < hi) {
    const mid = (lo + hi) >>> 1;
    if (a[mid] <= t) lo = mid + 1;
    else hi = mid;
  }
  return lo;
}
