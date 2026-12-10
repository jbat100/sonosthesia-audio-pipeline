// The range on view (window.md, section 3), in seconds: one for the window,
// shared by every lane, the ruler and the navigator.

export const MIN_WIDTH = 0.01;
/** A notch of the wheel scales the width by about this much. */
export const ZOOM_NOTCH = 4 / 3;

export class TimeRange {
  t0 = 0;
  t1 = 1;
  duration = 1;

  /** 2% of the duration. */
  get pad(): number {
    return 0.02 * this.duration;
  }

  get width(): number {
    return this.t1 - this.t0;
  }

  /** A new track, shown whole. */
  reset(duration: number): void {
    this.duration = Math.max(duration, 1e-3);
    this.t0 = 0;
    this.t1 = this.duration;
  }

  /** Sets the range, kept within the limits; true when it changed. */
  set(t0: number, t1: number): boolean {
    const pad = this.pad;
    let width = Math.min(Math.max(t1 - t0, MIN_WIDTH), this.duration + 2 * pad);
    if (!Number.isFinite(width)) width = this.duration;
    const lo = -pad;
    const hi = this.duration + pad - width;
    const start = Math.min(Math.max(t0, lo), Math.max(lo, hi));
    if (start === this.t0 && start + width === this.t1) return false;
    this.t0 = start;
    this.t1 = start + width;
    return true;
  }

  /** Scales the width by `factor` about the time `at`, which stays where it is. */
  zoom(factor: number, at: number): boolean {
    const width = Math.min(Math.max(this.width * factor, MIN_WIDTH), this.duration + 2 * this.pad);
    const f = (at - this.t0) / this.width;
    return this.set(at - f * width, at - f * width + width);
  }

  /** Moves the range by `dt` seconds. */
  pan(dt: number): boolean {
    return this.set(this.t0 + dt, this.t1 + dt);
  }

  whole(): boolean {
    return this.set(0, this.duration);
  }
}
