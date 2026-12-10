// The range on view in the form the shaders take (PLAN.md, section 4.3,
// precision): every time is a double here; the shaders get the left edge as a
// whole tick and a fraction, and ticks per pixel.

export class View {
  /** Range on view, in ticks (doubles). */
  t0 = 0;
  t1 = 1;
  /** Width of the plot, in device pixels. */
  width = 1;
  leftTick = 0;
  leftFrac = 0;
  ticksPerPixel = 1;

  set(t0Ticks: number, t1Ticks: number, widthPx: number): void {
    this.t0 = t0Ticks;
    this.t1 = t1Ticks;
    this.width = Math.max(1, widthPx);
    this.leftTick = Math.floor(t0Ticks);
    this.leftFrac = t0Ticks - this.leftTick;
    this.ticksPerPixel = (t1Ticks - t0Ticks) / this.width;
  }

  /** Pixel of a tick, from the left of the plot. */
  px(tick: number): number {
    return (tick - this.t0) / this.ticksPerPixel;
  }
}
