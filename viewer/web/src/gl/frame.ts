// A frame (PLAN.md, section 4.3): the ruler and the lanes on view, each in
// its viewport and scissor rectangle, from data already on the graphics
// processor; then the grid and the playhead (drawing.md, sections 6 and 7).
// Sizes come in logical pixels and are made device pixels here.

import { barStep, firstTick, lower, MedianSpacing, numbered, timeStep, timeText, upper } from "../model/ruler";
import type { Gpu } from "./gpu";
import type { LaneGl } from "./lane";
import type { NavigatorGl } from "./navigator";
import { RectMode, rectStyle, type RectLayer } from "./rects";
import { AXIS, hex, INK, PLANE, SECONDARY, SURFACE, WARNING } from "./theme";
import { View } from "./view";

export interface Box {
  x: number;
  y: number;
  w: number;
  h: number;
}

export interface LaneSlot {
  lane: LaneGl;
  /** The plot, in logical pixels of the window. */
  box: Box;
  /** The vertical axis, when it is not the plan's. */
  axis?: [number, number];
}

/** The bars and beats of a file, for the ruler and the grid. */
export interface MetreTicks {
  /** Bar lines in seconds and in ticks; the text of each bar's number. */
  bars: Float64Array;
  barTicks: Float64Array;
  barText: string[];
  barNumber: Int32Array;
  beats: Float64Array;
  beatTicks: Float64Array;
}

export interface FrameInput {
  /** Ticks a second. */
  rate: number;
  /** The range on view, in seconds. */
  t0: number;
  t1: number;
  /** Device pixels to a logical one. */
  scale: number;
  /** The ruler's plot, or null. */
  ruler: Box | null;
  /** The lanes in view and the box they are clipped to. */
  lanes: LaneSlot[];
  clip: Box;
  grid: boolean;
  playhead: number;
  /** The playhead is under the pointer. */
  hot: boolean;
  /** The navigator's plot, and whether the pointer is over its frame. */
  navigator: { gl: NavigatorGl; box: Box; hot: boolean } | null;
}

const C_PLANE = hex(PLANE);
const C_SURFACE = hex(SURFACE);
const C_INK = hex(INK);
const C_SECONDARY = hex(SECONDARY);
const C_AXIS = hex(AXIS);
const C_HOT = hex(WARNING);

export class Frame {
  readonly view = new View();
  private metre: MetreTicks | null = null;
  private barLayer: RectLayer | null = null;
  private beatLayer: RectLayer | null = null;
  private readonly spacing = new MedianSpacing();
  private readonly gridStyle = rectStyle(RectMode.Line);
  private readonly timeTexts = new Map<number, string>();
  private textStep = 0;
  /** The last frame's spacing of bars and beats on view, in logical pixels (for tests). */
  barSpacing: number | null = null;
  beatSpacing: number | null = null;

  constructor(private gpu: Gpu) {}

  /** A new context: what was uploaded is gone. */
  reset(gpu: Gpu): void {
    this.gpu = gpu;
    this.barLayer = this.beatLayer = null;
    if (this.metre) this.setMetre(this.metre);
  }

  setMetre(m: MetreTicks | null): void {
    const g = this.gpu;
    if (this.barLayer) g.inkRects.delete(this.barLayer);
    if (this.beatLayer) g.inkRects.delete(this.beatLayer);
    this.barLayer = this.beatLayer = null;
    this.metre = m;
    if (!m) return;
    const layer = (ticks: Float64Array) => {
      const n = ticks.length;
      const zeros = new Float32Array(n);
      return g.inkRects.upload(ticks, ticks, zeros, zeros, zeros, new Float32Array(n).fill(1));
    };
    this.barLayer = layer(m.barTicks);
    this.beatLayer = layer(m.beatTicks);
  }

  draw(f: FrameInput): void {
    const g = this.gpu;
    const gl = g.gl;
    const s = f.scale;
    const H = gl.drawingBufferHeight;
    const W = gl.drawingBufferWidth;
    gl.disable(gl.SCISSOR_TEST);
    gl.viewport(0, 0, W, H);
    gl.clearColor(C_PLANE[0], C_PLANE[1], C_PLANE[2], 1);
    gl.clear(gl.COLOR_BUFFER_BIT);
    gl.enable(gl.BLEND);
    gl.blendFuncSeparate(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA, gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
    gl.enable(gl.SCISSOR_TEST);

    const plotW = Math.round((f.ruler?.w ?? f.clip.w) * s);
    this.view.set(f.t0 * f.rate, f.t1 * f.rate, plotW);
    const view = this.view;
    const pxPerSecond = f.rate / view.ticksPerPixel / s;

    // the grid's spacing, once a frame (the median of what is on view)
    const m = this.metre;
    this.barSpacing = this.beatSpacing = null;
    if (m && f.grid) {
      const b0 = lower(m.bars, f.t0);
      const b1 = upper(m.bars, f.t1);
      const bs = b1 > b0 ? this.spacing.of(m.bars, b0, b1) : null;
      this.barSpacing = bs === null ? null : bs * pxPerSecond;
      const k0 = lower(m.beats, f.t0);
      const k1 = upper(m.beats, f.t1);
      const ks = k1 > k0 ? this.spacing.of(m.beats, k0, k1) : null;
      this.beatSpacing = ks === null ? null : ks * pxPerSecond;
    }

    if (f.ruler) this.drawRuler(f, f.ruler, pxPerSecond);
    if (f.navigator) {
      const b = f.navigator.box;
      const x = Math.round(b.x * s);
      const y = Math.round(b.y * s);
      const w = Math.round((b.x + b.w) * s) - x;
      const h = Math.round((b.y + b.h) * s) - y;
      if (w > 0 && h > 0) {
        gl.viewport(x, H - y - h, w, h);
        gl.scissor(x, H - y - h, w, h);
        gl.clearColor(C_SURFACE[0], C_SURFACE[1], C_SURFACE[2], 1);
        gl.clear(gl.COLOR_BUFFER_BIT);
        f.navigator.gl.draw(x, H - y - h, w, h, s, f.t0, f.t1, f.playhead, f.navigator.hot);
      }
    }

    const cx0 = Math.round(f.clip.x * s);
    const cy0 = Math.round(f.clip.y * s);
    const cx1 = Math.round((f.clip.x + f.clip.w) * s);
    const cy1 = Math.round((f.clip.y + f.clip.h) * s);
    for (const slot of f.lanes) {
      const x = Math.round(slot.box.x * s);
      const y = Math.round(slot.box.y * s);
      const w = Math.round((slot.box.x + slot.box.w) * s) - x;
      const h = Math.round((slot.box.y + slot.box.h) * s) - y;
      const sx0 = Math.max(x, cx0);
      const sy0 = Math.max(y, cy0);
      const sx1 = Math.min(x + w, cx1);
      const sy1 = Math.min(y + h, cy1);
      if (sx1 <= sx0 || sy1 <= sy0 || w <= 0 || h <= 0) continue;
      const oy = H - y - h;
      gl.viewport(x, oy, w, h);
      gl.scissor(sx0, H - sy1, sx1 - sx0, sy1 - sy0);
      gl.clearColor(C_SURFACE[0], C_SURFACE[1], C_SURFACE[2], 1);
      gl.clear(gl.COLOR_BUFFER_BIT);
      slot.lane.draw(view, x, oy, w, h, s, slot.axis);
      this.drawGrid(w, h, s);
      this.drawPlayhead(f, w, h);
    }
    gl.disable(gl.SCISSOR_TEST);
  }

  private drawGrid(w: number, h: number, s: number): void {
    const style = this.gridStyle;
    const rects = this.gpu.inkRects;
    if (this.beatLayer && this.beatSpacing !== null && this.beatSpacing >= 9) {
      style.alpha = 0.12;
      rects.draw(this.beatLayer, this.view, w, h, s, style);
    }
    if (this.barLayer && this.barSpacing !== null && this.barSpacing >= 4) {
      style.alpha = 0.28;
      rects.draw(this.barLayer, this.view, w, h, s, style);
    }
  }

  private drawPlayhead(f: FrameInput, w: number, h: number): void {
    const solid = this.gpu.solid;
    const x = Math.floor(this.view.px(f.playhead * f.rate));
    const lineW = f.hot ? 2 * f.scale : f.scale;
    if (x + lineW < 0 || x > w) return;
    solid.begin(w, h);
    solid.rect(x, 0, x + lineW, h, f.hot ? C_HOT : C_INK);
    solid.flush();
  }

  private drawRuler(f: FrameInput, box: Box, pxPerSecond: number): void {
    const g = this.gpu;
    const gl = g.gl;
    const s = f.scale;
    const H = gl.drawingBufferHeight;
    const x = Math.round(box.x * s);
    const y = Math.round(box.y * s);
    const w = Math.round((box.x + box.w) * s) - x;
    const h = Math.round((box.y + box.h) * s) - y;
    if (w <= 0 || h <= 0) return;
    gl.viewport(x, H - y - h, w, h);
    gl.scissor(x, H - y - h, w, h);
    const view = this.view;
    const solid = g.solid;
    const glyphs = g.glyphs;
    const line = g.atlas.lineHeight;

    // time: an axis line under the labels, ticks of 4 pixels below it
    const axisY = Math.round(2 * s + line);
    solid.begin(w, h);
    glyphs.begin();
    solid.rect(0, axisY, w, axisY + s, C_AXIS);
    const step = timeStep(pxPerSecond);
    if (step !== this.textStep) {
      this.timeTexts.clear();
      this.textStep = step;
    }
    for (let k = firstTick(f.t0, step); k * step <= f.t1; k++) {
      const t = k * step;
      const px = Math.floor(view.px(t * f.rate));
      solid.rect(px, axisY, px + s, axisY + 4 * s, C_AXIS);
      let text = this.timeTexts.get(k);
      if (text === undefined) {
        text = timeText(t, step);
        this.timeTexts.set(k, text);
      }
      // centred on its tick, kept inside the ruler
      const tw = glyphs.width(text);
      glyphs.add(text, Math.min(Math.max(0, px - tw / 2), w - tw), 2 * s);
    }
    glyphs.flush(w, h, C_SECONDARY);

    // bars: a tick at each, 7 pixels when numbered, else 3; the number beside
    const m = this.metre;
    if (m) {
      const i0 = lower(m.bars, f.t0);
      const i1 = upper(m.bars, f.t1);
      if (i1 > i0) {
        const bstep = barStep((pxPerSecond * (f.t1 - f.t0)) / Math.max(1, i1 - i0));
        glyphs.begin();
        for (let i = i0; i < i1; i++) {
          const px = Math.floor(view.px(m.barTicks[i]));
          const major = numbered(m.barNumber[i], bstep);
          solid.rect(px, h - (major ? 7 : 3) * s, px + s, h, C_AXIS);
          if (major) glyphs.add(m.barText[i], px + 3 * s, h - 4 * s - line + Math.round(3 * s));
        }
      }
    }
    solid.flush();
    glyphs.flush(w, h, C_SECONDARY);
    this.drawPlayhead(f, w, h);
  }
}

/** The bars and beats of a metre, in seconds and ticks. */
export function metreTicks(
  bars: { start: Float64Array; count: number } | null,
  beats: { start: Float64Array; count: number } | null,
  barNumber: (k: number) => number,
  rate: number,
): MetreTicks | null {
  if (!bars) return null;
  const toTicks = (a: Float64Array) => a.map((t) => Math.round(t * rate));
  const number = new Int32Array(bars.count);
  for (let k = 0; k < bars.count; k++) number[k] = barNumber(k);
  const beatStart = beats ? beats.start : new Float64Array(0);
  return {
    bars: bars.start,
    barTicks: toTicks(bars.start),
    barNumber: number,
    barText: Array.from(number, (n) => String(n)),
    beats: beatStart,
    beatTicks: toTicks(beatStart),
  };
}
