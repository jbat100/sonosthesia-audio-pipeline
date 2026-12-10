// Events as instances (PLAN.md, section 4.3): bands, notes, the stems of
// markers and their flags, and grid lines are all rectangles, one instance
// per record, sorted by start, with the start and end in ticks as integer
// attributes. A frame draws the range of instances found by a binary search
// on the range on view, by pointing the attributes at its first instance
// (WebGL2 has no base instance).

import { GLSL_HEADER, program, type Program } from "./context";
import type { View } from "./view";

/** Bytes per instance: start, end (int32); row, height, colour, alpha (float). */
export const RECT_STRIDE = 24;

export const RectMode = {
  /** A band: from start to end, inset, in its row. */
  Band: 0,
  /** The stem of a marker: at the start, rising 0.88 * height from 6% above the bottom of its row. */
  Stem: 1,
  /** The flag of a marker: from start to end at the top of its stem. */
  Flag: 2,
  /** A line at the start over the whole height. */
  Line: 3,
} as const;
export type RectMode = (typeof RectMode)[keyof typeof RectMode];

const VS = `${GLSL_HEADER}
layout(location = 0) in ivec2 aSpan;
layout(location = 1) in vec4 aRow;   // row, height (0..1), colour index, alpha
uniform int uLeftTick;
uniform float uLeftFrac;
uniform float uTpp;
uniform vec2 uPx;
uniform float uRowTop;
uniform float uRowStep;
uniform float uRowH;
uniform float uInsetX;
uniform float uInsetY;
uniform float uMinW;
uniform int uMode;
uniform float uScale;
uniform vec4 uPalette[8];
uniform float uAlpha;
out vec4 vColour;

float px(int t) { return (float(t - uLeftTick) - uLeftFrac) / uTpp; }

void main() {
  float x0 = px(aSpan.x);
  float x1;
  float top = uRowTop + aRow.x * uRowStep;
  float y0;
  float y1;
  if (uMode == 1) {
    x0 = floor(x0);
    x1 = x0 + uScale;
    y1 = top + uRowH * 0.94;
    y0 = y1 - 0.88 * aRow.y * uRowH;
  } else if (uMode == 2) {
    x0 = floor(x0);
    x1 = aSpan.y > aSpan.x ? max(floor(px(aSpan.y)), x0 + uScale) : x0;
    y0 = top + uRowH * 0.94 - 0.88 * aRow.y * uRowH;
    y1 = y0 + uScale;
  } else if (uMode == 3) {
    x0 = floor(x0);
    x1 = x0 + uScale;
    y0 = 0.0;
    y1 = uPx.y;
  } else {
    x1 = px(aSpan.y) - uInsetX;
    x0 += uInsetX;
    if (x1 - x0 < uMinW) x1 = x0 + uMinW;
    y0 = top + uInsetY;
    y1 = top + uRowH - uInsetY;
  }
  x0 = clamp(x0, -2.0, uPx.x + 2.0);
  x1 = clamp(x1, -2.0, uPx.x + 2.0);
  float cx = float(gl_VertexID & 1);
  float cy = float(gl_VertexID >> 1);
  float x = mix(x0, x1, cx);
  float y = mix(y0, y1, cy);
  gl_Position = vec4(x / uPx.x * 2.0 - 1.0, 1.0 - y / uPx.y * 2.0, 0.0, 1.0);
  vec4 c = uPalette[int(aRow.z) % 8];
  vColour = vec4(c.rgb, c.a * aRow.w * uAlpha);
}
`;

const FS = `${GLSL_HEADER}
in vec4 vColour;
out vec4 outColour;
void main() { outColour = vColour; }
`;

export interface RectLayer {
  buffer: WebGLBuffer;
  count: number;
  /** Starts, for the binary search. */
  start: Float64Array;
  /** The longest record, in ticks: records starting that much before the view may reach it. */
  longest: number;
  bytes: number;
}

export interface RectStyle {
  rowTop: number;
  rowStep: number;
  rowH: number;
  insetX: number;
  insetY: number;
  minW: number;
  mode: RectMode;
  alpha: number;
}

export function rectStyle(mode: RectMode = RectMode.Band): RectStyle {
  return { rowTop: 0, rowStep: 0, rowH: 0, insetX: 0, insetY: 0, minW: 1, mode, alpha: 1 };
}

/** First index whose start is >= t, in a sorted array. */
export function lowerBound(a: ArrayLike<number>, t: number): number {
  let lo = 0;
  let hi = a.length;
  while (lo < hi) {
    const mid = (lo + hi) >>> 1;
    if (a[mid] < t) lo = mid + 1;
    else hi = mid;
  }
  return lo;
}

export class RectRenderer {
  private readonly p: Program;
  private readonly vao: WebGLVertexArrayObject;
  private readonly gl: WebGL2RenderingContext;

  constructor(gl: WebGL2RenderingContext, palette: Float32Array) {
    this.gl = gl;
    this.p = program(gl, VS, FS, [
      "uLeftTick", "uLeftFrac", "uTpp", "uPx", "uRowTop", "uRowStep", "uRowH", "uInsetX",
      "uInsetY", "uMinW", "uMode", "uScale", "uPalette", "uAlpha",
    ]);
    gl.useProgram(this.p.program);
    gl.uniform4fv(this.p.u.uPalette, palette);
    this.vao = gl.createVertexArray()!;
    gl.bindVertexArray(this.vao);
    gl.enableVertexAttribArray(0);
    gl.enableVertexAttribArray(1);
    gl.vertexAttribDivisor(0, 1);
    gl.vertexAttribDivisor(1, 1);
    gl.bindVertexArray(null);
  }

  /** Records sorted by start. `row`, `height`, `colour`, `alpha` per record. */
  upload(
    start: ArrayLike<number>, end: ArrayLike<number>, row: ArrayLike<number>, height: ArrayLike<number>,
    colour: ArrayLike<number>, alpha: ArrayLike<number>,
  ): RectLayer {
    const n = start.length;
    const buf = new ArrayBuffer(Math.max(1, n) * RECT_STRIDE);
    const i32 = new Int32Array(buf);
    const f32 = new Float32Array(buf);
    const starts = new Float64Array(n);
    let longest = 0;
    for (let i = 0; i < n; i++) {
      const o = i * 6;
      i32[o] = start[i];
      i32[o + 1] = end[i];
      f32[o + 2] = row[i];
      f32[o + 3] = height[i];
      f32[o + 4] = colour[i];
      f32[o + 5] = alpha[i];
      starts[i] = start[i];
      longest = Math.max(longest, end[i] - start[i]);
    }
    const gl = this.gl;
    const b = gl.createBuffer()!;
    gl.bindBuffer(gl.ARRAY_BUFFER, b);
    gl.bufferData(gl.ARRAY_BUFFER, buf, gl.STATIC_DRAW);
    return { buffer: b, count: n, start: starts, longest, bytes: buf.byteLength };
  }

  delete(layer: RectLayer): void {
    this.gl.deleteBuffer(layer.buffer);
  }

  draw(layer: RectLayer, view: View, wPx: number, hPx: number, scale: number, style: RectStyle): void {
    if (layer.count === 0) return;
    const first = lowerBound(layer.start, view.t0 - layer.longest - view.ticksPerPixel * 4 - 1);
    const end = lowerBound(layer.start, view.t1 + view.ticksPerPixel * 2 + 1);
    if (end <= first) return;
    const gl = this.gl;
    const u = this.p.u;
    gl.useProgram(this.p.program);
    gl.bindVertexArray(this.vao);
    gl.bindBuffer(gl.ARRAY_BUFFER, layer.buffer);
    gl.vertexAttribIPointer(0, 2, gl.INT, RECT_STRIDE, first * RECT_STRIDE);
    gl.vertexAttribPointer(1, 4, gl.FLOAT, false, RECT_STRIDE, first * RECT_STRIDE + 8);
    gl.uniform1i(u.uLeftTick, view.leftTick);
    gl.uniform1f(u.uLeftFrac, view.leftFrac);
    gl.uniform1f(u.uTpp, view.ticksPerPixel);
    gl.uniform2f(u.uPx, wPx, hPx);
    gl.uniform1f(u.uRowTop, style.rowTop);
    gl.uniform1f(u.uRowStep, style.rowStep);
    gl.uniform1f(u.uRowH, style.rowH);
    gl.uniform1f(u.uInsetX, style.insetX);
    gl.uniform1f(u.uInsetY, style.insetY);
    gl.uniform1f(u.uMinW, style.minW);
    gl.uniform1i(u.uMode, style.mode);
    gl.uniform1f(u.uScale, scale);
    gl.uniform1f(u.uAlpha, style.alpha);
    gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 4, end - first);
  }
}
