// Text drawn by the graphics processor (PLAN.md, section 4.3).
//
// - The atlas: each different text is drawn once with a 2D canvas at the
//   scale of the display and packed in a texture.
// - Labels of segments: an instance per label, with its segment in ticks,
//   its row and its rectangle in the atlas. The vertex shader places it 3
//   pixels inside the segment or the view (it stays on view while its
//   segment is), and leaves it out (bands) or cuts it at the pixel and adds
//   an ellipsis as a second instance (text) where it does not fit.
// - Glyph text: strings placed in pixels, a glyph an instance, for the
//   ruler, whose labels change as the view moves.
//
// Drawing thousands of different texts into the atlas takes tens of
// milliseconds (PLAN.md, risk 4). A layer uploaded with `lazy` is drawn at
// once with the texts the atlas already holds; `work` draws the others in
// slices, those on view first, and the atlas sends only the rows that
// changed to the graphics processor.

import { GLSL_HEADER, program, type Program } from "./context";
import { lowerBound } from "./rects";
import type { View } from "./view";

export const ELLIPSIS = "…";

export class Atlas {
  readonly canvas: HTMLCanvasElement;
  readonly ctx: CanvasRenderingContext2D;
  readonly size: number;
  readonly lineHeight: number;
  readonly scale: number;
  private readonly rects = new Map<string, [number, number, number, number]>();
  private x = 0;
  private y = 0;
  texture: WebGLTexture | null = null;
  /** Rows of the canvas drawn since the last upload. */
  private dirtyTop = 0;
  private dirtyBottom = 0;

  constructor(scale: number, size = 2048) {
    this.size = size;
    this.scale = scale;
    this.canvas = document.createElement("canvas");
    this.canvas.width = size;
    this.canvas.height = size;
    this.ctx = this.canvas.getContext("2d", { willReadFrequently: false })!;
    this.lineHeight = Math.ceil(14 * scale);
    this.ctx.font = `${Math.round(11 * scale)}px system-ui, sans-serif`;
    this.ctx.textBaseline = "middle";
    this.ctx.fillStyle = "#ffffff";
  }

  /** The rectangle of a text already in the atlas, without drawing it. */
  peek(text: string): [number, number, number, number] | undefined {
    return this.rects.get(text);
  }

  /** The rectangle of a text in the atlas, drawing it the first time. When
   * the atlas is full, texts not yet drawn are given the ellipsis. */
  rect(text: string): [number, number, number, number] {
    let r = this.rects.get(text);
    if (r) return r;
    const w = Math.ceil(this.ctx.measureText(text).width) + 1;
    if (this.x + w > this.size) {
      this.x = 0;
      this.y += this.lineHeight;
    }
    if (this.y + this.lineHeight > this.size || w > this.size) {
      return text === ELLIPSIS ? [0, 0, 1, this.lineHeight] : this.rect(ELLIPSIS);
    }
    this.ctx.fillText(text, this.x, this.y + this.lineHeight / 2);
    r = [this.x, this.y, w, this.lineHeight];
    this.rects.set(text, r);
    this.x += w + 1;
    if (this.dirtyBottom <= this.dirtyTop) {
      this.dirtyTop = this.y;
      this.dirtyBottom = this.y + this.lineHeight;
    } else {
      this.dirtyTop = Math.min(this.dirtyTop, this.y);
      this.dirtyBottom = Math.max(this.dirtyBottom, this.y + this.lineHeight);
    }
    return r;
  }

  /** Advance of a single character, in device pixels. */
  advance(ch: string): number {
    return this.rect(ch)[2] - 1;
  }

  upload(gl: WebGL2RenderingContext): WebGLTexture {
    gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, false);
    if (!this.texture) {
      this.texture = gl.createTexture()!;
      gl.bindTexture(gl.TEXTURE_2D, this.texture);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, gl.RGBA, gl.UNSIGNED_BYTE, this.canvas);
      this.dirtyTop = this.dirtyBottom = 0;
    } else if (this.dirtyBottom > this.dirtyTop) {
      // the rows drawn since the last upload (WebGL2 honours the skip for a canvas)
      gl.bindTexture(gl.TEXTURE_2D, this.texture);
      const top = this.dirtyTop;
      const rows = Math.min(this.size, this.dirtyBottom) - top;
      gl.pixelStorei(gl.UNPACK_SKIP_ROWS, top);
      gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, top, this.size, rows, gl.RGBA, gl.UNSIGNED_BYTE, this.canvas);
      gl.pixelStorei(gl.UNPACK_SKIP_ROWS, 0);
      this.dirtyTop = this.dirtyBottom = 0;
    }
    return this.texture;
  }

  delete(gl: WebGL2RenderingContext): void {
    if (this.texture) gl.deleteTexture(this.texture);
    this.texture = null;
  }
}

/** Bytes per instance: start, end (int32); atlas x, y, w, h, row (float). */
const STRIDE = 28;

const VS = `${GLSL_HEADER}
layout(location = 0) in ivec2 aSpan;
layout(location = 1) in vec4 aAtlas;
layout(location = 2) in float aRow;
uniform int uLeftTick;
uniform float uLeftFrac;
uniform float uTpp;
uniform vec2 uPx;
uniform float uRowTop;
uniform float uRowStep;
uniform float uRowH;
uniform float uScale;
uniform int uCut;
uniform int uPass;       // 0 the text, 1 the ellipsis of a cut text
uniform vec4 uEllipsis;  // its rectangle in the atlas
out vec2 vUv;

float px(int t) { return (float(t - uLeftTick) - uLeftFrac) / uTpp; }

void hide() { gl_Position = vec4(2.0, 2.0, 0.0, 1.0); vUv = vec2(0.0); }

void main() {
  float l = px(aSpan.x);
  float r = px(aSpan.y);
  float visL = max(l, 0.0);
  float visR = min(r, uPx.x);
  float x0 = floor(visL + 3.0 * uScale);
  float avail = visR - 3.0 * uScale - x0;
  vec4 a = aAtlas;
  if (visR - visL < 12.0 * uScale || uRowH < a.w) { hide(); return; }
  float w = a.z;
  if (w > avail) {
    if (uCut == 0) { hide(); return; }
    float keep = floor(max(avail - uEllipsis.z, 0.0));
    if (uPass == 1) {
      x0 += keep;
      a = uEllipsis;
      w = min(a.z, max(avail - keep, 0.0));
    } else {
      w = keep;
    }
  } else if (uPass == 1) { hide(); return; }
  if (w <= 0.0) { hide(); return; }
  float y0 = floor(uRowTop + aRow * uRowStep + (uRowH - a.w) * 0.5);
  float cx = float(gl_VertexID & 1);
  float cy = float(gl_VertexID >> 1);
  float x = x0 + w * cx;
  float y = y0 + a.w * cy;
  vUv = a.xy + vec2(w * cx, a.w * cy);
  gl_Position = vec4(x / uPx.x * 2.0 - 1.0, 1.0 - y / uPx.y * 2.0, 0.0, 1.0);
}
`;

const FS = `${GLSL_HEADER}
uniform sampler2D uAtlas;
uniform vec4 uInk;
in vec2 vUv;
out vec4 outColour;
void main() {
  float a = texelFetch(uAtlas, ivec2(vUv), 0).a;
  if (a <= 0.0) discard;
  outColour = vec4(uInk.rgb, uInk.a * a);
}
`;

export interface LabelLayer {
  buffer: WebGLBuffer;
  count: number;
  start: Float64Array;
  longest: number;
  bytes: number;
  /** The instances as uploaded, and the text of each. */
  data: Float32Array;
  texts: string[];
  /** Instances whose text is not yet in the atlas, in order. */
  todo: Int32Array;
  todoCount: number;
}

export class LabelRenderer {
  private readonly p: Program;
  private readonly vao: WebGLVertexArrayObject;
  private readonly gl: WebGL2RenderingContext;
  atlas: Atlas;

  constructor(gl: WebGL2RenderingContext, atlas: Atlas) {
    this.gl = gl;
    this.atlas = atlas;
    this.p = program(gl, VS, FS, [
      "uLeftTick", "uLeftFrac", "uTpp", "uPx", "uRowTop", "uRowStep", "uRowH", "uScale", "uCut", "uAtlas", "uInk",
      "uPass", "uEllipsis",
    ]);
    this.vao = gl.createVertexArray()!;
    gl.bindVertexArray(this.vao);
    for (let i = 0; i < 3; i++) {
      gl.enableVertexAttribArray(i);
      gl.vertexAttribDivisor(i, 1);
    }
    gl.bindVertexArray(null);
  }

  /**
   * Labels sorted by start; an empty text is left out. With `lazy`, texts
   * not yet in the atlas are left for `work`.
   */
  upload(start: ArrayLike<number>, end: ArrayLike<number>, row: ArrayLike<number>, texts: string[], lazy = false): LabelLayer {
    const keep: number[] = [];
    for (let i = 0; i < start.length; i++) if (texts[i]) keep.push(i);
    const n = keep.length;
    const buf = new ArrayBuffer(Math.max(1, n) * STRIDE);
    const i32 = new Int32Array(buf);
    const f32 = new Float32Array(buf);
    const starts = new Float64Array(n);
    const kept: string[] = new Array<string>(n);
    const todo = new Int32Array(n);
    let todoCount = 0;
    let longest = 0;
    const none: [number, number, number, number] = [0, 0, 0, 0];
    for (let k = 0; k < n; k++) {
      const i = keep[k];
      const o = k * 7;
      kept[k] = texts[i];
      let r = lazy ? this.atlas.peek(texts[i]) : this.atlas.rect(texts[i]);
      if (!r) {
        todo[todoCount++] = k;
        r = none;
      }
      i32[o] = start[i];
      i32[o + 1] = end[i];
      f32[o + 2] = r[0];
      f32[o + 3] = r[1];
      f32[o + 4] = r[2];
      f32[o + 5] = r[3];
      f32[o + 6] = row[i];
      starts[k] = start[i];
      longest = Math.max(longest, end[i] - start[i]);
    }
    this.atlas.rect(ELLIPSIS);
    const gl = this.gl;
    const b = gl.createBuffer()!;
    gl.bindBuffer(gl.ARRAY_BUFFER, b);
    gl.bufferData(gl.ARRAY_BUFFER, buf, gl.STATIC_DRAW);
    this.atlas.upload(gl);
    return { buffer: b, count: n, start: starts, longest, bytes: buf.byteLength, data: f32, texts: kept, todo, todoCount };
  }

  /**
   * Draws texts of a lazy layer into the atlas until `deadline`
   * (performance.now()), starting with those on view; true when some are
   * left.
   */
  work(layer: LabelLayer, view: View, deadline: number): boolean {
    const n = layer.todoCount;
    if (n === 0) return false;
    const todo = layer.todo;
    const first = lowerBound(layer.start, view.t0 - layer.longest - 1);
    let p = 0;
    let hi = n;
    while (p < hi) {
      const mid = (p + hi) >>> 1;
      if (todo[mid] < first) p = mid + 1;
      else hi = mid;
    }
    const f32 = layer.data;
    let done = 0;
    for (let c = 0; c < n; c++) {
      const j = (p + c) % n;
      const k = todo[j];
      const r = this.atlas.rect(layer.texts[k]);
      const o = k * 7;
      f32[o + 2] = r[0];
      f32[o + 3] = r[1];
      f32[o + 4] = r[2];
      f32[o + 5] = r[3];
      todo[j] = -1;
      done++;
      if ((done & 7) === 0 && performance.now() > deadline) break;
    }
    let w = 0;
    for (let j = 0; j < n; j++) if (todo[j] >= 0) todo[w++] = todo[j];
    layer.todoCount = w;
    const gl = this.gl;
    gl.bindBuffer(gl.ARRAY_BUFFER, layer.buffer);
    gl.bufferSubData(gl.ARRAY_BUFFER, 0, f32);
    return w > 0;
  }

  delete(layer: LabelLayer): void {
    this.gl.deleteBuffer(layer.buffer);
  }

  draw(
    layer: LabelLayer, view: View, wPx: number, hPx: number, scale: number,
    rowTop: number, rowStep: number, rowH: number, cut: boolean, ink: ArrayLike<number>,
  ): number {
    if (layer.count === 0) return 0;
    const first = lowerBound(layer.start, view.t0 - layer.longest - 1);
    const end = lowerBound(layer.start, view.t1 + 1);
    if (end <= first) return 0;
    const gl = this.gl;
    const u = this.p.u;
    gl.useProgram(this.p.program);
    gl.bindVertexArray(this.vao);
    gl.bindBuffer(gl.ARRAY_BUFFER, layer.buffer);
    const at = first * STRIDE;
    gl.vertexAttribIPointer(0, 2, gl.INT, STRIDE, at);
    gl.vertexAttribPointer(1, 4, gl.FLOAT, false, STRIDE, at + 8);
    gl.vertexAttribPointer(2, 1, gl.FLOAT, false, STRIDE, at + 24);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, this.atlas.upload(gl));
    gl.uniform1i(u.uAtlas, 0);
    gl.uniform1i(u.uLeftTick, view.leftTick);
    gl.uniform1f(u.uLeftFrac, view.leftFrac);
    gl.uniform1f(u.uTpp, view.ticksPerPixel);
    gl.uniform2f(u.uPx, wPx, hPx);
    gl.uniform1f(u.uRowTop, rowTop);
    gl.uniform1f(u.uRowStep, rowStep);
    gl.uniform1f(u.uRowH, rowH);
    gl.uniform1f(u.uScale, scale);
    gl.uniform1i(u.uCut, cut ? 1 : 0);
    gl.uniform4f(u.uInk, ink[0], ink[1], ink[2], ink[3]);
    const e = this.atlas.rect(ELLIPSIS);
    gl.uniform4f(u.uEllipsis, e[0], e[1], e[2], e[3]);
    gl.uniform1i(u.uPass, 0);
    gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 4, end - first);
    if (cut) {
      gl.uniform1i(u.uPass, 1);
      gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 4, end - first);
    }
    return end - first;
  }
}

// ------------------------------------------------------------ glyph text

const GLYPH_VS = `${GLSL_HEADER}
layout(location = 0) in vec4 aPlace;  // x, y of the top left, in pixels; atlas x, y
layout(location = 1) in vec2 aSize;   // w, h
uniform vec2 uPx;
out vec2 vUv;
void main() {
  float cx = float(gl_VertexID & 1);
  float cy = float(gl_VertexID >> 1);
  float x = aPlace.x + aSize.x * cx;
  float y = aPlace.y + aSize.y * cy;
  vUv = aPlace.zw + vec2(aSize.x * cx, aSize.y * cy);
  gl_Position = vec4(x / uPx.x * 2.0 - 1.0, 1.0 - y / uPx.y * 2.0, 0.0, 1.0);
}
`;

/** Strings placed in pixels, rebuilt each frame into arrays kept. */
export class GlyphText {
  private readonly p: Program;
  private readonly vao: WebGLVertexArrayObject;
  private readonly buffer: WebGLBuffer;
  private readonly data: Float32Array;
  private n = 0;
  private readonly capacity: number;

  constructor(
    private readonly gl: WebGL2RenderingContext,
    public atlas: Atlas,
    capacity = 4096,
  ) {
    this.capacity = capacity;
    this.p = program(gl, GLYPH_VS, FS, ["uPx", "uAtlas", "uInk"]);
    this.data = new Float32Array(capacity * 6);
    this.buffer = gl.createBuffer()!;
    gl.bindBuffer(gl.ARRAY_BUFFER, this.buffer);
    gl.bufferData(gl.ARRAY_BUFFER, this.data.byteLength, gl.DYNAMIC_DRAW);
    this.vao = gl.createVertexArray()!;
    gl.bindVertexArray(this.vao);
    gl.enableVertexAttribArray(0);
    gl.enableVertexAttribArray(1);
    gl.vertexAttribDivisor(0, 1);
    gl.vertexAttribDivisor(1, 1);
    gl.vertexAttribPointer(0, 4, gl.FLOAT, false, 24, 0);
    gl.vertexAttribPointer(1, 2, gl.FLOAT, false, 24, 16);
    gl.bindVertexArray(null);
  }

  begin(): void {
    this.n = 0;
  }

  /** Width of a string in device pixels. */
  width(text: string): number {
    let w = 0;
    for (let i = 0; i < text.length; i++) w += this.atlas.advance(text[i]);
    return w;
  }

  /** Places a string with its top left at (x, y). */
  add(text: string, x: number, y: number): void {
    for (let i = 0; i < text.length && this.n < this.capacity; i++) {
      const r = this.atlas.rect(text[i]);
      const o = this.n++ * 6;
      this.data[o] = Math.round(x);
      this.data[o + 1] = Math.round(y);
      this.data[o + 2] = r[0];
      this.data[o + 3] = r[1];
      this.data[o + 4] = r[2];
      this.data[o + 5] = r[3];
      x += r[2] - 1;
    }
  }

  /** Draws what was added since `begin` into the current viewport. */
  flush(wPx: number, hPx: number, ink: ArrayLike<number>): void {
    if (this.n === 0) return;
    const gl = this.gl;
    gl.useProgram(this.p.program);
    gl.bindVertexArray(this.vao);
    gl.bindBuffer(gl.ARRAY_BUFFER, this.buffer);
    gl.bufferSubData(gl.ARRAY_BUFFER, 0, this.data, 0, this.n * 6);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, this.atlas.upload(gl));
    gl.uniform1i(this.p.u.uAtlas, 0);
    gl.uniform2f(this.p.u.uPx, wPx, hPx);
    gl.uniform4f(this.p.u.uInk, ink[0], ink[1], ink[2], ink[3]);
    gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 4, this.n);
    this.n = 0;
  }
}
