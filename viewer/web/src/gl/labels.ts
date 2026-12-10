// Labels of segments (PLAN.md, section 4.3): each different text is drawn once
// with a 2D canvas at the scale of the display and packed in a texture. A
// label is an instance: its segment in ticks, its row, its rectangle in the
// atlas. The vertex shader places it 3 pixels inside the segment or the view,
// and leaves it out (bands) or cuts it (text) where it does not fit.
//
// W0: the cut is at the pixel, without the ellipsis.

import { GLSL_HEADER, program, type Program } from "./context";
import { lowerBound } from "./rects";
import type { View } from "./view";

export class Atlas {
  readonly canvas: HTMLCanvasElement;
  readonly ctx: CanvasRenderingContext2D;
  readonly size: number;
  readonly lineHeight: number;
  private readonly rects = new Map<string, [number, number, number, number]>();
  private x = 0;
  private y = 0;
  texture: WebGLTexture | null = null;
  private dirty = true;

  constructor(scale: number, size = 2048) {
    this.size = size;
    this.canvas = document.createElement("canvas");
    this.canvas.width = size;
    this.canvas.height = size;
    this.ctx = this.canvas.getContext("2d", { willReadFrequently: false })!;
    this.lineHeight = Math.ceil(14 * scale);
    this.ctx.font = `${Math.round(11 * scale)}px system-ui, sans-serif`;
    this.ctx.textBaseline = "middle";
    this.ctx.fillStyle = "#ffffff";
  }

  /** The rectangle of a text in the atlas, drawing it the first time. */
  rect(text: string): [number, number, number, number] {
    let r = this.rects.get(text);
    if (r) return r;
    const w = Math.ceil(this.ctx.measureText(text).width) + 1;
    if (this.x + w > this.size) {
      this.x = 0;
      this.y += this.lineHeight;
    }
    if (this.y + this.lineHeight > this.size) throw new Error("label atlas is full");
    this.ctx.fillText(text, this.x, this.y + this.lineHeight / 2);
    r = [this.x, this.y, w, this.lineHeight];
    this.rects.set(text, r);
    this.x += w + 1;
    this.dirty = true;
    return r;
  }

  upload(gl: WebGL2RenderingContext): WebGLTexture {
    if (!this.texture) {
      this.texture = gl.createTexture()!;
      gl.bindTexture(gl.TEXTURE_2D, this.texture);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    }
    if (this.dirty) {
      gl.bindTexture(gl.TEXTURE_2D, this.texture);
      gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, false);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, gl.RGBA, gl.UNSIGNED_BYTE, this.canvas);
      this.dirty = false;
    }
    return this.texture;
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
out vec2 vUv;

float px(int t) { return (float(t - uLeftTick) - uLeftFrac) / uTpp; }

void main() {
  float l = px(aSpan.x);
  float r = px(aSpan.y);
  float visL = max(l, 0.0);
  float visR = min(r, uPx.x);
  float x0 = floor(visL + 3.0 * uScale);
  float avail = visR - 3.0 * uScale - x0;
  float w = aAtlas.z;
  bool hidden = visR - visL < 12.0 * uScale || uRowH < aAtlas.w;
  if (w > avail) {
    if (uCut == 1) w = max(avail, 0.0); else hidden = true;
  }
  if (hidden || w <= 0.0) { gl_Position = vec4(2.0, 2.0, 0.0, 1.0); vUv = vec2(0.0); return; }
  float y0 = floor(uRowTop + aRow * uRowStep + (uRowH - aAtlas.w) * 0.5);
  float cx = float(gl_VertexID & 1);
  float cy = float(gl_VertexID >> 1);
  float x = x0 + w * cx;
  float y = y0 + aAtlas.w * cy;
  vUv = aAtlas.xy + vec2(w * cx, aAtlas.w * cy);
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
}

export class LabelRenderer {
  private readonly p: Program;
  private readonly vao: WebGLVertexArrayObject;
  private readonly gl: WebGL2RenderingContext;
  readonly atlas: Atlas;

  constructor(gl: WebGL2RenderingContext, atlas: Atlas) {
    this.gl = gl;
    this.atlas = atlas;
    this.p = program(gl, VS, FS, [
      "uLeftTick", "uLeftFrac", "uTpp", "uPx", "uRowTop", "uRowStep", "uRowH", "uScale", "uCut", "uAtlas", "uInk",
    ]);
    this.vao = gl.createVertexArray()!;
    gl.bindVertexArray(this.vao);
    for (let i = 0; i < 3; i++) {
      gl.enableVertexAttribArray(i);
      gl.vertexAttribDivisor(i, 1);
    }
    gl.bindVertexArray(null);
  }

  upload(start: Float64Array, end: Float64Array, row: Float32Array, texts: string[]): LabelLayer {
    const n = start.length;
    const buf = new ArrayBuffer(n * STRIDE);
    const i32 = new Int32Array(buf);
    const f32 = new Float32Array(buf);
    let longest = 0;
    for (let i = 0; i < n; i++) {
      const o = i * 7;
      const r = this.atlas.rect(texts[i]);
      i32[o] = start[i];
      i32[o + 1] = end[i];
      f32[o + 2] = r[0];
      f32[o + 3] = r[1];
      f32[o + 4] = r[2];
      f32[o + 5] = r[3];
      f32[o + 6] = row[i];
      longest = Math.max(longest, end[i] - start[i]);
    }
    const gl = this.gl;
    const b = gl.createBuffer()!;
    gl.bindBuffer(gl.ARRAY_BUFFER, b);
    gl.bufferData(gl.ARRAY_BUFFER, buf, gl.STATIC_DRAW);
    this.atlas.upload(gl);
    return { buffer: b, count: n, start, longest };
  }

  draw(layer: LabelLayer, view: View, wPx: number, hPx: number, scale: number, rowTop: number, rowStep: number, rowH: number, cut: boolean, ink: ArrayLike<number>): number {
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
    gl.bindTexture(gl.TEXTURE_2D, this.atlas.texture);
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
    gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 4, end - first);
    return end - first;
  }
}
