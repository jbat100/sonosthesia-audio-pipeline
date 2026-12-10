// Continuous signals drawn from levels kept on the graphics processor
// (PLAN.md, section 4.3; performance.md, section 6): one instanced draw per
// layer, an instance per pixel column, no vertex buffer. Each column finds
// the frames it covers, reads the level that holds them in a few look-ups,
// and draws a rectangle from the lowest to the highest value, including the
// values at its two edges so that columns join.
//
// - Linear: the edges are interpolated between frames, unless a frame is
//   empty (an unvoiced pitch) or a break lies between them (a wrap, a phase
//   that falls back).
// - Step: a value is held until the next frame, and the last for one period.
// - Fill: the area from a base value to the line (a gate).
// - Fitted: a value is mapped through [fitLo, fitHi] onto [destLo, destHi],
//   clamped, before the axis maps it to pixels.

import { GLSL_HEADER, pairTexture, program, type Program } from "./context";
import { EMPTY_HI, EMPTY_LO, type Levels } from "../derived/levels";
import type { View } from "./view";
import type { RGBA } from "./theme";

const MAX_LEVELS = 16;

const VS = `${GLSL_HEADER}
uniform sampler2D uTex;
uniform sampler2D uBreaks;
uniform int uHasBreaks;
uniform int uTexW;
uniform int uOffsets[${MAX_LEVELS}];
uniform int uSizes[${MAX_LEVELS}];
uniform int uLevelCount;
uniform int uFrames;
uniform int uLeftFrame;
uniform float uLeftFrac;
uniform float uFpp;
uniform vec2 uPx;
uniform float uHalfWidth;
uniform int uStep;
uniform int uFitted;
uniform vec4 uFit;     // fitLo, fitHi, destLo, destHi
uniform vec2 uAxis;    // values at the bottom and the top
uniform int uFill;
uniform float uBase;

vec2 pairAt(int i) { return texelFetch(uTex, ivec2(i % uTexW, i / uTexW), 0).rg; }
bool brokenAfter(int i) {
  return uHasBreaks == 1 && texelFetch(uBreaks, ivec2(i % uTexW, i / uTexW), 0).r > 0.5;
}

float lo;
float hi;
void take(float v) { lo = min(lo, v); hi = max(hi, v); }

// The value at frame coordinate x (relative to uLeftFrame), where there is
// one: its lowest and highest, which differ for a waveform's samples.
void edge(float x) {
  float fx = floor(x);
  int i = uLeftFrame + int(fx);
  float f = x - fx;
  if (uStep == 1) {
    if (i < 0 || i >= uFrames) return;
    vec2 p = pairAt(uOffsets[0] + i);
    if (p.x <= p.y) { take(p.x); take(p.y); }
    return;
  }
  if (i < 0 || i > uFrames - 1) return;
  vec2 a = pairAt(uOffsets[0] + i);
  if (i == uFrames - 1 || f == 0.0) {
    if (f == 0.0 && a.x <= a.y) { take(a.x); take(a.y); }
    return;
  }
  vec2 b = pairAt(uOffsets[0] + i + 1);
  if (a.x <= a.y && b.x <= b.y && !brokenAfter(i)) { take(mix(a.x, b.x, f)); take(mix(a.y, b.y, f)); }
}

float place(float v) {
  if (uFitted == 1) v = uFit.z + (uFit.w - uFit.z) * clamp((v - uFit.x) / max(uFit.y - uFit.x, 1e-12), 0.0, 1.0);
  return (v - uAxis.x) / (uAxis.y - uAxis.x) * uPx.y;
}

void main() {
  int col = gl_InstanceID;
  // Relative to uLeftFrame, so that a long track keeps its precision.
  float a = uLeftFrac + float(col) * uFpp;
  float b = a + uFpp;
  float limit = float((uStep == 1 ? uFrames : uFrames - 1) - uLeftFrame);
  float start = float(-uLeftFrame);
  lo = ${EMPTY_LO.toExponential()};
  hi = ${EMPTY_HI.toExponential()};
  if (b >= start && a <= limit) {
    edge(a);
    edge(min(b, limit - (uStep == 1 ? 1e-3 : 0.0)));
    int first = max(uLeftFrame + int(floor(a)) + 1, 0);
    int last = min(uLeftFrame + int(floor(b)), uFrames - 1);
    if (last >= first) {
      int span = last - first + 1;
      int k = 0;
      for (int j = 1; j < ${MAX_LEVELS}; j++) {
        if (j >= uLevelCount || uSizes[j] > span) break;
        k = j;
      }
      int size = uSizes[k];
      int b0 = first / size;
      int b1 = last / size;
      for (int q = b0; q <= b1 && q < b0 + 6; q++) {
        vec2 m = pairAt(uOffsets[k] + q);
        lo = min(lo, m.x);
        hi = max(hi, m.y);
      }
    }
  }
  if (lo > hi) {
    gl_Position = vec4(2.0, 2.0, 0.0, 1.0);
    return;
  }
  float y0;
  float y1;
  if (uFill == 1) {
    float base = place(uBase);
    float top = place(hi);
    y0 = min(base, top);
    y1 = max(base, top);
  } else {
    y0 = place(lo) - uHalfWidth;
    y1 = place(hi) + uHalfWidth;
  }
  float cx = float(gl_VertexID & 1);
  float cy = float(gl_VertexID >> 1);
  float x = (float(col) + cx) / uPx.x * 2.0 - 1.0;
  float y = mix(y0, y1, cy) / uPx.y * 2.0 - 1.0;
  gl_Position = vec4(x, y, 0.0, 1.0);
}
`;

const FS = `${GLSL_HEADER}
uniform vec4 uColour;
out vec4 outColour;
void main() { outColour = uColour; }
`;

export interface CurveLayer {
  texture: WebGLTexture;
  breaks: WebGLTexture | null;
  texWidth: number;
  offsets: Int32Array;
  sizes: Int32Array;
  levelCount: number;
  frames: number;
  firstTick: number;
  periodTicks: number;
  bytes: number;
}

export interface CurveStyle {
  step: boolean;
  fitted: boolean;
  fitLo: number;
  fitHi: number;
  destLo: number;
  destHi: number;
  /** Values at the bottom and the top of the viewport. */
  axisLo: number;
  axisHi: number;
  colour: RGBA;
  widthPx: number;
  fill: boolean;
  fillBase: number;
}

export function curveStyle(): CurveStyle {
  return {
    step: false, fitted: false, fitLo: 0, fitHi: 1, destLo: 0, destHi: 1, axisLo: 0, axisHi: 1,
    colour: [1, 1, 1, 1], widthPx: 1, fill: false, fillBase: 0,
  };
}

export class CurveRenderer {
  private readonly p: Program;
  private readonly vao: WebGLVertexArrayObject;
  private readonly gl: WebGL2RenderingContext;
  private readonly texRow: number;

  constructor(gl: WebGL2RenderingContext, maxTextureSize: number) {
    this.gl = gl;
    this.texRow = Math.min(4096, maxTextureSize);
    this.p = program(gl, VS, FS, [
      "uTex", "uBreaks", "uHasBreaks", "uTexW", "uOffsets", "uSizes", "uLevelCount", "uFrames", "uLeftFrame",
      "uLeftFrac", "uFpp", "uPx", "uHalfWidth", "uStep", "uFitted", "uFit", "uAxis", "uFill", "uBase", "uColour",
    ]);
    this.vao = gl.createVertexArray()!;
  }

  /** Levels of a curve, with level 0 its frames; `breaks[i]` is 1 where the
   * line must not join frame i to frame i + 1. */
  upload(levels: Levels, firstTick: number, periodTicks: number, breaks?: Uint8Array): CurveLayer {
    if (levels.sizes[0] !== 1) throw new Error("a curve's level 0 is its frames");
    const gl = this.gl;
    const { texture, width } = pairTexture(gl, levels.data, this.texRow);
    let breakTex: WebGLTexture | null = null;
    let bytes = levels.data.byteLength;
    if (breaks) {
      const rows = Math.max(1, Math.ceil(breaks.length / width));
      const padded = new Uint8Array(width * rows);
      padded.set(breaks.subarray(0, Math.min(breaks.length, padded.length)));
      breakTex = gl.createTexture()!;
      gl.bindTexture(gl.TEXTURE_2D, breakTex);
      for (const p of [gl.TEXTURE_MIN_FILTER, gl.TEXTURE_MAG_FILTER]) gl.texParameteri(gl.TEXTURE_2D, p, gl.NEAREST);
      gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.R8, width, rows, 0, gl.RED, gl.UNSIGNED_BYTE, padded.map((x) => (x ? 255 : 0)));
      bytes += padded.length;
    }
    const offsets = new Int32Array(MAX_LEVELS);
    const sizes = new Int32Array(MAX_LEVELS);
    const n = Math.min(MAX_LEVELS, levels.offsets.length);
    for (let i = 0; i < n; i++) {
      offsets[i] = levels.offsets[i];
      sizes[i] = levels.sizes[i];
    }
    return {
      texture, breaks: breakTex, texWidth: width, offsets, sizes, levelCount: n,
      frames: levels.counts[0], firstTick, periodTicks, bytes,
    };
  }

  delete(layer: CurveLayer): void {
    this.gl.deleteTexture(layer.texture);
    if (layer.breaks) this.gl.deleteTexture(layer.breaks);
  }

  /** Draws a layer into the current viewport, of `wPx` by `hPx` device pixels. */
  draw(layer: CurveLayer, view: View, wPx: number, hPx: number, s: CurveStyle): void {
    if (layer.frames === 0) return;
    const gl = this.gl;
    const u = this.p.u;
    gl.useProgram(this.p.program);
    gl.bindVertexArray(this.vao);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, layer.texture);
    gl.uniform1i(u.uTex, 0);
    gl.activeTexture(gl.TEXTURE1);
    gl.bindTexture(gl.TEXTURE_2D, layer.breaks);
    gl.uniform1i(u.uBreaks, 1);
    gl.uniform1i(u.uHasBreaks, layer.breaks ? 1 : 0);
    gl.uniform1i(u.uTexW, layer.texWidth);
    gl.uniform1iv(u.uOffsets, layer.offsets);
    gl.uniform1iv(u.uSizes, layer.sizes);
    gl.uniform1i(u.uLevelCount, layer.levelCount);
    gl.uniform1i(u.uFrames, layer.frames);
    // Left edge in frames, as a whole frame and a fraction, from doubles.
    const rel = view.leftTick - layer.firstTick;
    const whole = Math.floor(rel / layer.periodTicks);
    const frac = (rel - whole * layer.periodTicks + view.leftFrac) / layer.periodTicks;
    gl.uniform1i(u.uLeftFrame, whole);
    gl.uniform1f(u.uLeftFrac, frac);
    gl.uniform1f(u.uFpp, view.ticksPerPixel / layer.periodTicks);
    gl.uniform2f(u.uPx, wPx, hPx);
    gl.uniform1f(u.uHalfWidth, s.widthPx / 2);
    gl.uniform1i(u.uStep, s.step ? 1 : 0);
    gl.uniform1i(u.uFitted, s.fitted ? 1 : 0);
    gl.uniform4f(u.uFit, s.fitLo, s.fitHi, s.destLo, s.destHi);
    gl.uniform2f(u.uAxis, s.axisLo, s.axisHi);
    gl.uniform1i(u.uFill, s.fill ? 1 : 0);
    gl.uniform1f(u.uBase, s.fillBase);
    gl.uniform4f(u.uColour, s.colour[0], s.colour[1], s.colour[2], s.colour[3]);
    gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 4, Math.ceil(wPx));
    gl.activeTexture(gl.TEXTURE0);
  }
}
