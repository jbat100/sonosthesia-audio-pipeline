// Continuous signals drawn from levels kept on the graphics processor
// (PLAN.md, section 4.3; performance.md, section 6): one instanced draw per
// layer, an instance per pixel column, no vertex buffer. Each column finds
// the frames it covers, reads the level that holds them in at most a few
// look-ups, and draws a rectangle from the lowest to the highest value,
// including the values at its two edges so that columns join.
//
// W0: `curve` (linear) only. `step`, `position`, `wrap` and breaks come in W2.

import { GLSL_HEADER, pairTexture, program, type Program } from "./context";
import type { Levels } from "../derived/levels";
import type { View } from "./view";

const MAX_LEVELS = 16;

const VS = `${GLSL_HEADER}
uniform sampler2D uTex;
uniform int uTexW;
uniform int uOffsets[${MAX_LEVELS}];
uniform int uSizes[${MAX_LEVELS}];
uniform int uLevelCount;
uniform int uFrames;
uniform int uLeftFrame;
uniform float uLeftFrac;
uniform float uFpp;
uniform vec2 uY;
uniform vec2 uPx;
uniform float uHalfWidth;

vec2 fetchPair(int i) { return texelFetch(uTex, ivec2(i % uTexW, i / uTexW), 0).rg; }
float valueAt(int i, float f) {
  int a = clamp(i, 0, uFrames - 1);
  int b = clamp(i + 1, 0, uFrames - 1);
  return mix(fetchPair(uOffsets[0] + a).r, fetchPair(uOffsets[0] + b).r, f);
}

void main() {
  int col = gl_InstanceID;
  float a = uLeftFrac + float(col) * uFpp;
  float b = a + uFpp;
  if (float(uLeftFrame) + b < 0.0 || float(uLeftFrame) + a > float(uFrames - 1)) {
    gl_Position = vec4(2.0, 2.0, 0.0, 1.0);
    return;
  }
  float fa = floor(a);
  float fb = floor(b);
  int ia = uLeftFrame + int(fa);
  int ib = uLeftFrame + int(fb);
  float va = valueAt(ia, a - fa);
  float vb = valueAt(ib, b - fb);
  float lo = min(va, vb);
  float hi = max(va, vb);
  int first = max(ia + 1, 0);
  int last = min(ib, uFrames - 1);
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
    for (int q = b0; q <= b1 && q < b0 + 8; q++) {
      vec2 m = fetchPair(uOffsets[k] + q);
      lo = min(lo, m.x);
      hi = max(hi, m.y);
    }
  }
  float cx = float(gl_VertexID & 1);
  float cy = float(gl_VertexID >> 1);
  float x = (float(col) + cx) / uPx.x * 2.0 - 1.0;
  float span = uY.y - uY.x;
  float y0 = (lo - uY.x) / span * uPx.y - uHalfWidth;
  float y1 = (hi - uY.x) / span * uPx.y + uHalfWidth;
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
  texWidth: number;
  offsets: Int32Array;
  sizes: Int32Array;
  levelCount: number;
  frames: number;
  firstTick: number;
  periodTicks: number;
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
      "uTex", "uTexW", "uOffsets", "uSizes", "uLevelCount", "uFrames", "uLeftFrame",
      "uLeftFrac", "uFpp", "uY", "uPx", "uHalfWidth", "uColour",
    ]);
    this.vao = gl.createVertexArray()!;
  }

  upload(levels: Levels, firstTick: number, periodTicks: number): CurveLayer {
    if (levels.sizes[0] !== 1) throw new Error("a curve's level 0 is its frames");
    const { texture, width } = pairTexture(this.gl, levels.data, this.texRow);
    const offsets = new Int32Array(MAX_LEVELS);
    const sizes = new Int32Array(MAX_LEVELS);
    const n = Math.min(MAX_LEVELS, levels.offsets.length);
    for (let i = 0; i < n; i++) {
      offsets[i] = levels.offsets[i];
      sizes[i] = levels.sizes[i];
    }
    return { texture, texWidth: width, offsets, sizes, levelCount: n, frames: levels.counts[0], firstTick, periodTicks };
  }

  /** Draws a layer into the current viewport, of `wPx` by `hPx` device
   * pixels. `yLo`, `yHi`: the values at the bottom and the top. */
  draw(layer: CurveLayer, view: View, wPx: number, hPx: number, yLo: number, yHi: number, colour: ArrayLike<number>, lineWidthPx: number): void {
    const gl = this.gl;
    const u = this.p.u;
    gl.useProgram(this.p.program);
    gl.bindVertexArray(this.vao);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, layer.texture);
    gl.uniform1i(u.uTex, 0);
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
    gl.uniform2f(u.uY, yLo, yHi);
    gl.uniform2f(u.uPx, wPx, hPx);
    gl.uniform1f(u.uHalfWidth, lineWidthPx / 2);
    gl.uniform4f(u.uColour, colour[0], colour[1], colour[2], colour[3]);
    gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 4, Math.ceil(wPx));
  }
}
