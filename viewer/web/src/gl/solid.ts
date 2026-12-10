// Rectangles in pixels, gathered during a frame into arrays kept and drawn
// in one call: ticks of the ruler, the playhead, reference lines, spans.

import { GLSL_HEADER, program, type Program } from "./context";

const VS = `${GLSL_HEADER}
layout(location = 0) in vec4 aRect;   // x0, y0, x1, y1 from the top left
layout(location = 1) in vec4 aColour;
uniform vec2 uPx;
out vec4 vColour;
void main() {
  float cx = float(gl_VertexID & 1);
  float cy = float(gl_VertexID >> 1);
  vec2 p = vec2(mix(aRect.x, aRect.z, cx), mix(aRect.y, aRect.w, cy));
  gl_Position = vec4(p.x / uPx.x * 2.0 - 1.0, 1.0 - p.y / uPx.y * 2.0, 0.0, 1.0);
  vColour = aColour;
}
`;

const FS = `${GLSL_HEADER}
in vec4 vColour;
out vec4 outColour;
void main() { outColour = vColour; }
`;

export class SolidRenderer {
  private readonly p: Program;
  private readonly vao: WebGLVertexArrayObject;
  private readonly buffer: WebGLBuffer;
  private readonly data: Float32Array;
  private readonly capacity: number;
  private n = 0;
  private w = 1;
  private h = 1;

  constructor(
    private readonly gl: WebGL2RenderingContext,
    capacity = 16384,
  ) {
    this.capacity = capacity;
    this.p = program(gl, VS, FS, ["uPx"]);
    this.data = new Float32Array(capacity * 8);
    this.buffer = gl.createBuffer()!;
    gl.bindBuffer(gl.ARRAY_BUFFER, this.buffer);
    gl.bufferData(gl.ARRAY_BUFFER, this.data.byteLength, gl.DYNAMIC_DRAW);
    this.vao = gl.createVertexArray()!;
    gl.bindVertexArray(this.vao);
    gl.enableVertexAttribArray(0);
    gl.enableVertexAttribArray(1);
    gl.vertexAttribDivisor(0, 1);
    gl.vertexAttribDivisor(1, 1);
    gl.vertexAttribPointer(0, 4, gl.FLOAT, false, 32, 0);
    gl.vertexAttribPointer(1, 4, gl.FLOAT, false, 32, 16);
    gl.bindVertexArray(null);
  }

  /** Starts gathering for a viewport of w by h device pixels. */
  begin(wPx: number, hPx: number): void {
    this.n = 0;
    this.w = wPx;
    this.h = hPx;
  }

  rect(x0: number, y0: number, x1: number, y1: number, c: ArrayLike<number>, alpha = 1): void {
    if (this.n >= this.capacity) return;
    const o = this.n++ * 8;
    const d = this.data;
    d[o] = x0;
    d[o + 1] = y0;
    d[o + 2] = x1;
    d[o + 3] = y1;
    d[o + 4] = c[0];
    d[o + 5] = c[1];
    d[o + 6] = c[2];
    d[o + 7] = c[3] * alpha;
  }

  /** A dashed horizontal line at y. */
  dashed(y: number, c: ArrayLike<number>, scale: number): void {
    const dash = 4 * scale;
    const y0 = Math.round(y);
    for (let x = 0; x < this.w; x += 2 * dash) this.rect(x, y0, x + dash, y0 + scale, c);
  }

  /** Draws what was gathered since `begin`. */
  flush(): void {
    if (this.n === 0) return;
    const gl = this.gl;
    gl.useProgram(this.p.program);
    gl.bindVertexArray(this.vao);
    gl.bindBuffer(gl.ARRAY_BUFFER, this.buffer);
    gl.bufferSubData(gl.ARRAY_BUFFER, 0, this.data, 0, this.n * 8);
    gl.uniform2f(this.p.u.uPx, this.w, this.h);
    gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 4, this.n);
    this.n = 0;
  }
}
