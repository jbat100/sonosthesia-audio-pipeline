// Solid rectangles in pixels: the playhead, grid lines, ticks of the ruler.

import { GLSL_HEADER, program, type Program } from "./context";

const VS = `${GLSL_HEADER}
uniform vec4 uRect; // x0, y0, x1, y1 in pixels from the top left of the viewport
uniform vec2 uPx;
void main() {
  float cx = float(gl_VertexID & 1);
  float cy = float(gl_VertexID >> 1);
  vec2 p = vec2(mix(uRect.x, uRect.z, cx), mix(uRect.y, uRect.w, cy));
  gl_Position = vec4(p.x / uPx.x * 2.0 - 1.0, 1.0 - p.y / uPx.y * 2.0, 0.0, 1.0);
}
`;

const FS = `${GLSL_HEADER}
uniform vec4 uColour;
out vec4 outColour;
void main() { outColour = uColour; }
`;

export class SolidRenderer {
  private readonly p: Program;
  private readonly vao: WebGLVertexArrayObject;
  private readonly gl: WebGL2RenderingContext;

  constructor(gl: WebGL2RenderingContext) {
    this.gl = gl;
    this.p = program(gl, VS, FS, ["uRect", "uPx", "uColour"]);
    this.vao = gl.createVertexArray()!;
  }

  begin(wPx: number, hPx: number): void {
    const gl = this.gl;
    gl.useProgram(this.p.program);
    gl.bindVertexArray(this.vao);
    gl.uniform2f(this.p.u.uPx, wPx, hPx);
  }

  rect(x0: number, y0: number, x1: number, y1: number, c: ArrayLike<number>): void {
    const gl = this.gl;
    gl.uniform4f(this.p.u.uRect, x0, y0, x1, y1);
    gl.uniform4f(this.p.u.uColour, c[0], c[1], c[2], c[3]);
    gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
  }
}
