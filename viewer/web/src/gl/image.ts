// Images with a column per frame (heat maps, the spectrogram, colour strips):
// R8 textures in tiles of at most 4096 columns, with coarser copies made by us
// by the larger-of-pair rule of derived-data.md, section 2.1, while they keep
// at least 2048 columns. NEAREST in time; where a pixel covers several rows,
// the fragment shader takes the largest of them. Coloured through a 256 by 1
// colour map.

import { GLSL_HEADER, program, type Program } from "./context";
import type { View } from "./view";

const VS = `${GLSL_HEADER}
uniform vec2 uX;   // left and right of the tile on view, in pixels
uniform vec2 uPx;
void main() {
  float cx = float(gl_VertexID & 1);
  float cy = float(gl_VertexID >> 1);
  float x = mix(uX.x, uX.y, cx);
  gl_Position = vec4(x / uPx.x * 2.0 - 1.0, cy * 2.0 - 1.0, 0.0, 1.0);
}
`;

const FS = `${GLSL_HEADER}
uniform sampler2D uTile;
uniform sampler2D uMap;
uniform vec2 uOrigin;   // viewport origin in window pixels
uniform vec2 uPx;
uniform int uColBase;   // original column at the left edge, less the first column of the tile
uniform float uColFrac; // and its fraction
uniform float uCpp;     // original columns per pixel
uniform int uStep;      // original columns per column of this copy
uniform int uTileCols;
uniform int uRows;
out vec4 outColour;
void main() {
  vec2 p = gl_FragCoord.xy - uOrigin;
  float rel = uColFrac + p.x * uCpp + 0.5;
  int col = uColBase + int(floor(rel));
  // Column of the copy: copy column a covers original columns a*step .. a*step+step-1
  int c = col >= 0 ? col / uStep : -1;
  if (c < 0 || c >= uTileCols) discard;
  float rowsPerPx = float(uRows) / uPx.y;
  int r0 = int(floor(p.y * rowsPerPx));
  int r1 = max(r0, int(ceil((p.y + 1.0) * rowsPerPx)) - 1);
  float v = 0.0;
  for (int r = r0; r <= r1 && r < r0 + 16; r++) {
    v = max(v, texelFetch(uTile, ivec2(c, clamp(r, 0, uRows - 1)), 0).r);
  }
  outColour = texelFetch(uMap, ivec2(int(v * 255.0 + 0.5), 0), 0);
}
`;

interface Tile {
  texture: WebGLTexture;
  firstColumn: number; // in columns of the copy
  columns: number;
}

interface Copy {
  step: number;
  columns: number;
  tiles: Tile[];
}

export interface ImageLayer {
  rows: number;
  columns: number;
  firstTick: number;
  periodTicks: number;
  copies: Copy[];
  bytes: number;
}

/** Halves the columns of an image (rows x columns, row-major) by the larger of each pair. */
export function halveColumns(src: Uint8Array, rows: number, columns: number): Uint8Array {
  const out = Math.ceil(columns / 2);
  const dst = new Uint8Array(rows * out);
  for (let r = 0; r < rows; r++) {
    const s = r * columns;
    const d = r * out;
    for (let c = 0; c < out; c++) {
      const a = src[s + 2 * c];
      const b = 2 * c + 1 < columns ? src[s + 2 * c + 1] : a;
      dst[d + c] = a > b ? a : b;
    }
  }
  return dst;
}

export class ImageRenderer {
  private readonly p: Program;
  private readonly vao: WebGLVertexArrayObject;
  private readonly gl: WebGL2RenderingContext;
  private readonly tileCols: number;
  readonly map: WebGLTexture;

  constructor(gl: WebGL2RenderingContext, maxTextureSize: number, colourMap: Uint8Array) {
    this.gl = gl;
    this.tileCols = Math.min(4096, maxTextureSize);
    this.p = program(gl, VS, FS, [
      "uX", "uPx", "uTile", "uMap", "uOrigin", "uColBase", "uColFrac", "uCpp", "uStep", "uTileCols", "uRows",
    ]);
    this.vao = gl.createVertexArray()!;
    this.map = gl.createTexture()!;
    gl.bindTexture(gl.TEXTURE_2D, this.map);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, 256, 1, 0, gl.RGBA, gl.UNSIGNED_BYTE, colourMap);
  }

  /** Uploads an image of rows x columns, row 0 (the bottom) first. */
  upload(values: Uint8Array, rows: number, columns: number, firstTick: number, periodTicks: number): ImageLayer {
    const gl = this.gl;
    const copies: Copy[] = [];
    let src = values;
    let cols = columns;
    let step = 1;
    let bytes = 0;
    gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
    for (;;) {
      const tiles: Tile[] = [];
      for (let first = 0; first < cols; first += this.tileCols) {
        const n = Math.min(this.tileCols, cols - first);
        const data = new Uint8Array(n * rows);
        for (let r = 0; r < rows; r++) data.set(src.subarray(r * cols + first, r * cols + first + n), r * n);
        const t = gl.createTexture()!;
        gl.bindTexture(gl.TEXTURE_2D, t);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
        gl.texImage2D(gl.TEXTURE_2D, 0, gl.R8, n, rows, 0, gl.RED, gl.UNSIGNED_BYTE, data);
        bytes += n * rows;
        tiles.push({ texture: t, firstColumn: first, columns: n });
      }
      copies.push({ step, columns: cols, tiles });
      if (Math.ceil(cols / 2) < 2048) break;
      src = halveColumns(src, rows, cols);
      cols = Math.ceil(cols / 2);
      step *= 2;
    }
    return { rows, columns, firstTick, periodTicks, copies, bytes };
  }

  /** Draws into the current viewport, whose origin in window pixels is (ox, oy). */
  draw(layer: ImageLayer, view: View, ox: number, oy: number, wPx: number, hPx: number): void {
    const gl = this.gl;
    const u = this.p.u;
    const cpp = view.ticksPerPixel / layer.periodTicks;
    // The finest copy that puts no more than two of its columns on a pixel.
    let copy = layer.copies[layer.copies.length - 1];
    for (const c of layer.copies) {
      if (cpp / c.step <= 2) {
        copy = c;
        break;
      }
    }
    gl.useProgram(this.p.program);
    gl.bindVertexArray(this.vao);
    gl.activeTexture(gl.TEXTURE1);
    gl.bindTexture(gl.TEXTURE_2D, this.map);
    gl.uniform1i(u.uMap, 1);
    gl.uniform1i(u.uTile, 0);
    gl.uniform2f(u.uPx, wPx, hPx);
    gl.uniform2f(u.uOrigin, ox, oy);
    gl.uniform1f(u.uCpp, cpp);
    gl.uniform1i(u.uStep, copy.step);
    gl.uniform1i(u.uRows, layer.rows);
    const rel = view.leftTick - layer.firstTick;
    const whole = Math.floor(rel / layer.periodTicks);
    const frac = (rel - whole * layer.periodTicks + view.leftFrac) / layer.periodTicks;
    gl.uniform1f(u.uColFrac, frac);
    gl.activeTexture(gl.TEXTURE0);
    for (const t of copy.tiles) {
      // Pixels of the tile: original columns [first*step - 0.5, (first+n)*step - 0.5)
      const c0 = t.firstColumn * copy.step - 0.5;
      const c1 = (t.firstColumn + t.columns) * copy.step - 0.5;
      const x0 = (c0 - whole - frac) / cpp;
      const x1 = (c1 - whole - frac) / cpp;
      if (x1 < 0 || x0 > wPx) continue;
      gl.bindTexture(gl.TEXTURE_2D, t.texture);
      gl.uniform2f(u.uX, Math.max(0, Math.floor(x0)), Math.min(wPx, Math.ceil(x1)));
      gl.uniform1i(u.uColBase, whole - t.firstColumn * copy.step);
      gl.uniform1i(u.uTileCols, t.columns);
      gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
    }
  }
}
