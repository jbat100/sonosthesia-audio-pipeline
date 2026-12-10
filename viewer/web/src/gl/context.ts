// The one WebGL2 context under the window (PLAN.md, section 4.3), and the
// helpers every renderer uses.

export interface GLInfo {
  renderer: string;
  vendor: string;
  maxTextureSize: number;
  /** True when the renderer reported is a software one (PLAN.md, risk 10). */
  software: boolean;
}

export function createContext(canvas: HTMLCanvasElement, powerPreference: WebGLPowerPreference = "default"): WebGL2RenderingContext {
  const gl = canvas.getContext("webgl2", {
    antialias: false,
    alpha: false,
    depth: false,
    stencil: false,
    premultipliedAlpha: false,
    preserveDrawingBuffer: false,
    powerPreference,
    desynchronized: false,
  });
  if (!gl) throw new Error("This browser has no WebGL2.");
  return gl;
}

export function glInfo(gl: WebGL2RenderingContext): GLInfo {
  // Firefox gives the real names in RENDERER and deprecates the extension;
  // Chromium masks RENDERER and needs it.
  let renderer = String(gl.getParameter(gl.RENDERER));
  let vendor = String(gl.getParameter(gl.VENDOR));
  if (/^WebKit/.test(renderer)) {
    const ext = gl.getExtension("WEBGL_debug_renderer_info");
    if (ext) {
      renderer = String(gl.getParameter(ext.UNMASKED_RENDERER_WEBGL));
      vendor = String(gl.getParameter(ext.UNMASKED_VENDOR_WEBGL));
    }
  }
  return {
    renderer,
    vendor,
    maxTextureSize: gl.getParameter(gl.MAX_TEXTURE_SIZE) as number,
    software: /swiftshader|llvmpipe|software|basic render/i.test(renderer),
  };
}

function compile(gl: WebGL2RenderingContext, type: number, source: string): WebGLShader {
  const s = gl.createShader(type)!;
  gl.shaderSource(s, source);
  gl.compileShader(s);
  if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) {
    const log = gl.getShaderInfoLog(s);
    gl.deleteShader(s);
    throw new Error(`shader: ${log}`);
  }
  return s;
}

export interface Program {
  program: WebGLProgram;
  u: Record<string, WebGLUniformLocation | null>;
}

/** Compiles and links a program, and looks up the uniforms named. */
export function program(gl: WebGL2RenderingContext, vs: string, fs: string, uniforms: string[]): Program {
  const p = gl.createProgram()!;
  gl.attachShader(p, compile(gl, gl.VERTEX_SHADER, vs));
  gl.attachShader(p, compile(gl, gl.FRAGMENT_SHADER, fs));
  gl.linkProgram(p);
  if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error(`link: ${gl.getProgramInfoLog(p)}`);
  const u: Record<string, WebGLUniformLocation | null> = {};
  for (const name of uniforms) u[name] = gl.getUniformLocation(p, name);
  return { program: p, u };
}

/** A float texture of (lowest, highest) pairs laid out in rows of `width`. */
export function pairTexture(gl: WebGL2RenderingContext, data: Float32Array, width: number): { texture: WebGLTexture; width: number } {
  const texels = data.length / 2;
  const w = Math.min(width, Math.max(1, texels));
  const rows = Math.max(1, Math.ceil(texels / w));
  const padded = new Float32Array(w * rows * 2);
  padded.set(data);
  const t = gl.createTexture()!;
  gl.bindTexture(gl.TEXTURE_2D, t);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
  gl.texImage2D(gl.TEXTURE_2D, 0, gl.RG32F, w, rows, 0, gl.RG, gl.FLOAT, padded);
  return { texture: t, width: w };
}

/** Common GLSL: the header and the place of a texel in a texture of rows. */
export const GLSL_HEADER = `#version 300 es
precision highp float;
precision highp int;
precision highp sampler2D;
`;
