// The colours of viewer/spec/drawing.md, section 2, for the shaders. The same
// values are custom properties of CSS in index.html.

export type RGBA = [number, number, number, number];

export function hex(h: string, alpha = 1): RGBA {
  const n = parseInt(h.slice(1), 16);
  return [((n >> 16) & 255) / 255, ((n >> 8) & 255) / 255, (n & 255) / 255, alpha];
}

export const SURFACE = "#191919";
export const PLANE = "#0b0b0b";
export const INK = "#efefef";
export const SECONDARY = "#9c9c9c";
export const AXIS = "#474747";
export const WARNING = "#fbb315";
export const SERIES = ["#338ced", "#e76624", "#00a888", "#d28e05", "#e24d8b", "#0aac23", "#9887ef", "#eb6263"];
export const SEQUENTIAL = ["#191919", "#0e3d7e", "#1b64be", "#338ced", "#84b9f3", "#cce3fd"];

/** The eight series colours as one array of 32 floats, for a uniform. */
export const SERIES_FLOATS = new Float32Array(SERIES.flatMap((c) => hex(c)));

/** The sequential map: 256 RGBA8 colours between six stops. */
export function sequentialMap(): Uint8Array {
  const stops = SEQUENTIAL.map((c) => hex(c));
  const out = new Uint8Array(256 * 4);
  for (let i = 0; i < 256; i++) {
    const x = (i / 255) * (stops.length - 1);
    const a = Math.min(stops.length - 2, Math.floor(x));
    const f = x - a;
    for (let c = 0; c < 3; c++) out[i * 4 + c] = Math.round(255 * (stops[a][c] + (stops[a + 1][c] - stops[a][c]) * f));
    out[i * 4 + 3] = 255;
  }
  return out;
}

/** Colours of segments in text mode, in turn (drawing.md, section 4.2). */
export const TEXT_SHADES = ["#383838", "#2c2c2c"];

/** Series colour `i mod 8` with an opacity. */
export function series(i: number, alpha = 1): RGBA {
  const c = hex(SERIES[((i % 8) + 8) % 8]);
  c[3] = alpha;
  return c;
}

/** A palette of eight colours for the rectangle renderer, all one colour. */
export function uniformPalette(c: string): Float32Array {
  return new Float32Array(Array.from({ length: 8 }, () => hex(c)).flat());
}

/** The two shades of text mode, repeated over the eight places of a palette. */
export const TEXT_PALETTE = new Float32Array(Array.from({ length: 8 }, (_, i) => hex(TEXT_SHADES[i % 2])).flat());

function hlsToRgb(h: number, l: number, s: number): [number, number, number] {
  // colorsys.hls_to_rgb
  if (s === 0) return [l, l, l];
  const m2 = l <= 0.5 ? l * (1 + s) : l + s - l * s;
  const m1 = 2 * l - m2;
  const v = (hue: number) => {
    hue = ((hue % 1) + 1) % 1;
    if (hue < 1 / 6) return m1 + (m2 - m1) * hue * 6;
    if (hue < 0.5) return m2;
    if (hue < 2 / 3) return m1 + (m2 - m1) * (2 / 3 - hue) * 6;
    return m1;
  };
  return [v(h + 1 / 3), v(h), v(h - 1 / 3)];
}

/** The cyclic map: hue i/256, lightness 0.55, saturation 0.7 (HLS). */
export function cyclicMap(): Uint8Array {
  const out = new Uint8Array(256 * 4);
  for (let i = 0; i < 256; i++) {
    const [r, g, b] = hlsToRgb(i / 256, 0.55, 0.7);
    out[i * 4] = Math.floor(r * 255);
    out[i * 4 + 1] = Math.floor(g * 255);
    out[i * 4 + 2] = Math.floor(b * 255);
    out[i * 4 + 3] = 255;
  }
  return out;
}

/** CSS text of a colour with an opacity. */
export function css(c: RGBA): string {
  return `rgba(${Math.round(c[0] * 255)}, ${Math.round(c[1] * 255)}, ${Math.round(c[2] * 255)}, ${c[3]})`;
}
