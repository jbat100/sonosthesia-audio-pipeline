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
