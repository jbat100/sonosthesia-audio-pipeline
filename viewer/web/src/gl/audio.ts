// What the audio gives the lanes and the navigator (drawing.md, sections 4.6
// and 8; derived-data.md, sections 1 to 3): the waveform levels, a window of
// the samples themselves for the closest zoom, and the spectrogram with its
// coarser copies. The data is kept here as well as on the graphics
// processor, so that a new context can have it again.
//
// Positions are ticks of the view (the XAS file's rate, or the audio's when
// there is none); the audio's samples are scaled to them.

import { buildLevels, type Levels } from "../derived/levels";
import { HOP, type Grid } from "../derived/cqt";
import { curveStyle, type CurveLayer } from "./curves";
import type { Gpu } from "./gpu";
import type { ImageLayer } from "./image";
import { series } from "./theme";
import type { View } from "./view";

/** The window of samples covers this many times the range on view, and never fewer samples than this. */
const WINDOW_SPAN = 3;
const WINDOW_MIN = 1 << 14;

const STYLE = curveStyle();

export class AudioGl {
  private buffer: AudioBuffer | null = null;
  /** View ticks per sample of the audio. */
  private scale = 1;
  private levels: Levels | null = null;
  private levelsLayer: CurveLayer | null = null;
  private win: { layer: CurveLayer; first: number; end: number } | null = null;
  private spec: { values: Uint8Array; grid: Grid; layer: ImageLayer | null } | null = null;

  constructor(private gpu: Gpu) {}

  /** The audio played, or none: forgets everything made from the one before. */
  setBuffer(buffer: AudioBuffer | null, viewRate: number): void {
    this.free();
    this.buffer = buffer;
    this.levels = null;
    this.spec = null;
    this.scale = buffer ? viewRate / buffer.sampleRate : 1;
  }

  /** The rate of the view changed (an XAS file read again at another rate). */
  setViewRate(viewRate: number): void {
    const scale = this.buffer ? viewRate / this.buffer.sampleRate : 1;
    if (scale === this.scale) return;
    this.free();
    this.scale = scale;
  }

  setWaveform(levels: Levels): void {
    this.levels = levels;
    this.dropLevels();
  }

  setSpectrogram(values: Uint8Array, grid: Grid): void {
    if (this.spec?.layer) this.gpu.images.delete(this.spec.layer);
    this.spec = { values, grid, layer: null };
  }

  get hasWaveform(): boolean {
    return this.levels !== null;
  }

  get hasSpectrogram(): boolean {
    return this.spec !== null;
  }

  /** The pitches the spectrogram covers: the lower edge of row 0, the upper edge of the top row. */
  pitchRange(): [number, number] | null {
    if (!this.spec) return null;
    const g = this.spec.grid;
    return [g.lowMidi - 1 / 6, g.lowMidi + (g.rows - 1) / 3 + 1 / 6];
  }

  /** A new context: everything is uploaded again when next drawn. */
  reset(gpu: Gpu): void {
    this.gpu = gpu;
    this.levelsLayer = null;
    this.win = null;
    if (this.spec) this.spec.layer = null;
  }

  /** Frees what is on the graphics processor. */
  free(): void {
    this.dropLevels();
    if (this.spec?.layer) {
      this.gpu.images.delete(this.spec.layer);
      this.spec.layer = null;
    }
  }

  private dropLevels(): void {
    if (this.levelsLayer) this.gpu.curves.delete(this.levelsLayer);
    this.levelsLayer = null;
    if (this.win) this.gpu.curves.delete(this.win.layer);
    this.win = null;
  }

  /** The area between the lowest and the highest sample of each pixel, on an axis from -1 to 1. */
  drawWaveform(view: View, w: number, h: number, scale: number, alpha = 0.9): void {
    const layer = this.waveLayer(view, w);
    if (!layer) return;
    STYLE.axisLo = -1;
    STYLE.axisHi = 1;
    STYLE.colour = series(0, alpha);
    STYLE.widthPx = scale;
    this.gpu.curves.draw(layer, view, w, h, STYLE);
  }

  /** The levels, or, closer than a block of level 0 per pixel, a window of the samples. */
  private waveLayer(view: View, w: number): CurveLayer | null {
    const levels = this.levels;
    const buffer = this.buffer;
    if (!levels || !buffer) return null;
    const perPixel = view.ticksPerPixel / this.scale;
    if (perPixel >= levels.sizes[0]) {
      // level 0's frames are its blocks: sizes in blocks, a block centred on (b + 0.5) * 16
      this.levelsLayer ??= this.gpu.curves.upload(
        { ...levels, sizes: levels.sizes.map((s) => s / levels.sizes[0]) },
        (levels.sizes[0] / 2) * this.scale,
        levels.sizes[0] * this.scale,
      );
      return this.levelsLayer;
    }
    // clamped to the audio, so that a view running past either end still fits the window
    const b = Math.max(0, Math.min(buffer.length, view.t0 / this.scale + w * perPixel));
    const a = Math.min(b, Math.max(0, view.t0 / this.scale));
    if (!this.win || a < this.win.first || b > this.win.end) {
      const span = Math.max(WINDOW_MIN, (b - a) * WINDOW_SPAN);
      const first = Math.max(0, Math.floor((a + b) / 2 - span / 2));
      const end = Math.min(buffer.length, Math.ceil(first + span));
      if (this.win) this.gpu.curves.delete(this.win.layer);
      this.win = { layer: this.windowLayer(buffer, first, end), first, end };
    }
    return this.win.layer;
  }

  private windowLayer(buffer: AudioBuffer, first: number, end: number): CurveLayer {
    const n = Math.max(0, end - first);
    const left = buffer.getChannelData(0).subarray(first, end);
    const right = buffer.numberOfChannels > 1 ? buffer.getChannelData(1).subarray(first, end) : left;
    const lo = new Float32Array(n);
    const hi = new Float32Array(n);
    for (let i = 0; i < n; i++) {
      const x = left[i];
      const y = right[i];
      lo[i] = x < y ? x : y;
      hi[i] = x < y ? y : x;
    }
    return this.gpu.curves.upload(buildLevels(lo, hi, 1, 4, 4), first * this.scale, this.scale);
  }

  /** The spectrogram between the pitches it covers, on a lane whose axis runs over `axis`. */
  drawSpectrogram(view: View, ox: number, oy: number, w: number, h: number, axis: [number, number]): void {
    const s = this.spec;
    if (!s) return;
    s.layer ??= this.gpu.images.upload(s.values, s.grid.rows, s.grid.columns, 0, HOP * this.scale, "max");
    const [low, high] = this.pitchRange()!;
    const [lo, hi] = axis;
    const y = (p: number) => ((p - lo) / (hi - lo)) * h;
    this.gpu.images.draw(s.layer, view, ox, oy, w, h, y(low), y(high));
  }
}
