// The navigator (drawing.md, section 8): the whole track from 2% of the
// duration before 0 to 2% after the end. The waveform, or with no audio the
// normalised mix.loudness mirrored about the middle, the
// sections as bands with their labels in a strip above it, the frame of the
// range on view and the playhead.

import { curveLevels } from "../derived/levels";
import { planLane, timing } from "../model/lanes";
import type { Lane } from "../model/pages";
import type { XasModel } from "../model/signals";
import { curveStyle, type CurveLayer } from "./curves";
import type { Gpu } from "./gpu";
import { LaneGl } from "./lane";
import { hex, INK, SECONDARY, series } from "./theme";
import { View } from "./view";

export const NAVIGATOR_HEIGHT = 76;
/** The strip of sections takes about a quarter of the height. */
export const SECTIONS_SHARE = 0.25;

const C_INK = hex(INK);
const C_SECONDARY = hex(SECONDARY);
const C_LOUDNESS = series(0, 0.6);

export class NavigatorGl {
  readonly view = new View();
  private sections: LaneGl | null = null;
  private loudness: CurveLayer | null = null;
  private range: [number, number] = [0, 1];
  private readonly style = curveStyle();
  duration = 1;
  rate = 1;

  constructor(private gpu: Gpu) {}

  /** The duration and the rate of a track without an XAS file: those of its audio. */
  setDuration(duration: number, rate: number): void {
    this.duration = Math.max(duration, 1e-3);
    this.rate = rate;
  }

  setModel(model: XasModel | null): void {
    this.sections = null;
    this.loudness = null;
    if (!model) return;
    this.duration = Math.max(model.duration, 1e-3);
    this.rate = model.rate;
    const g = this.gpu;
    const sections = model.get("structure.sections");
    if (sections && sections.kind === "segment" && sections.count > 0) {
      const lane: Lane = {
        key: "Navigator/sections", title: "sections", height: 19, options: {}, kind: "rows",
        layers: [{ renderer: "bands", signal: sections.name, options: {} }],
      };
      this.sections = new LaneGl(g, planLane(model, lane, { normalised: false, notesOverSpectrogram: false }));
    }
    const loud = model.get("mix.loudness");
    if (loud && loud.kind === "continuous" && loud.dimension === 1 && loud.component) {
      const values = loud.component.data.values;
      const t = timing(loud);
      this.loudness = g.curve("Navigator/loudness", () => g.curves.upload(curveLevels(values), t.firstTick, t.periodTicks));
      this.range = [loud.range[0], loud.range[1]];
    }
  }

  /** A new context: upload again. */
  reset(gpu: Gpu, model: XasModel | null): void {
    this.gpu = gpu;
    this.setModel(model);
  }

  /** Time of a pixel of the plot, `w` pixels wide. */
  timeAt(x: number, w: number): number {
    const pad = 0.02 * this.duration;
    return -pad + (x / w) * (this.duration + 2 * pad);
  }

  /** Pixel of a time. */
  xOf(t: number, w: number): number {
    const pad = 0.02 * this.duration;
    return ((t + pad) / (this.duration + 2 * pad)) * w;
  }

  /** Draws into the current viewport, of `w` by `h` device pixels at (ox, oy). */
  draw(ox: number, oy: number, w: number, h: number, scale: number, t0: number, t1: number, playhead: number, hot: boolean): void {
    const g = this.gpu;
    const gl = g.gl;
    const pad = 0.02 * this.duration;
    this.view.set(-pad * this.rate, (this.duration + pad) * this.rate, w);
    const strip = Math.round(h * SECTIONS_SHARE);
    // the waveform, or the loudness mirrored about its middle, under the strip
    if (g.audio?.hasWaveform) {
      gl.viewport(ox, oy, w, h - strip);
      g.audio.drawWaveform(this.view, w, h - strip, scale);
    } else if (this.loudness) {
      const s = this.style;
      const [lo, hi] = this.range;
      gl.viewport(ox, oy, w, h - strip);
      s.fitted = true;
      s.fitLo = lo;
      s.fitHi = hi;
      s.axisLo = 0;
      s.axisHi = 1;
      s.fill = true;
      // the base is a value of the signal: its lowest, mapped to the middle
      s.fillBase = lo;
      s.colour = C_LOUDNESS;
      s.widthPx = 0;
      s.destLo = 0.5;
      s.destHi = 1;
      g.curves.draw(this.loudness, this.view, w, h - strip, s);
      s.destLo = 0.5;
      s.destHi = 0;
      g.curves.draw(this.loudness, this.view, w, h - strip, s);
    }
    if (this.sections) {
      gl.viewport(ox, oy + h - strip, w, strip);
      this.sections.work(this.view, performance.now() + 2);
      this.sections.draw(this.view, ox, oy + h - strip, w, strip, scale);
    }
    // the frame of the view and the playhead, over the whole height
    gl.viewport(ox, oy, w, h);
    const solid = g.solid;
    solid.begin(w, h);
    const x0 = Math.round(this.xOf(t0, w));
    const x1 = Math.max(x0 + scale, Math.round(this.xOf(t1, w)));
    solid.rect(x0, 0, x1, h, C_INK, hot ? 0.16 : 0.1);
    solid.rect(x0, 0, x0 + scale, h, C_SECONDARY);
    solid.rect(x1 - scale, 0, x1, h, C_SECONDARY);
    const p = Math.floor(this.xOf(playhead, w));
    solid.rect(p, 0, p + scale, h, C_INK);
    solid.flush();
  }

  /** Label texts of the strip still to draw. */
  pending(): boolean {
    return this.sections?.work(this.view, 0) ?? false;
  }
}
