// A lane on the graphics processor: the items of its plan uploaded (once per
// track, through the cache of Gpu) and drawn into its viewport.

import { curveLevels } from "../derived/levels";
import { SPAN_COLOUR, type LanePlan, type PlanItem } from "../model/lanes";
import { curveStyle, type CurveLayer } from "./curves";
import type { Gpu } from "./gpu";
import type { ImageLayer } from "./image";
import type { LabelLayer } from "./labels";
import { RectMode, rectStyle, type RectLayer } from "./rects";
import { AXIS, hex, INK } from "./theme";
import type { View } from "./view";

type Ready =
  | { item: Extract<PlanItem, { type: "curve" }>; curve: CurveLayer }
  | { item: Extract<PlanItem, { type: "strip" }>; image: ImageLayer }
  | { item: Extract<PlanItem, { type: "heat" }>; image: ImageLayer }
  | { item: Extract<PlanItem, { type: "rects" }>; rects: RectLayer }
  | { item: Extract<PlanItem, { type: "labels" }>; labels: LabelLayer }
  | { item: Extract<PlanItem, { type: "line" | "spans" | "spectrogram" | "waveform" }> };

const INK_C = hex(INK);
const AXIS_C = hex(AXIS);

const MODES = { band: RectMode.Band, stem: RectMode.Stem, flag: RectMode.Flag, note: RectMode.Band } as const;

// Kept, not made per frame.
const CURVE = curveStyle();
const RECT = rectStyle();

export class LaneGl {
  private ready: Ready[] = [];

  constructor(
    private readonly gpu: Gpu,
    readonly plan: LanePlan,
  ) {
    this.upload();
  }

  /** Uploads what is not yet on the graphics processor (again after a change of scale). */
  upload(): void {
    const g = this.gpu;
    this.ready = this.plan.items.map((item): Ready => {
      switch (item.type) {
        case "curve":
          return {
            item,
            curve: g.curve(item.key, () => g.curves.upload(curveLevels(item.values()), item.firstTick, item.periodTicks, item.breaks?.())),
          };
        case "strip":
          return { item, image: g.image(item.key, () => g.images.upload(item.image(), 1, item.columns, item.firstTick, item.periodTicks, "first", item.rgba)) };
        case "heat":
          return { item, image: g.image(item.key, () => g.images.upload(item.image(), item.rows, item.columns, item.firstTick, item.periodTicks, "max")) };
        case "rects":
          return {
            item,
            rects: g.rectLayer(item.key, () => g.rects.upload(item.start, item.end, item.row, item.height, item.colour, item.alpha)),
          };
        case "labels":
          return { item, labels: g.labelLayer(item.key, () => g.labels.upload(item.start, item.end, item.row, item.texts, true)) };
        default:
          return { item };
      }
    });
  }

  /** Draws label texts into the atlas until `deadline`; true when some are left. */
  work(view: View, deadline: number): boolean {
    let more = false;
    for (const r of this.ready) {
      if (!("labels" in r) || r.labels.todoCount === 0) continue;
      if (performance.now() > deadline) return true;
      more = this.gpu.labels.work(r.labels, view, deadline) || more;
    }
    return more;
  }

  /**
   * Draws into the current viewport of `w` by `h` device pixels, whose
   * bottom left corner is at (ox, oy) in window pixels. `axis` is the
   * vertical range (the plan's, or the pitches of the spectrogram).
   */
  draw(view: View, ox: number, oy: number, w: number, h: number, scale: number, axis: [number, number] = this.plan.axis): void {
    const g = this.gpu;
    const [axLo, axHi] = axis;
    const toY = (v: number) => h - ((v - axLo) / (axHi - axLo)) * h;
    const rows = Math.max(1, this.plan.rows);
    for (const r of this.ready) {
      const item = r.item;
      switch (item.type) {
        case "spans": {
          g.solid.begin(w, h);
          for (let i = 0; i + 1 < item.pairs.length; i += 2) {
            const x0 = view.px(item.pairs[i]);
            const x1 = view.px(item.pairs[i + 1]);
            if (x1 < 0 || x0 > w) continue;
            g.solid.rect(Math.max(-1, x0), 0, Math.min(w + 1, x1), h, SPAN_COLOUR);
          }
          g.solid.flush();
          break;
        }
        case "heat":
          if ("image" in r) g.images.draw(r.image, view, ox, oy, w, h);
          break;
        case "strip":
          if ("image" in r) {
            const bottom = h - toY(item.lo);
            const top = h - toY(item.hi);
            g.images.draw(r.image, view, ox, oy, w, h, bottom, top, item.rgba ? g.images.map : g.cyclic);
          }
          break;
        case "curve": {
          if (!("curve" in r)) break;
          CURVE.step = item.step;
          CURVE.fitted = item.fitted;
          CURVE.fitLo = item.fit[0];
          CURVE.fitHi = item.fit[1];
          CURVE.destLo = item.dest[0];
          CURVE.destHi = item.dest[1];
          CURVE.axisLo = axLo;
          CURVE.axisHi = axHi;
          if (item.fill) {
            CURVE.fill = true;
            CURVE.fillBase = item.fill.base;
            CURVE.colour = item.fill.colour;
            CURVE.widthPx = 0;
            g.curves.draw(r.curve, view, w, h, CURVE);
          }
          CURVE.fill = false;
          CURVE.colour = item.colour;
          CURVE.widthPx = item.width * scale;
          g.curves.draw(r.curve, view, w, h, CURVE);
          break;
        }
        case "rects": {
          if (!("rects" in r)) break;
          RECT.mode = MODES[item.mode];
          RECT.alpha = 1;
          if (item.mode === "note") {
            const pps = h / (axHi - axLo);
            RECT.rowTop = h + axLo * pps - 0.5 * pps;
            RECT.rowStep = -pps;
            RECT.rowH = pps;
            RECT.insetX = 0;
            RECT.insetY = 0.08 * pps;
            RECT.minW = scale;
          } else {
            RECT.rowTop = 0;
            RECT.rowStep = h / rows;
            RECT.rowH = h / rows;
            RECT.insetX = 0.5 * scale;
            RECT.insetY = Math.min(2 * scale, h / rows / 4);
            RECT.minW = scale;
          }
          (item.palette === "text" ? g.textRects : g.rects).draw(r.rects, view, w, h, scale, RECT);
          break;
        }
        case "labels":
          if ("labels" in r) g.labels.draw(r.labels, view, w, h, scale, 0, h / rows, h / rows, item.cut, INK_C);
          break;
        case "line":
          g.solid.begin(w, h);
          g.solid.dashed(toY(item.at), AXIS_C, scale);
          g.solid.flush();
          break;
        case "waveform":
          g.audio?.drawWaveform(view, w, h, scale);
          break;
        case "spectrogram":
          g.audio?.drawSpectrogram(view, ox, oy, w, h, axis);
          break;
        default:
          break;
      }
    }
  }
}
