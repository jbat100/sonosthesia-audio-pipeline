// The window, as much of it as W2 needs to show a page (PLAN.md, W2): a file
// picker, the page list, the ruler, the lanes with their captions and axes,
// a Selection panel, zoom and pan, picking, and the keys N, B and Ctrl+0.
// W3 adds the rest of window.md.

import { Frame, metreTicks, type LaneSlot } from "../gl/frame";
import { Gpu } from "../gl/gpu";
import { LaneGl } from "../gl/lane";
import { css } from "../gl/theme";
import { View } from "../gl/view";
import { planLane, pick, valueTicks, type LanePlan, type Tick } from "../model/lanes";
import { buildPages, freshState, pageOnView, type Page, type ViewState } from "../model/pages";
import { selectionRows } from "../model/panels";
import { TimeRange, ZOOM_NOTCH } from "../model/range";
import { XasModel } from "../model/signals";
import { Metre } from "../model/time";
import type { LoadReply, LoadRequest } from "../workers/load.worker";
import { el, setText } from "./dom";
import { AXIS_WIDTH, stackLanes, type LaneBox } from "./layout";

interface LaneView {
  plan: LanePlan;
  gl: LaneGl;
  box: LaneBox;
  axis?: [number, number];
}

/** What the tests read (test/browser/viewer.spec.ts). */
export interface ViewerProbe {
  pages(): string[];
  show(page: string): Promise<void>;
  frames(): number;
  glError(): number;
  page(): string;
  lanes(): number;
  range(): [number, number];
  setRange(t0: number, t1: number): void;
  barSpacing(): number | null;
  /** Time of building the last page's lanes (plans, levels, uploads), in ms. */
  buildMs(): number;
}

/** The pointer must move this far for a press to be a drag and not a click. */
const DRAG = 3;
/** A click selects a point event within this many pixels (drawing.md, section 9). */
const PICK_PIXELS = 6;
/** Time a frame may spend drawing label texts into the atlas, in ms (PLAN.md, risk 4). */
const ATLAS_SLICE = 4;

export class Viewer {
  private readonly canvas: HTMLCanvasElement;
  private gpu: Gpu;
  private frame: Frame;
  private scale = window.devicePixelRatio || 1;

  private readonly root: HTMLDivElement;
  private readonly fileName: HTMLSpanElement;
  private readonly status: HTMLSpanElement;
  private readonly pageList: HTMLDivElement;
  private readonly ruler: HTMLDivElement;
  private readonly lanesEl: HTMLDivElement;
  private readonly content: HTMLDivElement;
  private readonly selection: HTMLTableSectionElement;

  private model: XasModel | null = null;
  private metre: Metre | null = null;
  private pages: Page[] = [];
  private page: Page | null = null;
  private state: ViewState = freshState();
  private views: LaneView[] = [];
  private readonly range = new TimeRange();
  private normalised = false;
  private grid = true;
  private playhead = 0;
  private hot = false;

  private loadWorker: Worker | null = null;
  private loads = 0;
  private pending = false;
  private lost = false;
  frames = 0;
  private buildMs = 0;

  // kept between frames
  private readonly slots: LaneSlot[] = [];
  private readonly workView = new View();
  private readonly rulerBox = { x: 0, y: 0, w: 0, h: 0 };
  private readonly clip = { x: 0, y: 0, w: 0, h: 0 };
  private plotLeft = 0;
  private plotWidth = 1;
  private lanesTop = 0;

  constructor(parent: HTMLElement) {
    this.canvas = el("canvas", "gl");
    parent.append(this.canvas);
    this.gpu = new Gpu(this.canvas, this.scale);
    this.frame = new Frame(this.gpu);

    this.root = el("div", "viewer");
    const toolbar = el("div", "toolbar");
    const open = el("label", "open", "Open…");
    const input = el("input");
    input.type = "file";
    input.accept = ".xas";
    input.multiple = true;
    input.hidden = true;
    input.addEventListener("change", () => {
      const file = input.files ? Array.from(input.files).find((f) => /\.xas$/i.test(f.name)) : undefined;
      if (file) void this.open(file);
      input.value = "";
    });
    open.append(input);
    this.fileName = el("span", "file-name", "No file");
    this.status = el("span", "status");
    toolbar.append(open, this.fileName, this.status);

    this.pageList = el("div", "pages");
    const pageEl = el("div", "page");
    this.ruler = el("div", "ruler");
    this.lanesEl = el("div", "lanes");
    this.content = el("div", "lanes-content");
    this.lanesEl.append(this.content);
    pageEl.append(this.ruler, this.lanesEl);

    const side = el("div", "side");
    const table = el("table", "rows");
    this.selection = el("tbody");
    table.append(this.selection);
    side.append(el("h3", "", "Selection"), table);

    this.root.append(toolbar, this.pageList, pageEl, side);
    parent.append(this.root);

    this.listen();
    this.layout();
  }

  // ------------------------------------------------------------------ files

  async open(file: File): Promise<void> {
    const load = ++this.loads;
    setText(this.status, "reading…");
    const bytes = await file.arrayBuffer();
    this.loadWorker ??= new Worker(new URL("../workers/load.worker.ts", import.meta.url), { type: "module" });
    const w = this.loadWorker;
    const reply = await new Promise<LoadReply>((resolve) => {
      const on = (e: MessageEvent<LoadReply>) => {
        if (e.data.load !== load) return;
        w.removeEventListener("message", on);
        resolve(e.data);
      };
      w.addEventListener("message", on);
      w.postMessage({ type: "read", load, bytes } satisfies LoadRequest, [bytes]);
    });
    if (load !== this.loads) return;
    if (reply.type === "error") {
      setText(this.status, `FAILED: ${reply.message}`);
      return;
    }
    if (reply.type !== "read") return;
    this.setModel(new XasModel(reply.file, file.name, file.size));
    setText(this.status, "");
  }

  private setModel(model: XasModel): void {
    this.gpu.clear();
    this.model = model;
    this.metre = new Metre(model);
    const bars = this.metre.bars;
    this.frame.setMetre(bars ? metreTicks(bars, this.metre.beats, (k) => this.metre!.barNumber(k), model.rate) : null);
    this.range.reset(model.duration);
    this.playhead = 0;
    this.state = freshState();
    setText(this.fileName, model.fileName);
    this.showSelection(null, null);
    this.buildPages();
  }

  // ------------------------------------------------------------------ pages

  private buildPages(): void {
    this.pages = buildPages(this.model, this.state);
    this.pageList.replaceChildren(
      ...this.pages.map((p) => {
        const b = el("button", "page-button", p.name);
        b.addEventListener("click", () => this.showPage(p.name));
        return b;
      }),
    );
    this.showPage(this.state.page);
  }

  showPage(name: string): void {
    if (!this.pages.length) return;
    this.page = pageOnView(this.pages, name);
    this.state.page = this.page.name;
    for (const b of this.pageList.children) b.classList.toggle("current", b.textContent === this.page.name);
    this.buildLanes();
  }

  private buildLanes(): void {
    const page = this.page;
    if (!page) return;
    const opts = { normalised: this.normalised, notesOverSpectrogram: false };
    const t = performance.now();
    this.views = page.lanes.map((lane) => {
      const plan = planLane(this.model, lane, opts);
      return { plan, gl: new LaneGl(this.gpu, plan), box: { top: 0, plotTop: 0, plotHeight: 0 } };
    });
    this.buildMs = performance.now() - t;
    this.lanesEl.scrollTop = 0;
    this.layout();
  }

  // ----------------------------------------------------------------- layout

  /** Places the lanes, their captions and axes; after a resize or a new page. */
  private layout(): void {
    const lanesRect = this.lanesEl.getBoundingClientRect();
    const rulerRect = this.ruler.getBoundingClientRect();
    this.plotLeft = lanesRect.left + AXIS_WIDTH;
    this.plotWidth = Math.max(1, this.lanesEl.clientWidth - AXIS_WIDTH);
    this.lanesTop = lanesRect.top;
    Object.assign(this.rulerBox, { x: rulerRect.left + AXIS_WIDTH, y: rulerRect.top, w: this.plotWidth, h: rulerRect.height });
    Object.assign(this.clip, { x: this.plotLeft, y: lanesRect.top, w: this.plotWidth, h: this.lanesEl.clientHeight });

    const { boxes, total } = stackLanes(
      this.views.map((v) => v.plan.lane.height),
      this.lanesEl.clientHeight,
    );
    this.content.style.height = `${total}px`;
    const children: HTMLElement[] = [];
    this.views.forEach((v, i) => {
      v.box = boxes[i];
      children.push(this.caption(v), ...this.axis(v), ...this.waiting(v));
    });
    this.content.replaceChildren(...children);
    this.invalidate();
  }

  private caption(v: LaneView): HTMLElement {
    const c = el("div", "caption");
    c.style.top = `${v.box.top}px`;
    for (const part of v.plan.caption) {
      if (part.square) {
        const sq = el("span", "square");
        sq.style.background = css(part.square);
        c.append(sq);
      }
      c.append(el("span", part.role, part.text));
    }
    return c;
  }

  private ticks(v: LaneView): Tick[] {
    if (v.plan.kind === "value") return valueTicks(v.plan.axis[0], v.plan.axis[1], v.box.plotHeight);
    return v.plan.ticks;
  }

  private axis(v: LaneView): HTMLElement[] {
    const [lo, hi] = v.axis ?? v.plan.axis;
    const out: HTMLElement[] = [];
    for (const t of this.ticks(v)) {
      if (t.at < Math.min(lo, hi) || t.at > Math.max(lo, hi)) continue;
      const y = v.box.plotTop + ((hi - t.at) / (hi - lo)) * v.box.plotHeight;
      const tick = el("div", "axis-tick", t.text);
      tick.style.top = `${Math.round(y)}px`;
      out.push(tick);
    }
    return out;
  }

  private waiting(v: LaneView): HTMLElement[] {
    const needs = v.plan.items.some((i) => i.type === "waveform" || i.type === "spectrogram");
    if (!needs) return [];
    const w = el("div", "waiting", "no audio");
    w.style.top = `${v.box.plotTop}px`;
    return [w];
  }

  // ------------------------------------------------------------------ frame

  invalidate(): void {
    if (this.pending || this.lost) return;
    this.pending = true;
    requestAnimationFrame(() => this.draw());
  }

  private draw(): void {
    this.pending = false;
    if (this.lost) return;
    const scroll = this.lanesEl.scrollTop;
    const slots = this.slots;
    slots.length = 0;
    for (const v of this.views) {
      const top = this.lanesTop + v.box.plotTop - scroll;
      if (top + v.box.plotHeight < this.clip.y || top > this.clip.y + this.clip.h) continue;
      slots.push({ lane: v.gl, box: { x: this.plotLeft, y: top, w: this.plotWidth, h: v.box.plotHeight }, axis: v.axis });
    }
    // label texts not yet in the atlas: those of the lanes on view first
    if (this.model) {
      const deadline = performance.now() + ATLAS_SLICE;
      const rate = this.model.rate;
      this.workView.set(this.range.t0 * rate, this.range.t1 * rate, this.plotWidth);
      let more = false;
      for (const s of slots) more = s.lane.work(this.workView, deadline) || more;
      for (const v of this.views) more = v.gl.work(this.workView, deadline) || more;
      if (more) this.invalidate();
    }
    this.frame.draw({
      rate: this.model?.rate ?? 1,
      t0: this.range.t0,
      t1: this.range.t1,
      scale: this.scale,
      ruler: this.model ? this.rulerBox : null,
      lanes: slots,
      clip: this.clip,
      grid: this.grid,
      playhead: this.playhead,
      hot: this.hot,
    });
    this.frames++;
  }

  // ------------------------------------------------------------------ input

  private timeAt(clientX: number): number {
    return this.range.t0 + ((clientX - this.plotLeft) / this.plotWidth) * this.range.width;
  }

  private laneAt(clientY: number): { v: LaneView; y: number } | null {
    const y = clientY - this.lanesTop + this.lanesEl.scrollTop;
    for (const v of this.views) {
      if (y >= v.box.plotTop && y < v.box.plotTop + v.box.plotHeight) return { v, y: y - v.box.plotTop };
    }
    return null;
  }

  private onWheel = (e: WheelEvent): void => {
    if (!this.model || e.clientX < this.plotLeft) return;
    e.preventDefault();
    const unit = e.deltaMode === 1 ? 33 : e.deltaMode === 2 ? this.plotWidth : 1;
    const dx = e.deltaX * unit;
    const dy = e.deltaY * unit;
    let changed: boolean;
    if (!e.ctrlKey && Math.abs(dx) > Math.abs(dy)) changed = this.range.pan((dx / this.plotWidth) * this.range.width);
    else changed = this.range.zoom(Math.pow(ZOOM_NOTCH, dy / 100), this.timeAt(e.clientX));
    if (changed) this.invalidate();
  };

  private listen(): void {
    this.lanesEl.addEventListener("wheel", this.onWheel, { passive: false });
    this.ruler.addEventListener("wheel", this.onWheel, { passive: false });
    this.lanesEl.addEventListener("scroll", () => this.invalidate());

    this.ruler.addEventListener("pointerdown", (e) => {
      if (!this.model || e.button !== 0 || e.clientX < this.plotLeft) return;
      this.seek(this.timeAt(e.clientX));
    });

    let press: { x: number; t0: number; dragged: boolean; id: number } | null = null;
    this.lanesEl.addEventListener("pointerdown", (e) => {
      if (!this.model || e.button !== 0 || e.clientX < this.plotLeft) return;
      press = { x: e.clientX, t0: this.range.t0, dragged: false, id: e.pointerId };
      this.lanesEl.setPointerCapture(e.pointerId);
    });
    this.lanesEl.addEventListener("pointermove", (e) => {
      if (press && press.id === e.pointerId) {
        const dx = e.clientX - press.x;
        if (Math.abs(dx) >= DRAG) press.dragged = true;
        if (press.dragged) {
          const width = this.range.width;
          const t0 = press.t0 - (dx / this.plotWidth) * width;
          if (this.range.set(t0, t0 + width)) this.invalidate();
        }
        return;
      }
      const px = this.plotLeft + ((this.playhead - this.range.t0) / this.range.width) * this.plotWidth;
      const hot = this.model !== null && Math.abs(e.clientX - px) <= 3;
      if (hot !== this.hot) {
        this.hot = hot;
        this.invalidate();
      }
    });
    const release = (e: PointerEvent) => {
      if (!press || press.id !== e.pointerId) return;
      const click = !press.dragged;
      press = null;
      if (click && e.type === "pointerup") this.click(e.clientX, e.clientY);
    };
    this.lanesEl.addEventListener("pointerup", release);
    this.lanesEl.addEventListener("pointercancel", release);

    window.addEventListener("keydown", (e) => {
      if (e.target instanceof HTMLInputElement) return;
      const ctrl = e.ctrlKey || e.metaKey;
      if (ctrl && e.key === "0") {
        e.preventDefault();
        if (this.range.whole()) this.invalidate();
      } else if (!ctrl && !e.altKey && (e.key === "n" || e.key === "N")) {
        e.preventDefault();
        this.normalised = !this.normalised;
        this.buildLanes();
      } else if (!ctrl && !e.altKey && (e.key === "b" || e.key === "B")) {
        e.preventDefault();
        this.grid = !this.grid;
        this.invalidate();
      }
    });

    const resized = (w: number, h: number) => {
      const scale = window.devicePixelRatio || 1;
      this.canvas.width = Math.max(1, w);
      this.canvas.height = Math.max(1, h);
      if (scale !== this.scale) {
        this.scale = scale;
        this.gpu.rescale(scale);
        for (const v of this.views) v.gl.upload();
      }
      this.layout();
    };
    const observer = new ResizeObserver((entries) => {
      const e = entries[0];
      const box = e.devicePixelContentBoxSize?.[0];
      if (box) resized(box.inlineSize, box.blockSize);
      else resized(Math.round(e.contentRect.width * devicePixelRatio), Math.round(e.contentRect.height * devicePixelRatio));
    });
    observer.observe(this.canvas);

    this.canvas.addEventListener("webglcontextlost", (e) => {
      e.preventDefault();
      this.lost = true;
    });
    this.canvas.addEventListener("webglcontextrestored", () => {
      this.lost = false;
      this.gpu = new Gpu(this.canvas, this.scale);
      this.frame.reset(this.gpu);
      for (const v of this.views) v.gl = new LaneGl(this.gpu, v.plan);
      this.invalidate();
    });
  }

  private seek(t: number): void {
    const d = this.model?.duration ?? 0;
    this.playhead = Math.min(Math.max(t, 0), d);
    this.invalidate();
  }

  private click(clientX: number, clientY: number): void {
    const model = this.model;
    const at = this.laneAt(clientY);
    if (!model || !at) return;
    const ticksPerPixel = (this.range.width * model.rate) / this.plotWidth;
    const picked = pick(at.v.plan, this.timeAt(clientX) * model.rate, at.y, at.v.box.plotHeight, PICK_PIXELS * ticksPerPixel);
    this.showSelection(picked?.signal ?? null, picked?.place ?? null);
  }

  private showSelection(name: string | null, place: number | null): void {
    if (!this.model || name === null) {
      this.selection.replaceChildren();
      return;
    }
    this.selection.replaceChildren(
      ...selectionRows(this.model, name, place).map(([k, v]) => {
        const tr = el("tr");
        tr.append(el("th", "", k), el("td", "", v));
        return tr;
      }),
    );
  }

  // ------------------------------------------------------------------ tests

  probe(): ViewerProbe {
    return {
      pages: () => this.pages.map((p) => p.name),
      show: (page: string) =>
        new Promise<void>((resolve) => {
          this.showPage(page);
          const n = this.frames;
          const wait = () => (this.frames > n ? resolve() : requestAnimationFrame(wait));
          requestAnimationFrame(wait);
        }),
      frames: () => this.frames,
      glError: () => this.gpu.gl.getError(),
      page: () => this.page?.name ?? "",
      lanes: () => this.views.length,
      range: () => [this.range.t0, this.range.t1],
      setRange: (t0: number, t1: number) => {
        if (this.range.set(t0, t1)) this.invalidate();
      },
      barSpacing: () => this.frame.barSpacing,
      buildMs: () => this.buildMs,
    };
  }
}
