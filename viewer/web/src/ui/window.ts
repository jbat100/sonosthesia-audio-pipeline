// The window (window.md): the state of the track on view and of the window
// in one place, the parts laid out around the page, the input, and one frame
// drawn per display refresh when something changed. Each part makes its
// elements once and is updated from here; no part reads another.

import { Frame, metreTicks, type LaneSlot } from "../gl/frame";
import { Gpu } from "../gl/gpu";
import { LaneGl } from "../gl/lane";
import { NavigatorGl } from "../gl/navigator";
import { css } from "../gl/theme";
import { View } from "../gl/view";
import { followRange, nextFollow, stepTarget } from "../model/follow";
import { planLane, pick, valueTicks, type LanePlan, type Tick } from "../model/lanes";
import { buildPages, freshState, pageOnView, type Page, type ViewState } from "../model/pages";
import { cursorRows, cursorTime, selectionRows } from "../model/panels";
import { clockText, fixed } from "../model/pyfmt";
import { TimeRange, ZOOM_NOTCH } from "../model/range";
import { XasModel } from "../model/signals";
import { checksumsCheck, type Check } from "../model/summary";
import { Metre, nowRows } from "../model/time";
import type { LoadReply, LoadRequest } from "../workers/load.worker";
import { el } from "./dom";
import { Help } from "./help";
import { AXIS_WIDTH, stackLanes, type LaneBox } from "./layout";
import { Menu } from "./menu";
import { Banner, NONE, PageHeader, SidePanel, StatusBar } from "./parts";
import { loadSettings, saveSettings, type Settings } from "./settings";
import { StreamTree, Summary } from "./summary";
import { Transport } from "./transport";

interface LaneView {
  plan: LanePlan;
  gl: LaneGl;
  box: LaneBox;
  axis?: [number, number];
}

/** What the tests read (test/browser/). */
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
  playhead(): number;
  settings(): Settings;
  /** The keys of the lanes on view. */
  laneKeys(): string[];
  /** Starts of the records of the lane under the pointer, in seconds, sorted. */
  records(): number[];
  /** Bar lines, in seconds. */
  bars(): number[];
}

/** The pointer must move this far for a press to be a drag and not a click. */
const DRAG = 3;
/** A click selects a point event within this many pixels (drawing.md, section 9). */
const PICK_PIXELS = 6;
/** The playhead is under the pointer within this many pixels. */
const HOT_PIXELS = 3;
/** Time a frame may spend drawing label texts into the atlas, in ms (PLAN.md, risk 4). */
const ATLAS_SLICE = 4;
/** Refresh periods, in ms (window.md, section 4.4 of PLAN.md). */
const NOW_PERIOD = 100;
const CURSOR_PERIOD = 1000 / 30;
const TITLE = "Sonosthesia Audio Viewer";

type Drag =
  | { kind: "pan"; id: number; x: number; t0: number; moved: boolean }
  | { kind: "scrub"; id: number }
  | { kind: "frame"; id: number; x: number; t0: number; t1: number; moved: boolean }
  | { kind: "edge"; id: number; which: 0 | 1 };

export class AppWindow {
  private readonly canvas: HTMLCanvasElement;
  private gpu: Gpu;
  private frame: Frame;
  private navGl: NavigatorGl;
  private scale = window.devicePixelRatio || 1;
  private settings: Settings = loadSettings(safeStorage());

  // parts
  private readonly root: HTMLDivElement;
  private readonly menu: Menu;
  private readonly transport: Transport;
  private readonly navEl: HTMLDivElement;
  private readonly pageList: HTMLDivElement;
  private readonly banner = new Banner();
  private readonly header: PageHeader;
  private readonly ruler: HTMLDivElement;
  private readonly body: HTMLDivElement;
  private readonly lanesEl: HTMLDivElement;
  private readonly content: HTMLDivElement;
  private readonly summary = new Summary();
  private readonly tree: StreamTree;
  private readonly side = new SidePanel();
  private readonly status = new StatusBar();
  private readonly help = new Help();
  private readonly input: HTMLInputElement;

  // the track
  private file: File | null = null;
  private model: XasModel | null = null;
  private xasError: string | null = null;
  private metre: Metre | null = null;
  private pages: Page[] = [];
  private page: Page | null = null;
  private state: ViewState = freshState();
  private views: LaneView[] = [];
  private readonly range = new TimeRange();
  private playhead = 0;
  private checks: Check[] = [];
  private selection: { signal: string; place: number | null } | null = null;
  private message = "";
  private loading = false;

  // the pointer
  private hot = false;
  private navHot = false;
  private cursorT: number | null = null;
  private pointerLane: LaneView | null = null;
  private drag: Drag | null = null;

  // the frame
  private loadWorker: Worker | null = null;
  private loads = 0;
  private pending = false;
  private lost = false;
  frames = 0;
  private buildMs = 0;
  private nowAt = -Infinity;
  private cursorAt = -Infinity;
  private panelsDirty = true;
  private readonly slots: LaneSlot[] = [];
  private readonly workView = new View();
  private readonly rulerBox = { x: 0, y: 0, w: 0, h: 0 };
  private readonly navBox = { x: 0, y: 0, w: 0, h: 0 };
  private readonly clip = { x: 0, y: 0, w: 0, h: 0 };
  private navigator = { gl: null as unknown as NavigatorGl, box: this.navBox, hot: false };
  private plotLeft = 0;
  private plotWidth = 1;
  private lanesTop = 0;

  constructor(parent: HTMLElement) {
    this.canvas = el("canvas", "gl");
    parent.append(this.canvas);
    this.gpu = new Gpu(this.canvas, this.scale);
    this.frame = new Frame(this.gpu);
    this.navGl = new NavigatorGl(this.gpu);
    this.navigator.gl = this.navGl;

    this.input = el("input");
    this.input.type = "file";
    this.input.accept = ".xas";
    this.input.multiple = true;
    this.input.hidden = true;
    this.input.addEventListener("change", () => {
      const file = this.input.files ? Array.from(this.input.files).find((f) => /\.xas$/i.test(f.name)) : undefined;
      if (file) void this.open(file);
      this.input.value = "";
    });

    this.menu = new Menu([
      ["File", [
        { label: "Open…", keys: "Ctrl+O", action: () => this.input.click() },
        { label: "Reload", keys: "F5", action: () => void this.reload(), enabled: () => this.file !== null },
        "-",
        { label: "Export subset…", keys: "Ctrl+E", action: () => {}, enabled: () => false },
        { label: "Export again", keys: "Ctrl+Shift+E", action: () => {}, enabled: () => false },
      ]],
      ["View", [
        { label: "Normalised", keys: "N", action: () => this.setNormalised(!this.settings.normalised), checked: () => this.settings.normalised },
        { label: "Bar and beat lines", keys: "B", action: () => this.setGrid(!this.settings.grid), checked: () => this.settings.grid },
        { label: "Whole track", keys: "Ctrl+0", action: () => this.whole() },
        { label: "Zoom in", keys: "Ctrl+=", action: () => this.zoomKey(0.5) },
        { label: "Zoom out", keys: "Ctrl+-", action: () => this.zoomKey(2) },
        { label: "Follow: next mode", keys: "F", action: () => this.cycleFollow() },
      ]],
      ["Playback", [
        { label: "Play or pause", keys: "Space", action: () => this.playPause(), enabled: () => false },
        { label: "Back to the start", keys: "Home", action: () => this.seek(0) },
        { label: "Stop", action: () => this.stop(), enabled: () => false },
        { label: "Previous record", keys: "Left", action: () => this.step(-1) },
        { label: "Next record", keys: "Right", action: () => this.step(1) },
      ]],
      ["Help", [{ label: "Keys and mouse", keys: "F1", action: () => this.help.toggle() }]],
    ]);

    this.transport = new Transport({
      start: () => this.seek(0),
      playPause: () => this.playPause(),
      stop: () => this.stop(),
      normalised: (on) => this.setNormalised(on),
      grid: (on) => this.setGrid(on),
      follow: () => this.cycleFollow(),
      volume: (v) => this.change({ volume: v }),
    });

    this.navEl = el("div", "navigator");
    this.pageList = el("div", "pages");
    this.header = new PageHeader({
      stem: (stem) => {
        if (!this.page) return;
        this.state.stems[this.page.name] = stem;
        this.buildPages();
      },
      height: (key, attribute) => {
        if (attribute) this.state.heights[key] = attribute === NONE ? "none" : attribute;
        else delete this.state.heights[key];
        this.buildPages();
      },
      notes: (on) => {
        this.change({ notesOverSpectrogram: on });
        this.buildLanes();
      },
    });
    this.tree = new StreamTree((ticked) => {
      this.state.ticked = ticked;
      this.buildPages();
    });

    const pageEl = el("div", "page");
    this.ruler = el("div", "ruler");
    this.body = el("div", "body");
    this.lanesEl = el("div", "lanes");
    this.content = el("div", "lanes-content");
    this.lanesEl.append(this.content);
    pageEl.append(this.banner.el, this.header.el, this.ruler, this.body);

    this.root = el("div", "viewer");
    const split = (cls: string, key: "pageList" | "side" | "summary" | "tree", sign: 1 | -1, vertical: boolean) => {
      const s = el("div", `splitter ${cls}`);
      s.addEventListener("pointerdown", (e) => {
        if (e.button !== 0) return;
        e.preventDefault();
        s.setPointerCapture(e.pointerId);
        const from = vertical ? e.clientY : e.clientX;
        const start = this.settings[key];
        const move = (m: PointerEvent) => {
          const d = ((vertical ? m.clientY : m.clientX) - from) * sign;
          this.settings[key] = Math.max(60, start + d);
          this.applySizes();
        };
        const up = () => {
          s.removeEventListener("pointermove", move);
          s.removeEventListener("pointerup", up);
          this.change({});
        };
        s.addEventListener("pointermove", move);
        s.addEventListener("pointerup", up);
      });
      return s;
    };
    this.summarySplit = split("summary-split", "summary", -1, true);
    this.treeSplit = split("tree-split", "tree", 1, false);
    this.root.append(
      this.menu.el, this.transport.el, this.navEl,
      this.pageList, split("left-split", "pageList", 1, false), pageEl, split("right-split", "side", -1, false), this.side.el,
      this.status.el, this.input, this.help.el,
    );
    parent.append(this.root);

    this.listen();
    this.applySizes();
    this.buildPages();
    this.updateParts();
  }

  private readonly summarySplit: HTMLDivElement;
  private readonly treeSplit: HTMLDivElement;

  // -------------------------------------------------------------- settings

  private change(s: Partial<Settings>): void {
    Object.assign(this.settings, s);
    saveSettings(safeStorage(), this.settings);
    this.updateParts();
    this.invalidate();
  }

  private applySizes(): void {
    const st = this.root.style;
    st.setProperty("--pages", `${this.settings.pageList}px`);
    st.setProperty("--side", `${this.settings.side}px`);
    st.setProperty("--summary", `${this.settings.summary}px`);
    st.setProperty("--tree", `${this.settings.tree}px`);
    this.layout();
  }

  private setNormalised(on: boolean): void {
    this.change({ normalised: on });
    this.buildLanes();
  }

  private setGrid(on: boolean): void {
    this.change({ grid: on });
  }

  private cycleFollow(): void {
    this.change({ follow: nextFollow(this.settings.follow) });
  }

  // ------------------------------------------------------------------ files

  async open(file: File, keep = false): Promise<void> {
    const load = ++this.loads;
    this.loading = true;
    this.updateParts();
    let bytes: ArrayBuffer;
    try {
      bytes = await file.arrayBuffer();
    } catch (e) {
      this.loading = false;
      this.message = `${file.name}: ${e instanceof Error ? e.message : String(e)}`;
      this.updateParts();
      return;
    }
    this.loadWorker ??= new Worker(new URL("../workers/load.worker.ts", import.meta.url), { type: "module" });
    const w = this.loadWorker;
    const ask = (req: LoadRequest, transfer: Transferable[]) =>
      new Promise<LoadReply>((resolve) => {
        const on = (e: MessageEvent<LoadReply>) => {
          if (e.data.load !== load || (e.data.type !== "error" && e.data.type !== req.type)) return;
          w.removeEventListener("message", on);
          resolve(e.data);
        };
        w.addEventListener("message", on);
        w.postMessage(req, transfer);
      });
    const reply = await ask({ type: "read", load, bytes }, [bytes]);
    if (load !== this.loads) return;
    this.file = file;
    if (reply.type === "read") {
      this.setModel(new XasModel(reply.file, file.name, file.size), keep);
      this.xasError = null;
      this.loading = false;
      this.message = "";
      this.updateParts();
      // the checksums, reported as the fourth check
      const verified = await ask({ type: "verify", load }, []);
      if (load !== this.loads) return;
      this.checks = [checksumsCheck(verified.type === "error" ? verified.message : null)];
    } else {
      this.setModel(null, false);
      this.xasError = `${file.name}: ${reply.type === "error" ? reply.message : "unexpected reply"}`;
      this.loading = false;
    }
    this.panelsDirty = true;
    this.updateParts();
  }

  /** Reads the file again, keeping what a reload keeps (data.md, section 5). */
  async reload(): Promise<void> {
    if (this.file) await this.open(this.file, true);
  }

  private setModel(model: XasModel | null, keep: boolean): void {
    this.gpu.clear();
    this.model = model;
    this.metre = model ? new Metre(model) : null;
    const bars = this.metre?.bars ?? null;
    this.frame.setMetre(bars && model ? metreTicks(bars, this.metre!.beats, (k) => this.metre!.barNumber(k), model.rate) : null);
    this.navGl.setModel(model);
    this.checks = [];
    const [t0, t1] = [this.range.t0, this.range.t1];
    this.range.reset(model?.duration ?? 1);
    if (keep) this.range.set(t0, t1);
    else {
      this.playhead = 0;
      this.state = freshState();
      this.selection = null;
    }
    this.playhead = Math.min(this.playhead, model?.duration ?? 0);
    document.title = model ? `${stemOf(model.fileName)} – ${TITLE}` : TITLE;
    this.buildPages();
  }

  // ------------------------------------------------------------------ pages

  private buildPages(): void {
    this.pages = this.model ? buildPages(this.model, this.state) : [];
    this.pageList.replaceChildren(
      ...this.pages.map((p) => {
        const b = el("button", "page-button", p.name);
        b.tabIndex = -1;
        b.addEventListener("mousedown", (e) => e.preventDefault());
        b.addEventListener("click", () => this.showPage(p.name));
        return b;
      }),
    );
    this.showPage(this.state.page);
  }

  showPage(name: string): void {
    this.page = this.pages.length ? pageOnView(this.pages, name) : null;
    if (this.page) this.state.page = this.page.name;
    for (const b of this.pageList.children) b.classList.toggle("current", b.textContent === this.page?.name);
    const parts: HTMLElement[] = [this.lanesEl];
    this.body.className = "body";
    if (this.page?.summary) {
      this.body.classList.add("with-summary");
      parts.push(this.summarySplit, this.summary.el);
    } else if (this.page?.tree) {
      this.body.classList.add("with-tree");
      parts.unshift(this.tree.el, this.treeSplit);
    }
    this.body.replaceChildren(...parts);
    this.buildLanes();
  }

  private buildLanes(): void {
    const page = this.page;
    const opts = { normalised: this.settings.normalised, notesOverSpectrogram: this.settings.notesOverSpectrogram };
    const t = performance.now();
    this.views = (page?.lanes ?? []).map((lane) => {
      const plan = planLane(this.model, lane, opts);
      return { plan, gl: new LaneGl(this.gpu, plan), box: { top: 0, plotTop: 0, plotHeight: 0 } };
    });
    this.buildMs = performance.now() - t;
    this.pointerLane = null;
    this.lanesEl.scrollTop = 0;
    this.panelsDirty = true;
    this.updateParts();
    this.layout();
  }

  // ----------------------------------------------------------------- layout

  /** Places the lanes, their captions and axes; after a resize or a new page. */
  private layout(): void {
    const lanesRect = this.lanesEl.getBoundingClientRect();
    const rulerRect = this.ruler.getBoundingClientRect();
    const navRect = this.navEl.getBoundingClientRect();
    this.plotLeft = lanesRect.left + AXIS_WIDTH;
    this.plotWidth = Math.max(1, this.lanesEl.clientWidth - AXIS_WIDTH);
    this.lanesTop = lanesRect.top;
    Object.assign(this.rulerBox, { x: this.plotLeft, y: rulerRect.top, w: this.plotWidth, h: rulerRect.height });
    Object.assign(this.navBox, { x: this.plotLeft, y: navRect.top, w: this.plotWidth, h: navRect.height });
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

  // ------------------------------------------------------------------ parts

  /** The parts that follow the state but not the playhead. */
  private updateParts(): void {
    this.transport.update({
      canPlay: false,
      playing: false,
      position: this.model ? clockText(this.playhead) : "",
      bar: this.metre?.text(this.playhead) ?? "",
      tempo: this.tempoText(),
      normalised: this.settings.normalised,
      grid: this.settings.grid,
      follow: this.settings.follow,
      volume: this.settings.volume,
      output: this.model ? "no audio" : "",
    });
    this.header.update(this.page, this.model, this.state.heights, this.settings.notesOverSpectrogram);
    const problems: string[] = [];
    if (this.xasError) problems.push(this.xasError);
    for (const c of this.checks) if (!c.ok) problems.push(c.message);
    this.banner.update(problems);
    if (this.page?.summary) {
      this.summary.update({
        model: this.model,
        xasError: this.xasError,
        checks: this.checks,
        audio: { present: false, error: "", pending: false, fileName: "", duration: 0, rate: 0 },
      });
    }
    if (this.page?.tree) this.tree.update(this.model, this.state.ticked);
    this.status.update(this.loading ? "Loading…" : this.message, "");
    this.panelsDirty = true;
    this.invalidate();
  }

  private tempoText(): string {
    const tempo = this.metre?.tempo(this.playhead);
    return tempo === null || tempo === undefined ? "" : `${fixed(tempo, 1)} /min`;
  }

  /** The panels and the position, at their rates. */
  private updatePanels(now: number): boolean {
    const m = this.model;
    let later = false;
    if (this.panelsDirty || now - this.nowAt >= NOW_PERIOD) {
      if (now - this.nowAt >= NOW_PERIOD || this.panelsDirty) {
        this.side.now.set(m ? nowRows(m, this.playhead) : []);
        this.nowAt = now;
      }
    }
    if (now - this.cursorAt >= CURSOR_PERIOD) {
      const rows = [cursorTime(this.cursorT)];
      if (m && this.page && this.cursorT !== null) rows.push(...cursorRows(m, this.page.lanes, this.cursorT));
      this.side.cursor.set(rows);
      this.cursorAt = now;
    } else later = true;
    if (this.panelsDirty) {
      this.side.selection.set(m && this.selection ? selectionRows(m, this.selection.signal, this.selection.place) : []);
      this.transport.position3(m ? clockText(this.playhead) : "", this.metre?.text(this.playhead) ?? "", this.tempoText());
      this.panelsDirty = false;
    }
    return later;
  }

  // ------------------------------------------------------------------ frame

  invalidate(): void {
    if (this.pending || this.lost) return;
    this.pending = true;
    requestAnimationFrame((t) => this.draw(t));
  }

  private draw(now: number): void {
    this.pending = false;
    if (this.lost) return;
    let again = this.updatePanels(now);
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
      for (const s of slots) again = s.lane.work(this.workView, deadline) || again;
      for (const v of this.views) again = v.gl.work(this.workView, deadline) || again;
    }
    this.navigator.hot = this.navHot;
    this.frame.draw({
      rate: this.model?.rate ?? 1,
      t0: this.range.t0,
      t1: this.range.t1,
      scale: this.scale,
      ruler: this.model ? this.rulerBox : null,
      lanes: slots,
      clip: this.clip,
      grid: this.settings.grid,
      playhead: this.playhead,
      hot: this.hot,
      navigator: this.model ? this.navigator : null,
    });
    this.frames++;
    if (this.model && this.navGl.pending()) again = true;
    if (again) this.invalidate();
  }

  // --------------------------------------------------------------- actions

  private seek(t: number): void {
    const d = this.model?.duration ?? 0;
    this.playhead = Math.min(Math.max(t, 0), d);
    // a follow mode applies while playing only (window.md, section 6)
    this.panelsDirty = true;
    this.invalidate();
  }

  /** Play or pause: with audio, from W4. */
  private playPause(): void {}

  private stop(): void {}

  private whole(): void {
    if (this.range.whole()) this.invalidate();
  }

  /** Halves (0.5) or doubles (2) the width about the playhead when on view, else about the middle. */
  private zoomKey(factor: number): void {
    const p = this.playhead;
    const at = p >= this.range.t0 && p <= this.range.t1 ? p : (this.range.t0 + this.range.t1) / 2;
    if (this.range.zoom(factor, at)) this.invalidate();
  }

  /** Left and Right: the records of the lane under the pointer, else the bar lines. */
  private step(dir: -1 | 1): void {
    const m = this.model;
    if (!m) return;
    const rate = m.rate;
    let times: ArrayLike<number>[] = [];
    const lane = this.pointerLane?.plan.recordTimes ?? [];
    if (lane.some((a) => a.length > 0)) times = lane.map((a) => Float64Array.from(a, (x) => x / rate));
    else if (this.metre?.bars) times = [this.metre.bars.start];
    this.seek(stepTarget(times, this.playhead, dir, m.duration));
  }

  /** A frame while playing (W4): the follow mode. */
  followFrame(): void {
    if (this.drag?.kind === "scrub") return;
    const r = followRange(this.settings.follow, this.range.t0, this.range.t1, this.playhead);
    if (r && this.range.set(r[0], r[1])) this.invalidate();
  }

  // ------------------------------------------------------------------ input

  private timeAt(clientX: number): number {
    return this.range.t0 + ((clientX - this.plotLeft) / this.plotWidth) * this.range.width;
  }

  private playheadX(): number {
    return this.plotLeft + ((this.playhead - this.range.t0) / this.range.width) * this.plotWidth;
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

  private setHot(hot: boolean): void {
    if (hot !== this.hot) {
      this.hot = hot;
      this.invalidate();
    }
  }

  private listen(): void {
    this.lanesEl.addEventListener("wheel", this.onWheel, { passive: false });
    this.ruler.addEventListener("wheel", this.onWheel, { passive: false });
    this.lanesEl.addEventListener("scroll", () => this.invalidate());

    // the ruler: a click seeks, the playhead can be dragged
    this.ruler.addEventListener("pointerdown", (e) => {
      if (!this.model || e.button !== 0 || e.clientX < this.plotLeft) return;
      this.ruler.setPointerCapture(e.pointerId);
      this.drag = { kind: "scrub", id: e.pointerId };
      this.seek(this.timeAt(e.clientX));
    });
    this.ruler.addEventListener("pointermove", (e) => {
      if (this.drag?.kind === "scrub" && this.drag.id === e.pointerId) this.seek(this.timeAt(e.clientX));
      else this.setHot(this.model !== null && Math.abs(e.clientX - this.playheadX()) <= HOT_PIXELS);
    });

    // the lanes: drag pans, a click selects, the playhead can be dragged
    this.lanesEl.addEventListener("pointerdown", (e) => {
      if (!this.model || e.button !== 0 || e.clientX < this.plotLeft) return;
      this.lanesEl.setPointerCapture(e.pointerId);
      if (Math.abs(e.clientX - this.playheadX()) <= HOT_PIXELS) this.drag = { kind: "scrub", id: e.pointerId };
      else this.drag = { kind: "pan", id: e.pointerId, x: e.clientX, t0: this.range.t0, moved: false };
    });
    this.lanesEl.addEventListener("pointermove", (e) => {
      const d = this.drag;
      if (d && d.id === e.pointerId && d.kind === "scrub") {
        this.seek(this.timeAt(e.clientX));
        return;
      }
      if (d && d.id === e.pointerId && d.kind === "pan") {
        const dx = e.clientX - d.x;
        if (Math.abs(dx) >= DRAG) d.moved = true;
        if (d.moved) {
          const width = this.range.width;
          const t0 = d.t0 - (dx / this.plotWidth) * width;
          if (this.range.set(t0, t0 + width)) this.invalidate();
        }
        return;
      }
      const inPlot = this.model !== null && e.clientX >= this.plotLeft;
      this.setHot(inPlot && Math.abs(e.clientX - this.playheadX()) <= HOT_PIXELS);
      const at = inPlot ? this.laneAt(e.clientY) : null;
      this.pointerLane = at?.v ?? null;
      this.cursorT = at ? this.timeAt(e.clientX) : null;
      this.invalidate();
    });
    this.lanesEl.addEventListener("pointerleave", () => {
      this.pointerLane = null;
      this.setHot(false);
    });
    const release = (e: PointerEvent) => {
      const d = this.drag;
      if (!d || d.id !== e.pointerId) return;
      this.drag = null;
      if (d.kind === "pan" && !d.moved && e.type === "pointerup") this.click(e.clientX, e.clientY);
    };
    for (const t of ["pointerup", "pointercancel"] as const) {
      this.lanesEl.addEventListener(t, release);
      this.ruler.addEventListener(t, release);
    }

    this.listenNavigator();
    this.listenKeys();

    const resized = (w: number, h: number) => {
      const scale = window.devicePixelRatio || 1;
      this.canvas.width = Math.max(1, w);
      this.canvas.height = Math.max(1, h);
      if (scale !== this.scale) {
        this.scale = scale;
        this.gpu.rescale(scale);
        for (const v of this.views) v.gl.upload();
        this.navGl.setModel(this.model);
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
    new ResizeObserver(() => this.layout()).observe(this.lanesEl);

    this.canvas.addEventListener("webglcontextlost", (e) => {
      e.preventDefault();
      this.lost = true;
    });
    this.canvas.addEventListener("webglcontextrestored", () => {
      this.lost = false;
      this.gpu = new Gpu(this.canvas, this.scale);
      this.frame.reset(this.gpu);
      this.navGl.reset(this.gpu, this.model);
      for (const v of this.views) v.gl = new LaneGl(this.gpu, v.plan);
      this.invalidate();
    });
  }

  /** The navigator: a click seeks, the frame moves the view, an edge zooms it. */
  private listenNavigator(): void {
    const nav = this.navEl;
    const at = (clientX: number) => this.navGl.timeAt(clientX - this.navBox.x, this.navBox.w);
    const xOf = (t: number) => this.navBox.x + this.navGl.xOf(t, this.navBox.w);
    const near = (clientX: number): "edge0" | "edge1" | "inside" | null => {
      const x0 = xOf(this.range.t0);
      const x1 = xOf(this.range.t1);
      if (Math.abs(clientX - x0) <= 4) return "edge0";
      if (Math.abs(clientX - x1) <= 4) return "edge1";
      if (clientX > x0 && clientX < x1) return "inside";
      return null;
    };
    nav.addEventListener("pointerdown", (e) => {
      if (!this.model || e.button !== 0 || e.clientX < this.navBox.x || e.clientX > this.navBox.x + this.navBox.w) return;
      nav.setPointerCapture(e.pointerId);
      const where = near(e.clientX);
      if (where === "edge0" || where === "edge1") this.drag = { kind: "edge", id: e.pointerId, which: where === "edge0" ? 0 : 1 };
      else if (where === "inside") this.drag = { kind: "frame", id: e.pointerId, x: e.clientX, t0: this.range.t0, t1: this.range.t1, moved: false };
      else this.seek(at(e.clientX));
    });
    nav.addEventListener("pointermove", (e) => {
      const d = this.drag;
      if (d && d.id === e.pointerId && d.kind === "edge") {
        const t = at(e.clientX);
        const changed = d.which === 0 ? this.range.set(Math.min(t, this.range.t1 - 0.01), this.range.t1) : this.range.set(this.range.t0, Math.max(t, this.range.t0 + 0.01));
        if (changed) this.invalidate();
        return;
      }
      if (d && d.id === e.pointerId && d.kind === "frame") {
        const dx = e.clientX - d.x;
        if (Math.abs(dx) >= DRAG) d.moved = true;
        if (d.moved) {
          const dt = at(e.clientX) - at(d.x);
          if (this.range.set(d.t0 + dt, d.t1 + dt)) this.invalidate();
        }
        return;
      }
      const hot = this.model !== null && near(e.clientX) !== null;
      nav.style.cursor = near(e.clientX)?.startsWith("edge") ? "ew-resize" : hot ? "grab" : "";
      if (hot !== this.navHot) {
        this.navHot = hot;
        this.invalidate();
      }
    });
    nav.addEventListener("pointerleave", () => {
      if (this.navHot) {
        this.navHot = false;
        this.invalidate();
      }
    });
    const release = (e: PointerEvent) => {
      const d = this.drag;
      if (!d || d.id !== e.pointerId) return;
      this.drag = null;
      // a click on the frame without a drag seeks, as anywhere else
      if (d.kind === "frame" && !d.moved && e.type === "pointerup") this.seek(at(e.clientX));
    };
    nav.addEventListener("pointerup", release);
    nav.addEventListener("pointercancel", release);
    nav.addEventListener("wheel", this.onWheel, { passive: false });
  }

  /** The keys of window.md, section 7: one listener, the viewer's keys taken from the browser. */
  private listenKeys(): void {
    window.addEventListener("keydown", (e) => {
      const target = e.target as HTMLElement | null;
      if (target && (target instanceof HTMLInputElement || target instanceof HTMLSelectElement || target instanceof HTMLTextAreaElement)) {
        if (!(target instanceof HTMLInputElement && (target.type === "checkbox" || target.type === "range"))) return;
      }
      if (this.help.el.open && e.key !== "F1") return;
      const ctrl = e.ctrlKey || e.metaKey;
      const plain = !ctrl && !e.altKey;
      const k = e.key;
      let done = true;
      if (k === " " && plain) this.playPause();
      else if (k === "Home" && plain) this.seek(0);
      else if (k === "ArrowLeft" && plain) this.step(-1);
      else if (k === "ArrowRight" && plain) this.step(1);
      else if ((k === "n" || k === "N") && plain) this.setNormalised(!this.settings.normalised);
      else if ((k === "b" || k === "B") && plain) this.setGrid(!this.settings.grid);
      else if ((k === "f" || k === "F") && plain) this.cycleFollow();
      else if (ctrl && k === "0") this.whole();
      else if (ctrl && (k === "=" || k === "+")) this.zoomKey(0.5);
      else if (ctrl && (k === "-" || k === "_")) this.zoomKey(2);
      else if (k === "F5") void this.reload();
      else if (ctrl && (k === "o" || k === "O")) this.input.click();
      else if (ctrl && (k === "e" || k === "E")) {
        // export: W7
      } else if (k === "F1") this.help.toggle();
      else done = false;
      if (done) e.preventDefault();
    });
  }

  private click(clientX: number, clientY: number): void {
    const model = this.model;
    const at = this.laneAt(clientY);
    if (!model || !at) return;
    const ticksPerPixel = (this.range.width * model.rate) / this.plotWidth;
    const picked = pick(at.v.plan, this.timeAt(clientX) * model.rate, at.y, at.v.box.plotHeight, PICK_PIXELS * ticksPerPixel);
    this.selection = picked ? { signal: picked.signal, place: picked.place } : null;
    this.panelsDirty = true;
    this.invalidate();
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
      playhead: () => this.playhead,
      settings: () => ({ ...this.settings }),
      laneKeys: () => this.views.map((v) => v.plan.lane.key),
      records: () => {
        const rate = this.model?.rate ?? 1;
        const all = (this.pointerLane?.plan.recordTimes ?? []).flatMap((a) => Array.from(a, (x) => x / rate));
        return all.sort((a, b) => a - b);
      },
      bars: () => Array.from(this.metre?.bars?.start ?? []),
    };
  }
}

function stemOf(name: string): string {
  const i = name.lastIndexOf(".");
  return i > 0 ? name.slice(0, i) : name;
}

function safeStorage(): Storage | null {
  try {
    return window.localStorage;
  } catch {
    return null;
  }
}
