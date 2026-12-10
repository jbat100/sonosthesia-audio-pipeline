// The window (window.md): the state of the track on view and of the window
// in one place, the parts laid out around the page, the input, and one frame
// drawn per display refresh when something changed. Each part makes its
// elements once and is updated from here; no part reads another.

import { PeakMatcher, SEARCH, alignmentCheck, peaksOf, result, type Alignment } from "../audio/align";
import { AudioError, decodeAudio, playable, type Decoded } from "../audio/decode";
import { Engine } from "../audio/engine";
import { heardTime, openOutput, setDevice } from "../audio/output";
import { AudioGl } from "../gl/audio";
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
import { lookupAmong } from "../host/files";
import { AUDIO_EXTENSIONS, PairingError, completes, resolvePair, stem, XAS_EXTENSION, type Pair } from "../model/pairing";
import { TimeRange, ZOOM_NOTCH } from "../model/range";
import { XasModel } from "../model/signals";
import { checksumsCheck, runChecks, type AudioFacts, type Check } from "../model/summary";
import { Metre, nowRows } from "../model/time";
import type { DeriveReply, DeriveRequest } from "../workers/derive.worker";
import type { LoadReply, LoadRequest } from "../workers/load.worker";
import { endTransform, startTransform } from "../workers/pool";
import { AudioDialog } from "./audio";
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
  /** The audio side: decoded, played, its checks. */
  audio(): AudioProbe;
  checks(): Check[];
  /** The text of the banner, a line per problem. */
  banner(): string[];
}

export interface AudioProbe {
  present: boolean;
  pending: boolean;
  error: string;
  rate: number;
  length: number;
  channels: number;
  playing: boolean;
  /** The offset found by the alignment check, when trusted. */
  offset: number;
  /** The output's note or error, as the transport shows it. */
  output: string;
  /** Whether the engine (and the output) has been made: on the first gesture that needs sound. */
  engine: boolean;
  /** Times of the last load of the audio, in ms: decoding, the alignment check, and from the start to playable. */
  ms: { decode: number; align: number; total: number; waveform: number; spectrogram: number };
  waveform: boolean;
  spectrogram: boolean;
}

/** The audio of the track on view. */
interface AudioSide {
  file: File;
  buffer: AudioBuffer;
  rate: number;
  facts: AudioFacts;
  alignment: Alignment | null;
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
/** Samples of a piece handed to the derive worker (PLAN.md, section 10, W0). */
const PIECE = 1 << 18;
/** Time the alignment check may take before giving the page a turn, in ms. */
const ALIGN_SLICE = 8;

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
  private readonly audioDialog: AudioDialog;
  private readonly input: HTMLInputElement;

  // the track
  private file: File | null = null;
  private audioFile: File | null = null;
  private model: XasModel | null = null;
  private audio: AudioSide | null = null;
  private audioError = "";
  private audioPending = false;
  private note = "";
  private checksums: Check | null = null;
  private engine: Engine | null = null;
  private ctx: AudioContext | null = null;
  private ctxRate = 0;
  private outputText = "";
  private audioMs = { decode: 0, align: 0, total: 0, waveform: 0, spectrogram: 0 };
  private audioGl: AudioGl;
  private deriveWorker: Worker | null = null;
  private spectrogramPending = false;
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
    this.audioGl = new AudioGl(this.gpu);
    this.gpu.audio = this.audioGl;
    this.frame = new Frame(this.gpu);
    this.navGl = new NavigatorGl(this.gpu);
    this.navigator.gl = this.navGl;

    this.input = el("input");
    this.input.type = "file";
    this.input.accept = [XAS_EXTENSION, ...AUDIO_EXTENSIONS].join(",");
    this.input.multiple = true;
    this.input.hidden = true;
    this.input.addEventListener("change", () => {
      const files = this.input.files ? Array.from(this.input.files) : [];
      if (files.length) void this.openFiles(files);
      this.input.value = "";
    });
    this.audioDialog = new AudioDialog({
      device: (id) => {
        this.change({ device: id });
        if (this.ctx) setDevice(this.ctx, id).catch((e: unknown) => this.setOutput(`no audio output: ${e instanceof Error ? e.message : String(e)}`));
      },
      latency: (ms) => this.change({ latencyMs: ms }),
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
        { label: "Play or pause", keys: "Space", action: () => this.playPause(), enabled: () => this.audio !== null },
        { label: "Back to the start", keys: "Home", action: () => this.seek(0) },
        { label: "Stop", action: () => this.stop(), enabled: () => this.audio !== null },
        { label: "Previous record", keys: "Left", action: () => this.step(-1) },
        { label: "Next record", keys: "Right", action: () => this.step(1) },
        "-",
        { label: "Output device…", action: () => this.audioDialog.show(this.settings.device, this.settings.latencyMs, "device") },
        { label: "Latency offset…", action: () => this.audioDialog.show(this.settings.device, this.settings.latencyMs, "latency") },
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
      volume: (v) => {
        this.change({ volume: v });
        this.engine?.setVolume(v);
      },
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
      this.status.el, this.input, this.help.el, this.audioDialog.el,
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

  /** Opens one or two files (data.md, section 1): a pair, or the other side of the track on view. */
  async openFiles(files: File[]): Promise<void> {
    let pair: Pair<File>;
    try {
      pair = await resolvePair(files, lookupAmong(files));
    } catch (e) {
      if (!(e instanceof PairingError)) throw e;
      this.message = e.message;
      this.updateParts();
      return;
    }
    const done = completes(pair, { audio: this.audioFile, xas: this.file });
    // audio given to an XAS file: the XAS side stays. An XAS file given to
    // audio: both are loaded, since the part of the audio kept depends on it.
    if (done && pair.audio) await this.load(done, { xas: false, audio: true, keep: true });
    else await this.load(done ?? pair, { xas: true, audio: true, keep: false });
  }

  /** Reads the XAS file again, keeping what a reload keeps (data.md, section 5): the audio among them. */
  async reload(): Promise<void> {
    if (this.file) await this.load({ xas: this.file, audio: this.audioFile, note: this.note }, { xas: true, audio: false, keep: true });
  }

  private async load(pair: Pair<File>, how: { xas: boolean; audio: boolean; keep: boolean }): Promise<void> {
    const load = ++this.loads;
    this.loading = true;
    this.message = "";
    this.note = pair.note;
    if (how.audio) this.dropAudio(pair.audio);
    this.updateParts();
    let verify: Promise<void> = Promise.resolve();
    if (how.xas) {
      this.file = pair.xas;
      if (pair.xas) {
        const read = await this.readXas(pair.xas, load, how.keep);
        if (load !== this.loads) return;
        if (read) verify = this.verifyXas(load);
      } else {
        this.xasError = null;
        this.setModel(null, false);
      }
    }
    if (how.audio && pair.audio) await this.loadAudio(pair.audio, load);
    await verify;
    if (load !== this.loads) return;
    this.loading = false;
    this.refreshChecks();
    this.panelsDirty = true;
    this.updateParts();
  }

  private ask(req: LoadRequest, transfer: Transferable[]): Promise<LoadReply> {
    this.loadWorker ??= new Worker(new URL("../workers/load.worker.ts", import.meta.url), { type: "module" });
    const w = this.loadWorker;
    return new Promise<LoadReply>((resolve) => {
      const on = (e: MessageEvent<LoadReply>) => {
        if (e.data.load !== req.load || (e.data.type !== "error" && e.data.type !== req.type)) return;
        w.removeEventListener("message", on);
        resolve(e.data);
      };
      w.addEventListener("message", on);
      w.postMessage(req, transfer);
    });
  }

  /** The XAS side, without its checksums. Returns whether it was read. */
  private async readXas(file: File, load: number, keep: boolean): Promise<boolean> {
    let bytes: ArrayBuffer;
    try {
      bytes = await file.arrayBuffer();
    } catch (e) {
      if (load !== this.loads) return false;
      this.xasError = `${file.name}: ${e instanceof Error ? e.message : String(e)}`;
      this.setModel(null, false);
      return false;
    }
    const reply = await this.ask({ type: "read", load, bytes }, [bytes]);
    if (load !== this.loads) return false;
    if (reply.type === "read") {
      this.xasError = null;
      this.setModel(new XasModel(reply.file, file.name, file.size), keep);
      this.updateParts();
      return true;
    }
    this.xasError = `${file.name}: ${reply.type === "error" ? reply.message : "unexpected reply"}`;
    this.setModel(null, false);
    return false;
  }

  /** The checksums, reported as the fourth check. */
  private async verifyXas(load: number): Promise<void> {
    const verified = await this.ask({ type: "verify", load }, []);
    if (load !== this.loads) return;
    this.checksums = checksumsCheck(verified.type === "error" ? verified.message : null);
    this.refreshChecks();
    this.updateParts();
  }

  /** Forgets the audio on view; `file` is the one about to be decoded. */
  private dropAudio(file: File | null): void {
    this.engine?.close();
    this.engine = null;
    this.audio = null;
    this.audioGl.setBuffer(null, 1);
    endTransform();
    this.spectrogramPending = false;
    this.audioFile = file;
    this.audioError = "";
    this.audioPending = file !== null;
    this.outputText = "";
  }

  /** The audio side (data.md, section 2, step 2; audio.md, sections 1 to 3). */
  private async loadAudio(file: File, load: number): Promise<void> {
    const model = this.model;
    const started = performance.now();
    this.updateParts();
    let decoded: Decoded;
    try {
      const bytes = await file.arrayBuffer();
      if (load !== this.loads) return;
      const src = model?.source;
      const part = src ? { start: typeof src.start === "number" ? src.start : 0, duration: typeof src.duration === "number" ? src.duration : null } : null;
      decoded = await decodeAudio(bytes, file.name, part, model ? model.duration : null);
    } catch (e) {
      if (load !== this.loads) return;
      this.audioPending = false;
      this.audioError = e instanceof AudioError ? e.message : `${file.name}: ${e instanceof Error ? e.message : String(e)}`;
      this.layout();
      this.updateParts();
      return;
    }
    if (load !== this.loads) return;
    const facts: AudioFacts = { sha256: decoded.sha256, rate: decoded.rate, length: decoded.channels[0]?.length ?? 0 };
    const aligning = performance.now();
    const alignment = model ? await this.align(decoded, model, load) : null;
    if (load !== this.loads) return;
    const offset = alignment?.trusted ? alignment.offset : 0;
    this.audio = { file, buffer: playable(decoded, offset), rate: decoded.rate, facts, alignment };
    const now = performance.now();
    this.audioMs = { decode: decoded.decodeMs, align: now - aligning, total: now - started, waveform: 0, spectrogram: 0 };
    this.audioGl.setBuffer(this.audio.buffer, this.rate);
    this.spectrogramPending = true;
    void this.derive(load, this.audio.buffer, model?.tuning ?? 0, started);
    if (!model) {
      this.navGl.setDuration(this.duration, this.rate);
      this.buildPages();
    }
    this.audioPending = false;
    if (!model) {
      this.range.reset(this.duration || 1);
      this.playhead = Math.min(this.playhead, this.duration);
    }
    this.setTitle();
    this.refreshChecks();
    this.layout();
    this.updateParts();
  }

  /**
   * The waveform levels and the spectrogram (data.md, section 2, steps 2
   * and 3): the samples handed to the derive worker in pieces, one piece a
   * task; its groups go on to the transform workers.
   */
  private async derive(load: number, buffer: AudioBuffer, tuning: number, started: number): Promise<void> {
    this.deriveWorker ??= new Worker(new URL("../workers/derive.worker.ts", import.meta.url), { type: "module" });
    const w = this.deriveWorker;
    const n = buffer.length;
    const run = startTransform(load, buffer.sampleRate, n, tuning);
    w.onmessage = (e: MessageEvent<DeriveReply>) => {
      const m = e.data;
      if (m.load !== this.loads || load !== this.loads) return;
      if (m.type === "levels") {
        this.audioGl.setWaveform(m.levels);
        this.audioMs.waveform = performance.now() - started;
        this.layout();
      } else run.add(m.g, m.signal);
    };
    w.postMessage({ type: "begin", load, samples: n, rate: buffer.sampleRate, tuning } satisfies DeriveRequest);
    const stereo = buffer.numberOfChannels > 1;
    for (let at = 0; at < n; at += PIECE) {
      const k = Math.min(PIECE, n - at);
      const left = new Float32Array(k);
      buffer.copyFromChannel(left, 0, at);
      let right: Float32Array<ArrayBuffer> | null = null;
      if (stereo) {
        right = new Float32Array(k);
        buffer.copyFromChannel(right, 1, at);
      }
      w.postMessage({ type: "piece", load, at, left, right } satisfies DeriveRequest, right ? [left.buffer, right.buffer] : [left.buffer]);
      await yieldTask();
      if (load !== this.loads) return;
    }
    w.postMessage({ type: "end", load } satisfies DeriveRequest);
    const { values } = await run.result;
    if (load !== this.loads) return;
    endTransform();
    this.audioGl.setSpectrogram(values, run.grid);
    this.audioMs.spectrogram = performance.now() - started;
    this.spectrogramPending = false;
    this.layout();
  }

  /** The alignment check (audio.md, section 3), spread over frames of the display. Null when skipped. */
  private async align(decoded: Decoded, model: XasModel, load: number): Promise<Alignment | null> {
    const peaks = peaksOf(model);
    if (typeof peaks === "string") return null;
    const reach = Math.trunc(SEARCH * decoded.rate);
    const matcher = new PeakMatcher(decoded.channels, peaks, -reach, reach);
    while (!matcher.work(performance.now() + ALIGN_SLICE)) {
      await yieldTask();
      if (load !== this.loads) return null;
    }
    return result(matcher);
  }

  /** The checks of data.md, section 4, in their order. */
  private refreshChecks(): void {
    const checks = runChecks(this.model, this.audio?.facts ?? null);
    if (this.model && this.audio?.alignment) checks.push(alignmentCheck(this.audio.alignment, this.audio.rate));
    if (this.checksums) checks.push(this.checksums);
    this.checks = checks;
  }

  /** Ticks per second of the view: the XAS file's rate, else the audio's. */
  private get rate(): number {
    return this.model?.rate ?? this.audio?.rate ?? 1;
  }

  /** The duration of the track: the XAS file's, else the audio's (data.md, section 2). */
  private get duration(): number {
    if (this.model) return this.model.duration;
    if (this.audio) return this.audio.buffer.length / this.audio.rate;
    return 0;
  }

  private setTitle(): void {
    const name = this.audioFile?.name ?? this.model?.fileName;
    document.title = name ? `${stem(name)} – ${TITLE}` : TITLE;
  }

  private setOutput(text: string): void {
    this.outputText = text;
    this.updateParts();
  }

  private setModel(model: XasModel | null, keep: boolean): void {
    this.gpu.clear();
    this.model = model;
    this.metre = model ? new Metre(model) : null;
    const bars = this.metre?.bars ?? null;
    this.frame.setMetre(bars && model ? metreTicks(bars, this.metre!.beats, (k) => this.metre!.barNumber(k), model.rate) : null);
    this.navGl.setModel(model);
    if (!model && this.audio) this.navGl.setDuration(this.duration, this.rate);
    this.audioGl.setViewRate(this.rate);
    this.checksums = null;
    this.refreshChecks();
    const [t0, t1] = [this.range.t0, this.range.t1];
    this.range.reset(this.duration || 1);
    if (keep) this.range.set(t0, t1);
    else {
      this.playhead = 0;
      this.engine?.seek(0);
      this.state = freshState();
      this.selection = null;
    }
    this.playhead = Math.min(this.playhead, this.duration);
    this.setTitle();
    this.buildPages();
  }

  // ------------------------------------------------------------------ pages

  private buildPages(): void {
    this.pages = this.model || this.audio || this.audioPending ? buildPages(this.model, this.state) : [];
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
    const pitches = this.audioGl.pitchRange();
    this.views.forEach((v, i) => {
      v.box = boxes[i];
      // the pitch range follows the spectrogram once it is there (drawing.md, section 4.4)
      if (v.plan.autoPitch) v.axis = pitches ?? undefined;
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
    const spectrogram = v.plan.items.some((i) => i.type === "spectrogram");
    const needs = spectrogram || v.plan.items.some((i) => i.type === "waveform");
    if (!needs) return [];
    // data.md, section 2; the waveform and the spectrogram are drawn from W5
    let text: string;
    if (this.audioPending || (this.audio && !spectrogram && !this.audioGl.hasWaveform)) text = "decoding the audio…";
    else if (this.audio) text = spectrogram && !this.audioGl.hasSpectrogram ? "computing the spectrogram…" : "";
    else text = this.audioError || "no audio";
    if (!text) return [];
    const w = el("div", "waiting", text);
    w.style.top = `${v.box.plotTop}px`;
    return [w];
  }

  // ------------------------------------------------------------------ parts

  /** The parts that follow the state but not the playhead. */
  private updateParts(): void {
    const track = this.model !== null || this.audio !== null;
    this.transport.update({
      canPlay: this.audio !== null,
      playing: this.engine?.playing ?? false,
      position: track ? clockText(this.playhead) : "",
      bar: this.metre?.text(this.playhead) ?? "",
      tempo: this.tempoText(),
      normalised: this.settings.normalised,
      grid: this.settings.grid,
      follow: this.settings.follow,
      volume: this.settings.volume,
      output: this.audio ? this.outputText : this.audioPending ? "decoding the audio…" : this.model ? "no audio" : "",
    });
    this.header.update(this.page, this.model, this.state.heights, this.settings.notesOverSpectrogram);
    this.banner.update(this.problems());
    if (this.page?.summary) {
      this.summary.update({
        model: this.model,
        xasError: this.xasError,
        checks: this.checks,
        audio: {
          present: this.audio !== null,
          error: this.audioError,
          pending: this.audioPending,
          fileName: this.audioFile?.name ?? "",
          duration: this.audio ? this.audio.buffer.length / this.audio.rate : 0,
          rate: this.audio?.rate ?? 0,
        },
      });
    }
    if (this.page?.tree) this.tree.update(this.model, this.state.ticked);
    this.status.update(this.loading ? "Loading…" : this.message, "");
    this.panelsDirty = true;
    this.invalidate();
  }

  /** The lines of the banner (window.md, section 5), in order. */
  private problems(): string[] {
    const problems: string[] = [];
    if (this.xasError) problems.push(this.xasError);
    if (this.audioError) problems.push(this.audioError);
    if (this.note) problems.push(this.note);
    for (const c of this.checks) if (!c.ok) problems.push(c.message);
    return problems;
  }

  private tempoText(): string {
    const tempo = this.metre?.tempo(this.playhead);
    return tempo === null || tempo === undefined ? "" : `${fixed(tempo, 1)} /min`;
  }

  private positionText(): string {
    return this.model || this.audio ? clockText(this.playhead) : "";
  }

  /** The panels and the position, at their rates. */
  private updatePanels(now: number): boolean {
    const m = this.model;
    let later = false;
    if (this.panelsDirty || now - this.nowAt >= NOW_PERIOD) {
      this.side.now.set(m ? nowRows(m, this.playhead) : []);
      if (!this.panelsDirty) this.transport.position3(this.positionText(), this.metre?.text(this.playhead) ?? "", this.tempoText());
      this.nowAt = now;
    } else if (this.engine?.playing) later = true;
    if (now - this.cursorAt >= CURSOR_PERIOD) {
      const rows = [cursorTime(this.cursorT)];
      if (m && this.page && this.cursorT !== null) rows.push(...cursorRows(m, this.page.lanes, this.cursorT));
      this.side.cursor.set(rows);
      this.cursorAt = now;
    } else later = true;
    if (this.panelsDirty) {
      this.side.selection.set(m && this.selection ? selectionRows(m, this.selection.signal, this.selection.place) : []);
      this.transport.position3(this.positionText(), this.metre?.text(this.playhead) ?? "", this.tempoText());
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
    const playing = this.engine?.playing === true && this.ctx !== null;
    if (playing) {
      this.playhead = this.engine!.playhead(heardTime(this.ctx!), this.settings.latencyMs / 1000) / this.engine!.rate;
      this.followFrame();
    }
    let again = this.updatePanels(now) || playing;
    const scroll = this.lanesEl.scrollTop;
    const slots = this.slots;
    slots.length = 0;
    for (const v of this.views) {
      const top = this.lanesTop + v.box.plotTop - scroll;
      if (top + v.box.plotHeight < this.clip.y || top > this.clip.y + this.clip.h) continue;
      slots.push({ lane: v.gl, box: { x: this.plotLeft, y: top, w: this.plotWidth, h: v.box.plotHeight }, axis: v.axis });
    }
    // label texts not yet in the atlas: those of the lanes on view first
    if (this.model || this.audio) {
      const deadline = performance.now() + ATLAS_SLICE;
      const rate = this.rate;
      this.workView.set(this.range.t0 * rate, this.range.t1 * rate, this.plotWidth);
      for (const s of slots) again = s.lane.work(this.workView, deadline) || again;
      for (const v of this.views) again = v.gl.work(this.workView, deadline) || again;
    }
    this.navigator.hot = this.navHot;
    this.frame.draw({
      rate: this.rate,
      t0: this.range.t0,
      t1: this.range.t1,
      scale: this.scale,
      ruler: this.model || this.audio ? this.rulerBox : null,
      lanes: slots,
      clip: this.clip,
      grid: this.settings.grid,
      playhead: this.playhead,
      hot: this.hot,
      navigator: this.model || this.audio ? this.navigator : null,
    });
    this.frames++;
    if (this.model && this.navGl.pending()) again = true;
    if (again) this.invalidate();
  }

  // --------------------------------------------------------------- actions

  private seek(t: number): void {
    this.playhead = Math.min(Math.max(t, 0), this.duration);
    this.engine?.seek(this.playhead * this.engine.rate);
    // a follow mode applies while playing only (window.md, section 6)
    this.panelsDirty = true;
    this.invalidate();
  }

  /** A step of a drag of the playhead: a grain while paused, a seek while playing (audio.md, section 4). */
  private scrub(t: number): void {
    this.playhead = Math.min(Math.max(t, 0), this.duration);
    // a drag is a gesture: the output may be opened for the grains
    const e = this.ensureEngine();
    if (e) {
      void this.ctx?.resume();
      e.scrub(this.playhead * e.rate);
    }
    this.panelsDirty = true;
    this.invalidate();
  }

  /** The engine of the audio on view, and the output it plays on, made on the first gesture that needs sound. */
  private ensureEngine(): Engine | null {
    const a = this.audio;
    if (!a) return null;
    if (this.engine) return this.engine;
    if (this.ctx && this.ctxRate !== a.rate) {
      void this.ctx.close();
      this.ctx = null;
    }
    if (!this.ctx) {
      const o = openOutput(a.rate);
      this.ctx = o.ctx;
      this.ctxRate = a.rate;
      this.outputText = o.error || o.note;
      if (this.ctx && this.settings.device) {
        setDevice(this.ctx, this.settings.device).catch((e: unknown) => this.setOutput(`audio: ${e instanceof Error ? e.message : String(e)}`));
      }
    }
    if (!this.ctx) {
      this.updateParts();
      return null;
    }
    const e = new Engine(this.ctx, a.buffer);
    e.setVolume(this.settings.volume);
    e.seek(Math.round(this.playhead * a.rate));
    e.onEnd = () => {
      if (this.engine !== e) return;
      this.playhead = e.cursor / e.rate;
      this.updateParts();
    };
    this.engine = e;
    return e;
  }

  /** Play or pause (audio.md, section 4). */
  private playPause(): void {
    const e = this.ensureEngine();
    if (!e) return;
    void this.ctx?.resume();
    if (e.playing) {
      e.pause();
      this.playhead = e.cursor / e.rate;
    } else e.play();
    this.updateParts();
  }

  /** Pause, then back to the start. */
  private stop(): void {
    this.engine?.pause();
    this.seek(0);
    this.updateParts();
  }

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
      if (this.drag?.kind === "scrub" && this.drag.id === e.pointerId) this.scrub(this.timeAt(e.clientX));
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
        this.scrub(this.timeAt(e.clientX));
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
      this.audioGl.reset(this.gpu);
      this.gpu.audio = this.audioGl;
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
      if (this.audioDialog.el.open) return;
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
      audio: () => ({
        present: this.audio !== null,
        pending: this.audioPending,
        error: this.audioError,
        rate: this.audio?.rate ?? 0,
        length: this.audio?.buffer.length ?? 0,
        channels: this.audio?.buffer.numberOfChannels ?? 0,
        playing: this.engine?.playing ?? false,
        offset: this.audio?.alignment?.trusted ? this.audio.alignment.offset : 0,
        output: this.outputText,
        engine: this.engine !== null,
        ms: { ...this.audioMs },
        waveform: this.audioGl.hasWaveform,
        spectrogram: this.audioGl.hasSpectrogram,
      }),
      checks: () => this.checks.map((c) => ({ ...c })),
      banner: () => this.problems(),
    };
  }
}

/** Gives the page a turn without the clamp of setTimeout. */
function yieldTask(): Promise<void> {
  return new Promise((resolve) => {
    const ch = new MessageChannel();
    ch.port1.onmessage = () => resolve();
    ch.port2.postMessage(0);
  });
}

function safeStorage(): Storage | null {
  try {
    return window.localStorage;
  } catch {
    return null;
  }
}
