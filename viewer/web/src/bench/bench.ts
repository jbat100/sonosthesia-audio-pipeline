// Bench mode on the synthetic track (PLAN.md, sections 5 and 6, W0):
// `?bench&synthetic=<minutes>&layout=page|dense`.
//
// It lays the window out as window.md, section 1, has it, draws the
// navigator, the ruler and every lane on view each frame from data already on
// the graphics processor, and runs the three modes of performance.md, section
// 5: 5 s of play with follow off, 5 s in centred follow, 3 s of zooming in
// and out about the middle. For each it records the wall time between frames
// and the time of our own work. The result is put on `window.__benchResult`
// and printed in the page.
//
// Layouts: `page` is a page as the specification lays it out, lanes at their
// heights and the page scrolled to the top (the expensive lanes first);
// `dense` squeezes every lane onto the window, the worst case: 35 lanes of
// three curves, 4 text lanes, sections, markers, a piano roll and the
// spectrogram all on view.

import { createContext, glInfo, type GLInfo } from "../gl/context";
import { CurveRenderer, curveStyle, type CurveLayer } from "../gl/curves";
import { ImageRenderer, type ImageLayer } from "../gl/image";
import { Atlas, LabelRenderer, type LabelLayer } from "../gl/labels";
import { RectMode, RectRenderer, lowerBound, rectStyle, type RectLayer, type RectStyle } from "../gl/rects";
import { SolidRenderer } from "../gl/solid";
import { INK, PLANE, SERIES_FLOATS, SURFACE, AXIS, WARNING, hex, sequentialMap } from "../gl/theme";
import { View } from "../gl/view";
import { curveLevels } from "../derived/levels";
import { HOP, RATE, makeSynthetic, type Segments, type Synthetic } from "./synthetic";
import { summarise, type Stats } from "./stats";

// Sizes in logical pixels (drawing.md, window.md)
const TRANSPORT = 40;
const NAVIGATOR = 56;
const RULER = 24;
const STATUS = 22;
const PAGES = 120;
const SIDE = 280;
const AXIS_W = 104;
const CAPTION = 17;
const GAP = 2;
const RULER_STEPS = [0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10, 15, 30, 60, 120, 300, 600, 1200];

type LaneKind = "curves" | "spectrogram" | "notes" | "text" | "sections" | "markers";

interface Lane {
  kind: LaneKind;
  title: string;
  height: number; // plot, logical
  top: number; // of the caption, in the lanes' content, logical
  caption: boolean;
  curves?: CurveLayer[];
  bands?: RectLayer;
  labels?: LabelLayer;
  rows?: number;
}

export interface BenchResult {
  userAgent: string;
  cores: number;
  gl: GLInfo;
  devicePixelRatio: number;
  canvas: [number, number];
  window: [number, number];
  minutes: number;
  layout: string;
  lanes: number;
  lanesOnView: number;
  labelsOnView: number;
  setupMs: number;
  uploadBytes: number;
  modes: Record<string, ModeResult>;
}

export interface ModeResult {
  frames: number;
  /** Wall time between frames. */
  wall: Stats;
  /** Our own work for the frame, on the main thread. */
  work: Stats;
  /** Time on the graphics processor, where the timer query exists. */
  gpu: Stats | null;
  /** Frames whose work took over 16 ms: [ms into the mode, ms]. */
  spikes: [number, number][];
}

declare global {
  interface Window {
    __benchResult?: BenchResult | import("./window").WindowBenchResult;
    __benchError?: string;
  }
}

const RED = hex(WARNING);
const INK_C = hex(INK);
const AXIS_C = hex(AXIS);
const SURFACE_C = hex(SURFACE);
const PLANE_C = hex(PLANE);
const SERIES_C = [0, 1, 2].map((i) => SERIES_FLOATS.subarray(i * 4, i * 4 + 4));
const TEXT_PALETTE = new Float32Array([...hex("#383838"), ...hex("#2c2c2c"), ...hex("#383838"), ...hex("#2c2c2c"), ...hex("#383838"), ...hex("#2c2c2c"), ...hex("#383838"), ...hex("#2c2c2c")]);
const CURVE = curveStyle();
function curve(colour: ArrayLike<number>, lo: number, hi: number, width: number) {
  CURVE.axisLo = lo;
  CURVE.axisHi = hi;
  CURVE.colour = [colour[0], colour[1], colour[2], colour[3]];
  CURVE.widthPx = width;
  return CURVE;
}

export async function runBench(params: URLSearchParams): Promise<void> {
  try {
    await bench(params);
  } catch (e) {
    window.__benchError = String(e instanceof Error ? e.stack ?? e.message : e);
    document.body.textContent = window.__benchError;
  }
}

async function bench(params: URLSearchParams): Promise<void> {
  const minutes = Number(params.get("synthetic") ?? 5);
  const layout = params.get("layout") === "dense" ? "dense" : "page";
  const setupStart = performance.now();

  // ---------------------------------------------------------------- DOM
  document.body.innerHTML = "";
  const canvas = document.createElement("canvas");
  canvas.className = "gl";
  document.body.appendChild(canvas);
  const transport = document.createElement("div");
  transport.className = "transport";
  const position = document.createElement("span");
  position.className = "position";
  transport.append("▶ ", position);
  document.body.appendChild(transport);
  const lanesBox = document.createElement("div");
  lanesBox.className = "lanes";
  lanesBox.style.cssText = `top:${TRANSPORT + NAVIGATOR + RULER}px;left:${PAGES}px;right:${SIDE}px;bottom:${STATUS}px`;
  const content = document.createElement("div");
  content.className = "lanes-content";
  lanesBox.appendChild(content);
  document.body.appendChild(lanesBox);
  const out = document.createElement("pre");
  out.className = "bench-out";
  document.body.appendChild(out);

  const dpr = window.devicePixelRatio || 1;
  const cssW = window.innerWidth;
  const cssH = window.innerHeight;
  canvas.style.width = `${cssW}px`;
  canvas.style.height = `${cssH}px`;
  canvas.width = Math.round(cssW * dpr);
  canvas.height = Math.round(cssH * dpr);

  // ---------------------------------------------------------------- data
  out.textContent = `making ${minutes} minutes of synthetic track…`;
  await new Promise((r) => setTimeout(r, 0));
  const syn = makeSynthetic(minutes);

  const gpu = params.get("gpu");
  const gl = createContext(canvas, gpu === "high-performance" || gpu === "low-power" ? gpu : "default");
  const info = glInfo(gl);
  const curves = new CurveRenderer(gl, info.maxTextureSize);
  const rects = new RectRenderer(gl, SERIES_FLOATS);
  const textRects = new RectRenderer(gl, TEXT_PALETTE);
  const atlas = new Atlas(dpr);
  const labels = new LabelRenderer(gl, atlas);
  const images = new ImageRenderer(gl, info.maxTextureSize, sequentialMap());
  const solid = new SolidRenderer(gl);
  let uploadBytes = 0;

  const curveLayers = syn.signals.map((s) => {
    const lv = curveLevels(s);
    uploadBytes += lv.data.byteLength;
    return curves.upload(lv, 0, HOP);
  });
  const spec: ImageLayer = images.upload(syn.spectrogram.values, syn.spectrogram.rows, syn.spectrogram.columns, 0, HOP);
  uploadBytes += spec.bytes;

  const segLayers = (s: Segments, text: boolean): { bands: RectLayer; labels: LabelLayer } => {
    const n = s.start.length;
    const colour = new Float32Array(n);
    const alpha = new Float32Array(n);
    for (let i = 0; i < n; i++) {
      colour[i] = text ? i % 2 : i % 8;
      alpha[i] = text ? 1 : 0.62;
    }
    uploadBytes += n * 52;
    return {
      bands: (text ? textRects : rects).upload(s.start, s.end, s.row, new Float32Array(n), colour, alpha),
      labels: labels.upload(s.start, s.end, s.row, s.texts),
    };
  };
  const sections = segLayers(syn.sections, false);
  const lyrics = syn.lyrics.map((l) => segLayers(l, true));
  const p = syn.points;
  const markers = rects.upload(p.start, p.start, p.row, Float32Array.from(p.strength, (v) => 0.15 + 0.85 * v), p.row, new Float32Array(p.start.length).fill(1));
  const nt = syn.notes;
  const notes = rects.upload(nt.start, nt.end, nt.pitch, new Float32Array(nt.start.length), new Float32Array(nt.start.length), new Float32Array(nt.start.length).fill(0.85));
  uploadBytes += (p.start.length + nt.start.length) * 24;

  // ---------------------------------------------------------------- lanes
  const lanes: Lane[] = [];
  lanes.push({ kind: "spectrogram", title: "spectrogram", height: 240, top: 0, caption: true });
  lanes.push({ kind: "notes", title: "notes", height: 240, top: 0, caption: true, bands: notes });
  lanes.push({ kind: "sections", title: "sections", height: 80, top: 0, caption: true, bands: sections.bands, labels: sections.labels, rows: 4 });
  lyrics.forEach((l, i) => lanes.push({ kind: "text", title: `lyrics ${i + 1}`, height: 80, top: 0, caption: true, bands: l.bands, labels: l.labels, rows: 3 }));
  lanes.push({ kind: "markers", title: "onsets", height: 80, top: 0, caption: true, bands: markers, rows: 4 });
  for (let i = 0; i < 35; i++) {
    lanes.push({ kind: "curves", title: `baked ${i + 1}`, height: 80, top: 0, caption: true, curves: [0, 1, 2].map((k) => curveLayers[(3 * i + k) % curveLayers.length]) });
  }
  const lanesH = cssH - (TRANSPORT + NAVIGATOR + RULER + STATUS);
  if (layout === "dense") {
    // Everything on view: no captions, the fixed lanes at the least height
    // their rows need, the curves sharing what is left.
    const fixed: Record<string, number> = { spectrogram: 100, notes: 60, sections: 4 * 15, text: 3 * 15, markers: 40 };
    let used = 0;
    let nCurves = 0;
    for (const l of lanes) {
      l.caption = false;
      if (l.kind === "curves") nCurves++;
      else used += (l.height = fixed[l.kind]) + GAP;
    }
    const each = Math.floor((lanesH - used) / nCurves) - GAP;
    for (const l of lanes) if (l.kind === "curves") l.height = Math.max(4, each);
  }
  let y = 0;
  for (const l of lanes) {
    l.top = y;
    y += (l.caption ? CAPTION : 0) + l.height + GAP;
    if (l.caption) {
      const c = document.createElement("div");
      c.className = "caption";
      c.style.top = `${l.top}px`;
      c.textContent = `${l.title}  [synthetic]`;
      content.appendChild(c);
    }
  }
  content.style.height = `${y}px`;

  // ---------------------------------------------------------------- frame
  const view = new View();
  const nav = new View();
  const plotX = PAGES + AXIS_W;
  const plotW = cssW - plotX - SIDE;
  const lanesTop = TRANSPORT + NAVIGATOR + RULER;
  const lanesBottom = cssH - STATUS;
  nav.set(0, syn.durationTicks, plotW * dpr);
  let playhead = 0;
  let lastPositionText = "";
  let lastPositionAt = 0;

  const setPlot = (x: number, yTop: number, w: number, h: number, clipTop: number, clipBottom: number): boolean => {
    const top = Math.max(yTop, clipTop);
    const bottom = Math.min(yTop + h, clipBottom);
    if (bottom <= top) return false;
    const X = Math.round(x * dpr);
    const W = Math.round(w * dpr);
    const H = Math.round(h * dpr);
    gl.viewport(X, canvas.height - Math.round(yTop * dpr) - H, W, H);
    gl.scissor(X, canvas.height - Math.round(bottom * dpr), W, Math.round((bottom - top) * dpr));
    gl.clearColor(SURFACE_C[0], SURFACE_C[1], SURFACE_C[2], 1);
    gl.clear(gl.COLOR_BUFFER_BIT);
    return true;
  };

  let lanesOnView = 0;
  const drawFrame = (now: number): void => {
    gl.disable(gl.SCISSOR_TEST);
    gl.viewport(0, 0, canvas.width, canvas.height);
    gl.clearColor(PLANE_C[0], PLANE_C[1], PLANE_C[2], 1);
    gl.clear(gl.COLOR_BUFFER_BIT);
    gl.enable(gl.SCISSOR_TEST);
    gl.enable(gl.BLEND);
    gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
    const W = plotW * dpr;

    // navigator: the whole track, the frame of the view, the playhead
    const navH = NAVIGATOR - 6;
    if (setPlot(plotX, TRANSPORT + 3, plotW, navH, 0, cssH)) {
      curves.draw(curveLayers[0], nav, W, navH * dpr, curve(SERIES_C[0], -1.2, 1.2, dpr));
      solid.begin(W, navH * dpr);
      const a = nav.px(view.t0);
      const b = nav.px(view.t1);
      solid.rect(a, 0, Math.max(a + dpr, b), dpr, INK_C);
      solid.rect(a, navH * dpr - dpr, Math.max(a + dpr, b), navH * dpr, INK_C);
      const ph = Math.round(nav.px(playhead));
      solid.rect(ph, 0, ph + dpr, navH * dpr, INK_C);
      solid.flush();
    }
    // ruler: a tick a second, or coarser, without text in W0
    if (setPlot(plotX, TRANSPORT + NAVIGATOR, plotW, RULER, 0, cssH)) {
      solid.begin(W, RULER * dpr);
      const secs = (view.t1 - view.t0) / RATE;
      let step = RULER_STEPS[RULER_STEPS.length - 1];
      for (let k = 0; k < RULER_STEPS.length; k++) {
        if (secs / RULER_STEPS[k] <= plotW / 60) {
          step = RULER_STEPS[k];
          break;
        }
      }
      const s0 = Math.ceil(view.t0 / RATE / step);
      for (let k = s0; k * step * RATE <= view.t1; k++) {
        const x = Math.round(view.px(k * step * RATE));
        solid.rect(x, RULER * dpr * 0.5, x + dpr, RULER * dpr, AXIS_C);
      }
      solid.flush();
    }
    // lanes
    const scroll = lanesBox.scrollTop;
    let onView = 0;
    for (let i = 0; i < lanes.length; i++) {
      const l = lanes[i];
      const top = lanesTop + l.top - scroll + (l.caption ? CAPTION : 0);
      if (top > lanesBottom || top + l.height < lanesTop) continue;
      if (!setPlot(plotX, top, plotW, l.height, lanesTop, lanesBottom)) continue;
      onView++;
      const H = l.height * dpr;
      switch (l.kind) {
        case "curves":
          for (let k = 0; k < l.curves!.length; k++) curves.draw(l.curves![k], view, W, H, curve(SERIES_C[k], -1.27, 1.27, dpr));
          break;
        case "spectrogram":
          images.draw(spec, view, Math.round(plotX * dpr), canvas.height - Math.round(top * dpr) - Math.round(H), W, H);
          break;
        case "notes": {
          const rowH = H / 85;
          rects.draw(l.bands!, view, W, H, dpr, noteStyle(H - (0 - 23) * rowH, -rowH, rowH));
          break;
        }
        case "markers": {
          const rowH = H / l.rows!;
          rects.draw(l.bands!, view, W, H, dpr, stemStyle(rowH));
          break;
        }
        case "text":
        case "sections": {
          const rowH = H / l.rows!;
          (l.kind === "text" ? textRects : rects).draw(l.bands!, view, W, H, dpr, bandStyle(rowH, dpr));
          labels.draw(l.labels!, view, W, H, dpr, 0, rowH, rowH, l.kind === "text", INK_C);
          break;
        }
      }
      solid.begin(W, H);
      const ph = Math.round(view.px(playhead));
      solid.rect(ph, 0, ph + dpr, H, RED);
      solid.flush();
    }
    lanesOnView = onView;
    // transport text, 30 times a second, written only when it changes
    if (now - lastPositionAt >= 33) {
      lastPositionAt = now;
      const s = playhead / RATE;
      const text = `${String(Math.floor(s / 60)).padStart(2, "0")}:${(s % 60).toFixed(3).padStart(6, "0")}`;
      if (text !== lastPositionText) {
        lastPositionText = text;
        position.textContent = text;
      }
    }
  };

  // Styles kept, not made per frame
  const bs: RectStyle = rectStyle();
  const bandStyle = (rowH: number, scale: number): RectStyle => {
    bs.rowStep = rowH;
    bs.rowH = rowH;
    bs.insetY = 2 * scale;
    bs.insetX = 0.5 * scale;
    bs.minW = scale;
    return bs;
  };
  const ns: RectStyle = rectStyle();
  const noteStyle = (rowTop: number, rowStep: number, rowH: number): RectStyle => {
    ns.rowTop = rowTop;
    ns.rowStep = rowStep;
    ns.rowH = rowH;
    ns.minW = dpr;
    return ns;
  };
  const ss: RectStyle = rectStyle(RectMode.Stem);
  const stemStyle = (rowH: number): RectStyle => {
    ss.rowStep = rowH;
    ss.rowH = rowH;
    return ss;
  };

  // ---------------------------------------------------------------- modes
  const setupMs = performance.now() - setupStart;
  const mid = syn.durationTicks / 2;
  const WIDTH = 30 * RATE;
  const modes: Record<string, ModeResult> = {};
  const wall = new Float64Array(100000);
  const work = new Float64Array(100000);
  const gpuTimes = new Float64Array(100000);
  // GPU time of each frame, where the browser has the timer query: a ring of
  // queries, read back a few frames later.
  const timer = gl.getExtension("EXT_disjoint_timer_query_webgl2") as { TIME_ELAPSED_EXT: number; GPU_DISJOINT_EXT: number } | null;
  const RING = 8;
  const queries: (WebGLQuery | null)[] = timer ? Array.from({ length: RING }, () => gl.createQuery()) : [];
  let qHead = 0;
  let qTail = 0;
  let gpuN = 0;
  const pollQueries = (): void => {
    while (qTail < qHead) {
      const q = queries[qTail % RING]!;
      if (!gl.getQueryParameter(q, gl.QUERY_RESULT_AVAILABLE)) break;
      const ns = gl.getQueryParameter(q, gl.QUERY_RESULT) as number;
      if (!gl.getParameter(timer!.GPU_DISJOINT_EXT) && gpuN < gpuTimes.length) gpuTimes[gpuN++] = ns / 1e6;
      qTail++;
    }
  };

  const run = (name: string, seconds: number, step: (t: number) => void): Promise<void> =>
    new Promise((resolve) => {
      let n = 0;
      let start = -1;
      let last = 0;
      const spikes: [number, number][] = [];
      gpuN = 0;
      const tick = (now: number) => {
        if (start < 0) {
          start = now;
          last = now;
        }
        const t = (now - start) / 1000;
        const w0 = performance.now();
        if (timer) {
          pollQueries();
          if (qHead - qTail < RING) gl.beginQuery(timer.TIME_ELAPSED_EXT, queries[qHead % RING]!);
        }
        step(t);
        drawFrame(now);
        if (timer && qHead - qTail < RING) {
          gl.endQuery(timer.TIME_ELAPSED_EXT);
          qHead++;
        }
        const w1 = performance.now();
        if (n > 0 && n < wall.length) {
          wall[n - 1] = now - last;
          work[n - 1] = w1 - w0;
          if (w1 - w0 > 16 && spikes.length < 40) spikes.push([Math.round(t * 1000), Math.round(w1 - w0)]);
        }
        last = now;
        n++;
        if (t < seconds) requestAnimationFrame(tick);
        else {
          modes[name] = {
            frames: n - 1,
            wall: summarise(wall, n - 1),
            work: summarise(work, n - 1),
            gpu: timer ? summarise(gpuTimes, gpuN) : null,
            spikes,
          };
          resolve();
        }
      };
      requestAnimationFrame(tick);
    });

  out.textContent = "";
  // warm up: a second of the play mode, not recorded
  view.set(mid, mid + WIDTH, plotW * dpr);
  await run("warmup", 1, (t) => (playhead = mid + 5 * RATE + t * RATE));
  delete modes.warmup;
  await run("play", 5, (t) => {
    playhead = mid + 5 * RATE + t * RATE;
  });
  const labelsOnView = countLabels(syn, view, plotW, dpr);
  await run("follow", 5, (t) => {
    playhead = mid + t * RATE;
    view.set(playhead - WIDTH / 2, playhead + WIDTH / 2, plotW * dpr);
  });
  const full = syn.durationTicks;
  await run("zoom", 3, (t) => {
    const k = 0.5 - 0.5 * Math.cos((2 * Math.PI * t) / 3);
    const w = Math.exp(Math.log(full) + (Math.log(RATE) - Math.log(full)) * k);
    view.set(mid - w / 2, mid + w / 2, plotW * dpr);
  });

  const result: BenchResult = {
    userAgent: navigator.userAgent,
    cores: navigator.hardwareConcurrency,
    gl: info,
    devicePixelRatio: dpr,
    canvas: [canvas.width, canvas.height],
    window: [cssW, cssH],
    minutes,
    layout,
    lanes: lanes.length,
    lanesOnView,
    labelsOnView,
    setupMs: Math.round(setupMs),
    uploadBytes,
    modes,
  };
  window.__benchResult = result;
  out.textContent = JSON.stringify(result, null, 1);
}

/** Labels a frame shows on a view: the rules of drawing.md, section 4.2, on the CPU. */
function countLabels(syn: Synthetic, view: View, plotW: number, dpr: number): number {
  let n = 0;
  const W = plotW * dpr;
  const fits = (s: Segments, cut: boolean, avgCharPx: number) => {
    const a = lowerBound(s.start, view.t0 - 60 * RATE);
    const b = lowerBound(s.start, view.t1);
    for (let i = a; i < b; i++) {
      const l = Math.max(0, view.px(s.start[i]));
      const r = Math.min(W, view.px(s.end[i]));
      if (r - l < 12 * dpr) continue;
      if (!cut && s.texts[i].length * avgCharPx * dpr > r - l - 6 * dpr) continue;
      n++;
    }
  };
  fits(syn.sections, false, 6);
  for (const l of syn.lyrics) fits(l, true, 6);
  return n;
}
