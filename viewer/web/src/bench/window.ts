// The bench mode of the window (performance.md, section 5; PLAN.md, W8):
// `?bench&xas=<url>[&audio=<url>][&long=<minutes>]`. It opens the pair in
// the viewer itself, records the times of loading (P8 to P11), then on each
// page, and each stem of a per-stem page: plays 5 s with follow off, 5 s in
// centred follow, and zooms in and out about the middle for 3 s without
// playing. Each frame gives the time between frames, the window's own work
// and, where the browser has the timer query, the graphics processor's. Last,
// it plays while the subset of every signal is written (P15), and writes one
// JSON document to `window.__benchResult`.
//
// `long` plays the XAS file again end to end to that many minutes (tile.ts)
// and opens it without its audio: the playhead then moves by the clock.
// `time` scales the length of every mode, for a test (1 by default);
// `pause` is the wait after loading, in ms (1000 by default), in which the
// script measures the memory.

import { glInfo, type GLInfo } from "../gl/context";
import type { FollowMode } from "../model/follow";
import { AppWindow, type BenchProbe, type ViewerProbe } from "../ui/window";
import type { ModeResult } from "./bench";
import { summarise } from "./stats";
import { tileXas } from "./tile";
import { readHeader } from "../xas/reader";

export interface PageResult {
  page: string;
  stem: string;
  lanes: number;
  /** From choosing the page (or the stem) to its first frame, in ms (P5). */
  pageMs: number;
  /** Bytes uploaded for the lanes of the track once this page is shown, every page before it included. */
  gpuBytes: number;
  modes: Record<string, ModeResult>;
}

export interface WindowBenchResult {
  kind: "window";
  userAgent: string;
  cores: number;
  gl: GLInfo;
  devicePixelRatio: number;
  window: [number, number];
  screen: [number, number];
  track: { xas: string; xasBytes: number; audio: string | null; audioBytes: number; seconds: number; copies: number; pages: number };
  /** Whether the audio played; else the playhead moved by the clock. */
  audioPlayed: boolean;
  /** From opening the pair, in ms: its first page drawn, playable with the waveform, the spectrogram, the checksums. */
  load: { page: number; playable: number; waveform: number; spectrogram: number; checksums: number };
  pages: PageResult[];
  /** Frames while the subset of every signal is written and the audio plays, and the time of writing it (P15). */
  export: { ms: number; frames: ModeResult } | null;
}

declare global {
  interface Window {
    /** What the bench is doing, for a run that does not end. */
    __benchStep?: string;
  }
}

const step = (s: string) => (window.__benchStep = s);

const VIEW_SECONDS = 30;
const WARM_SECONDS = 1;

const nextFrame = () => new Promise<number>((r) => requestAnimationFrame(r));
const wait = (ms: number) => new Promise((r) => setTimeout(r, ms));

async function fetchFile(url: string, name?: string): Promise<File> {
  const r = await fetch(url);
  if (!r.ok) throw new Error(`${url}: ${r.status}`);
  return new File([await r.blob()], name ?? decodeURIComponent(url.split("/").pop() ?? "file"));
}

/** Frame times of one mode, recorded through the window's hook. */
class Recorder {
  private readonly wall = new Float64Array(100000);
  private readonly work = new Float64Array(100000);
  private readonly gpu = new Float64Array(100000);
  private readonly timer: { TIME_ELAPSED_EXT: number; GPU_DISJOINT_EXT: number } | null;
  private readonly queries: WebGLQuery[];
  private head = 0;
  private tail = 0;
  private open = false;

  constructor(private readonly gl: WebGL2RenderingContext) {
    this.timer = gl.getExtension("EXT_disjoint_timer_query_webgl2") as typeof this.timer;
    this.queries = this.timer ? Array.from({ length: 8 }, () => gl.createQuery()) : [];
  }

  /** Runs a mode for `seconds`, or until `seconds` says it is done; `step` is called after each frame with the seconds since the start. */
  run(b: BenchProbe, seconds: number | ((t: number) => boolean), step: (t: number) => void = () => {}): Promise<ModeResult> {
    const done = typeof seconds === "number" ? (t: number) => t >= seconds : seconds;
    const gl = this.gl;
    const timer = this.timer;
    let n = 0;
    let gpuN = 0;
    let start = -1;
    let last = 0;
    const spikes: [number, number][] = [];
    const poll = () => {
      while (timer && this.tail < this.head) {
        const q = this.queries[this.tail % this.queries.length];
        if (!gl.getQueryParameter(q, gl.QUERY_RESULT_AVAILABLE)) break;
        const ns = gl.getQueryParameter(q, gl.QUERY_RESULT) as number;
        if (!gl.getParameter(timer.GPU_DISJOINT_EXT) && gpuN < this.gpu.length) this.gpu[gpuN++] = ns / 1e6;
        this.tail++;
      }
    };
    return new Promise((resolve) => {
      b.hook({
        begin: () => {
          if (!timer) return;
          poll();
          if (this.head - this.tail < this.queries.length) {
            gl.beginQuery(timer.TIME_ELAPSED_EXT, this.queries[this.head % this.queries.length]);
            this.open = true;
          }
        },
        end: (now, work) => {
          if (timer && this.open) {
            gl.endQuery(timer.TIME_ELAPSED_EXT);
            this.open = false;
            this.head++;
          }
          if (start < 0) start = now;
          const t = (now - start) / 1000;
          if (n > 0 && n <= this.wall.length) {
            this.wall[n - 1] = now - last;
            this.work[n - 1] = work;
            if (now - last > 16 && spikes.length < 40) spikes.push([Math.round(t * 1000), Math.round(now - last)]);
          }
          last = now;
          n++;
          if (!done(t)) {
            step(t);
            return;
          }
          b.hook(null);
          const frames = Math.min(n - 1, this.wall.length);
          resolve({
            frames,
            wall: summarise(this.wall, frames),
            work: summarise(this.work, frames),
            gpu: timer ? summarise(this.gpu, gpuN) : null,
            spikes,
          });
        },
      });
    });
  }
}

export async function runWindowBench(params: URLSearchParams): Promise<void> {
  const out = document.createElement("pre");
  try {
    const xasUrl = params.get("xas");
    if (!xasUrl) throw new Error("?bench needs xas=<url> (or synthetic=<minutes>)");
    const audioUrl = params.get("audio");
    const minutes = Number(params.get("long") ?? 0);
    const time = Number(params.get("time") ?? 1);
    const pauseMs = Number(params.get("pause") ?? 1000 * time);

    let xas = await fetchFile(xasUrl);
    let copies = 1;
    if (minutes > 0) {
      const bytes = new Uint8Array(await xas.arrayBuffer());
      const h = readHeader(bytes);
      copies = Math.ceil((minutes * 60 * h.ticksPerSecond) / h.durationTicks);
      xas = new File([tileXas(bytes, copies) as Uint8Array<ArrayBuffer>], xas.name.replace(/\.xas$/i, `-x${copies}.xas`));
    }
    const audio = audioUrl && !minutes ? await fetchFile(audioUrl) : null;

    const viewer = new AppWindow(document.body);
    const probe: ViewerProbe = viewer.probe();
    window.__viewer = probe;
    const b = probe.bench;
    await nextFrame();
    step("open");
    await b.openFiles(audio ? [xas, audio] : [xas]);
    step("load");

    // the load: until every part is in, or a minute
    const due = performance.now() + 60_000;
    for (;;) {
      const l = b.loadMs();
      const a = probe.audio();
      const done = l.page > 0 && l.checksums > 0 && (!audio || a.error !== "" || (l.playable > 0 && l.waveform > 0 && l.spectrogram > 0));
      if (done || performance.now() > due) break;
      await wait(20);
    }
    const load = b.loadMs();
    step(`loaded ${JSON.stringify(load)}`);
    await wait(pauseMs);

    const recorder = new Recorder(b.gl());
    const duration = b.duration();
    const width = Math.min(VIEW_SECONDS, duration);
    const p0 = duration * 0.3;
    let audioPlayed = false;

    /** Plays from `p0` by the audio, or by the clock where there is none or it would not start. */
    const play = () => {
      b.seek(p0);
      audioPlayed = audio !== null && b.play(true);
      if (!audioPlayed) {
        const t0 = performance.now();
        b.clock(() => p0 + (performance.now() - t0) / 1000);
      }
    };
    const pause = () => {
      b.play(false);
      b.clock(null);
    };
    const follow = (m: FollowMode) => b.follow(m);

    const modes = async (): Promise<Record<string, ModeResult>> => {
      const r: Record<string, ModeResult> = {};
      step(`${probe.page()} ${b.stems().join(",")}`);
      // a second of playing first, not recorded: the label texts of the page go into the atlas
      follow("off");
      probe.setRange(p0 - width * 0.2, p0 + width * 0.8);
      play();
      await recorder.run(b, WARM_SECONDS * time);
      pause();
      probe.setRange(p0 - width * 0.2, p0 + width * 0.8);
      play();
      r.play = await recorder.run(b, 5 * time);
      follow("centred");
      r.follow = await recorder.run(b, 5 * time);
      pause();
      follow("off");
      const mid = duration / 2;
      r.zoom = await recorder.run(b, 3 * time, (t) => {
        const k = 0.5 - 0.5 * Math.cos((2 * Math.PI * t) / (3 * time));
        const w = Math.exp(Math.log(duration) + (Math.log(2) - Math.log(duration)) * k);
        probe.setRange(mid - w / 2, mid + w / 2);
      });
      return r;
    };

    const pages: PageResult[] = [];
    for (const page of probe.pages()) {
      await probe.show(page);
      let pageMs = b.pageMs();
      const stems = b.stems();
      for (const [i, stem] of (stems.length ? stems : [""]).entries()) {
        if (i > 0) {
          b.setStem(stem);
          await nextFrame();
          await nextFrame();
          pageMs = b.pageMs();
        }
        pages.push({ page, stem, lanes: probe.lanes(), pageMs: Math.round(pageMs * 10) / 10, gpuBytes: b.gpuBytes(), modes: await modes() });
      }
    }

    // P15: the subset of every signal written while the audio plays
    let exported: WindowBenchResult["export"] = null;
    if (!minutes) {
      await probe.show(probe.pages()[0]);
      // no save dialog: a download, which needs no hand
      delete (window as { showSaveFilePicker?: unknown }).showSaveFilePicker;
      follow("off");
      probe.setRange(p0 - width * 0.2, p0 + width * 0.8);
      play();
      await recorder.run(b, WARM_SECONDS * time);
      step("export");
      let finished = false;
      const writing = b.exportAll().then(() => (finished = true));
      const frames = await recorder.run(b, () => finished);
      await writing;
      pause();
      exported = { ms: Math.round(probe.exportMs()), frames };
    }

    const info = glInfo(b.gl());
    const result: WindowBenchResult = {
      kind: "window",
      userAgent: navigator.userAgent,
      cores: navigator.hardwareConcurrency,
      gl: info,
      devicePixelRatio,
      window: [innerWidth, innerHeight],
      screen: [screen.width, screen.height],
      track: { xas: xas.name, xasBytes: xas.size, audio: audio?.name ?? null, audioBytes: audio?.size ?? 0, seconds: Math.round(duration * 10) / 10, copies, pages: probe.pages().length },
      audioPlayed,
      load: round(load),
      pages,
      export: exported,
    };
    window.__benchResult = result;
  } catch (e) {
    window.__benchError = e instanceof Error ? `${e.message}\n${e.stack ?? ""}` : String(e);
    out.textContent = window.__benchError;
    document.body.append(out);
  }
}

function round<T extends Record<string, number>>(o: T): T {
  const r = { ...o };
  for (const k of Object.keys(r) as (keyof T)[]) r[k] = Math.round(r[k] as number) as T[keyof T];
  return r;
}
