// npm run bench -- [audio] [xas] [--parts=window,long] [--long=45]
//                  [--minutes=5,45] [--scales=1,2] [--layouts=page,dense]
//                  [--vsync] [--headless] [--channel=chrome|msedge]
//
// C14 (PLAN.md, sections 5 and 6): builds the viewer, serves it with
// `vite preview`, starts Chromium and runs the parts asked for:
//
// - window (W8, the default with a pair): the bench mode of the window
//   (`?bench&xas=&audio=`, performance.md, section 5) on the pair: its
//   loading (P8 to P11), every page and stem played, followed and zoomed
//   (P1 to P3, P5), frames while a subset is written (P15); the time to an
//   empty window (P7) and the memory of the browser after it all (P13);
// - long (W8, the default with a pair): the same on the XAS file played
//   again end to end to --long minutes, without its audio (P4);
// - synthetic (W0, the default without a pair): the bench mode on the
//   synthetic track, for each length, scale and layout;
// - load (W0): the pair's loading through the probes of W0, and the
//   memory before and after it;
// - transform (W0): the spectrogram of five minutes of noise.
//
// --vsync leaves the frame rate locked to the display, as section 5 asks;
// without it the rate is unlocked, for comparison.
//
// --gpu=low-power,high-performance chooses the graphics processors to run on.
//
// Writes one JSON document to bench-results/ and prints a summary. Headed by
// default: a headless browser may draw in software.

/* global performance, requestAnimationFrame -- in functions run in the page */
import { execFileSync } from "node:child_process";
import { mkdir, writeFile } from "node:fs/promises";
import { readFile } from "node:fs/promises";
import { basename, dirname, resolve, sep } from "node:path";
import { chromium } from "@playwright/test";
import { preview } from "vite";

const args = process.argv.slice(2);
const opt = (name, def) => {
  const a = args.find((x) => x.startsWith(`--${name}`));
  if (!a) return def;
  return a.includes("=") ? a.split("=")[1] : true;
};
const files = args.filter((a) => !a.startsWith("--"));
const audio = files.find((f) => !f.endsWith(".xas"));
const xas = files.find((f) => f.endsWith(".xas"));
const minutesList = String(opt("minutes", "5,45")).split(",").map(Number);
const scales = String(opt("scales", "1,2")).split(",").map(Number);
const layouts = String(opt("layouts", "page,dense")).split(",");
const headless = Boolean(opt("headless", false));
const channel = opt("channel", undefined);
const skipFrames = Boolean(opt("no-frames", false));
// The graphics processor asked for: low-power (the built-in one) or high-performance.
const gpus = String(opt("gpu", "low-power")).split(",");
// --vsync: leave the frame rate locked to the display (no unlocking flags).
const vsync = Boolean(opt("vsync", false));
const skipTransform = Boolean(opt("no-transform", false));
const parts = String(opt("parts", xas ? "window,long" : "synthetic,transform")).split(",");
const longMinutes = Number(opt("long", 45));
const PORT = 4174;

const sh = (cmd) => execFileSync(cmd, { stdio: "inherit", shell: true });

function commit() {
  try {
    return execFileSync("git", ["rev-parse", "--short", "HEAD"]).toString().trim() +
      (execFileSync("git", ["status", "--porcelain", "."]).toString().trim() ? "+changes" : "");
  } catch {
    return "unknown";
  }
}

/** Memory of every process of the browser started from `exe`: working set and private bytes, in MB, in all and by the type of process. */
function browserMemory(exe) {
  if (process.platform !== "win32") return null;
  const ps = `Get-CimInstance Win32_Process | Where-Object { $_.ExecutablePath -eq '${exe.replace(/'/g, "''")}' } | ForEach-Object { $p = Get-Process -Id $_.ProcessId -ErrorAction SilentlyContinue; if ($p) { $t = if ($_.CommandLine -match '--type=([a-z-]+)') { $Matches[1] } else { 'browser' }; '{0} {1} {2}' -f $p.WorkingSet64, $p.PrivateMemorySize64, $t } }`;
  const out = execFileSync("powershell", ["-NoProfile", "-Command", ps]).toString().trim().split(/\r?\n/).filter(Boolean);
  let ws = 0;
  let priv = 0;
  const byType = {};
  for (const line of out) {
    const [a, b, type] = line.split(" ");
    ws += Number(a);
    priv += Number(b);
    byType[type] = (byType[type] ?? 0) + Math.round(Number(b) / 2 ** 20);
  }
  return { processes: out.length, workingSetMB: Math.round(ws / 2 ** 20), privateMB: Math.round(priv / 2 ** 20), privateByType: byType };
}

async function main() {
  sh("npm run build");
  const server = await preview({ preview: { port: PORT, strictPort: true }, logLevel: "warn" });
  const base = `http://localhost:${PORT}/`;
  const browser = await chromium.launch({
    headless,
    channel,
    args: [
      "--autoplay-policy=no-user-gesture-required",
      "--js-flags=--expose-gc",
      ...(vsync ? [] : ["--disable-frame-rate-limit", "--disable-gpu-vsync"]),
    ],
  });
  const exe = channel ? null : chromium.executablePath();
  const result = {
    date: new Date().toISOString(),
    commit: commit(),
    browser: `${channel ?? "chromium"} ${browser.version()}`,
    headless,
    vsync,
    machine: { platform: process.platform, node: process.version },
    window: [],
    frames: [],
    load: null,
    transform: null,
    memory: null,
  };

  const roots = {};
  if (audio) roots.audio = dirname(resolve(audio));
  if (xas) roots.xas = dirname(resolve(xas));
  const serve = (page) =>
    page.route("**/__files/**", async (route) => {
      const url = new URL(route.request().url());
      if (!url.pathname.startsWith("/__files/")) return route.fallback();
      const [, , name, ...rest] = decodeURIComponent(url.pathname).split("/");
      const root = roots[name];
      const path = root ? resolve(root, ...rest) : "";
      if (!root || !path.startsWith(root + sep)) return route.fulfill({ status: 404 });
      return route.fulfill({ status: 200, body: await readFile(path) });
    });
  const enc = (s) => encodeURIComponent(s);

  try {
    // W8: the bench mode of the window, on the pair and on the long track
    const runs = [];
    if (xas && parts.includes("window")) runs.push({ track: "reference", query: `xas=/__files/xas/${enc(basename(xas))}` + (audio ? `&audio=/__files/audio/${enc(basename(audio))}` : "") });
    if (xas && parts.includes("long")) runs.push({ track: "long", query: `xas=/__files/xas/${enc(basename(xas))}&long=${longMinutes}` });
    for (const scale of runs.length ? scales : []) {
      for (const run of runs) {
        const ctx = await browser.newContext({ viewport: { width: 1500, height: 950 }, deviceScaleFactor: scale, acceptDownloads: true });
        // P7: from start to an empty window, in a new context (nothing cached)
        const empty = await ctx.newPage();
        await empty.goto(base);
        const emptyMs = await empty.evaluate(
          () => new Promise((r) => {
            const f = () => (window.__viewer?.frames() ? r(Math.round(performance.now())) : requestAnimationFrame(f));
            f();
          }),
        );
        await empty.evaluate(() => window.gc?.());
        await empty.waitForTimeout(1000);
        const emptyMemory = exe ? browserMemory(exe) : null;
        await empty.close();
        const page = await ctx.newPage();
        await serve(page);
        await page.goto(`${base}?bench&${run.query}&pause=8000`);
        // P13: the memory once the track is loaded, collected first
        await page.waitForFunction(() => window.__benchStep?.startsWith("loaded") || window.__benchError, null, { timeout: 120_000, polling: 100 });
        await page.evaluate(() => window.gc?.());
        await page.waitForTimeout(1500);
        const loadedMemory = exe ? browserMemory(exe) : null;
        await page.waitForFunction(() => window.__benchResult || window.__benchError, null, { timeout: 1_800_000, polling: 1000 });
        const err = await page.evaluate(() => window.__benchError);
        if (err) throw new Error(err);
        const r = await page.evaluate(() => window.__benchResult);
        await page.evaluate(() => window.gc?.());
        await page.waitForTimeout(1500);
        r.memory = { emptyWindow: emptyMemory, loaded: loadedMemory, browser: exe ? browserMemory(exe) : null, heapMB: await page.evaluate(() => (performance.memory ? Math.round(performance.memory.usedJSHeapSize / 2 ** 20) : null)) };
        r.emptyWindowMs = emptyMs;
        r.scale = scale;
        r.run = run.track;
        result.window.push(r);
        printWindow(r);
        await ctx.close();
      }
    }

    if (!skipFrames && parts.includes("synthetic")) {
      for (const scale of scales) {
        for (const gpu of gpus) {
      for (const minutes of minutesList) {
          for (const layout of layouts) {
            const ctx = await browser.newContext({ viewport: { width: 1500, height: 950 }, deviceScaleFactor: scale });
            const page = await ctx.newPage();
            await page.goto(`${base}?bench&synthetic=${minutes}&layout=${layout}&gpu=${gpu}`);
            await page.waitForFunction(() => window.__benchResult || window.__benchError, null, { timeout: 600_000, polling: 500 });
            const err = await page.evaluate(() => window.__benchError);
            if (err) throw new Error(err);
            const r = await page.evaluate(() => window.__benchResult);
            result.frames.push(r);
            const m = r.modes;
            console.log(
              `${r.gl.renderer.replace(/^ANGLE \((.*?)\).*$/, "$1").slice(0, 40)}  scale ${scale}  ${String(minutes).padStart(2)} min  ${layout.padEnd(5)}  lanes on view ${String(r.lanesOnView).padStart(2)}  labels ${String(r.labelsOnView).padStart(3)}  ` +
                Object.entries(m).map(([k, v]) => `${k}: wall p50 ${v.wall.median} p95 ${v.wall.p95} max ${v.wall.max} >16:${v.wall.over16} / work p95 ${v.work.p95} / gpu ${v.gpu ? `p50 ${v.gpu.median} p95 ${v.gpu.p95} max ${v.gpu.max}` : "n/a"} (${v.frames} fr)`).join("  |  "),
            );
            await ctx.close();
          }
        }
      }
      }
    }

    // Probes: a real pair and memory (in a fresh page, collected first), then the transform
    const ctx = await browser.newContext({ viewport: { width: 1500, height: 950 } });
    const page = await ctx.newPage();
    await serve(page);
    await page.goto(`${base}?probe`);
    await page.waitForSelector("body[data-probe=ready]");

    if (audio && xas && parts.includes("load")) {
      await page.evaluate(() => window.gc?.());
      await page.waitForTimeout(1000);
      const before = exe ? browserMemory(exe) : null;
      const heapBefore = await page.evaluate(() => window.__probe.heapUsed());
      result.load = await page.evaluate(
        ([a, x]) => window.__probe.load(x, a),
        [`/__files/audio/${enc(basename(audio))}`, `/__files/xas/${enc(basename(xas))}`],
      );
      await page.evaluate(() => window.gc?.());
      await page.waitForTimeout(1500);
      const after = exe ? browserMemory(exe) : null;
      const heapAfter = await page.evaluate(() => window.__probe.heapUsed());
      result.memory = { before, after, heapBeforeMB: heapBefore && Math.round(heapBefore / 2 ** 20), heapAfterMB: heapAfter && Math.round(heapAfter / 2 ** 20), heldMB: Math.round(result.load.heldBytes / 2 ** 20) };
      const l = result.load;
      console.log(`load ${basename(xas)} (${(l.xasBytes / 2 ** 20).toFixed(1)} MB) + ${basename(audio)} (${l.audio.seconds} s): xas ${l.xasReadMs} ms (worker ${l.xasWorkerMs}), checksums ${l.checksumsMs} ms, decode ${l.decodeMs} ms, hash ${l.hashMs} ms, playable with waveform ${l.playableWithWaveformMs} ms, spectrogram ${l.spectrogramMs} ms, longest piece ${l.longestPieceMs} ms`);
      console.log(`memory: before ${JSON.stringify(before)}, after ${JSON.stringify(after)}, JS heap ${result.memory.heapBeforeMB} -> ${result.memory.heapAfterMB} MB, held by the page ${result.memory.heldMB} MB`);
    }
    if (!skipTransform && parts.includes("transform")) {
      result.transform = await page.evaluate(() => window.__probe.transform(5));
      console.log(`transform, 5 min of noise at 48 kHz: ${result.transform.ms} ms (groups ${result.transform.groupMs.join(", ")})`);
      // a second run, warm
      result.transformWarm = await page.evaluate(() => window.__probe.transform(5));
      console.log(`transform again: ${result.transformWarm.ms} ms`);
      await page.evaluate(() => window.__probe.release());
    }
    await ctx.close();
  } finally {
    await browser.close();
    await server.close();
  }
  await mkdir("bench-results", { recursive: true });
  const name = `bench-results/${result.date.replace(/[:.]/g, "-")}.json`;
  await writeFile(name, JSON.stringify(result, null, 1));
  console.log(`written ${name}`);
}

/** One line per page and stem: P5, then per mode the wall time p50 / p95 / max, frames over 16 ms, our work p95, the GPU's p95. */
function printWindow(r) {
  const f = (m) => (m ? `${m.wall.median}/${m.wall.p95}/${m.wall.max} >16:${m.wall.over16} work ${m.work.p95} gpu ${m.gpu ? m.gpu.p95 : "n/a"}` : "");
  console.log(`${r.run} ${r.track.xas} (${r.track.seconds} s${r.track.audio ? ` + ${r.track.audio}` : ""}), scale ${r.scale}, ${r.gl.renderer.replace(/^ANGLE \((.*?)\).*$/, "$1").slice(0, 40)}, audio played: ${r.audioPlayed}`);
  console.log(`  empty window ${r.emptyWindowMs} ms; load: page ${r.load.page}, playable ${r.load.playable}, waveform ${r.load.waveform}, spectrogram ${r.load.spectrogram}, checksums ${r.load.checksums} ms; memory ${JSON.stringify(r.memory)}`);
  for (const p of r.pages) {
    console.log(`  ${(p.page + (p.stem ? ` [${p.stem}]` : "")).padEnd(28)} lanes ${String(p.lanes).padStart(2)}  P5 ${String(p.pageMs).padStart(6)}  play ${f(p.modes.play)}  |  follow ${f(p.modes.follow)}  |  zoom ${f(p.modes.zoom)}`);
  }
  if (r.export) console.log(`  export ${r.export.ms} ms, frames meanwhile: ${f(r.export.frames)} (${r.export.frames.frames} fr)`);
}

main().catch((e) => {
  console.error(e);
  process.exit(1);
});
