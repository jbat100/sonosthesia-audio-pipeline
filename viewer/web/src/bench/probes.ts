// The measurements of W0 that are not frames (PLAN.md, section 6, W0), put on
// `window.__probe` by `?probe` for Playwright to call:
//
// - decode: C9 on fixtures/audio, per file: the length and the clicks, as
//   the browser's own decoder gives them (section 4.5, steps 1 to 3).
// - load: a real pair: the XAS file read in the load worker, its checksums,
//   the audio decoded and hashed, the waveform levels, the spectrogram.
// - transform: the spectrogram of noise of a given length, in workers.
//
// W4's conformance tests of the audio (C9, C10, C13) are in audioprobes.ts.
//
// Files are fetched from URLs that the test routes to the disk.

import { sniff, type Sniffed } from "../audio/sniff";
import { probeC10, probeC13, probeC9 } from "./audioprobes";
import type { LoadReply, LoadRequest } from "../workers/load.worker";
import type { DeriveReply, DeriveRequest } from "../workers/derive.worker";
import { startTransform } from "../workers/pool";

const PIECE = 1 << 20;

/** Yields to the event loop without the clamp of setTimeout. */
function yieldTask(): Promise<void> {
  return new Promise((resolve) => {
    const ch = new MessageChannel();
    ch.port1.onmessage = () => resolve();
    ch.port2.postMessage(0);
  });
}

async function fetchBytes(url: string): Promise<ArrayBuffer> {
  const r = await fetch(url);
  if (!r.ok) throw new Error(`${url}: ${r.status}`);
  return r.arrayBuffer();
}

async function sha256(bytes: ArrayBuffer): Promise<string> {
  const d = new Uint8Array(await crypto.subtle.digest("SHA-256", bytes));
  return Array.from(d, (b) => b.toString(16).padStart(2, "0")).join("");
}

/** Decodes at the file's own rate, so that the browser does not resample. */
async function decode(bytes: ArrayBuffer, s: Sniffed): Promise<AudioBuffer> {
  const rate = s.sampleRate || 48000;
  const ctx = new OfflineAudioContext(Math.max(1, s.channels || 2), 1, rate);
  return ctx.decodeAudioData(bytes);
}

// ------------------------------------------------------------------ decode

interface ExpectedFile {
  file: string;
  sha256: string;
  sampleRate: number;
  channels: number;
  frames: number;
  clicks: number[];
  clickTolerance: number;
  lossy: boolean;
}

export async function probeDecode(base: string): Promise<unknown[]> {
  const expected = JSON.parse(new TextDecoder().decode(await fetchBytes(`${base}/audio.expected.json`))) as { files: ExpectedFile[] };
  const out: unknown[] = [];
  for (const f of expected.files) {
    const bytes = await fetchBytes(`${base}/${f.file}`);
    const s = sniff(new Uint8Array(bytes));
    const hash = await sha256(bytes);
    let buf: AudioBuffer;
    try {
      buf = await decode(bytes.slice(0), s);
    } catch (e) {
      out.push({ file: f.file, error: String(e) });
      continue;
    }
    const left = buf.getChannelData(0);
    const clicks = f.clicks.map((c) => {
      let best = -1;
      let at = -1;
      for (let n = Math.max(0, c - 2000); n < Math.min(left.length, c + 2000); n++) {
        if (Math.abs(left[n]) > best) {
          best = Math.abs(left[n]);
          at = n;
        }
      }
      return at;
    });
    const offsets = clicks.map((c, i) => c - f.clicks[i]);
    out.push({
      file: f.file,
      sniffed: { rate: s.sampleRate, channels: s.channels, frames: s.frames, mp3: s.mp3 },
      decoded: { rate: buf.sampleRate, channels: buf.numberOfChannels, length: buf.length },
      expected: { rate: f.sampleRate, channels: f.channels, length: f.frames, clicks: f.clicks, tolerance: f.clickTolerance },
      clicks,
      offsets,
      lengthOk: buf.length === f.frames,
      clicksOk: offsets.every((d) => Math.abs(d) <= f.clickTolerance),
      constantOffset: offsets.every((d) => d === offsets[0]) ? offsets[0] : null,
      sha256Ok: hash === f.sha256,
    });
  }
  return out;
}

// ------------------------------------------------------------------ load

const held: unknown[] = [];
let loadWorker: Worker | null = null;
let deriveWorker: Worker | null = null;
let loads = 0;

function ask<T>(w: Worker, msg: unknown, transfer: Transferable[], match: (m: T) => boolean): Promise<T> {
  return new Promise((resolve) => {
    const on = (e: MessageEvent<T>) => {
      if (match(e.data)) {
        w.removeEventListener("message", on);
        resolve(e.data);
      }
    };
    w.addEventListener("message", on);
    w.postMessage(msg, transfer);
  });
}

export interface LoadTimes {
  xasBytes: number;
  audioBytes: number;
  /** P8 without drawing: from the bytes in hand to every stream in typed arrays on the main thread. */
  xasReadMs: number;
  xasWorkerMs: number;
  /** P11: every chunk's checksum, in the load worker. */
  checksumsMs: number;
  decodeMs: number;
  hashMs: number;
  /** Handing the samples to the derive worker in pieces. */
  handoverMs: number;
  /** Longest single piece on the main thread. */
  longestPieceMs: number;
  /** P9: decoded, hashed and the waveform levels built. */
  playableWithWaveformMs: number;
  /** P10: to the spectrogram's 8-bit grid. */
  spectrogramMs: number;
  groupMs: number[];
  audio: { rate: number; channels: number; length: number; seconds: number };
  sniffed: Sniffed;
  streams: number;
  heldBytes: number;
}

export async function probeLoad(xasUrl: string, audioUrl: string): Promise<LoadTimes> {
  const load = ++loads;
  loadWorker ??= new Worker(new URL("../workers/load.worker.ts", import.meta.url), { type: "module" });
  deriveWorker ??= new Worker(new URL("../workers/derive.worker.ts", import.meta.url), { type: "module" });
  const [xasBytes, audioBytes] = await Promise.all([fetchBytes(xasUrl), fetchBytes(audioUrl)]);
  const sizes = { xas: xasBytes.byteLength, audio: audioBytes.byteLength };

  // XAS: read, then checksums
  let t = performance.now();
  const read = await ask<LoadReply>(loadWorker, { type: "read", load, bytes: xasBytes } satisfies LoadRequest, [xasBytes], (m) => m.load === load);
  const xasReadMs = performance.now() - t;
  if (read.type === "error") throw new Error(read.message);
  if (read.type !== "read") throw new Error("unexpected reply");
  t = performance.now();
  const ver = await ask<LoadReply>(loadWorker, { type: "verify", load } satisfies LoadRequest, [], (m) => m.load === load);
  const checksumsMs = performance.now() - t;
  if (ver.type === "error") throw new Error(ver.message);

  // Audio: hash and decode at once
  const start = performance.now();
  const s = sniff(new Uint8Array(audioBytes));
  let hashMs = 0;
  let decodeMs = 0;
  const hashP = sha256(audioBytes).then((h) => {
    hashMs = performance.now() - start;
    return h;
  });
  const buf = await decode(audioBytes.slice(0), s).then((b) => {
    decodeMs = performance.now() - start;
    return b;
  });
  await hashP;

  // Pieces to the derive worker; groups on to the transform workers.
  const tuningRaw = ((read.file.descriptor as { metadata?: { harmony?: { tuning?: unknown } } }).metadata?.harmony?.tuning);
  const tuning = typeof tuningRaw === "number" && Number.isFinite(tuningRaw) ? tuningRaw : 0;
  const n = buf.length;
  const run = startTransform(load, buf.sampleRate, n, tuning);
  const levelsP = new Promise<number>((resolve) => {
    const on = (e: MessageEvent<DeriveReply>) => {
      const m = e.data;
      if (m.load !== load) return;
      if (m.type === "levels") {
        held.push(m.levels);
        resolve(performance.now() - start);
      } else {
        run.add(m.g, m.signal);
        if (m.g === run.grid.groups - 1) deriveWorker!.removeEventListener("message", on);
      }
    };
    deriveWorker!.addEventListener("message", on);
  });
  const handover = performance.now();
  deriveWorker.postMessage({ type: "begin", load, samples: n, rate: buf.sampleRate, tuning } satisfies DeriveRequest);
  let longestPieceMs = 0;
  for (let at = 0; at < n; at += PIECE) {
    const p0 = performance.now();
    const len = Math.min(PIECE, n - at);
    const left = new Float32Array(len);
    const right = new Float32Array(len);
    buf.copyFromChannel(left, 0, at);
    if (buf.numberOfChannels > 1) buf.copyFromChannel(right, 1, at);
    else right.set(left);
    deriveWorker.postMessage({ type: "piece", load, at, left, right } satisfies DeriveRequest, [left.buffer, right.buffer]);
    longestPieceMs = Math.max(longestPieceMs, performance.now() - p0);
    await yieldTask();
  }
  deriveWorker.postMessage({ type: "end", load } satisfies DeriveRequest);
  const handoverMs = performance.now() - handover;
  const playableWithWaveformMs = Math.max(await levelsP, hashMs, decodeMs);
  const spec = await run.result;
  const spectrogramMs = performance.now() - start;

  held.push(read.file.streams, buf, spec.values);
  let streamBytes = 0;
  for (const st of read.file.streams) {
    if (st.kind === "continuous") for (const c of st.components) streamBytes += c.values.byteLength;
    else streamBytes += st.count * 16 + st.attributes.length * st.count * 4;
  }
  const heldBytes = streamBytes + buf.length * buf.numberOfChannels * 4 + spec.values.byteLength;
  const r = (x: number) => Math.round(x);
  return {
    xasBytes: sizes.xas,
    audioBytes: sizes.audio,
    xasReadMs: r(xasReadMs),
    xasWorkerMs: r(read.ms),
    checksumsMs: r(checksumsMs),
    decodeMs: r(decodeMs),
    hashMs: r(hashMs),
    handoverMs: r(handoverMs),
    longestPieceMs: Math.round(longestPieceMs * 100) / 100,
    playableWithWaveformMs: r(playableWithWaveformMs),
    spectrogramMs: r(spectrogramMs),
    groupMs: spec.groupMs,
    audio: { rate: buf.sampleRate, channels: buf.numberOfChannels, length: buf.length, seconds: Math.round((buf.length / buf.sampleRate) * 10) / 10 },
    sniffed: s,
    streams: read.file.streams.length,
    heldBytes,
  };
}

// ------------------------------------------------------------------ transform

/** The spectrogram of `minutes` of noise at `rate`, from the samples handed
 * to the derive worker to the 8-bit grid. */
export async function probeTransform(minutes: number, rate = 48000): Promise<{ ms: number; groupMs: number[]; rows: number; columns: number }> {
  const load = ++loads;
  deriveWorker ??= new Worker(new URL("../workers/derive.worker.ts", import.meta.url), { type: "module" });
  const n = Math.round(minutes * 60 * rate);
  const run = startTransform(load, rate, n, 0);
  const on = (e: MessageEvent<DeriveReply>) => {
    const m = e.data;
    if (m.load === load && m.type === "group") run.add(m.g, m.signal);
  };
  deriveWorker.addEventListener("message", on);
  let s = 12345;
  const pieces: Float32Array[] = [];
  for (let at = 0; at < n; at += PIECE) {
    const p = new Float32Array(Math.min(PIECE, n - at));
    for (let i = 0; i < p.length; i++) {
      s = (s * 1103515245 + 12345) >>> 0;
      p[i] = s / 2 ** 31 - 1;
    }
    pieces.push(p);
  }
  const start = performance.now();
  deriveWorker.postMessage({ type: "begin", load, samples: n, rate, tuning: 0 } satisfies DeriveRequest);
  let at = 0;
  for (const p of pieces) {
    deriveWorker.postMessage({ type: "piece", load, at, left: p, right: p.slice() } satisfies DeriveRequest, [p.buffer]);
    at += p.length;
  }
  deriveWorker.postMessage({ type: "end", load } satisfies DeriveRequest);
  const spec = await run.result;
  deriveWorker.removeEventListener("message", on);
  return { ms: Math.round(performance.now() - start), groupMs: spec.groupMs, rows: run.grid.rows, columns: run.grid.columns };
}

export function installProbes(): void {
  (window as unknown as { __probe: unknown }).__probe = {
    decode: probeDecode,
    c9: probeC9,
    c10: probeC10,
    c13: probeC13,
    load: probeLoad,
    transform: probeTransform,
    heapUsed: () => (performance as unknown as { memory?: { usedJSHeapSize: number } }).memory?.usedJSHeapSize ?? null,
    release: () => (held.length = 0),
  };
  document.body.dataset.probe = "ready";
}
