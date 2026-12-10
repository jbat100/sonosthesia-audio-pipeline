// W4's conformance tests that need a browser's audio (viewer/spec/
// conformance.md, C9, C10 and C13), on `window.__probe` with `?probe`. Each
// runs the viewer's own modules and returns what it found; the test
// (test/browser/audio.spec.ts) compares.

import { PeakMatcher, align, alignmentCheck, peaksOf, type Peaks } from "../audio/align";
import { decodeAudio, playable, type Decoded } from "../audio/decode";
import { Engine, FADE, GRAIN } from "../audio/engine";
import { XasModel } from "../model/signals";
import { runChecks, type Check } from "../model/summary";
import { readXas } from "../xas/reader";

async function fetchBytes(url: string): Promise<ArrayBuffer> {
  const r = await fetch(url);
  if (!r.ok) throw new Error(`${url}: ${r.status}`);
  return r.arrayBuffer();
}

async function fetchJson<T>(url: string): Promise<T> {
  return JSON.parse(new TextDecoder().decode(await fetchBytes(url))) as T;
}

// --------------------------------------------------------------------- C9

interface AudioFile {
  file: string;
  sha256: string;
  sampleRate: number;
  channels: number;
  frames: number;
  clicks: number[];
  clickTolerance: number;
}

export interface C9Row {
  file: string;
  error?: string;
  rate: number;
  channels: number;
  length: number;
  sha256: string;
  fixed: string;
  clicks: number[];
  expected: AudioFile;
  /** The mono file: the click as played on the left and on the right. */
  played?: [number, number];
}

/** The sample of the largest magnitude of the left channel within 2000 samples of `at`. */
function clickNear(left: Float32Array, at: number): number {
  let best = -1;
  let top = -1;
  for (let n = Math.max(0, at - 2000); n < Math.min(left.length, at + 2001); n++) {
    const x = Math.abs(left[n]);
    if (x > top) {
      top = x;
      best = n;
    }
  }
  return best;
}

export async function probeC9(base: string): Promise<C9Row[]> {
  const expected = await fetchJson<{ written: { clicks: number[] }; files: AudioFile[] }>(`${base}/audio.expected.json`);
  const rows: C9Row[] = [];
  for (const f of expected.files) {
    const row: C9Row = { file: f.file, rate: 0, channels: 0, length: 0, sha256: "", fixed: "", clicks: [], expected: f };
    try {
      const d = await decodeAudio(await fetchBytes(`${base}/${f.file}`), f.file, null, null);
      const left = d.channels[0];
      row.rate = d.rate;
      row.channels = d.fileChannels;
      row.length = left.length;
      row.sha256 = d.sha256;
      row.fixed = d.fixed;
      row.clicks = expected.written.clicks.map((c) => clickNear(left, c < 0 ? left.length + c : c));
      if (d.fileChannels === 1) {
        // played: rendered through the engine into two channels
        const buffer = playable(d, 0);
        const ctx = new OfflineAudioContext(2, buffer.length + 4800, d.rate);
        const engine = new Engine(ctx, buffer, () => 0);
        engine.play();
        const out = await ctx.startRendering();
        const at = row.clicks[1];
        row.played = [out.getChannelData(0)[at], out.getChannelData(1)[at]];
      }
    } catch (e) {
      row.error = e instanceof Error ? e.message : String(e);
    }
    rows.push(row);
  }
  return rows;
}

// -------------------------------------------------------------------- C10

export interface C10Result {
  checks: Check[];
  match: Record<string, number>;
  search: { offset: number; match: number; trusted: boolean; check: Check };
  shifted: { offset: number; match: number; matchAtZero: number; trusted: boolean };
  other: { checks: Check[]; offset: number; match: number; trusted: boolean; check: Check };
  framesUsed: number;
}

function partOf(model: XasModel) {
  const s = model.source;
  return { start: typeof s.start === "number" ? s.start : 0, duration: typeof s.duration === "number" ? s.duration : null };
}

function facts(d: Decoded) {
  return { sha256: d.sha256, rate: d.rate, length: d.channels[0].length };
}

export async function probeC10(track: string, audio: string): Promise<C10Result> {
  const expected = await fetchJson<{ alignment: { match: Record<string, number>; shifted: { samples: number } } }>(`${track}/track.expected.json`);
  const bytes = new Uint8Array(await fetchBytes(`${track}/drums.xas`));
  const model = new XasModel(readXas(bytes), "drums.xas", bytes.length);
  const decoded = await decodeAudio(await fetchBytes(`${track}/drums.mp3`), "drums.mp3", partOf(model), model.duration);
  const peaks = peaksOf(model) as Peaks;
  if (typeof peaks === "string") throw new Error(peaks);

  const offsets = Object.keys(expected.alignment.match).map(Number);
  const m = new PeakMatcher(decoded.channels, peaks, Math.min(...offsets), Math.max(...offsets));
  m.work();
  const match: Record<string, number> = {};
  for (const d of offsets) match[String(d)] = m.match(d);

  const search = align(decoded.channels, peaks, decoded.rate);

  const k = expected.alignment.shifted.samples;
  const late = decoded.channels.map((c) => {
    const x = new Float32Array(c.length + k);
    x.set(c, k);
    return x;
  });
  const shifted = align(late, peaks, decoded.rate);
  const atZero = new PeakMatcher(late, peaks, 0, 0);
  atZero.work();

  const wrong = await decodeAudio(await fetchBytes(`${audio}/clicks-48000.wav`), "clicks-48000.wav", partOf(model), model.duration);
  const other = align(wrong.channels, peaks, wrong.rate);

  return {
    checks: runChecks(model, facts(decoded)),
    match,
    search: { ...search, check: alignmentCheck(search, decoded.rate) },
    shifted: { offset: shifted.offset, match: shifted.match, trusted: shifted.trusted, matchAtZero: atZero.match(0) },
    other: { checks: runChecks(model, facts(wrong)), ...other, check: alignmentCheck(other, wrong.rate) },
    framesUsed: m.used,
  };
}

// -------------------------------------------------------------------- C13

const RATE = 48000;

/** A test signal in which the value says the tick: 0.25 + 0.5 n / length. */
function ramp(length: number): AudioBuffer {
  const b = new AudioBuffer({ length, numberOfChannels: 2, sampleRate: RATE });
  const x = new Float32Array(length);
  for (let n = 0; n < length; n++) x[n] = 0.25 + (0.5 * n) / length;
  b.copyToChannel(x, 0);
  b.copyToChannel(x, 1);
  return b;
}

const at = (t: number) => Math.round(t * RATE);

/** Each scenario: the actions at given context times, then what came out. */
export async function probeC13(): Promise<Record<string, unknown>> {
  const L = RATE; // one second of signal
  const value = (n: number) => 0.25 + (0.5 * n) / L;
  const out: Record<string, unknown> = { length: L, fade: FADE, grain: GRAIN };

  // A: play, pause, seek while paused, play, seek while playing, the end
  {
    const ctx = new OfflineAudioContext(2, 2 * RATE, RATE);
    let now = 0;
    const e = new Engine(ctx, ramp(L), () => now);
    let ended = 0;
    e.onEnd = () => ended++;
    const playheads: Record<string, number> = {};
    now = 0.1;
    e.play();
    playheads.atPlay = e.playhead(0.09);
    now = 0.3;
    e.pause();
    playheads.paused = e.playhead(0.31);
    playheads.cursorAtPause = e.cursor;
    now = 0.4;
    e.seek(30000);
    playheads.seekPaused = e.playhead(0.45);
    now = 0.5;
    e.play();
    now = 0.6;
    e.seek(10000);
    playheads.afterSeekBefore = e.playhead(0.59);
    playheads.afterSeekAt = e.playhead(0.6);
    playheads.afterSeek10ms = e.playhead(0.61);
    playheads.afterSeekOffset = e.playhead(0.61, 0.005);
    const buf = await ctx.startRendering();
    await new Promise((r) => setTimeout(r, 100));
    const y = buf.getChannelData(0);
    const peakIn = (t0: number, t1: number) => {
      let m = 0;
      for (let n = at(t0); n < at(t1); n++) m = Math.max(m, Math.abs(y[n]));
      return m;
    };
    out.A = {
      playheads,
      silentBefore: peakIn(0, 0.1),
      fadeInHalf: y[at(0.1) + at(FADE) / 2] / value(at(FADE) / 2),
      afterFadeIn: [y[at(0.1) + 1000], value(1000)],
      pausedSilence: peakIn(0.3 + FADE + 0.001, 0.5),
      fadeOutHalf: y[at(0.3) + at(FADE) / 2] / value(at(0.2) + at(FADE) / 2),
      playedFromSeek: [y[at(0.5) + 1000], value(30000 + 1000)],
      afterSeekPlaying: [y[at(0.6) + 1000], value(10000 + 1000)],
      // the end: from tick 10000 at 0.6 s, the last tick at 0.6 + 38000 / rate
      endTime: 0.6 + (L - 10000) / RATE,
      soundBeforeEnd: Math.abs(y[at(0.6 + (L - 10000) / RATE) - 10]),
      silentAfterEnd: peakIn(0.6 + (L - 10000) / RATE + 0.001, 2),
      ended,
      playing: e.playing,
      cursor: e.cursor,
      playheadAtEnd: e.playhead(5),
    };
  }

  // B: play at the end of the track plays from the start; the gain
  {
    const ctx = new OfflineAudioContext(2, RATE, RATE);
    let now = 0;
    const e = new Engine(ctx, ramp(L), () => now);
    e.setVolume(0.5);
    e.seek(L);
    const cursorAtEnd = e.cursor;
    now = 0.1;
    e.play();
    const run = e.playbackRun;
    const buf = await ctx.startRendering();
    const y = buf.getChannelData(1);
    out.B = { cursorAtEnd, startTick: run.startTick, played: [y[at(0.1) + 1000], 0.5 * value(1000)] };
  }

  // C: grains, one per move of a drag and none at rest
  {
    const ctx = new OfflineAudioContext(2, RATE, RATE);
    let now = 0;
    const e = new Engine(ctx, ramp(L), () => now);
    now = 0.1;
    e.scrub(20000); // a grain
    now = 0.12;
    e.scrub(20000); // during the grain, not moved: nothing more
    now = 0.3;
    e.scrub(20000); // at rest: nothing
    now = 0.5;
    e.scrub(30000); // moved: a grain
    const cursor = e.cursor;
    const buf = await ctx.startRendering();
    const y = buf.getChannelData(0);
    // runs of sound
    const runs: [number, number][] = [];
    let start = -1;
    for (let n = 0; n < y.length; n++) {
      const on = Math.abs(y[n]) > 1e-6;
      if (on && start < 0) start = n;
      if (!on && start >= 0) {
        runs.push([start / RATE, n / RATE]);
        start = -1;
      }
    }
    if (start >= 0) runs.push([start / RATE, y.length / RATE]);
    const middle = y[at(0.5) + at(GRAIN) / 2] / value(30000 + at(GRAIN) / 2);
    out.C = { runs, cursor, middle, playing: e.playing };
  }
  return out;
}
