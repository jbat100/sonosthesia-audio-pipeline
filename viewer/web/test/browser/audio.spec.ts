// W4: C9 (decoding), C10 (checks and alignment) and C13 (playback) of
// viewer/spec/conformance.md, in Chromium and Firefox, through the viewer's
// own modules (src/bench/audioprobes.ts). C13 runs the engine on an
// OfflineAudioContext, so no device is needed.
import { test, expect, type Page } from "@playwright/test";
import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { FIXTURES, serveFiles } from "./files";
import type { C10Result, C9Row } from "../../src/bench/audioprobes";

type Probe = {
  c9(base: string): Promise<C9Row[]>;
  c10(track: string, audio: string): Promise<C10Result>;
  c13(): Promise<Record<string, Record<string, unknown>>>;
};

async function probe(page: Page): Promise<void> {
  await serveFiles(page, { fixtures: FIXTURES });
  await page.goto("./?probe");
  await page.waitForSelector("body[data-probe=ready]");
}

const call = <T>(page: Page, f: (p: Probe) => Promise<T>) =>
  page.evaluate(`(${f.toString()})(window.__probe)`) as Promise<T>;

test("C9: decoding of fixtures/audio", async ({ page, browserName }) => {
  await probe(page);
  const rows = await call(page, (p) => p.c9("/__files/fixtures/audio"));
  expect(rows.length).toBe(9);
  for (const r of rows) {
    const e = r.expected;
    const what = `${browserName} ${r.file}`;
    expect(r.error, what).toBeUndefined();
    expect(r.rate, what).toBe(e.sampleRate);
    expect(r.channels, what).toBe(e.channels);
    expect(r.length, what).toBe(e.frames);
    expect(r.sha256, what).toBe(e.sha256);
    r.clicks.forEach((c, i) => expect(Math.abs(c - e.clicks[i]), `${what} click ${i}: ${c} for ${e.clicks[i]}`).toBeLessThanOrEqual(e.clickTolerance));
    if (e.channels === 1) {
      expect(r.played, what).toBeDefined();
      const [l, rr] = r.played!;
      expect(Math.abs(l), what).toBeGreaterThan(0.5);
      expect(rr, what).toBeCloseTo(l, 6);
    }
    if (r.fixed) console.log(`${what}: ${r.fixed}`);
  }
});

/** C10's tolerance on match: the browsers' MP3 decoders clip at full scale, the reference does not (conformance.md, C10). */
const MATCH_TOLERANCE = 0.04;

test("C10: checks and alignment on fixtures/track", async ({ page }) => {
  const expected = JSON.parse(readFileSync(resolve(FIXTURES, "track/track.expected.json"), "utf8")) as {
    checks: { key: string; ok: boolean; message: string }[];
    alignment: { framesAboveFloor: number; match: Record<string, number>; shifted: { samples: number; match: number; matchAtZero: number } };
  };
  await probe(page);
  const r = await call(page, (p) => p.c10("/__files/fixtures/track", "/__files/fixtures/audio"));
  // the three checks pass with their messages
  expect(r.checks).toEqual(expected.checks);
  expect(r.framesUsed).toBe(expected.alignment.framesAboveFloor);
  for (const [d, m] of Object.entries(expected.alignment.match)) expect(Math.abs(r.match[d] - m), `match(${d})`).toBeLessThanOrEqual(MATCH_TOLERANCE);
  // the search finds 0
  expect(r.search.offset).toBe(0);
  expect(r.search.trusted).toBe(true);
  expect(r.search.check).toEqual({ key: "alignment", ok: true, message: "Sample 0 of the audio is tick 0 of the file." });
  // with zeros put before, it finds that offset
  expect(r.shifted.offset).toBe(expected.alignment.shifted.samples);
  expect(Math.abs(r.shifted.match - expected.alignment.shifted.match)).toBeLessThanOrEqual(MATCH_TOLERANCE);
  expect(Math.abs(r.shifted.matchAtZero - expected.alignment.shifted.matchAtZero)).toBeLessThanOrEqual(MATCH_TOLERANCE);
  // another audio file: hash, rate and length fail; the offset is not trusted
  const failed = Object.fromEntries(r.other.checks.map((c) => [c.key, c.ok]));
  expect(failed).toEqual({ hash: false, rate: false, length: false });
  expect(r.other.trusted).toBe(false);
  expect(r.other.check.ok).toBe(false);
  expect(r.other.check.message).toMatch(/^The audio does not line up with the analysis \(\d+% of the frames agree at best\); times cannot be trusted\.$/);
});

test("C13: playback, on an OfflineAudioContext", async ({ page }) => {
  await probe(page);
  const r = await call(page, (p) => p.c13());
  const L = r.length as unknown as number;
  const A = r.A as Record<string, unknown> & { playheads: Record<string, number> };
  const near = (pair: unknown, digits = 4) => {
    const [a, b] = pair as [number, number];
    expect(a).toBeCloseTo(b, digits);
  };
  // play: silence before, a linear fade in of 5 ms, then the signal
  expect(A.silentBefore).toBe(0);
  expect(A.fadeInHalf as number).toBeCloseTo(0.5, 1);
  near(A.afterFadeIn);
  // pause: a fade out, then silence; the playhead is the cursor exactly
  expect(A.fadeOutHalf as number).toBeCloseTo(0.5, 1);
  expect(A.playheads.cursorAtPause).toBe(Math.round(0.2 * 48000));
  expect(A.playheads.paused).toBe(A.playheads.cursorAtPause);
  // a seek while paused: the cursor moves, nothing sounds
  expect(A.playheads.seekPaused).toBe(30000);
  expect(A.pausedSilence).toBe(0);
  // play from there; a seek while playing plays from the target
  near(A.playedFromSeek);
  near(A.afterSeekPlaying);
  // the playhead: never before the run's start, the target after a seek
  expect(A.playheads.atPlay).toBe(0);
  expect(A.playheads.afterSeekBefore).toBe(10000);
  expect(A.playheads.afterSeekAt).toBe(10000);
  expect(A.playheads.afterSeek10ms).toBeCloseTo(10000 + 480, 6);
  expect(A.playheads.afterSeekOffset).toBeCloseTo(10000 + 240, 6);
  // the end: paused there, cursor and playhead at the end
  expect(A.soundBeforeEnd as number).toBeGreaterThan(0.5);
  expect(A.silentAfterEnd).toBe(0);
  expect(A.ended).toBe(1);
  expect(A.playing).toBe(false);
  expect(A.cursor).toBe(L);
  expect(A.playheadAtEnd).toBe(L);
  // play at the end plays from the start, with the gain
  const B = r.B;
  expect(B.cursorAtEnd).toBe(L);
  expect(B.startTick).toBe(0);
  near(B.played);
  // grains: one per move of the drag, none at rest
  const C = r.C as { runs: [number, number][]; cursor: number; middle: number; playing: boolean };
  expect(C.playing).toBe(false);
  expect(C.cursor).toBe(30000);
  expect(C.runs.length).toBe(2);
  expect(C.runs[0][0]).toBeCloseTo(0.1, 2);
  expect(C.runs[0][1]).toBeCloseTo(0.15, 2);
  expect(C.runs[1][0]).toBeCloseTo(0.5, 2);
  expect(C.runs[1][1]).toBeCloseTo(0.55, 2);
  expect(C.middle).toBeCloseTo(1, 1);
});
