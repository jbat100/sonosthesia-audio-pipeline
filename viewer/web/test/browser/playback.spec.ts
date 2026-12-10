// W4 in the window: a track of an audio file and an XAS file (data.md,
// sections 1, 2 and 4), the checks and the banner, play and pause, the
// playhead running, the volume and the latency offset kept as settings.
import { existsSync } from "node:fs";
import { resolve } from "node:path";
import { test, expect, type Page } from "@playwright/test";
import { FIXTURES } from "./files";

const XAS = resolve(FIXTURES, "track/drums.xas");
const MP3 = resolve(FIXTURES, "track/drums.mp3");
const WRONG = resolve(FIXTURES, "audio/clicks-48000.wav");

async function start(page: Page): Promise<string[]> {
  const errors: string[] = [];
  page.on("pageerror", (e) => errors.push(String(e)));
  page.on("console", (m) => {
    if (m.type() === "error") errors.push(m.text());
  });
  await page.setViewportSize({ width: 1500, height: 950 });
  await page.goto("./");
  await page.evaluate(() => localStorage.clear());
  await page.reload();
  await page.waitForFunction(() => window.__viewer !== undefined);
  return errors;
}

async function open(page: Page, files: string[]): Promise<void> {
  await page.locator("input[type=file]").setInputFiles(files);
}

const audioReady = (page: Page) =>
  page.waitForFunction(() => {
    const a = window.__viewer!.audio();
    return !a.pending && (a.present || a.error !== "");
  }, null, { timeout: 30_000 });

const probe = <T>(page: Page, f: () => T) => page.evaluate(f);

test("the pair: decoded, checked, aligned, and the banner empty", async ({ page }) => {
  const errors = await start(page);
  await open(page, [XAS, MP3]);
  await audioReady(page);
  await page.waitForFunction(() => window.__viewer!.checks().some((c) => c.key === "checksums"));
  const a = await probe(page, () => window.__viewer!.audio());
  expect(a).toMatchObject({ present: true, error: "", rate: 44100, length: 617400, channels: 1, offset: 0 });
  const checks = await probe(page, () => window.__viewer!.checks());
  expect(checks.map((c) => [c.key, c.ok])).toEqual([["hash", true], ["rate", true], ["length", true], ["alignment", true], ["checksums", true]]);
  expect(await probe(page, () => window.__viewer!.banner())).toEqual([]);
  expect(await page.title()).toBe("drums – Sonosthesia Audio Viewer");
  // the Checks tab of the Overview page
  await page.locator(".summary .tab", { hasText: /^Checks/ }).click();
  await expect(page.locator(".summary")).toContainText("ok: Sample 0 of the audio is tick 0 of the file.");
  expect(errors).toEqual([]);
});

test("Space plays and pauses; the playhead runs and stops", async ({ page }) => {
  const errors = await start(page);
  await open(page, [XAS, MP3]);
  await audioReady(page);
  await page.mouse.move(700, 500);
  await page.keyboard.press(" ");
  await expect.poll(() => probe(page, () => window.__viewer!.audio().playing)).toBe(true);
  await expect(page.locator(".transport .play")).toHaveText("⏸");
  // the playhead runs (headless Chromium and Firefox both have an output)
  await page.waitForFunction(() => window.__viewer!.playhead() > 0.3, null, { timeout: 10_000 });
  await page.keyboard.press(" ");
  await expect.poll(() => probe(page, () => window.__viewer!.audio().playing)).toBe(false);
  await expect(page.locator(".transport .play")).toHaveText("▶");
  expect((await probe(page, () => window.__viewer!.audio())).output).toBe("");
  // paused: the playhead stays
  const p0 = await probe(page, () => window.__viewer!.playhead());
  await page.waitForTimeout(200);
  expect(await probe(page, () => window.__viewer!.playhead())).toBe(p0);
  // Stop: back to the start
  await page.locator(".transport .stop").click();
  expect(await probe(page, () => window.__viewer!.playhead())).toBe(0);
  expect(errors).toEqual([]);
});

test("the volume and the latency offset are settings", async ({ page }) => {
  await start(page);
  await open(page, [XAS, MP3]);
  await audioReady(page);
  await page.locator(".transport .volume input").fill("40");
  expect((await probe(page, () => window.__viewer!.settings())).volume).toBeCloseTo(0.4, 6);
  await page.locator(".menu-title", { hasText: "Playback" }).click();
  await page.locator(".menu-item", { hasText: "Latency offset" }).click();
  await expect(page.locator(".audio-dialog")).toBeVisible();
  await page.locator(".audio-dialog .latency").fill("120");
  await page.locator(".audio-dialog .latency").press("Enter");
  await page.locator(".audio-dialog .latency").blur();
  await expect.poll(async () => (await probe(page, () => window.__viewer!.settings())).latencyMs).toBe(120);
  await page.locator(".audio-dialog .close").click();
  await page.reload();
  await page.waitForFunction(() => window.__viewer !== undefined);
  const s = await probe(page, () => window.__viewer!.settings());
  expect([s.volume, s.latencyMs]).toEqual([0.4, 120]);
});

test("pairing: audio alone, its note; then the XAS file completes the track", async ({ page }) => {
  const errors = await start(page);
  await open(page, [MP3]);
  await audioReady(page);
  expect(await probe(page, () => window.__viewer!.banner())).toEqual(["No drums.xas beside the audio. Open the XAS file of this track."]);
  // the page of a track without an XAS file: the waveform and the spectrogram (W5)
  expect(await probe(page, () => window.__viewer!.pages())).toEqual(["Overview"]);
  expect(await probe(page, () => window.__viewer!.laneKeys())).toEqual(["Overview/0", "Overview/1"]);
  // the duration is the audio's: Home and End of the range
  expect((await probe(page, () => window.__viewer!.range()))[1]).toBeCloseTo(617400 / 44100, 3);
  await open(page, [XAS]);
  await page.waitForFunction(() => window.__viewer!.pages().length > 0);
  await audioReady(page);
  await page.waitForFunction(() => window.__viewer!.checks().length === 5);
  expect(await probe(page, () => window.__viewer!.banner())).toEqual([]);
  expect((await probe(page, () => window.__viewer!.audio())).present).toBe(true);
  expect(errors).toEqual([]);
});

test("pairing: the XAS file alone names its audio; two audio files are refused", async ({ page }) => {
  await start(page);
  await open(page, [XAS]);
  await page.waitForFunction(() => window.__viewer!.pages().length > 0);
  await expect.poll(() => probe(page, () => window.__viewer!.banner())).toEqual([
    "The audio drums.mp3 is not beside the XAS file. Open it to hear the track and see its waveform.",
  ]);
  await expect(page.locator(".transport .output")).toHaveText("no audio");
  await expect(page.locator(".waiting").first()).toHaveText("no audio");
  await open(page, [MP3, WRONG]);
  await expect(page.locator(".status-bar")).toContainText("two audio files given; the viewer plays one");
  expect(await probe(page, () => window.__viewer!.pages().length)).toBeGreaterThan(0);
});

test("another audio file: the checks fail and say so in the banner", async ({ page }) => {
  await start(page);
  await open(page, [XAS, WRONG]);
  await audioReady(page);
  await page.waitForFunction(() => window.__viewer!.checks().some((c) => c.key === "alignment"));
  const checks = await probe(page, () => window.__viewer!.checks());
  expect(checks.filter((c) => !c.ok).map((c) => c.key)).toEqual(["hash", "rate", "length", "alignment"]);
  const banner = await probe(page, () => window.__viewer!.banner());
  expect(banner[0]).toBe("The analysis was made from another version of this audio.");
  expect(banner[3]).toMatch(/^The audio does not line up with the analysis/);
  await expect(page.locator(".banner")).toBeVisible();
});

test("follow while playing: a page at a time, and centred (window.md, section 6)", async ({ page }) => {
  await start(page);
  await open(page, [XAS, MP3]);
  await audioReady(page);
  await page.mouse.move(700, 500);
  await page.keyboard.press("f"); // page
  await probe(page, () => window.__viewer!.setRange(0, 0.4));
  await page.keyboard.press(" ");
  await page.waitForFunction(() => window.__viewer!.playhead() > 0.5, null, { timeout: 10_000 });
  const [a0, a1] = await probe(page, () => window.__viewer!.range());
  expect(a0).toBeGreaterThanOrEqual(0.4);
  expect(a1 - a0).toBeCloseTo(0.4, 6);
  await page.keyboard.press("f"); // centred
  await page.waitForTimeout(200);
  const [c0, c1] = await probe(page, () => window.__viewer!.range());
  const p = await probe(page, () => window.__viewer!.playhead());
  expect(Math.abs((c0 + c1) / 2 - p)).toBeLessThan(0.1);
  await page.keyboard.press(" ");
  // paused: the range stays
  const r = await probe(page, () => window.__viewer!.range());
  await page.waitForTimeout(200);
  expect(await probe(page, () => window.__viewer!.range())).toEqual(r);
});

test.describe("real tracks", () => {
  const MUSIC = resolve(FIXTURES, "../../music");
  const TRACKS: [string, string][] = [
    [resolve(MUSIC, "Jonquilla/ES_jonquilla.xas"), resolve(MUSIC, "Jonquilla/ES_jonquilla.mp3")],
    [resolve(MUSIC, "Anubis/Anubis.xas"), resolve(MUSIC, "Anubis/Anubis.mp3")],
  ];
  for (const [xas, audio] of TRACKS) {
    test(`${xas.split(/[\\/]/).pop()}: decoded and aligned`, async ({ page, browserName }) => {
      test.skip(!existsSync(xas) || !existsSync(audio), "the track is not on this machine");
      const errors = await start(page);
      await open(page, [xas, audio]);
      await audioReady(page);
      await page.waitForFunction(() => window.__viewer!.checks().some((c) => c.key === "checksums"), null, { timeout: 30_000 });
      const a = await probe(page, () => window.__viewer!.audio());
      const checks = await probe(page, () => window.__viewer!.checks());
      if (process.env.TIMES) {
        await page.waitForFunction(() => window.__viewer!.audio().spectrogram, null, { timeout: 60_000 });
        const b = await probe(page, () => window.__viewer!.audio());
        console.log(`${browserName} ${audio.split(/[\\/]/).pop()}: decode ${Math.round(a.ms.decode)} ms, alignment ${Math.round(a.ms.align)} ms, playable after ${Math.round(a.ms.total)} ms, waveform after ${Math.round(b.ms.waveform)} ms, spectrogram after ${Math.round(b.ms.spectrogram)} ms; offset ${a.offset}`);
        for (const c of checks) console.log(`  ${c.key}: ${c.ok ? "ok" : "FAILED"}: ${c.message}`);
      }
      expect(a.present).toBe(true);
      expect(checks.find((c) => c.key === "alignment")?.message).toMatch(/^(Sample 0 of the audio|This decoder places the audio)/);
      expect(errors).toEqual([]);
    });
  }
});

test.describe("W5: the waveform and the spectrogram", () => {
  test("made from the audio, drawn in the lanes and the navigator, at every zoom", async ({ page }) => {
    const errors = await start(page);
    await open(page, [XAS, MP3]);
    await audioReady(page);
    await page.waitForFunction(() => window.__viewer!.audio().waveform && window.__viewer!.audio().spectrogram, null, { timeout: 30_000 });
    // nothing waits any more
    await expect(page.locator(".waiting")).toHaveCount(0);
    const frames = () => probe(page, () => window.__viewer!.frames());
    // most of the track, a second, a few samples per pixel, the narrowest range (under a sample per pixel)
    for (const [t0, t1] of [[1, 13], [5, 6], [5, 5.05], [5, 5.01]]) {
      const n = await frames();
      await page.evaluate(([a, b]) => window.__viewer!.setRange(a, b), [t0, t1]);
      await page.waitForFunction((k) => window.__viewer!.frames() > k, n);
      expect(await probe(page, () => window.__viewer!.glError())).toBe(0);
    }
    expect(errors).toEqual([]);
  });

  test("the pitch range of a lane without notes follows the spectrogram", async ({ page }) => {
    await start(page);
    await open(page, [MP3]);
    await audioReady(page);
    await page.waitForFunction(() => window.__viewer!.audio().spectrogram, null, { timeout: 30_000 });
    // C1 less a sixth of a semitone, to 108 rows of thirds above, plus a sixth
    const ticks = await page.locator(".axis-tick").allTextContents();
    expect(ticks).toContain("C1  33");
    expect(ticks.some((t) => t.startsWith("C9"))).toBe(true);
    await expect(page.locator(".waiting")).toHaveCount(0);
  });
});
