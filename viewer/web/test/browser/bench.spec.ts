// W8: the bench mode of the window (performance.md, section 5) runs
// without hands and gives its JSON document. The modes are shortened here
// (`time`); `npm run bench` runs them at their length on a real track.
import { test, expect } from "@playwright/test";
import type { WindowBenchResult } from "../../src/bench/window";
import { FIXTURES, serveFiles } from "./files";

async function bench(page: import("@playwright/test").Page, query: string): Promise<WindowBenchResult> {
  const errors: string[] = [];
  page.on("pageerror", (e) => errors.push(String(e)));
  page.on("console", (m) => {
    if (m.type() === "error" || /GL_INVALID|WebGL: INVALID|CONTEXT_LOST/i.test(m.text())) errors.push(m.text());
  });
  await serveFiles(page, { fixtures: FIXTURES });
  await page.setViewportSize({ width: 1500, height: 950 });
  await page.goto(`./?bench&${query}`);
  await page
    .waitForFunction(() => window.__benchResult || window.__benchError, null, { timeout: 110_000 })
    .catch(async (e: unknown) => {
      throw new Error(`${String(e)}; the bench was at: ${await page.evaluate(() => window.__benchStep)}`);
    });
  expect((await page.evaluate(() => window.__benchError)) ?? "").toBe("");
  expect(errors).toEqual([]);
  return (await page.evaluate(() => window.__benchResult!)) as WindowBenchResult;
}

test("C14 the bench mode of the window: a pair, every page, the load and the export", async ({ page }) => {
  const r = await bench(page, "xas=/__files/fixtures/track/drums.xas&audio=/__files/fixtures/track/drums.mp3&time=0.1");
  expect(r.kind).toBe("window");
  expect(r.track.audio).toBe("drums.mp3");
  for (const k of ["page", "playable", "waveform", "spectrogram", "checksums"] as const) expect(r.load[k]).toBeGreaterThan(0);
  expect(r.pages.length).toBeGreaterThanOrEqual(r.track.pages);
  for (const p of r.pages) {
    for (const m of ["play", "follow", "zoom"]) expect(p.modes[m].frames, `${p.page} ${p.stem} ${m}`).toBeGreaterThan(0);
  }
  expect(r.export!.ms).toBeGreaterThan(0);
  expect(r.export!.frames.frames).toBeGreaterThanOrEqual(0);
});

test("C14 the bench mode of the window: the long track, made from a file", async ({ page }) => {
  const r = await bench(page, "xas=/__files/fixtures/track/drums.xas&long=1&time=0.05");
  expect(r.track.copies).toBe(5);
  expect(r.track.seconds).toBeGreaterThanOrEqual(60);
  expect(r.track.audio).toBeNull();
  expect(r.audioPlayed).toBe(false);
  expect(r.pages[0].modes.follow.frames).toBeGreaterThan(0);
  expect(r.export).toBeNull();
});
