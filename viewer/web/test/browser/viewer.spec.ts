// The drawing smoke test of W2: every page of the conformance file, of the
// fixture track and of the real tracks at hand draws without an error of
// WebGL or of the page, whole and zoomed in. With SHOTS=<folder> each page
// is also saved as a picture there, for comparing with the Qt viewer.
import { existsSync, mkdirSync } from "node:fs";
import { resolve } from "node:path";
import { test, expect, type Page } from "@playwright/test";
import { FIXTURES, REPO } from "./files";

const MUSIC = resolve(REPO, "../music");
const FILES = [
  resolve(FIXTURES, "xas2/conformance.xas"),
  resolve(FIXTURES, "track/drums.xas"),
  resolve(MUSIC, "Jonquilla/ES_jonquilla.xas"),
  resolve(MUSIC, "Anubis/Anubis.xas"),
].filter((f) => existsSync(f));

function watchErrors(page: Page): string[] {
  const errors: string[] = [];
  page.on("pageerror", (e) => errors.push(String(e)));
  page.on("console", (m) => {
    if (m.type() === "error" || /GL_INVALID|WebGL: INVALID|CONTEXT_LOST/i.test(m.text())) errors.push(m.text());
  });
  return errors;
}

for (const file of FILES) {
  const name = file.split(/[\\/]/).pop()!;
  test(`every page of ${name} draws`, async ({ page, browserName }) => {
    const errors = watchErrors(page);
    await page.setViewportSize({ width: 1500, height: 950 });
    await page.goto("./");
    await page.waitForFunction(() => window.__viewer !== undefined);
    await page.locator("input[type=file]").setInputFiles(file);
    await page.waitForFunction(() => window.__viewer!.pages().length > 0, null, { timeout: 30_000 });
    const pages = await page.evaluate(() => window.__viewer!.pages());
    expect(pages[0]).toBe("Overview");
    const shots = process.env.SHOTS;
    if (shots) mkdirSync(shots, { recursive: true });
    const built: string[] = [];
    for (const p of pages) {
      await page.evaluate((p) => window.__viewer!.show(p), p);
      built.push(`${p} ${(await page.evaluate(() => window.__viewer!.buildMs())).toFixed(1)}`);
      expect(await page.evaluate(() => window.__viewer!.page())).toBe(p);
      expect(await page.evaluate(() => window.__viewer!.glError()), `${p}: WebGL error`).toBe(0);
      if (shots) await page.screenshot({ path: resolve(shots, `${browserName}-${name}-${p.replace(/[^\w-]+/g, "_")}.png`) });
      // zoomed in on the middle
      const n = await page.evaluate(() => {
        const n = window.__viewer!.frames();
        const [t0, t1] = window.__viewer!.range();
        const mid = (t0 + t1) / 2;
        window.__viewer!.setRange(mid - 2, mid + 2);
        return n;
      });
      await page.waitForFunction((n) => window.__viewer!.frames() > n, n);
      expect(await page.evaluate(() => window.__viewer!.glError()), `${p} zoomed: WebGL error`).toBe(0);
      if (shots) await page.screenshot({ path: resolve(shots, `${browserName}-${name}-${p.replace(/[^\w-]+/g, "_")}-zoomed.png`) });
      await page.keyboard.press("Control+0");
    }
    if (process.env.TIMES) console.log(`${browserName} ${name}, ms to build each page the first time: ${built.join(", ")}`);
    expect(errors).toEqual([]);
  });
}

test("wheel zooms about the pointer and a click selects", async ({ page }) => {
  const errors = watchErrors(page);
  await page.setViewportSize({ width: 1500, height: 950 });
  await page.goto("./");
  await page.waitForFunction(() => window.__viewer !== undefined);
  await page.locator("input[type=file]").setInputFiles(resolve(FIXTURES, "xas2/conformance.xas"));
  await page.waitForFunction(() => window.__viewer!.pages().length > 0);
  const lanes = page.locator(".lanes");
  const box = (await lanes.boundingBox())!;
  const before = await page.evaluate(() => window.__viewer!.range());
  await page.mouse.move(box.x + 104 + (box.width - 104) / 4, box.y + 40);
  await page.mouse.wheel(0, -100);
  await page.waitForFunction((w) => {
    const [t0, t1] = window.__viewer!.range();
    return t1 - t0 < w;
  }, before[1] - before[0]);
  const after = await page.evaluate(() => window.__viewer!.range());
  expect(after[1] - after[0]).toBeCloseTo((before[1] - before[0]) * 0.75, 5);
  // the sections row of the structure lane: a segment
  const caption = (await page.locator(".caption", { hasText: /^structure/ }).boundingBox())!;
  await page.mouse.click(box.x + 104 + (box.width - 104) / 8, caption.y + 17 + 10);
  await expect(page.locator(".side .selection tr").first()).toBeVisible();
  expect(await page.locator(".side .selection").innerText()).toContain("structure.sections");
  expect(errors).toEqual([]);
});
