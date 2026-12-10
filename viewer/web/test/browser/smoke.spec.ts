// The bench page draws the synthetic track without a WebGL error.
import { test, expect } from "@playwright/test";
import type { BenchResult } from "../../src/bench/bench";

test("bench page draws a synthetic track", async ({ page }) => {
  const errors: string[] = [];
  page.on("pageerror", (e) => errors.push(String(e)));
  page.on("console", (m) => {
    // Errors, and WebGL errors reported as warnings; not a driver's notes on performance.
    if (m.type() === "error" || /GL_INVALID|WebGL: INVALID|CONTEXT_LOST/i.test(m.text())) errors.push(m.text());
  });
  await page.setViewportSize({ width: 1500, height: 950 });
  await page.goto("./?bench&synthetic=1");
  await page.waitForFunction(() => window.__benchResult || window.__benchError, null, { timeout: 90_000 });
  const err = await page.evaluate(() => window.__benchError);
  expect(err ?? "").toBe("");
  const r = (await page.evaluate(() => window.__benchResult!)) as BenchResult;
  expect(r.modes.play.frames).toBeGreaterThan(10);
  expect(errors).toEqual([]);
});
