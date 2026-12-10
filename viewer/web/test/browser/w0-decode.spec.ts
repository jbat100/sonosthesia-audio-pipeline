// W0: does the browser decode to the sample? C9 on fixtures/audio, measured,
// not yet required (W4 makes it a pass or fail). The table is written to
// test-results/w0-decode-<browser>.json and printed.
import { test, expect } from "@playwright/test";
import { mkdir, writeFile } from "node:fs/promises";
import { FIXTURES, serveFiles } from "./files";

test("W0 decoding of fixtures/audio", async ({ page, browserName }) => {
  await serveFiles(page, { fixtures: FIXTURES });
  await page.goto("./?probe");
  await page.waitForSelector("body[data-probe=ready]");
  const rows = (await page.evaluate(() => (window as unknown as { __probe: { decode(b: string): Promise<unknown[]> } }).__probe.decode("/__files/fixtures/audio"))) as Record<string, unknown>[];
  await mkdir("test-results", { recursive: true });
  await writeFile(`test-results/w0-decode-${browserName}.json`, JSON.stringify(rows, null, 1));
  for (const r of rows) {
    const d = r.decoded as { rate: number; length: number } | undefined;
    const e = r.expected as { length: number } | undefined;
    console.log(`${browserName} ${r.file}: ${r.error ?? `rate ${d!.rate}, length ${d!.length} (expected ${e!.length}), click offsets ${JSON.stringify(r.offsets)}, length ${r.lengthOk ? "ok" : "WRONG"}, clicks ${r.clicksOk ? "ok" : "WRONG"}`}`);
  }
  expect(rows.length).toBe(9);
});
