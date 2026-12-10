// W3: the rows of window.md, sections 7 (input) and 8 (settings), checked in
// a browser, on the conformance file. Rows that need the audio (Space, the
// volume, the output device, the latency offset, follow while playing) are
// W4's; dropping files is W6's; Ctrl+E is W7's.
import { mkdtempSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { test, expect, type Page } from "@playwright/test";
import { FIXTURES } from "./files";

const CONFORMANCE = resolve(FIXTURES, "xas2/conformance.xas");

async function openFile(page: Page, file = CONFORMANCE): Promise<void> {
  await page.locator("input[type=file]").setInputFiles(file);
  await page.waitForFunction(() => window.__viewer!.pages().length > 0, null, { timeout: 30_000 });
}

async function start(page: Page): Promise<string[]> {
  const errors: string[] = [];
  page.on("pageerror", (e) => errors.push(String(e)));
  page.on("console", (m) => {
    if (m.type() === "error" || /GL_INVALID|WebGL: INVALID/i.test(m.text())) errors.push(m.text());
  });
  await page.setViewportSize({ width: 1500, height: 950 });
  await page.goto("./");
  await page.evaluate(() => localStorage.clear());
  await page.reload();
  await page.waitForFunction(() => window.__viewer !== undefined);
  await openFile(page);
  return errors;
}

const v = <T>(page: Page, f: () => T) => page.evaluate(f);
const range = (page: Page) => v(page, () => window.__viewer!.range());
const playhead = (page: Page) => v(page, () => window.__viewer!.playhead());

/** The plot of the lanes: its left, right, and the top of the lanes. */
async function plot(page: Page) {
  const lanes = (await page.locator(".lanes").boundingBox())!;
  const left = lanes.x + 104;
  const right = lanes.x + (await page.locator(".lanes").evaluate((e) => e.clientWidth));
  return { left, right, top: lanes.y, width: right - left, xOf: async (t: number) => {
    const [t0, t1] = await range(page);
    return left + ((t - t0) / (t1 - t0)) * (right - left);
  } };
}

/** The middle of the plot of the lane whose caption starts with `title`. */
async function laneY(page: Page, title: RegExp): Promise<number> {
  const caption = (await page.locator(".caption", { hasText: title }).first().boundingBox())!;
  return caption.y + 17 + 20;
}

test.describe("window.md, section 7: input", () => {
  test("wheel, horizontal scroll and drag in a lane", async ({ page }) => {
    const errors = await start(page);
    const p = await plot(page);
    const y = await laneY(page, /^loudness/);
    const [a0, a1] = await range(page);
    // wheel: zoom about the pointer
    const tAt = a0 + 0.25 * (a1 - a0);
    await page.mouse.move(p.left + 0.25 * p.width, y);
    await page.mouse.wheel(0, -100);
    await expect.poll(async () => (await range(page))[1] - (await range(page))[0]).toBeCloseTo((a1 - a0) * 0.75, 5);
    const [b0, b1] = await range(page);
    expect((tAt - b0) / (b1 - b0)).toBeCloseTo(0.25, 2);
    // horizontal scroll: pan
    await page.mouse.wheel(100, 0);
    await expect.poll(async () => (await range(page))[0]).toBeGreaterThan(b0);
    const [c0, c1] = await range(page);
    expect(c1 - c0).toBeCloseTo(b1 - b0, 6);
    // drag: pan the other way, by the width dragged
    await page.mouse.move(p.left + 400, y);
    await page.mouse.down();
    await page.mouse.move(p.left + 300, y, { steps: 5 });
    await page.mouse.up();
    const [d0] = await range(page);
    expect(d0 - c0).toBeCloseTo((100 / p.width) * (c1 - c0), 2);
    expect(errors).toEqual([]);
  });

  test("a click in the ruler or the navigator seeks; the playhead can be dragged", async ({ page }) => {
    const errors = await start(page);
    const p = await plot(page);
    const ruler = (await page.locator(".ruler").boundingBox())!;
    const [t0, t1] = await range(page);
    await page.mouse.click(p.left + 0.5 * p.width, ruler.y + 20);
    expect(await playhead(page)).toBeCloseTo(t0 + 0.5 * (t1 - t0), 1);
    // the navigator: outside the frame once zoomed in
    await v(page, () => window.__viewer!.setRange(1, 5));
    const nav = (await page.locator(".navigator").boundingBox())!;
    const duration = 41.5; // the conformance file
    const navX = (t: number) => p.left + ((t + 0.02 * duration) / (1.04 * duration)) * p.width;
    await page.mouse.click(navX(30), nav.y + 60);
    expect(await playhead(page)).toBeCloseTo(30, 0);
    // drag the playhead in a lane: scrub
    await v(page, () => window.__viewer!.setRange(20, 40));
    const y = await laneY(page, /^loudness/);
    const x = await p.xOf(30);
    await page.mouse.move(x, y);
    await page.mouse.down();
    await page.mouse.move(x + 100, y, { steps: 4 });
    await page.mouse.up();
    expect(await playhead(page)).toBeCloseTo(30 + (100 / p.width) * 20, 1);
    expect(await range(page)).toEqual([20, 40]);
    expect(errors).toEqual([]);
  });

  test("a click in a lane selects; the Cursor panel follows the pointer", async ({ page }) => {
    const errors = await start(page);
    const p = await plot(page);
    const y = await laneY(page, /^structure/);
    await page.mouse.move(p.left + 100, y);
    await expect(page.locator(".side .cursor")).toContainText(" s");
    await expect(page.locator(".side .cursor")).toContainText("structure.sections");
    await page.mouse.click(p.left + 100, y - 10);
    await expect(page.locator(".side .selection")).toContainText("structure.sections");
    await expect(page.locator(".side .selection")).toContainText("record");
    expect(errors).toEqual([]);
  });

  test("the frame of the navigator moves the view, an edge zooms it", async ({ page }) => {
    const errors = await start(page);
    const p = await plot(page);
    const nav = (await page.locator(".navigator").boundingBox())!;
    const duration = 41.5;
    const navX = (t: number) => p.left + ((t + 0.02 * duration) / (1.04 * duration)) * p.width;
    await v(page, () => window.__viewer!.setRange(10, 20));
    await page.mouse.move(navX(15), nav.y + 50);
    await page.mouse.down();
    await page.mouse.move(navX(20), nav.y + 50, { steps: 5 });
    await page.mouse.up();
    const [a0, a1] = await range(page);
    expect(a0).toBeCloseTo(15, 0);
    expect(a1 - a0).toBeCloseTo(10, 6);
    // the right edge
    await page.mouse.move(navX(a1), nav.y + 50);
    await page.mouse.down();
    await page.mouse.move(navX(a1 + 5), nav.y + 50, { steps: 5 });
    await page.mouse.up();
    const [b0, b1] = await range(page);
    expect(b0).toBeCloseTo(a0, 6);
    expect(b1).toBeCloseTo(a1 + 5, 0);
    expect(errors).toEqual([]);
  });

  test("keys: Home, Left and Right, N, B, F, Ctrl+0, Ctrl+= and Ctrl+-", async ({ page }) => {
    const errors = await start(page);
    const p = await plot(page);
    // Left and Right over a lane: its records
    const y = await laneY(page, /^structure/);
    await page.mouse.move(p.left + 50, y);
    const records = await v(page, () => window.__viewer!.records());
    expect(records.length).toBeGreaterThan(2);
    await page.keyboard.press("ArrowRight");
    const first = records.find((t) => t > 0.0001)!;
    expect(await playhead(page)).toBeCloseTo(first, 9);
    await page.keyboard.press("ArrowRight");
    expect(await playhead(page)).toBeCloseTo(records.find((t) => t > first + 0.0001)!, 9);
    await page.keyboard.press("ArrowLeft");
    expect(await playhead(page)).toBeCloseTo(first, 9);
    // over no lane: the bar lines
    await page.mouse.move(5, 5);
    const bars = await v(page, () => window.__viewer!.bars());
    await page.keyboard.press("ArrowRight");
    expect(await playhead(page)).toBeCloseTo(bars.find((t) => t > first + 0.0001)!, 9);
    await page.keyboard.press("Home");
    expect(await playhead(page)).toBe(0);
    // N, B, F
    const s0 = await v(page, () => window.__viewer!.settings());
    await page.keyboard.press("n");
    await page.keyboard.press("b");
    await page.keyboard.press("f");
    const s1 = await v(page, () => window.__viewer!.settings());
    expect([s1.normalised, s1.grid, s1.follow]).toEqual([!s0.normalised, !s0.grid, "page"]);
    await expect(page.locator(".transport")).toContainText("Follow: page");
    await page.keyboard.press("f");
    await page.keyboard.press("f");
    expect((await v(page, () => window.__viewer!.settings())).follow).toBe("off");
    // zoom keys: about the playhead when on view, else the middle
    await v(page, () => window.__viewer!.setRange(10, 30));
    await page.keyboard.press("Control+Equal");
    let [a0, a1] = await range(page);
    expect(a1 - a0).toBeCloseTo(10, 6);
    expect((a0 + a1) / 2).toBeCloseTo(20, 6); // the playhead (0) is not on view: the middle
    await page.keyboard.press("Control+Minus");
    [a0, a1] = await range(page);
    expect(a1 - a0).toBeCloseTo(20, 6);
    await page.keyboard.press("Control+Digit0");
    expect(await range(page)).toEqual([0, 41.5]);
    expect(errors).toEqual([]);
  });

  test("F1 shows the keys and mouse with the version; Ctrl+O opens; F5 reloads keeping the view", async ({ page }) => {
    const errors = await start(page);
    await page.keyboard.press("F1");
    await expect(page.locator("dialog.help")).toBeVisible();
    await expect(page.locator("dialog.help")).toContainText("version");
    await expect(page.locator("dialog.help")).toContainText("Ctrl+Shift+E");
    await page.keyboard.press("F1");
    await expect(page.locator("dialog.help")).toBeHidden();
    // Ctrl+O: the picker of handles where the browser has one (W6), else the file input
    const picker = await v(page, () => {
      const w = window as unknown as { showOpenFilePicker?: unknown; picked?: boolean };
      if (typeof w.showOpenFilePicker !== "function") return false;
      w.showOpenFilePicker = () => {
        w.picked = true;
        return Promise.reject(new DOMException("cancelled", "AbortError"));
      };
      return true;
    });
    const chooser = picker ? null : page.waitForEvent("filechooser");
    await page.keyboard.press("Control+o");
    if (chooser) await chooser;
    else await page.waitForFunction(() => (window as unknown as { picked?: boolean }).picked === true);
    // F5: the page, the range and the playhead stay
    await v(page, () => window.__viewer!.show("Structure"));
    await v(page, () => window.__viewer!.setRange(5, 15));
    await page.keyboard.press("Home");
    const frames = await v(page, () => window.__viewer!.frames());
    await page.keyboard.press("F5");
    await page.waitForFunction((n) => window.__viewer!.frames() > n, frames);
    expect(await v(page, () => window.__viewer!.page())).toBe("Structure");
    expect(await range(page)).toEqual([5, 15]);
    expect(errors).toEqual([]);
  });
});

test.describe("window.md, section 8: settings", () => {
  test("kept between runs; the page and the range are not", async ({ page }) => {
    const errors = await start(page);
    await page.keyboard.press("n");
    await page.keyboard.press("b");
    await page.keyboard.press("f");
    await page.keyboard.press("f");
    // the boundary between the page list and the page
    const split = (await page.locator(".left-split").boundingBox())!;
    await page.mouse.move(split.x + 2, split.y + 100);
    await page.mouse.down();
    await page.mouse.move(split.x + 42, split.y + 100, { steps: 4 });
    await page.mouse.up();
    await v(page, () => window.__viewer!.show("Structure"));
    await page.reload();
    await page.waitForFunction(() => window.__viewer !== undefined);
    await openFile(page);
    const s = await v(page, () => window.__viewer!.settings());
    expect([s.normalised, s.grid, s.follow, s.notesOverSpectrogram]).toEqual([true, true, "centred", true]);
    expect(s.pageList).toBeCloseTo(160, -1);
    expect(await v(page, () => window.__viewer!.page())).toBe("Overview");
    expect(await range(page)).toEqual([0, 41.5]);
    expect(errors).toEqual([]);
  });

  test("defaults", async ({ page }) => {
    await start(page);
    const s = await v(page, () => window.__viewer!.settings());
    expect(s).toMatchObject({ volume: 1, latencyMs: 0, device: "", follow: "off", normalised: false, grid: false, notesOverSpectrogram: true });
  });
});

test.describe("the other parts of window.md, section 1", () => {
  test("title, transport, Now, header, tree, summary and banner", async ({ page }) => {
    const errors = await start(page);
    expect(await page.title()).toBe("conformance – Sonosthesia Audio Viewer");
    await expect(page.locator(".transport .position")).toHaveText("00:00.000");
    await expect(page.locator(".transport .tempo")).toContainText("/min");
    await expect(page.locator(".side .now")).toContainText("section");
    // the banner: the note of the pairing, the audio not being beside (W4)
    await expect(page.locator(".banner")).toHaveText(/^⚠ The audio \S+ is not beside the XAS file\. Open it to hear the track and see its waveform\.$/);
    // the summary: four tabs; the checksums are checked, the audio is not loaded
    await page.locator(".summary .tab", { hasText: "Checks" }).click();
    await expect(page.locator(".summary .checks")).toContainText("checksums");
    await expect(page.locator(".summary .checks")).toContainText("audio");
    await page.locator(".summary .tab", { hasText: "Streams" }).click();
    await expect(page.locator(".summary .streams")).toContainText("KiB");
    // the header: a height for the markers of a lane with "choice"
    await v(page, () => window.__viewer!.show("Onsets"));
    await expect(page.locator(".page-header")).toBeVisible();
    await page.locator(".page-header select.height").first().selectOption("none");
    await v(page, () => window.__viewer!.show("Drums"));
    await v(page, () => window.__viewer!.show("Onsets"));
    await expect(page.locator(".page-header select.height").first()).toHaveValue("none");
    // the tree of All: a tick draws a lane
    await v(page, () => window.__viewer!.show("All"));
    expect(await v(page, () => window.__viewer!.lanes())).toBe(0);
    await page.locator(".tree label.node", { hasText: "structure.sections" }).first().locator("input").check();
    await expect.poll(() => v(page, () => window.__viewer!.laneKeys())).toEqual(["All/structure.sections"]);
    expect(errors).toEqual([]);
  });

  test("a file the reader refuses is reported in the banner and the summary", async ({ page }) => {
    await start(page);
    const dir = mkdtempSync(join(tmpdir(), "xas-"));
    const bad = join(dir, "broken.xas");
    writeFileSync(bad, Buffer.from("not an xas file at all, not even close"));
    await page.locator("input[type=file]").setInputFiles(bad);
    await expect(page.locator(".banner")).toBeVisible();
    await expect(page.locator(".banner")).toContainText("broken.xas: ");
  });
});
