// W6: files (data.md, sections 1, 2 and 5; window.md, section 9). The
// pickers are the browser's own and cannot be driven, so files and folders
// are handed over as handles of the origin's private file system, which
// behave as the picker's do: they can be read again, so the file is
// watched. A rewrite by `bake` is played by writing the file with its
// header blank, then whole, as the pipeline writes the header last.
import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { test, expect, type Page } from "@playwright/test";
import { FIXTURES } from "./files";

const XAS = resolve(FIXTURES, "track/drums.xas");
const MP3 = resolve(FIXTURES, "track/drums.mp3");
const CONFORMANCE = resolve(FIXTURES, "xas2/conformance.xas");
const b64 = (path: string) => readFileSync(path).toString("base64");

async function start(page: Page): Promise<string[]> {
  const errors: string[] = [];
  page.on("pageerror", (e) => errors.push(String(e)));
  page.on("console", (m) => {
    if (m.type() === "error") errors.push(m.text());
  });
  await page.setViewportSize({ width: 1500, height: 950 });
  await page.goto("./");
  await page.evaluate(async () => {
    localStorage.clear();
    await new Promise((r) => {
      const req = indexedDB.deleteDatabase("sonosthesia-xas-viewer");
      req.onsuccess = req.onerror = req.onblocked = r;
    });
    const root = await navigator.storage.getDirectory();
    for await (const name of root.keys()) await root.removeEntry(name, { recursive: true });
  });
  await page.reload();
  await page.waitForFunction(() => window.__viewer !== undefined);
  return errors;
}

/** Writes files to the private file system: path to base64. */
async function put(page: Page, files: Record<string, string>): Promise<void> {
  await page.evaluate(async (files) => {
    const root = await navigator.storage.getDirectory();
    for (const [path, data] of Object.entries(files)) {
      const parts = path.split("/");
      let dir = root;
      for (const p of parts.slice(0, -1)) dir = await dir.getDirectoryHandle(p, { create: true });
      const h = await dir.getFileHandle(parts[parts.length - 1], { create: true });
      const w = await h.createWritable();
      await w.write(Uint8Array.from(atob(data), (c) => c.charCodeAt(0)));
      await w.close();
    }
  }, files);
}

/** Opens a file of the private file system as the picker would, with `folder` granted. */
async function openHandle(page: Page, path: string, folder: string): Promise<void> {
  await page.evaluate(
    async ([path, folder]) => {
      const root = await navigator.storage.getDirectory();
      const walk = async (p: string) => {
        let dir = root;
        for (const part of p.split("/").filter(Boolean)) dir = await dir.getDirectoryHandle(part);
        return dir;
      };
      const parts = path.split("/");
      const dir = await walk(parts.slice(0, -1).join("/"));
      const file = await dir.getFileHandle(parts[parts.length - 1]);
      await window.__viewer!.openHandles([file], await walk(folder));
    },
    [path, folder],
  );
}

const audioReady = (page: Page) =>
  page.waitForFunction(() => {
    const a = window.__viewer!.audio();
    return !a.pending && (a.present || a.error !== "") && window.__viewer!.status()[0] !== "Loading…";
  }, null, { timeout: 30_000 });

const probe = <T>(page: Page, f: () => T) => page.evaluate(f);

/**
 * Rewrites a file as `bake` does: first with a blank header, which the
 * reader refuses, then whole. Returns the time from the file complete to
 * the new XAS side read, in ms.
 */
async function rewrite(page: Page, path: string, data: string): Promise<number> {
  return page.evaluate(
    async ([path, data]) => {
      const root = await navigator.storage.getDirectory();
      const parts = path.split("/");
      let dir = root;
      for (const p of parts.slice(0, -1)) dir = await dir.getDirectoryHandle(p);
      const h = await dir.getFileHandle(parts[parts.length - 1]);
      const bytes = Uint8Array.from(atob(data), (c) => c.charCodeAt(0));
      const reads = window.__viewer!.xas().reads;
      const blank = bytes.slice();
      blank.fill(0, 0, 64);
      let w = await h.createWritable();
      await w.write(blank);
      await w.close();
      await new Promise((r) => setTimeout(r, 600));
      w = await h.createWritable();
      await w.write(bytes);
      await w.close();
      const t0 = performance.now();
      while (window.__viewer!.xas().reads === reads) {
        if (performance.now() - t0 > 5000) return -1;
        await new Promise((r) => setTimeout(r, 5));
      }
      return performance.now() - t0;
    },
    [path, data],
  );
}

test.describe("W6: files", () => {
  test("files from the input are not watched, and the status bar says so", async ({ page }) => {
    const errors = await start(page);
    await page.locator("input[type=file]").setInputFiles([XAS, MP3]);
    await audioReady(page);
    expect(await probe(page, () => window.__viewer!.status())).toEqual(["this browser cannot watch the file", ""]);
    expect(await probe(page, () => window.__viewer!.xas().watched)).toBe(false);
    expect(errors).toEqual([]);
  });

  test("files dropped together are paired; one dropped alone is noted", async ({ page }) => {
    const errors = await start(page);
    const drop = async (files: [string, string][]) => {
      const dt = await page.evaluateHandle((files) => {
        const dt = new DataTransfer();
        for (const [name, data] of files) dt.items.add(new File([Uint8Array.from(atob(data), (c) => c.charCodeAt(0))], name));
        return dt;
      }, files);
      await page.dispatchEvent(".viewer", "dragover", { dataTransfer: dt });
      await page.dispatchEvent(".viewer", "drop", { dataTransfer: dt });
    };
    await drop([["drums.xas", b64(XAS)], ["drums.mp3", b64(MP3)]]);
    await page.waitForFunction(() => window.__viewer!.audio().present && window.__viewer!.audio().waveform, null, { timeout: 30_000 });
    expect(await probe(page, () => window.__viewer!.xas().name)).toBe("drums.xas");
    expect(await probe(page, () => window.__viewer!.banner())).toEqual([]);
    await drop([["conformance.xas", b64(CONFORMANCE)]]);
    await page.waitForFunction(() => window.__viewer!.xas().name === "conformance.xas");
    expect((await probe(page, () => window.__viewer!.banner())).join("\n")).toMatch(/is not beside the XAS file/);
    expect(errors).toEqual([]);
  });

  test("a folder granted: its tracks listed, a track paired in its own folder, the folder remembered", async ({ page }) => {
    const errors = await start(page);
    await put(page, { "music/conformance.xas": b64(CONFORMANCE), "music/drums/drums.xas": b64(XAS), "music/drums/drums.mp3": b64(MP3) });
    const labels = await page.evaluate(async () => {
      const root = await navigator.storage.getDirectory();
      return window.__viewer!.openFolder(await root.getDirectoryHandle("music"));
    });
    expect(labels).toEqual(["conformance", "drums/drums"]);
    await probe(page, () => window.__viewer!.chooseTrack("drums/drums"));
    await audioReady(page);
    expect(await probe(page, () => window.__viewer!.audio().present)).toBe(true);
    expect(await probe(page, () => window.__viewer!.banner())).toEqual([]);
    expect(await probe(page, () => window.__viewer!.xas().watched)).toBe(true);
    // the audio is looked for in the track's own folder, not the folder's top
    await probe(page, () => window.__viewer!.chooseTrack("conformance"));
    await page.waitForFunction(() => window.__viewer!.xas().name === "conformance.xas");
    expect((await probe(page, () => window.__viewer!.banner())).join("\n")).toMatch(/is not beside the XAS file/);

    // the next visit offers the folder again, from the File menu
    await page.reload();
    await page.waitForFunction(() => window.__viewer !== undefined);
    await page.locator(".menu-title", { hasText: "File" }).click();
    const item = page.locator(".menu-item", { hasText: "Tracks in music…" });
    await expect(item).toBeVisible();
    await item.click();
    await expect(page.locator("dialog.tracks-dialog")).toBeVisible();
    await expect(page.locator("dialog.tracks-dialog .track-label")).toHaveText(["conformance", "drums/drums"]);
    await page.locator("dialog.tracks-dialog .track", { hasText: "drums/drums" }).click();
    await audioReady(page);
    expect(await probe(page, () => window.__viewer!.banner())).toEqual([]);
    expect(errors).toEqual([]);
  });

  test("rewritten from the same audio: only the XAS side is replaced, playback goes on (P12)", async ({ page, browserName }) => {
    const errors = await start(page);
    await put(page, { "t/drums.xas": b64(XAS), "t/drums.mp3": b64(MP3) });
    await openHandle(page, "t/drums.xas", "t");
    await audioReady(page);
    expect(await probe(page, () => window.__viewer!.xas().watched)).toBe(true);
    await probe(page, () => window.__viewer!.show("Signal"));
    await probe(page, () => window.__viewer!.setRange(2, 4));
    await page.waitForFunction(() => window.__viewer!.audio().spectrogram, null, { timeout: 30_000 });
    // P12: 0.5 s, of which 0.3 s is the wait. Measured in PLAN.md, section 9;
    // here a guard with room for a loaded machine drawing in software
    const ms = await rewrite(page, "t/drums.xas", b64(XAS));
    expect(ms).toBeGreaterThan(0);
    expect(ms).toBeLessThan(1000);
    await page.waitForFunction(() => /^reloaded at \d\d:\d\d:\d\d$/.test(window.__viewer!.status()[1]));
    // again while playing: headless Chromium draws each frame in software on
    // the page's thread, which delays the watch; headed it takes as long as above
    await page.keyboard.press("Space");
    await page.waitForFunction(() => window.__viewer!.audio().playing);
    const playing = await rewrite(page, "t/drums.xas", b64(XAS));
    if (process.env.TIMES) console.log(`${browserName} P12: ${Math.round(ms)} ms, while playing ${Math.round(playing)} ms`);
    expect(playing).toBeGreaterThan(0);
    expect(playing).toBeLessThan(3000);
    const a = await probe(page, () => window.__viewer!.audio());
    expect([a.present, a.playing, a.waveform]).toEqual([true, true, true]);
    expect(await probe(page, () => window.__viewer!.page())).toBe("Signal");
    expect(await probe(page, () => window.__viewer!.range())).toEqual([2, 4]);
    await page.waitForFunction(() => window.__viewer!.checks().length === 5);
    expect((await probe(page, () => window.__viewer!.checks())).map((c) => c.ok)).toEqual([true, true, true, true, true]);
    await page.keyboard.press("Space");
    expect(errors).toEqual([]);
  });

  test("rewritten from other audio: everything is loaded again, keeping the page, the range and the playhead", async ({ page }) => {
    const errors = await start(page);
    await put(page, { "t/drums.xas": b64(XAS), "t/drums.mp3": b64(MP3) });
    await openHandle(page, "t/drums.xas", "t");
    await audioReady(page);
    await probe(page, () => window.__viewer!.show("Signal"));
    await probe(page, () => window.__viewer!.setRange(2, 4));
    const ms = await rewrite(page, "t/drums.xas", b64(CONFORMANCE));
    expect(ms).toBeGreaterThan(0);
    await audioReady(page);
    await page.waitForFunction(() => window.__viewer!.xas().size > 200_000 && window.__viewer!.audio().present);
    expect(await probe(page, () => window.__viewer!.page())).toBe("Signal");
    expect(await probe(page, () => window.__viewer!.range())).toEqual([2, 4]);
    expect(await probe(page, () => window.__viewer!.status()[1])).toMatch(/^reloaded at /);
    // another audio was analysed: the hash says so
    await page.waitForFunction(() => window.__viewer!.checks().length > 0);
    expect((await probe(page, () => window.__viewer!.checks()))[0].ok).toBe(false);
    expect(await probe(page, () => window.__viewer!.xas().watched)).toBe(true);
    expect(errors).toEqual([]);
  });

  test("a rewrite the reader keeps refusing: given up after 10 s, the track stays", async ({ page }) => {
    test.setTimeout(60_000);
    const errors = await start(page);
    await put(page, { "t/drums.xas": b64(XAS), "t/drums.mp3": b64(MP3) });
    await openHandle(page, "t/drums.xas", "t");
    await audioReady(page);
    await page.evaluate(async () => {
      const dir = await (await navigator.storage.getDirectory()).getDirectoryHandle("t");
      const w = await (await dir.getFileHandle("drums.xas")).createWritable();
      await w.write(new Uint8Array(1000));
      await w.close();
    });
    await page.waitForFunction(() => window.__viewer!.status()[0].startsWith("The file changed and could not be read again: "), null, { timeout: 15_000 });
    expect(await probe(page, () => window.__viewer!.xas().name)).toBe("drums.xas");
    expect(await probe(page, () => window.__viewer!.audio().present)).toBe(true);
    expect(errors).toEqual([]);
  });
});
