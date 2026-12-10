// W7: the export panel, writing and saving a subset (export.md, sections 4
// and 5). The browser's save dialog cannot be driven, so where there is one
// it is replaced by a function giving a handle of the origin's private file
// system; elsewhere the subset is a download. The bytes written are tested
// in test/unit/subset.test.ts.
import { existsSync, readFileSync } from "node:fs";
import { resolve } from "node:path";
import { test, expect, type Page } from "@playwright/test";
import { FIXTURES } from "./files";

const CONFORMANCE = resolve(FIXTURES, "xas2/conformance.xas");
const MUSIC = resolve(FIXTURES, "../../music");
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
    const root = await navigator.storage.getDirectory();
    for await (const name of root.keys()) await root.removeEntry(name, { recursive: true });
  });
  await page.reload();
  await page.waitForFunction(() => window.__viewer !== undefined);
  return errors;
}

/** Opens a file through a handle of the private file system, as the picker would. */
async function openAsHandle(page: Page, name: string, data: string): Promise<void> {
  await page.evaluate(
    async ([name, data]) => {
      const root = await navigator.storage.getDirectory();
      const h = await root.getFileHandle(name, { create: true });
      const w = await h.createWritable();
      await w.write(Uint8Array.from(atob(data), (c) => c.charCodeAt(0)));
      await w.close();
      await window.__viewer!.openHandles([h]);
    },
    [name, data],
  );
  await page.waitForFunction(() => window.__viewer!.pages().length > 0 && window.__viewer!.status()[0] !== "Loading…", null, { timeout: 60_000 });
}

/** The save dialog answers with a file of the private file system of that name. */
async function saveAs(page: Page, name: string): Promise<void> {
  await page.evaluate((name) => {
    const w = window as unknown as { showSaveFilePicker?: unknown };
    w.showSaveFilePicker = async () => (await navigator.storage.getDirectory()).getFileHandle(name, { create: true });
  }, name);
}

/** No save dialog and no open picker: downloads and the file input, as in Firefox. */
async function noPickers(page: Page): Promise<void> {
  await page.evaluate(() => {
    const w = window as unknown as Record<string, unknown>;
    delete w.showSaveFilePicker;
    delete w.showOpenFilePicker;
    w.showSaveFilePicker = undefined;
    w.showOpenFilePicker = undefined;
  });
}

/** Ticks a signal: its component line, else (an event stream) its stream line. */
async function tick(page: Page, name: string): Promise<void> {
  const named = { has: page.locator(".name", { hasText: new RegExp(`^${name.replace(/\./g, "\\.")}$`) }) };
  const component = page.locator(".export-tree .node.component", named);
  await ((await component.count()) ? component : page.locator(".export-tree .node.stream", named)).locator("input").click();
}

const status = (page: Page) => page.evaluate(() => window.__viewer!.status()[0]);

test.describe("W7: export", () => {
  test("the panel: ticks, musical time, the total, the notes; exported through the save dialog, then again", async ({ page, browserName }) => {
    test.skip(browserName !== "chromium", "the save dialog is Chrome's and Edge's");
    const errors = await start(page);
    await openAsHandle(page, "conformance.xas", b64(CONFORMANCE));
    await page.keyboard.press("Control+e");
    const panel = page.locator("dialog.export-dialog");
    await expect(panel).toBeVisible();
    await panel.locator("button", { hasText: /^None$/ }).click();
    // musical time stays, ticked and fixed
    await expect(panel.locator(".total")).toHaveText(/^10 of 60 signals, \d+ of \d+ KiB \(\d+\.\d%\)$/);
    const position = panel.locator(".export-tree .node", { has: page.locator(".name", { hasText: /^bar\.position$/ }) }).locator("input");
    await expect(position).toBeChecked();
    await expect(position).toBeDisabled();
    await tick(page, "mix.loudness");
    await tick(page, "baked.crest");
    await expect(panel.locator(".total")).toHaveText(/^12 of 60 signals, /);
    const notes = await page.evaluate(() => window.__viewer!.exportNotes());
    expect(notes).toContain("⚠ baked.crest is kept without mix.peak, which it was made from.");
    expect(notes).toContain("⚠ mix.peak is not kept: a viewer cannot check that the audio lines up with this file.");
    // unticking musical time gives the choice back
    await panel.locator(".musical input").click();
    await expect(position).toBeEnabled();
    await expect(position).not.toBeChecked();
    await expect(panel.locator(".total")).toHaveText(/^2 of 60 signals, /);
    expect(await page.evaluate(() => window.__viewer!.exportNotes())).toContain(
      "⚠ Not kept: bar.position, beat.position, pulse.position, phrase.position, section.position. A reader cannot use durations in those units.",
    );
    // the filter
    await panel.locator(".filter").fill("*.position");
    await expect(panel.locator(".export-tree .node:visible .name")).toHaveText([
      "metre.position", "bar.position", "beat.position", "pulse.position", "structure.position", "phrase.position", "section.position", "timbre.position", "timbre.position",
    ]);
    await panel.locator(".filter").fill("");

    // the source itself is refused
    await saveAs(page, "conformance.xas");
    await panel.locator("button", { hasText: "Export…" }).click();
    await expect.poll(() => status(page)).toBe("The export would overwrite the file on view. Choose another name.");

    await saveAs(page, "out.subset.xas");
    await panel.locator("button", { hasText: "Export…" }).click();
    await expect.poll(() => status(page)).toMatch(/^Exported out\.subset\.xas: 2 signals, \d+ KiB \(\d+\.\d% of conformance\.xas\)$/);
    await expect(panel).toBeHidden();
    const size = () => page.evaluate(async () => (await (await (await navigator.storage.getDirectory()).getFileHandle("out.subset.xas")).getFile()).size);
    const first = await size();
    expect(first).toBeGreaterThan(1000);

    // Export again: the same selection and target, without the panel
    await page.evaluate(async () => {
      const w = await (await (await navigator.storage.getDirectory()).getFileHandle("out.subset.xas")).createWritable();
      await w.write(new Uint8Array(10));
      await w.close();
    });
    await page.keyboard.press("Control+Shift+E");
    await expect.poll(size).toBe(first);
    await expect(panel).toBeHidden();

    // the subset opens like any file, and says what it is
    await page.evaluate(async () => window.__viewer!.openHandles([await (await navigator.storage.getDirectory()).getFileHandle("out.subset.xas")]));
    await page.waitForFunction(() => window.__viewer!.xas().name === "out.subset.xas");
    await expect(page.locator(".summary")).toContainText("2 of 60 signals of conformance.xas");
    expect(await page.evaluate(() => window.__viewer!.banner())).toEqual([expect.stringMatching(/is not beside the XAS file/)]);
    expect(errors).toEqual([]);
  });

  test("without a save dialog: the subset and the selection are downloads; a selection file is loaded", async ({ page }) => {
    const errors = await start(page);
    await page.locator("input[type=file]").setInputFiles(CONFORMANCE);
    await page.waitForFunction(() => window.__viewer!.pages().length > 0);
    await noPickers(page);
    await page.keyboard.press("Control+e");
    const panel = page.locator("dialog.export-dialog");
    await panel.locator("button", { hasText: /^None$/ }).click();
    await tick(page, "bass.notes");

    const saved = page.waitForEvent("download");
    await panel.locator("button", { hasText: "Save the selection…" }).click();
    const selection = await saved;
    expect(selection.suggestedFilename()).toBe("conformance.xsel.json");
    expect(JSON.parse(readFileSync(await selection.path(), "utf8"))).toEqual({
      format: "sonosthesia-xas-selection", version: 1, keep: ["bass.notes"], musicalTime: true,
    });

    const download = page.waitForEvent("download");
    await panel.locator("button", { hasText: "Export…" }).click();
    const d = await download;
    expect(d.suggestedFilename()).toBe("conformance.subset.xas");
    const bytes = readFileSync(await d.path());
    expect(bytes.subarray(0, 4).toString("ascii")).toBe("XAS2");
    await expect.poll(() => status(page)).toMatch(/^Exported conformance\.subset\.xas: 11 signals, /);

    // a selection file: its patterns resolved, those that match nothing noted
    await page.keyboard.press("Control+e");
    const load = async (text: string) => {
      const chooser = page.waitForEvent("filechooser");
      await panel.locator("button", { hasText: "Load a selection…" }).click();
      await (await chooser).setFiles({ name: "piece.xsel.json", mimeType: "application/json", buffer: Buffer.from(text) });
    };
    await load(JSON.stringify({ format: "sonosthesia-xas-selection", version: 1, keep: ["mix.*", "nothing.*"], musicalTime: false }));
    await expect(panel.locator(".total")).toHaveText(/^6 of 60 signals, /);
    expect(await page.evaluate(() => window.__viewer!.exportNotes())).toContain("⚠ nothing.* matches no signal of this file.");
    await load(JSON.stringify({ format: "sonosthesia-xas-selection", version: 2 }));
    await expect.poll(() => page.evaluate(() => window.__viewer!.exportNotes())).toContain("⚠ piece.xsel.json: this selection is version 2; this viewer reads version 1");
    expect(errors).toEqual([]);
  });

  test("P15: a subset of the reference track written within 1 s", async ({ page, browserName }) => {
    const xas = resolve(MUSIC, "Jonquilla/ES_jonquilla.xas");
    test.skip(!existsSync(xas), "the reference track is not beside this repository");
    test.setTimeout(120_000);
    const errors = await start(page);
    await openAsHandle(page, "ES_jonquilla.xas", b64(xas));
    if (browserName === "chromium") await saveAs(page, "ES_jonquilla.subset.xas");
    else await noPickers(page);
    const panel = page.locator("dialog.export-dialog");
    // components taken out of continuous streams: chunks written again frame by frame
    const times: string[] = [];
    let downloaded = "";
    for (const how of ["All", "some components"]) {
      await page.keyboard.press("Control+e");
      await panel.locator(".filter").fill("");
      await panel.locator("button", { hasText: /^None$/ }).click();
      if (how === "All") await panel.locator("button", { hasText: /^All$/ }).click();
      else {
        // three components of the first stream that has more
        const names = await page.evaluate(() => {
          const rows = Array.from(document.querySelectorAll(".export-tree .node"));
          for (let i = 0; i < rows.length; i++) {
            if (!rows[i].classList.contains("stream")) continue;
            const comps: string[] = [];
            for (let j = i + 1; j < rows.length && rows[j].classList.contains("component"); j++) comps.push(rows[j].querySelector(".name")!.textContent!);
            if (comps.length > 3) return comps.slice(0, 3);
          }
          return [];
        });
        expect(names.length).toBe(3);
        for (const n of names) await tick(page, n);
      }
      const download = browserName === "chromium" ? null : page.waitForEvent("download");
      const before = await page.evaluate(() => window.__viewer!.exportMs());
      await panel.locator("button", { hasText: "Export…" }).click();
      await page.waitForFunction((b) => window.__viewer!.exportMs() !== b, before, { timeout: 30_000 });
      if (download) downloaded = await (await download).path();
      const ms = await page.evaluate(() => window.__viewer!.exportMs());
      times.push(`${how} ${Math.round(ms)} ms`);
      expect(ms).toBeLessThan(1000);
    }
    if (process.env.TIMES) console.log(`${browserName} P15: ${times.join(", ")}; ${await status(page)}`);
    // the subset of a real file opens in this viewer, with the pages of what it holds
    if (browserName === "chromium") {
      await page.evaluate(async () => window.__viewer!.openHandles([await (await navigator.storage.getDirectory()).getFileHandle("ES_jonquilla.subset.xas")]));
    } else await page.locator("input[type=file]").setInputFiles({ name: "ES_jonquilla.subset.xas", mimeType: "application/octet-stream", buffer: readFileSync(downloaded) });
    await page.waitForFunction(() => window.__viewer!.xas().name === "ES_jonquilla.subset.xas" && window.__viewer!.pages().length > 0);
    await expect(page.locator(".summary")).toContainText(/13 of \d+ signals of ES_jonquilla\.xas/);
    expect(errors).toEqual([]);
  });
});
