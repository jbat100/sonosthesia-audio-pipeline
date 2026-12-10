// W9: the static build runs from any folder of a host (PLAN.md, W9): the
// built folder is served here under a folder of a host that is not the
// root, and a file is opened, so that the page, its styles and the
// workers are all found by relative paths.
import { readFile } from "node:fs/promises";
import { resolve, sep } from "node:path";
import { test, expect } from "@playwright/test";
import { FIXTURES, REPO } from "./files";

const DIST = resolve(REPO, "viewer/web/dist");
const TYPES: Record<string, string> = { html: "text/html", js: "text/javascript", css: "text/css", map: "application/json", xas: "application/octet-stream" };

test("the built viewer runs from a folder of a host that is not its root", async ({ page }) => {
  const errors: string[] = [];
  page.on("pageerror", (e) => errors.push(String(e)));
  page.on("console", (m) => {
    if (m.type() === "error") errors.push(m.text());
  });
  const served: string[] = [];
  await page.route("http://viewer.test/**", async (route) => {
    const path = decodeURIComponent(new URL(route.request().url()).pathname);
    const [root, prefix] = path.startsWith("/some/deep/folder/") ? [DIST, "/some/deep/folder/"] : path.startsWith("/data/") ? [FIXTURES, "/data/"] : ["", ""];
    const file = root ? resolve(root, path.slice(prefix.length) || "index.html") : "";
    if (!root || !(file === root || file.startsWith(root + sep))) return route.fulfill({ status: 404 });
    try {
      const body = await readFile(file);
      served.push(path);
      return route.fulfill({ status: 200, body, contentType: TYPES[file.split(".").pop() ?? ""] ?? "application/octet-stream" });
    } catch {
      return route.fulfill({ status: 404, body: path });
    }
  });
  await page.goto("http://viewer.test/some/deep/folder/");
  await page.waitForFunction(() => window.__viewer !== undefined);
  await page.evaluate(async () => {
    const bytes = await (await fetch("/data/xas2/conformance.xas")).blob();
    await window.__viewer!.bench.openFiles([new File([bytes], "conformance.xas")]);
  });
  await expect.poll(() => page.evaluate(() => window.__viewer!.pages().length)).toBeGreaterThan(1);
  expect(served.some((p) => /^\/some\/deep\/folder\/assets\/index-.*\.css$/.test(p))).toBe(true);
  expect(errors).toEqual([]);
});
