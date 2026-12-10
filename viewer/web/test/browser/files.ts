// Hands files of the disk to the page: a request for /__files/<root>/<path>
// is answered from the disk by the test, so nothing is fetched from the
// network and nothing is copied into the build.
import { readFile } from "node:fs/promises";
import { fileURLToPath } from "node:url";
import { dirname, resolve, sep } from "node:path";
import type { Page } from "@playwright/test";

const here = dirname(fileURLToPath(import.meta.url));
export const REPO = resolve(here, "../../../..");
export const FIXTURES = resolve(REPO, "fixtures");

const TYPES: Record<string, string> = { json: "application/json", xas: "application/octet-stream" };

/** Serves `roots[name]` at /__files/<name>/… */
export async function serveFiles(page: Page, roots: Record<string, string>): Promise<void> {
  await page.route("**/__files/**", async (route) => {
    const url = new URL(route.request().url());
    // the page's own address may name a file in its query (the bench mode)
    if (!url.pathname.startsWith("/__files/")) return route.fallback();
    const [, , name, ...rest] = decodeURIComponent(url.pathname).split("/");
    const root = roots[name];
    const path = root ? resolve(root, ...rest) : "";
    if (!root || !(path === root || path.startsWith(root + sep))) return route.fulfill({ status: 404 });
    try {
      const body = await readFile(path);
      const ext = path.split(".").pop() ?? "";
      return route.fulfill({ status: 200, body, contentType: TYPES[ext] ?? "application/octet-stream" });
    } catch {
      return route.fulfill({ status: 404 });
    }
  });
}
