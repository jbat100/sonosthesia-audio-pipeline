// Paths to the shared fixtures, read in place: nothing is copied from there.
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { dirname, resolve } from "node:path";

const here = dirname(fileURLToPath(import.meta.url));
export const FIXTURES = resolve(here, "../../../../fixtures");

export function fixtureBytes(path: string): Uint8Array {
  return new Uint8Array(readFileSync(resolve(FIXTURES, path)));
}

export function fixtureJson<T = unknown>(path: string): T {
  return JSON.parse(readFileSync(resolve(FIXTURES, path), "utf8")) as T;
}
