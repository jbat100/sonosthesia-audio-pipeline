// The conformance file as a model, read once for the tests that need it.
import { statSync } from "node:fs";
import { resolve } from "node:path";
import { XasModel } from "../../src/model/signals";
import { readXas } from "../../src/xas/reader";
import { FIXTURES, fixtureBytes } from "./fixtures";

let cached: XasModel | undefined;

export function conformanceModel(): XasModel {
  if (!cached) {
    const path = "xas2/conformance.xas";
    const bytes = fixtureBytes(path);
    cached = new XasModel(readXas(bytes), "conformance.xas", statSync(resolve(FIXTURES, path)).size);
  }
  return cached;
}
