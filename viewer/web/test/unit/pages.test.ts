import { describe, expect, it } from "vitest";
import {
  buildPages,
  freshState,
  globToRegExp,
  markerRows,
  rendererFor,
  streamTree,
  type Page,
} from "../../src/model/pages";
import type { XasModel } from "../../src/model/signals";
import { fixtureJson } from "./fixtures";
import { conformanceModel } from "./model";

interface Expected {
  stems: string[];
  signals: { name: string; kind: string; stream: string; badge: string; renderer: string }[];
  tree: [string, string[]][];
  default: unknown[];
  tickedStreams: string[];
  ticked: unknown[];
  withoutXas: unknown[];
}

const expected = fixtureJson<Expected>("viewer/pages.json");

/** The pages as the fixture writes them. */
function asFixture(model: XasModel, pages: Page[]): unknown[] {
  return pages.map((p) => ({
    name: p.name, stems: p.stems, stem: p.stem, summary: p.summary, tree: p.tree, notes: p.notes,
    lanes: p.lanes.map((l) => ({
      key: l.key, title: l.title, height: l.height, kind: l.kind, options: l.options,
      layers: l.layers.map((y) => {
        const entry: Record<string, unknown> = { renderer: y.renderer, signal: y.signal, options: y.options };
        if (y.signal && y.renderer === "markers") entry.rows = markerRows(model.get(y.signal)!, y.options);
        return entry;
      }),
    })),
  }));
}

describe("C3 signals", () => {
  const model = conformanceModel();
  it("lists the signals in order with kind, stream, badge and renderer", () => {
    expect(model.list.map((s) => ({
      name: s.name, kind: s.kind, stream: s.stream, badge: s.badge, renderer: rendererFor(s),
    }))).toEqual(expected.signals);
  });
  it("has the stems", () => expect(model.stems).toEqual(expected.stems));
  it("has the tree", () => expect(streamTree(model)).toEqual(expected.tree));
});

describe("C4 pages", () => {
  const model = conformanceModel();
  it("resolves the default pages", () => {
    const got = asFixture(model, buildPages(model, freshState())) as { name: string }[];
    const want = expected.default as { name: string }[];
    expect(got.map((p) => p.name)).toEqual(want.map((p) => p.name));
    got.forEach((p, i) => expect(p, p.name).toEqual(want[i]));
  });
  it("resolves the All page with streams ticked, one of them absent", () => {
    const state = { ...freshState(), ticked: [...expected.tickedStreams] };
    const all = asFixture(model, buildPages(model, state)).filter((p) => (p as Page).name === "All");
    expect(all).toEqual(expected.ticked);
    expect(state.ticked).not.toContain("no.such.stream");
  });
  it("resolves the pages without an XAS file", () => {
    const pages = buildPages(null, freshState()).map((p) => ({
      name: p.name, summary: p.summary,
      lanes: p.lanes.map((l) => ({
        key: l.key, title: l.title, height: l.height,
        layers: l.layers.map((y) => ({ renderer: y.renderer, signal: y.signal })),
      })),
    }));
    expect(pages).toEqual(expected.withoutXas);
  });
  it("keeps the stem chosen while it is offered", () => {
    const state = freshState();
    state.stems.Signal = "no-such-stem";
    const signal = buildPages(model, state).find((p) => p.name === "Signal")!;
    expect(signal.stem).toBe(signal.stems[0]);
    expect(state.stems.Signal).toBe(signal.stem);
  });
});

describe("shell patterns", () => {
  it("match as fnmatchcase does", () => {
    const m = (p: string, s: string) => globToRegExp(p).test(s);
    expect(m("*.active", "drums.kick.active")).toBe(true);
    expect(m("mix.band.*", "mix.band.low")).toBe(true);
    expect(m("Mix.*", "mix.loudness")).toBe(false);
    expect(m("a?c", "abc")).toBe(true);
    expect(m("[ab]x", "bx")).toBe(true);
    expect(m("[!ab]x", "cx")).toBe(true);
    expect(m("[!ab]x", "ax")).toBe(false);
    expect(m("a[", "a[")).toBe(true);
    expect(m("a(b)+", "a(b)+")).toBe(true);
  });
});
