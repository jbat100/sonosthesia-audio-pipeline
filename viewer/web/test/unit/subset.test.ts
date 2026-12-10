// W7: a selection resolved and a subset written (export.md, sections 2 and
// 3). Until fixtures/export/ exists (C15), the writer is tested against our
// own reader, as conformance.md, section 3, says: every kept signal reads
// back with the values it had, every other is absent, every checksum is
// right, and the C1 cases of a kept signal answer as on the source.
import { describe, expect, it } from "vitest";
import {
  MUSICAL_TIME, parseSelection, resolve, selectionText, SelectionError, signalsOf, subsetSize, type Selection,
} from "../../src/model/selection";
import { Reader } from "../../src/xas/ops";
import { parseJson } from "../../src/xas/pyjson";
import { readXas, type XasFile } from "../../src/xas/reader";
import { writeSubset } from "../../src/xas/subset";
import { fixtureBytes, fixtureJson } from "./fixtures";

const SOURCE = fixtureBytes("xas2/conformance.xas");
const FILE = readXas(SOURCE);
const TOOL = { name: "test", version: "1" };
const sel = (s: Partial<Selection>): Selection => ({ musicalTime: true, ...s });

/** Every value of a signal, as the reader decodes it. */
function valuesOf(f: XasFile, name: string): unknown {
  for (const s of f.streams) {
    if (s.kind === "event" && s.descriptor.name === name) {
      return { start: Array.from(s.start), duration: Array.from(s.duration), channel: Array.from(s.channel), label: Array.from(s.label), attributes: s.attributes.map((a) => Array.from(a)) };
    }
    if (s.kind === "continuous") {
      const c = s.components.find((x) => x.descriptor.name === name);
      if (c) return { frames: s.frames, first: s.descriptor.firstTick, period: s.descriptor.periodTicks, values: Array.from(c.values), descriptor: c.descriptor };
    }
  }
  return undefined;
}

describe("a selection file (export.md, section 2.1)", () => {
  it("is read with its defaults", () => {
    expect(parseSelection("a.xsel.json", '{"format":"sonosthesia-xas-selection","version":1}')).toEqual({ musicalTime: true });
    const s = parseSelection("a", JSON.stringify({ format: "sonosthesia-xas-selection", version: 1, keep: ["x"], drop: [], musicalTime: false, note: "n", other: 1 }));
    expect(s).toEqual({ keep: ["x"], drop: [], musicalTime: false, note: "n" });
    expect(parseSelection("a", selectionText(s))).toEqual(s);
  });

  it("is refused with the messages of the specification", () => {
    const refusal = (text: string) => {
      try {
        parseSelection("piece.xsel.json", text);
      } catch (e) {
        expect(e).toBeInstanceOf(SelectionError);
        return (e as Error).message;
      }
      return "";
    };
    expect(refusal("{")).toBe("piece.xsel.json: not a selection file");
    expect(refusal('{"format":"other","version":1}')).toBe("piece.xsel.json: not a selection file");
    expect(refusal('{"format":"sonosthesia-xas-selection"}')).toBe("piece.xsel.json: not a selection file");
    expect(refusal('{"format":"sonosthesia-xas-selection","version":2}')).toBe(
      "piece.xsel.json: this selection is version 2; this viewer reads version 1",
    );
    expect(refusal('{"format":"sonosthesia-xas-selection","version":1,"keep":"x"}')).toBe("piece.xsel.json: not a selection file");
  });
});

describe("resolving (export.md, sections 2.2 to 2.4)", () => {
  const d = FILE.descriptor;

  it("keeps what matches keep, with musical time, less what matches drop, in the order of the file", () => {
    const r = resolve(d, sel({ keep: ["mix.loudness", "drums.*", "nothing.*"], drop: ["beat.*", "never"] }));
    const present = signalsOf(d).map((x) => x.name);
    const wanted = present.filter((n) => n === "mix.loudness" || n.startsWith("drums.") || (MUSICAL_TIME.includes(n) && !n.startsWith("beat.")));
    expect(r.kept).toEqual(wanted);
    expect(r.unmatched).toEqual(["nothing.*", "never"]);
    expect(r.notes[0]).toBe("nothing.* matches no signal of this file.");
    expect(r.notes[1]).toBe("never matches no signal of this file.");
    expect(r.notes).toContain("Not kept: beat.position. A reader cannot use durations in those units.");
    expect(r.notes).toContain("mix.peak is not kept: a viewer cannot check that the audio lines up with this file.");
  });

  it("keeps everything without keep; musicalTime false leaves the choice to keep", () => {
    expect(resolve(d, sel({})).kept).toEqual(signalsOf(d).map((x) => x.name));
    expect(resolve(d, sel({ keep: ["mix.peak"], musicalTime: false })).kept).toEqual(["mix.peak"]);
    expect(resolve(d, sel({ keep: [], musicalTime: false })).kept).toEqual([]);
  });

  it("names the sources of a baked signal kept without them, recipes within recipes included", () => {
    const r = resolve(d, sel({ keep: ["baked.crest", "baked.tension.ratio", "baked.loudness.trailing", "mix.loudness"], musicalTime: false }));
    expect(r.notes).toContain("baked.crest is kept without mix.peak, which it was made from.");
    expect(r.notes).toContain("baked.tension.ratio is kept without director.tension, mix.flatness, which it was made from.");
    expect(r.notes.some((n) => n.startsWith("baked.loudness.trailing"))).toBe(false);
  });

  it("knows the size before writing (section 3.4)", () => {
    for (const s of [sel({}), sel({ keep: ["mix.loudness", "bass.notes", "test.vector"] })]) {
      const r = resolve(d, s);
      const written = writeSubset(SOURCE, s, "conformance.xas", TOOL).bytes;
      const descriptorBytes = new DataView(written.buffer).getUint32(28, true);
      expect(subsetSize(r, FILE.index, descriptorBytes)).toBe(written.length);
    }
  });
});

describe("the subset written (export.md, section 3)", () => {
  const selection = sel({ keep: ["mix.loudness", "mix.spectrum", "harmony.key", "test.vector", "bass.notes", "structure.sections", "baked.crest"] });
  const out = writeSubset(SOURCE, selection, "conformance.xas", TOOL);
  const sub = readXas(out.bytes, { verify: true });

  it("opens with every checksum right, its ids kept with gaps", () => {
    expect(sub.header.fileSize).toBe(out.bytes.length);
    expect(sub.header.flags).toBe(3);
    expect(sub.header.ticksPerSecond).toBe(FILE.header.ticksPerSecond);
    expect(sub.header.durationTicks).toBe(FILE.header.durationTicks);
    const ids = sub.descriptor.streams.map((s) => s.id);
    expect(ids).toEqual(FILE.descriptor.streams.filter((s) => out.resolved.streams.some((p) => p.stream.id === s.id)).map((s) => s.id));
    expect(ids).not.toEqual(ids.map((_, i) => i));
  });

  it("holds each kept signal with the values it had, and no other", () => {
    for (const x of signalsOf(FILE.descriptor)) {
      if (out.resolved.kept.includes(x.name)) expect(valuesOf(sub, x.name), x.name).toEqual(valuesOf(FILE, x.name));
      else expect(valuesOf(sub, x.name), x.name).toBeUndefined();
    }
  });

  it("has the descriptor of the source with streams, baked and subset changed", () => {
    const src = parseJson(FILE.descriptorText) as Record<string, unknown>;
    const got = parseJson(sub.descriptorText) as Record<string, unknown>;
    for (const k of Object.keys(src)) {
      if (k !== "streams" && k !== "baked") expect(got[k], k).toEqual(src[k]);
    }
    expect(got.baked).toEqual(["baked.crest"]);
    const features = (got.streams as { name: string; frameSize: number; components: { name: string }[] }[]).find((s) => s.name === "mix.features")!;
    expect(features.components.map((c) => c.name)).toEqual(["mix.loudness", "mix.spectrum", "harmony.key"]);
    expect(features.frameSize).toBe(signalsOf(FILE.descriptor).filter((x) => ["mix.loudness", "mix.spectrum", "harmony.key"].includes(x.name)).reduce((n, x) => n + x.width, 0));
    expect(got.subset).toEqual({
      of: { file: "conformance.xas", fileSize: SOURCE.length, descriptorCrc32: FILE.header.descriptorCrc32.toString(16).padStart(8, "0"), streams: FILE.descriptor.streams.length, signals: 60 },
      kept: { streams: out.streams, signals: out.signals },
      selection: { keep: selection.keep, drop: [], musicalTime: true },
      tool: TOOL,
    });
  });

  it("answers the C1 cases of a kept signal as the source does", () => {
    type Case = { op: string; name: string; t?: number[]; ticks?: number[]; t0?: number; t1?: number; tick0?: number; tick1?: number; channel?: string; element?: number };
    const cases = fixtureJson<{ cases: Case[] }>("xas2/conformance.expected.json").cases.filter((c) => out.resolved.kept.includes(c.name));
    expect(cases.length).toBeGreaterThan(10);
    const a = new Reader(FILE);
    const b = new Reader(sub);
    const rate = a.rate;
    for (const c of cases) {
      const times = c.t ?? (c.ticks ?? []).map((k) => k / rate);
      const ask = (r: Reader) => {
        if (c.op === "sample") return times.map((t) => r.sample(c.name, t, c.element ?? 0));
        if (c.op === "normalised") return times.map((t) => r.normalised(c.name, t, c.element ?? 0));
        if (c.op === "events_in") return r.eventsIn(c.name, c.t0 ?? c.tick0! / rate, c.t1 ?? c.tick1! / rate, c.channel).map((x) => x.index);
        if (c.op === "segment_at") return times.map((t) => r.segmentAt(c.name, t, c.channel)?.index ?? -1);
        return null;
      };
      expect(ask(b), `${c.op} ${c.name}`).toEqual(ask(a));
    }
  });

  it("keeps the chunks of a whole stream byte for byte, and everything kept gives the source's chunks", () => {
    const all = writeSubset(SOURCE, sel({}), "conformance.xas", TOOL);
    const whole = readXas(all.bytes, { verify: true });
    const chunk = (f: Uint8Array, x: XasFile, id: number, k: number) => {
      const e = x.index.get(id)![k];
      return Array.from(f.subarray(e.chunkOffset, e.chunkOffset + e.storedSize));
    };
    for (const s of FILE.descriptor.streams) {
      const n = FILE.index.get(s.id)!.length;
      for (let k = 0; k < n; k++) expect(chunk(all.bytes, whole, s.id, k)).toEqual(chunk(SOURCE, FILE, s.id, k));
    }
    const src = parseJson(FILE.descriptorText) as Record<string, unknown>;
    const got = parseJson(whole.descriptorText) as Record<string, unknown>;
    delete got.subset;
    expect(got).toEqual(src);
  });

  it("a subset of a subset names the first file in `of`", () => {
    const again = writeSubset(out.bytes, sel({ keep: ["mix.loudness"] }), "conformance.subset.xas", TOOL);
    const d = parseJson(readXas(again.bytes, { verify: true }).descriptorText) as { subset: { of: { file: string; signals: number } } };
    expect(d.subset.of.file).toBe("conformance.xas");
    expect(d.subset.of.signals).toBe(60);
  });

  it("refuses a selection that keeps nothing", () => {
    expect(() => writeSubset(SOURCE, sel({ keep: [], musicalTime: false }), "c.xas", TOOL)).toThrow("Nothing is selected.");
  });

  it("writes the same bytes for the same source and selection", () => {
    expect(Array.from(writeSubset(SOURCE, selection, "conformance.xas", TOOL).bytes)).toEqual(Array.from(out.bytes));
  });
});
