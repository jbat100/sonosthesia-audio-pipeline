import { describe, expect, it } from "vitest";
import { crc32c } from "../../src/xas/crc32c";
import { Reader } from "../../src/xas/ops";
import { parseJson } from "../../src/xas/pyjson";
import { readXas, verifyChunks, XasError } from "../../src/xas/reader";
import { fixtureBytes, fixtureJson } from "./fixtures";

describe("CRC-32C", () => {
  it("has the check value of schemas/xas2.md, section 1", () => {
    expect(crc32c(new TextEncoder().encode("123456789"))).toBe(0xe3069283);
  });
  it("agrees between the fast path and byte by byte", () => {
    const b = new Uint8Array(1000).map((_, i) => (i * 131 + 7) & 0xff);
    let c = 0xffffffff;
    for (const x of b) {
      c ^= x;
      for (let k = 0; k < 8; k++) c = c & 1 ? (c >>> 1) ^ 0x82f63b78 : c >>> 1;
    }
    expect(crc32c(b)).toBe((c ^ 0xffffffff) >>> 0);
  });
});

describe("reader", () => {
  it("reads the conformance file with every checksum", () => {
    const bytes = fixtureBytes("xas2/conformance.xas");
    const file = readXas(bytes, { verify: true });
    expect(file.descriptor.streams.length).toBe(46);
    let signals = 0;
    for (const s of file.streams) signals += s.kind === "continuous" ? s.components.length : 1;
    expect(signals).toBe(60);
    expect(verifyChunks(bytes, file)).toBe(file.header.chunkCount);
  });
  it("reads drums.xas", () => {
    const file = readXas(fixtureBytes("track/drums.xas"), { verify: true });
    expect(file.header.ticksPerSecond).toBe(44100);
    expect(file.header.durationTicks).toBe(617400);
    expect(file.streams.length).toBe(3);
  });
  it("reads JSON as Python writes it", () => {
    expect(parseJson('{"a": NaN, "b": [Infinity, -Infinity], "c": 1.5e3}')).toEqual({
      a: NaN, b: [Infinity, -Infinity], c: 1500,
    });
    const o = parseJson('{"__proto__": 1}') as Record<string, unknown>;
    expect(Object.getPrototypeOf(o)).toBe(Object.prototype);
    expect(Object.keys(o)).toEqual(["__proto__"]);
  });
});

interface Case {
  op: string;
  name: string;
  t?: number[];
  ticks?: number[];
  t0?: number;
  t1?: number;
  tick0?: number;
  tick1?: number;
  channel?: string;
  element?: number;
  expected: (number | null)[];
  progress?: number[];
}

function close(actual: number, expected: number): boolean {
  return Math.abs(actual - expected) <= Math.max(1e-5, 1e-5 * Math.abs(expected));
}

describe("C1 reader, basic level", () => {
  const file = readXas(fixtureBytes("xas2/conformance.xas"));
  const reader = new Reader(file);
  const rate = reader.rate;
  const cases = fixtureJson<{ cases: Case[] }>("xas2/conformance.expected.json").cases.filter((c) =>
    ["sample", "normalised", "events_in", "segment_at"].includes(c.op),
  );

  it("has the cases", () => expect(cases.length).toBeGreaterThan(100));

  it.each(cases.map((c, i) => [i, c.op, c.name, c] as const))("case %i: %s %s", (_, op, name, c) => {
    const times = c.t ?? (c.ticks ?? []).map((k) => k / rate);
    const ch = c.channel;
    if (op === "sample" || op === "normalised") {
      const f = op === "sample" ? reader.sample.bind(reader) : reader.normalised.bind(reader);
      const bad: string[] = [];
      times.forEach((t, i) => {
        const got = f(name, t, c.element ?? 0);
        const want = c.expected[i];
        if (want === null ? got === got : !close(got, want)) bad.push(`t=${t}: ${got} against ${want}`);
      });
      expect(bad).toEqual([]);
    } else if (op === "events_in") {
      const t0 = c.t0 ?? c.tick0! / rate;
      const t1 = c.t1 ?? c.tick1! / rate;
      expect(reader.eventsIn(name, t0, t1, ch).map((r) => r.index)).toEqual(c.expected);
    } else {
      const found = times.map((t) => reader.segmentAt(name, t, ch));
      expect(found.map((r) => (r ? r.index : -1))).toEqual(c.expected);
      found.forEach((r, i) => {
        const want = c.progress?.[i];
        if (r && want !== undefined) expect(close(r.progress, want), `progress at ${times[i]}`).toBe(true);
      });
    }
  });
});

describe("C2 reader, refusals", () => {
  const original = fixtureBytes("xas2/conformance.xas");
  const copy = () => original.slice();
  const fixHeader = (b: Uint8Array) =>
    new DataView(b.buffer).setUint32(60, crc32c(b, 0, 60), true);
  const refused = (b: Uint8Array, message: RegExp) => {
    expect(() => readXas(b)).toThrow(XasError);
    expect(() => readXas(b)).toThrow(message);
  };

  it("refuses a changed magic", () => {
    const b = copy();
    b[0] = 0x59;
    refused(b, /not an XAS v2 file/);
  });
  it("refuses major version 3", () => {
    const b = copy();
    new DataView(b.buffer).setUint16(4, 3, true);
    fixHeader(b);
    refused(b, /not an XAS v2 file .*version 3/);
  });
  it("refuses a file cut short", () => {
    refused(original.slice(0, original.length - 100), /outside the file/);
    refused(original.slice(0, 40), /truncated XAS header/);
  });
  it("refuses a header whose checksum is wrong", () => {
    const b = copy();
    b[61] ^= 0xff;
    refused(b, /XAS header CRC mismatch/);
  });
  it("refuses a header without the FINALIZED flag", () => {
    const b = copy();
    const v = new DataView(b.buffer);
    v.setUint16(10, v.getUint16(10, true) & ~2, true);
    fixHeader(b);
    refused(b, /XAS file is not finalized/);
  });
  it("reports a changed payload byte only with verification", () => {
    const b = copy();
    const file = readXas(b);
    const entry = [...file.index.values()][0][0];
    b[entry.chunkOffset + 48 + 3] ^= 0x55;
    expect(() => readXas(b, { verify: true })).toThrow(/chunk CRC mismatch/);
    expect(() => readXas(b)).not.toThrow();
    expect(() => verifyChunks(b, readXas(b))).toThrow(/chunk CRC mismatch/);
  });
});
