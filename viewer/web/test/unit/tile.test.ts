// W8: the long track of the bench, a real file played again end to end.
import { describe, expect, it } from "vitest";
import { tileXas } from "../../src/bench/tile";
import { readXas } from "../../src/xas/reader";
import { fixtureBytes } from "./fixtures";

const SOURCE = fixtureBytes("xas2/conformance.xas");
const FILE = readXas(SOURCE);

describe("the long track of the bench", () => {
  it("is a valid file, every checksum right, three times as long", () => {
    const long = readXas(tileXas(SOURCE, 3), { verify: true });
    expect(long.header.durationTicks).toBe(3 * FILE.header.durationTicks);
    expect(long.descriptor.duration).toBeCloseTo(3 * FILE.descriptor.duration, 6);
    expect(long.header.chunkCount).toBe(3 * FILE.header.chunkCount);
  });

  it("repeats every stream, each copy moved on", () => {
    const long = readXas(tileXas(SOURCE, 3));
    const D = FILE.header.durationTicks;
    FILE.streams.forEach((s, i) => {
      const t = long.streams[i];
      if (s.kind === "continuous" && t.kind === "continuous") {
        expect(t.frames).toBe(3 * s.frames);
        s.components.forEach((c, k) => {
          const n = c.values.length;
          expect(Array.from(t.components[k].values.subarray(2 * n, 3 * n))).toEqual(Array.from(c.values));
        });
      } else if (s.kind === "event" && t.kind === "event") {
        expect(t.count).toBe(3 * s.count);
        expect(t.descriptor.count).toBe(s.descriptor.count === undefined ? undefined : 3 * s.descriptor.count);
        const n = s.count;
        expect(Array.from(t.start.subarray(n, 2 * n))).toEqual(Array.from(s.start, (x) => x + D));
        expect(Array.from(t.duration.subarray(2 * n))).toEqual(Array.from(s.duration));
      } else throw new Error("kinds differ");
    });
  });

  it("is the source itself for one copy", () => {
    const one = readXas(tileXas(SOURCE, 1), { verify: true });
    expect(one.streams.length).toBe(FILE.streams.length);
    expect(one.header.durationTicks).toBe(FILE.header.durationTicks);
  });
});
