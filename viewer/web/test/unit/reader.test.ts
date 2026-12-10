import { describe, expect, it } from "vitest";
import { crc32c } from "../../src/xas/crc32c";
import { readXas, verifyChunks } from "../../src/xas/reader";
import { fixtureBytes } from "./fixtures";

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

describe("reader (rough, W0)", () => {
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
});
