// The long track of the bench (performance.md, section 2): a real XAS file
// played again end to end until it is long enough. No real track of 45
// minutes is at hand (PLAN.md, section 9), and the synthetic track of W0 is
// not an XAS file, so the window could not open it.
//
// Each copy's chunks are those of the source, payloads untouched: a record's
// start is relative to its chunk's first tick, so moving the chunk moves its
// records. An event stream's copy k moves by k times the duration; a
// continuous stream's by k times its own frames, so that its frames stay on
// its grid (the streams of a copy may then start a few frames apart, which
// the bench does not mind). Pure: it runs in Node and in the page.

import { dumpsCompact } from "../model/pyfmt";
import { crc32c } from "../xas/crc32c";
import { parsePy, PyFloat, type Py, type PyDict } from "../xas/pyjson";
import {
  FLAG_FINALIZED, FLAG_HAS_INDEX, HEADER_SIZE, INDEX_ENTRY_SIZE, INDEX_HEADER_SIZE,
  readDescriptor, readHeader, readIndexEntries, XasError,
} from "../xas/reader";

const pad8 = (n: number) => (n + 7) & ~7;

function times(v: Py | undefined, k: number): Py | undefined {
  if (v instanceof PyFloat) return new PyFloat(v.value * k);
  if (typeof v === "number") return v * k;
  return v;
}

/** `source` played `copies` times end to end, as one XAS file. */
export function tileXas(source: Uint8Array, copies: number): Uint8Array {
  if (!Number.isInteger(copies) || copies < 1) throw new XasError(`cannot make ${copies} copies`);
  const header = readHeader(source);
  const { descriptor, descriptorText } = readDescriptor(source, header);
  const entries = readIndexEntries(source, header);

  // how far copy 1 moves each stream, in ticks
  const frames = new Map<number, number>();
  for (const e of entries) frames.set(e.streamId, (frames.get(e.streamId) ?? 0) + e.recordCount);
  const step = new Map<number, number>();
  for (const s of descriptor.streams) {
    step.set(s.id, s.kind === "continuous" ? (frames.get(s.id) ?? 0) * s.periodTicks : header.durationTicks);
  }

  const d = parsePy(descriptorText);
  if (!(d instanceof Map)) throw new XasError("invalid XAS descriptor");
  d.set("duration", times(d.get("duration"), copies) ?? null);
  const streams = d.get("streams");
  if (Array.isArray(streams)) {
    for (const s of streams) {
      if (s instanceof Map && s.get("kind") === "event" && s.has("count")) s.set("count", times(s.get("count"), copies) ?? null);
    }
  }
  const text = new TextEncoder().encode(dumpsCompact(d as PyDict));

  let size = HEADER_SIZE + pad8(text.length);
  for (const e of entries) size += copies * e.storedSize;
  const indexOffset = size;
  const count = entries.length * copies;
  size += INDEX_HEADER_SIZE + INDEX_ENTRY_SIZE * count;
  if (size > 2 ** 31) throw new XasError("the long track would be over 2 GiB");

  const out = new Uint8Array(size);
  const v = new DataView(out.buffer);
  out.set(text, HEADER_SIZE);
  const ie = header.indexOffset + INDEX_HEADER_SIZE;
  const firstEntry = indexOffset + INDEX_HEADER_SIZE;
  let at = HEADER_SIZE + pad8(text.length);
  let n = 0;
  for (let k = 0; k < copies; k++) {
    entries.forEach((e, i) => {
      const by = k * step.get(e.streamId)!;
      out.set(source.subarray(e.chunkOffset, e.chunkOffset + e.storedSize), at);
      v.setBigUint64(at + 28, BigInt(e.firstTick + by), true);
      v.setBigUint64(at + 36, BigInt(e.lastTick + by), true);
      const en = firstEntry + n * INDEX_ENTRY_SIZE;
      out.set(source.subarray(ie + i * INDEX_ENTRY_SIZE, ie + (i + 1) * INDEX_ENTRY_SIZE), en);
      v.setBigUint64(en + 8, BigInt(at), true);
      v.setBigUint64(en + 24, BigInt(e.firstTick + by), true);
      v.setBigUint64(en + 32, BigInt(e.lastTick + by), true);
      at += e.storedSize;
      n++;
    });
  }
  if (at !== indexOffset) throw new XasError("chunk sizes disagree with the index");

  out.set([0x58, 0x41, 0x53, 0x49], indexOffset); // "XASI"
  v.setUint16(indexOffset + 4, 2, true);
  v.setUint16(indexOffset + 6, INDEX_HEADER_SIZE, true);
  v.setUint16(indexOffset + 8, INDEX_ENTRY_SIZE, true);
  v.setUint32(indexOffset + 12, count, true);
  v.setBigUint64(indexOffset + 16, BigInt(firstEntry), true);
  v.setUint32(indexOffset + 24, crc32c(out, firstEntry, firstEntry + count * INDEX_ENTRY_SIZE), true);

  out.set(source.subarray(0, 8), 0); // magic and version
  v.setUint16(8, HEADER_SIZE, true);
  v.setUint16(10, FLAG_HAS_INDEX | FLAG_FINALIZED, true);
  out.set(source.subarray(12, 16), 12); // ticksPerSecond
  v.setBigUint64(16, BigInt(header.durationTicks * copies), true);
  v.setUint32(24, HEADER_SIZE, true);
  v.setUint32(28, text.length, true);
  v.setBigUint64(32, BigInt(indexOffset), true);
  v.setUint32(40, count, true);
  v.setBigUint64(48, BigInt(size), true);
  v.setUint32(56, crc32c(out, HEADER_SIZE, HEADER_SIZE + text.length), true);
  v.setUint32(60, crc32c(out, 0, 60), true);
  return out;
}
