// Writing a subset (export.md, section 3), from the bytes of the source:
// a chunk kept whole is copied as it is, header, payload and padding; a
// chunk that loses components is written again frame by frame from byte
// ranges worked out once per stream. Nothing is decoded and encoded again,
// so no stored value can differ. Pure: it runs in Node and in the load
// worker.

import { dumpsCompact } from "../model/pyfmt";
import { pad8, payloadOf, resolve, SelectionError, signalsOf, type Resolved, type Selection, type StreamPlan } from "../model/selection";
import { crc32c } from "./crc32c";
import { parsePy, type Py, type PyDict } from "./pyjson";
import {
  CHUNK_HEADER_SIZE, FLAG_FINALIZED, FLAG_HAS_INDEX, HEADER_SIZE, INDEX_ENTRY_SIZE, INDEX_HEADER_SIZE,
  readDescriptor, readHeader, readIndexEntries, XasError, type IndexEntry,
} from "./reader";

export interface Tool {
  name: string;
  version: string;
}

export interface Subset {
  bytes: Uint8Array;
  resolved: Resolved;
  /** Streams and signals kept. */
  streams: number;
  signals: number;
}

const hex8 = (n: number) => (n >>> 0).toString(16).padStart(8, "0");

/** The `selection` of `subset`: the selection applied, without `format`, `version` and `note`. */
function selectionPy(s: Selection): PyDict {
  const m: PyDict = new Map();
  if (s.keep !== undefined) m.set("keep", [...s.keep]);
  m.set("drop", [...(s.drop ?? [])]);
  m.set("musicalTime", s.musicalTime);
  return m;
}

/** The descriptor of the subset (section 3.2), as Python values, keeping the source's numbers as they were written. */
function subsetDescriptor(text: string, r: Resolved, s: Selection, of: PyDict, tool: Tool): PyDict {
  const src = parsePy(text);
  if (!(src instanceof Map)) throw new XasError("invalid XAS descriptor");
  const plans = new Map<number, StreamPlan>(r.streams.map((p) => [p.stream.id, p]));
  const keptNames = new Set<string>([...r.kept, ...r.streams.map((p) => p.stream.name)]);
  const out: PyDict = new Map();
  for (const [k, v] of src) {
    if (k === "streams" && Array.isArray(v)) {
      const streams: Py[] = [];
      for (const st of v) {
        const id = st instanceof Map ? st.get("id") : undefined;
        const plan = typeof id === "number" ? plans.get(id) : undefined;
        if (!plan || !(st instanceof Map)) continue;
        if (plan.whole) {
          streams.push(st);
          continue;
        }
        const copy: PyDict = new Map();
        for (const [sk, sv] of st) {
          if (sk === "components" && Array.isArray(sv)) copy.set(sk, plan.components.map((i) => sv[i]));
          else if (sk === "frameSize") copy.set(sk, plan.frameSize);
          else copy.set(sk, sv);
        }
        streams.push(copy);
      }
      out.set(k, streams);
    } else if (k === "baked" && Array.isArray(v)) {
      out.set(k, v.filter((n) => typeof n === "string" && keptNames.has(n)));
    } else out.set(k, v);
  }
  const sub = src.get("subset");
  const sourceOf = sub instanceof Map ? sub.get("of") : undefined;
  out.set(
    "subset",
    new Map<string, Py>([
      ["of", sourceOf instanceof Map ? sourceOf : of],
      ["kept", new Map<string, Py>([["streams", r.streams.length], ["signals", r.kept.length]])],
      ["selection", selectionPy(s)],
      ["tool", new Map<string, Py>([["name", tool.name], ["version", tool.version]])],
    ]),
  );
  return out;
}

/**
 * The subset of `source` that `selection` keeps. `fileName` is the name of
 * the source, for `subset.of`. Throws SelectionError when nothing is kept,
 * XasError when the source is refused.
 */
export function writeSubset(source: Uint8Array, selection: Selection, fileName: string, tool: Tool): Subset {
  const header = readHeader(source);
  const { descriptor, descriptorText } = readDescriptor(source, header);
  const entries = readIndexEntries(source, header);
  const r = resolve(descriptor, selection);
  if (!r.kept.length) throw new SelectionError("Nothing is selected.");

  const of: PyDict = new Map<string, Py>([
    ["file", fileName],
    ["fileSize", header.fileSize],
    ["descriptorCrc32", hex8(header.descriptorCrc32)],
    ["streams", descriptor.streams.length],
    ["signals", signalsOf(descriptor).length],
  ]);
  const text = new TextEncoder().encode(dumpsCompact(subsetDescriptor(descriptorText, r, selection, of, tool)));

  // the chunks kept, in the order of the source, and where each comes from
  const plans = new Map<number, StreamPlan>(r.streams.map((p) => [p.stream.id, p]));
  const ranges = new Map<number, [number, number][]>();
  for (const p of r.streams) {
    if (p.whole || p.stream.kind !== "continuous") continue;
    const all = signalsOf({ ...descriptor, streams: [p.stream] });
    ranges.set(p.stream.id, p.components.map((i) => [all[i].offset, all[i].width]));
  }
  const ie = header.indexOffset + INDEX_HEADER_SIZE;
  const kept: { e: IndexEntry; i: number; plan: StreamPlan }[] = [];
  entries.forEach((e, i) => {
    const plan = plans.get(e.streamId);
    if (plan) kept.push({ e, i, plan });
  });

  let size = HEADER_SIZE + pad8(text.length);
  for (const { e, plan } of kept) size += CHUNK_HEADER_SIZE + pad8(payloadOf(plan, e));
  const indexOffset = size;
  size += INDEX_HEADER_SIZE + INDEX_ENTRY_SIZE * kept.length;

  const out = new Uint8Array(size);
  const v = new DataView(out.buffer);
  out.set(text, HEADER_SIZE);
  let at = HEADER_SIZE + pad8(text.length);
  const firstEntry = indexOffset + INDEX_HEADER_SIZE;
  kept.forEach(({ e, i, plan }, n) => {
    const payload = payloadOf(plan, e);
    if (plan.whole) {
      if (e.chunkOffset + e.storedSize > source.length) throw new XasError(`chunk header disagrees with index (stream ${e.streamId})`);
      out.set(source.subarray(e.chunkOffset, e.chunkOffset + CHUNK_HEADER_SIZE + pad8(payload)), at);
    } else {
      const frameSize = plan.stream.kind === "continuous" ? plan.stream.frameSize : 0;
      if (e.payloadSize !== e.recordCount * frameSize) throw new XasError(`${plan.stream.name}: frame size mismatch`);
      out.set(source.subarray(e.chunkOffset, e.chunkOffset + CHUNK_HEADER_SIZE), at);
      let w = at + CHUNK_HEADER_SIZE;
      let r0 = e.chunkOffset + CHUNK_HEADER_SIZE;
      const parts = ranges.get(e.streamId)!;
      for (let f = 0; f < e.recordCount; f++, r0 += frameSize) {
        for (const [o, width] of parts) {
          const from = r0 + o;
          for (let b = 0; b < width; b++) out[w++] = source[from + b];
        }
      }
      v.setUint32(at + 16, payload, true);
      v.setUint32(at + 44, crc32c(out, at + CHUNK_HEADER_SIZE, at + CHUNK_HEADER_SIZE + payload), true);
    }
    // the index entry: the source's, with the chunk's new place and sizes
    const en = firstEntry + n * INDEX_ENTRY_SIZE;
    out.set(source.subarray(ie + i * INDEX_ENTRY_SIZE, ie + (i + 1) * INDEX_ENTRY_SIZE), en);
    v.setBigUint64(en + 8, BigInt(at), true);
    v.setUint32(en + 16, CHUNK_HEADER_SIZE + pad8(payload), true);
    v.setUint32(en + 40, payload, true);
    at += CHUNK_HEADER_SIZE + pad8(payload);
  });

  // the index header
  out.set([0x58, 0x41, 0x53, 0x49], indexOffset); // "XASI"
  v.setUint16(indexOffset + 4, 2, true);
  v.setUint16(indexOffset + 6, INDEX_HEADER_SIZE, true);
  v.setUint16(indexOffset + 8, INDEX_ENTRY_SIZE, true);
  v.setUint32(indexOffset + 12, kept.length, true);
  v.setBigUint64(indexOffset + 16, BigInt(firstEntry), true);
  v.setUint32(indexOffset + 24, crc32c(out, firstEntry, firstEntry + kept.length * INDEX_ENTRY_SIZE), true);

  // the file header: the source's rate and duration, both flags
  out.set(source.subarray(0, 8), 0); // magic and version
  v.setUint16(8, HEADER_SIZE, true);
  v.setUint16(10, FLAG_HAS_INDEX | FLAG_FINALIZED, true);
  out.set(source.subarray(12, 24), 12); // ticksPerSecond, durationTicks
  v.setUint32(24, HEADER_SIZE, true);
  v.setUint32(28, text.length, true);
  v.setBigUint64(32, BigInt(indexOffset), true);
  v.setUint32(40, kept.length, true);
  v.setBigUint64(48, BigInt(size), true);
  v.setUint32(56, crc32c(out, HEADER_SIZE, HEADER_SIZE + text.length), true);
  v.setUint32(60, crc32c(out, 0, HEADER_SIZE - 4), true);

  return { bytes: out, resolved: r, streams: r.streams.length, signals: r.kept.length };
}
