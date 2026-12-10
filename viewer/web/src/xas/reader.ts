// The reader of XAS version 2 (schemas/xas2.md, sections 2 to 4): the header,
// the descriptor, the index, and every stream decoded to typed arrays.
// Imports nothing of the browser, so that it runs in Node and in a worker.

import { crc32c } from "./crc32c";
import { parseJson } from "./pyjson";

export const HEADER_SIZE = 64;
export const CHUNK_HEADER_SIZE = 48;
export const INDEX_HEADER_SIZE = 32;
export const INDEX_ENTRY_SIZE = 48;
export const FLAG_HAS_INDEX = 1;
export const FLAG_FINALIZED = 2;

/** A refusal of the reader. The message is the reference reader's wording. */
export class XasError extends Error {
  override name = "XasError";
}

export interface Header {
  majorVersion: number;
  minorVersion: number;
  flags: number;
  ticksPerSecond: number;
  durationTicks: number;
  descriptorOffset: number;
  descriptorSize: number;
  indexOffset: number;
  chunkCount: number;
  fileSize: number;
  descriptorCrc32: number;
  headerCrc32: number;
}

export type Codec = "float32" | "uint16" | "uint8";

export interface ComponentDescriptor {
  name: string;
  codec: Codec;
  interpolation?: "linear" | "step" | "wrap";
  period?: number;
  dimension?: number;
  quant?: [number, number];
  range?: [number, number];
  unit?: string;
  monotonic?: boolean;
  baked?: boolean;
  [key: string]: unknown;
}

export interface ContinuousStreamDescriptor {
  id: number;
  kind: "continuous";
  name: string;
  encoding: string;
  firstTick: number;
  periodTicks: number;
  frameSize: number;
  components: ComponentDescriptor[];
  source?: string;
  [key: string]: unknown;
}

export interface EventStreamDescriptor {
  id: number;
  kind: "event";
  name: string;
  encoding: string;
  semantics?: "point" | "segment";
  recordSize: number;
  channels?: string[];
  labels?: string[];
  attributes?: string[];
  count?: number;
  source?: string;
  [key: string]: unknown;
}

export type StreamDescriptor = ContinuousStreamDescriptor | EventStreamDescriptor;

export interface Descriptor {
  format: string;
  version: number;
  sampleRate: number;
  duration: number;
  analysisHop: number;
  streams: StreamDescriptor[];
  source?: { file?: string; sha256?: string; start?: number | null; duration?: number | null };
  metadata?: Record<string, unknown>;
  [key: string]: unknown;
}

export interface IndexEntry {
  kind: number;
  codec: number;
  streamId: number;
  chunkOffset: number;
  storedSize: number;
  recordCount: number;
  firstTick: number;
  lastTick: number;
  payloadSize: number;
}

export interface ComponentData {
  descriptor: ComponentDescriptor;
  dimension: number;
  /** frames * dimension values, frame by frame. Not-a-number made 0. */
  values: Float32Array;
}

export interface ContinuousData {
  kind: "continuous";
  descriptor: ContinuousStreamDescriptor;
  frames: number;
  components: ComponentData[];
}

export interface EventData {
  kind: "event";
  descriptor: EventStreamDescriptor;
  count: number;
  /** Start of each record, in ticks. */
  start: Float64Array;
  /** Duration of each record, in ticks. */
  duration: Uint32Array;
  channel: Uint16Array;
  label: Uint16Array;
  /** One array per name of `attributes`, a value per record. */
  attributes: Float32Array[];
}

export type StreamData = ContinuousData | EventData;

export interface XasFile {
  header: Header;
  descriptor: Descriptor;
  /** The descriptor as written, for text that shows it as Python does. */
  descriptorText: string;
  /** Entries of each stream, by stream id, sorted by first tick. */
  index: Map<number, IndexEntry[]>;
  /** Every stream, in the order of the descriptor. */
  streams: StreamData[];
}

export interface ReadOptions {
  /** Verify the checksum of every chunk payload (the header, descriptor and
   * index are always verified: it costs nothing). */
  verify?: boolean;
}

const CODEC_SIZE: Record<string, number> = { float32: 4, uint16: 2, uint8: 1 };
const CODEC_MAX: Record<string, number> = { uint16: 65535, uint8: 255 };

function big(view: DataView, offset: number): number {
  return Number(view.getBigUint64(offset, true));
}

function ascii(bytes: Uint8Array, offset: number, length: number): string {
  let s = "";
  for (let i = 0; i < length; i++) s += String.fromCharCode(bytes[offset + i]);
  return s;
}

export function readHeader(bytes: Uint8Array): Header {
  if (bytes.length < HEADER_SIZE) throw new XasError("truncated XAS header");
  const v = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const magic = ascii(bytes, 0, 4);
  const major = v.getUint16(4, true);
  if (magic !== "XAS2" || major !== 2) {
    throw new XasError(`not an XAS v2 file (magic ${JSON.stringify(magic)}, version ${major})`);
  }
  const headerSize = v.getUint16(8, true);
  const flags = v.getUint16(10, true);
  if (headerSize !== HEADER_SIZE || (flags & ~(FLAG_HAS_INDEX | FLAG_FINALIZED)) !== 0) {
    throw new XasError("unsupported XAS header");
  }
  const header: Header = {
    majorVersion: major,
    minorVersion: v.getUint16(6, true),
    flags,
    ticksPerSecond: v.getUint32(12, true),
    durationTicks: big(v, 16),
    descriptorOffset: v.getUint32(24, true),
    descriptorSize: v.getUint32(28, true),
    indexOffset: big(v, 32),
    chunkCount: v.getUint32(40, true),
    fileSize: big(v, 48),
    descriptorCrc32: v.getUint32(56, true),
    headerCrc32: v.getUint32(60, true),
  };
  if (crc32c(bytes, 0, HEADER_SIZE - 4) !== header.headerCrc32) {
    throw new XasError("XAS header CRC mismatch");
  }
  if (!(flags & FLAG_FINALIZED) || !(flags & FLAG_HAS_INDEX)) {
    throw new XasError("XAS file is not finalized");
  }
  if (
    header.fileSize !== bytes.length ||
    header.descriptorOffset + header.descriptorSize > bytes.length ||
    header.indexOffset >= bytes.length
  ) {
    throw new XasError("XAS header offsets are outside the file");
  }
  return header;
}

/** The descriptor, its checksum verified. */
export function readDescriptor(bytes: Uint8Array, header: Header): { descriptor: Descriptor; descriptorText: string } {
  const dStart = header.descriptorOffset;
  const dEnd = dStart + header.descriptorSize;
  if (crc32c(bytes, dStart, dEnd) !== header.descriptorCrc32) {
    throw new XasError("XAS descriptor CRC mismatch");
  }
  const descriptorText = new TextDecoder().decode(bytes.subarray(dStart, dEnd));
  try {
    return { descriptor: parseJson(descriptorText) as Descriptor, descriptorText };
  } catch {
    throw new XasError("invalid XAS descriptor");
  }
}

/** The entries of the index in file order, its checksum verified. */
export function readIndexEntries(bytes: Uint8Array, header: Header): IndexEntry[] {
  const v = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const io = header.indexOffset;
  if (io + INDEX_HEADER_SIZE > bytes.length) throw new XasError("invalid XAS index");
  const count = v.getUint32(io + 12, true);
  if (
    ascii(bytes, io, 4) !== "XASI" ||
    v.getUint16(io + 8, true) !== INDEX_ENTRY_SIZE ||
    count !== header.chunkCount ||
    io + INDEX_HEADER_SIZE + count * INDEX_ENTRY_SIZE > bytes.length
  ) {
    throw new XasError("invalid XAS index");
  }
  const eStart = io + INDEX_HEADER_SIZE;
  if (crc32c(bytes, eStart, eStart + count * INDEX_ENTRY_SIZE) !== v.getUint32(io + 24, true)) {
    throw new XasError("XAS index CRC mismatch");
  }
  const entries: IndexEntry[] = [];
  for (let i = 0; i < count; i++) {
    const o = eStart + i * INDEX_ENTRY_SIZE;
    entries.push({
      kind: v.getUint8(o),
      codec: v.getUint8(o + 1),
      streamId: v.getUint32(o + 4, true),
      chunkOffset: big(v, o + 8),
      storedSize: v.getUint32(o + 16, true),
      recordCount: v.getUint32(o + 20, true),
      firstTick: big(v, o + 24),
      lastTick: big(v, o + 32),
      payloadSize: v.getUint32(o + 40, true),
    });
  }
  return entries;
}

/** Reads a whole file held in memory. Throws XasError on a refusal. */
export function readXas(bytes: Uint8Array, options: ReadOptions = {}): XasFile {
  const header = readHeader(bytes);
  const v = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const { descriptor, descriptorText } = readDescriptor(bytes, header);
  const entries = readIndexEntries(bytes, header);

  const byId = new Map<number, StreamDescriptor>();
  const index = new Map<number, IndexEntry[]>();
  for (const s of descriptor.streams) {
    byId.set(s.id, s);
    index.set(s.id, []);
  }
  for (const entry of entries) {
    const list = index.get(entry.streamId);
    if (!list) throw new XasError(`index entry for unknown stream ${entry.streamId}`);
    list.push(entry);
  }
  for (const list of index.values()) {
    list.sort((a, b) => a.firstTick - b.firstTick || a.lastTick - b.lastTick || a.chunkOffset - b.chunkOffset);
  }

  const verify = options.verify ?? false;
  const streams: StreamData[] = descriptor.streams.map((s) =>
    s.kind === "continuous"
      ? readContinuous(bytes, v, s, index.get(s.id)!, verify)
      : readEvents(bytes, v, s, index.get(s.id)!, verify),
  );
  return { header, descriptor, descriptorText, index, streams };
}

/** Checks a chunk header against its index entry, and its payload's checksum
 * when asked. Returns the offset of the payload. */
function chunkPayload(bytes: Uint8Array, v: DataView, sid: number, e: IndexEntry, verify: boolean): number {
  const o = e.chunkOffset;
  if (o + CHUNK_HEADER_SIZE + e.payloadSize > bytes.length) {
    throw new XasError(`chunk header disagrees with index (stream ${sid})`);
  }
  if (
    ascii(bytes, o, 4) !== "XASK" ||
    v.getUint8(o + 4) !== e.kind ||
    v.getUint8(o + 5) !== e.codec ||
    v.getUint32(o + 8, true) !== sid ||
    v.getUint32(o + 16, true) !== e.payloadSize ||
    v.getUint32(o + 20, true) !== e.recordCount ||
    big(v, o + 28) !== e.firstTick ||
    big(v, o + 36) !== e.lastTick
  ) {
    throw new XasError(`chunk header disagrees with index (stream ${sid})`);
  }
  const p = o + CHUNK_HEADER_SIZE;
  if (verify && crc32c(bytes, p, p + e.payloadSize) !== v.getUint32(o + 44, true)) {
    throw new XasError(`chunk CRC mismatch (stream ${sid})`);
  }
  return p;
}

function readContinuous(
  bytes: Uint8Array,
  v: DataView,
  s: ContinuousStreamDescriptor,
  entries: IndexEntry[],
  verify: boolean,
): ContinuousData {
  if (s.encoding !== "frame-v2") throw new XasError(`${s.name}: unknown encoding ${s.encoding}`);
  let frameSize = 0;
  const layout = s.components.map((c) => {
    const size = CODEC_SIZE[c.codec];
    if (!size) throw new XasError(`${s.name}: unknown codec ${c.codec}`);
    const dimension = c.dimension ?? 1;
    const at = frameSize;
    frameSize += size * dimension;
    return { c, size, dimension, at };
  });
  if (frameSize !== s.frameSize) throw new XasError(`${s.name}: frame size mismatch`);

  let frames = 0;
  for (const e of entries) frames += e.recordCount;
  const components: ComponentData[] = layout.map(({ c, dimension }) => ({
    descriptor: c,
    dimension,
    values: new Float32Array(frames * dimension),
  }));

  let f0 = 0;
  for (const e of entries) {
    if (e.payloadSize !== e.recordCount * frameSize) {
      throw new XasError(`${s.name}: frame size mismatch`);
    }
    const p = chunkPayload(bytes, v, s.id, e, verify);
    for (let k = 0; k < layout.length; k++) {
      const { c, dimension, at } = layout[k];
      const out = components[k].values;
      let w = f0 * dimension;
      if (c.codec === "float32") {
        for (let i = 0; i < e.recordCount; i++) {
          let q = p + i * frameSize + at;
          for (let d = 0; d < dimension; d++, q += 4) {
            const x = v.getFloat32(q, true);
            out[w++] = x === x ? x : 0;
          }
        }
      } else {
        const [lo, hi] = c.quant ?? [0, 1];
        const scale = (hi - lo) / CODEC_MAX[c.codec];
        const wide = c.codec === "uint16";
        for (let i = 0; i < e.recordCount; i++) {
          let q = p + i * frameSize + at;
          for (let d = 0; d < dimension; d++) {
            const stored = wide ? v.getUint16(q, true) : bytes[q];
            q += wide ? 2 : 1;
            out[w++] = lo + stored * scale;
          }
        }
      }
    }
    f0 += e.recordCount;
  }
  return { kind: "continuous", descriptor: s, frames, components };
}

function readEvents(
  bytes: Uint8Array,
  v: DataView,
  s: EventStreamDescriptor,
  entries: IndexEntry[],
  verify: boolean,
): EventData {
  if (s.encoding !== "record-v2") throw new XasError(`${s.name}: unknown encoding ${s.encoding}`);
  const names = s.attributes ?? [];
  const recordSize = 12 + 4 * names.length;
  if (recordSize !== s.recordSize) throw new XasError(`${s.name}: record size mismatch`);
  let count = 0;
  for (const e of entries) count += e.recordCount;
  const start = new Float64Array(count);
  const duration = new Uint32Array(count);
  const channel = new Uint16Array(count);
  const label = new Uint16Array(count);
  const attributes = names.map(() => new Float32Array(count));
  let r = 0;
  for (const e of entries) {
    if (e.payloadSize !== e.recordCount * recordSize) {
      throw new XasError(`${s.name}: record size mismatch`);
    }
    const p = chunkPayload(bytes, v, s.id, e, verify);
    for (let i = 0; i < e.recordCount; i++, r++) {
      const q = p + i * recordSize;
      start[r] = e.firstTick + v.getUint32(q, true);
      duration[r] = v.getUint32(q + 4, true);
      channel[r] = v.getUint16(q + 8, true);
      label[r] = v.getUint16(q + 10, true);
      for (let a = 0; a < names.length; a++) {
        const x = v.getFloat32(q + 12 + 4 * a, true);
        attributes[a][r] = x === x ? x : 0;
      }
    }
  }
  let sorted = true;
  for (let i = 1; i < count && sorted; i++) sorted = start[i - 1] <= start[i];
  if (!sorted) {
    // Records are kept sorted by start, the order the operations count in
    // (a stable sort, as the reference reader's).
    const order = Array.from({ length: count }, (_, i) => i).sort((a, b) => start[a] - start[b] || a - b);
    const take = <T extends Float64Array | Uint32Array | Uint16Array | Float32Array>(x: T): T => {
      const y = x.slice() as T;
      for (let i = 0; i < count; i++) y[i] = x[order[i]];
      return y;
    };
    return {
      kind: "event", descriptor: s, count, start: take(start), duration: take(duration),
      channel: take(channel), label: take(label), attributes: attributes.map(take),
    };
  }
  return { kind: "event", descriptor: s, count, start, duration, channel, label, attributes };
}

/** Verifies the checksum of every chunk payload. Returns the number checked. */
export function verifyChunks(bytes: Uint8Array, file: XasFile): number {
  const v = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  let n = 0;
  for (const [sid, entries] of file.index) {
    for (const e of entries) {
      chunkPayload(bytes, v, sid, e, true);
      n++;
    }
  }
  return n;
}
