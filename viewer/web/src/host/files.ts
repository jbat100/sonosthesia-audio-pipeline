// The browser host's side of pairing (data.md, section 1; window.md, section
// 9): "beside" means among the files handed over together.

import type { Lookup } from "../model/pairing";

/** `source.file` of an XAS file, from its header and descriptor alone; null when it cannot be read. */
export async function sourceFileOf(file: Blob): Promise<string | null> {
  try {
    const head = new DataView(await file.slice(0, 64).arrayBuffer());
    if (head.byteLength < 64 || head.getUint32(0, true) !== 0x32534158) return null; // "XAS2"
    const offset = head.getUint32(24, true);
    const size = head.getUint32(28, true);
    if (offset + size > file.size) return null;
    const text = await file.slice(offset, offset + size).text();
    const source = (JSON.parse(text) as { source?: { file?: unknown } }).source;
    return source && typeof source.file === "string" && source.file ? source.file : null;
  } catch {
    return null;
  }
}

/** The lookup over the files handed over with the one given. */
export function lookupAmong(files: File[]): Lookup<File> {
  return {
    beside: (_of, name) => files.find((f) => f.name === name) ?? null,
    sourceFile: (xas) => sourceFileOf(xas),
  };
}
