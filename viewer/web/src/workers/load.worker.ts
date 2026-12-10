// The load worker (PLAN.md, section 4.2): reads an XAS file to typed arrays,
// and verifies the checksums when asked. Every message carries the number of
// its load; the main thread drops results of an old load.

import { workerScope } from "./scope";
import { SelectionError, type Selection } from "../model/selection";
import { readXas, verifyChunks, XasError, type XasFile } from "../xas/reader";
import { writeSubset, type Tool } from "../xas/subset";

export type LoadRequest =
  | { type: "read"; load: number; bytes: ArrayBuffer }
  | { type: "verify"; load: number }
  | { type: "subset"; load: number; bytes: ArrayBuffer; selection: Selection; fileName: string; tool: Tool };

export type LoadReply =
  | { type: "read"; load: number; ms: number; file: XasFile }
  | { type: "verify"; load: number; ms: number; chunks: number }
  | { type: "subset"; load: number; ms: number; bytes: ArrayBuffer; streams: number; signals: number }
  | { type: "error"; load: number; message: string };

const scope = workerScope<LoadRequest>();
let held: { load: number; bytes: Uint8Array; file: XasFile } | null = null;

scope.onmessage = (e: MessageEvent<LoadRequest>) => {
  const m = e.data;
  try {
    if (m.type === "read") {
      const t = performance.now();
      const bytes = new Uint8Array(m.bytes);
      const file = readXas(bytes);
      held = { load: m.load, bytes, file };
      const transfer: ArrayBuffer[] = [];
      for (const s of file.streams) {
        if (s.kind === "continuous") for (const c of s.components) transfer.push(c.values.buffer as ArrayBuffer);
        else {
          transfer.push(s.start.buffer as ArrayBuffer, s.duration.buffer as ArrayBuffer, s.channel.buffer as ArrayBuffer, s.label.buffer as ArrayBuffer);
          for (const a of s.attributes) transfer.push(a.buffer as ArrayBuffer);
        }
      }
      const reply: LoadReply = { type: "read", load: m.load, ms: performance.now() - t, file };
      scope.postMessage(reply, transfer);
    } else if (m.type === "verify" && held && held.load === m.load) {
      const t = performance.now();
      const chunks = verifyChunks(held.bytes, held.file);
      scope.postMessage({ type: "verify", load: m.load, ms: performance.now() - t, chunks } satisfies LoadReply);
    } else if (m.type === "subset") {
      // the subset of export.md, section 3, from the bytes of the source read again
      const t = performance.now();
      const out = writeSubset(new Uint8Array(m.bytes), m.selection, m.fileName, m.tool);
      const bytes = out.bytes.buffer as ArrayBuffer;
      scope.postMessage({ type: "subset", load: m.load, ms: performance.now() - t, bytes, streams: out.streams, signals: out.signals } satisfies LoadReply, [bytes]);
    } else if (m.type === "verify") {
      // another file was read since: the caller drops the answer, but must have one
      scope.postMessage({ type: "error", load: m.load, message: "replaced" } satisfies LoadReply);
    }
  } catch (err) {
    const message = err instanceof XasError || err instanceof SelectionError ? err.message : String(err);
    scope.postMessage({ type: "error", load: m.load, message } satisfies LoadReply);
  }
};
