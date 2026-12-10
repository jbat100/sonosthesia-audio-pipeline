// The load worker (PLAN.md, section 4.2): reads an XAS file to typed arrays,
// and verifies the checksums when asked. Every message carries the number of
// its load; the main thread drops results of an old load.

import { workerScope } from "./scope";
import { readXas, verifyChunks, XasError, type StreamData } from "../xas/reader";

export type LoadRequest = { type: "read"; load: number; bytes: ArrayBuffer } | { type: "verify"; load: number };

export type LoadReply =
  | { type: "read"; load: number; ms: number; descriptor: unknown; durationTicks: number; ticksPerSecond: number; streams: StreamData[] }
  | { type: "verify"; load: number; ms: number; chunks: number }
  | { type: "error"; load: number; message: string };

const scope = workerScope<LoadRequest>();
let held: { load: number; bytes: Uint8Array; file: ReturnType<typeof readXas> } | null = null;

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
      const reply: LoadReply = {
        type: "read",
        load: m.load,
        ms: performance.now() - t,
        descriptor: file.descriptor,
        durationTicks: file.header.durationTicks,
        ticksPerSecond: file.header.ticksPerSecond,
        streams: file.streams,
      };
      scope.postMessage(reply, transfer);
    } else if (m.type === "verify" && held && held.load === m.load) {
      const t = performance.now();
      const chunks = verifyChunks(held.bytes, held.file);
      scope.postMessage({ type: "verify", load: m.load, ms: performance.now() - t, chunks } satisfies LoadReply);
    }
  } catch (err) {
    const message = err instanceof XasError ? err.message : String(err);
    scope.postMessage({ type: "error", load: m.load, message } satisfies LoadReply);
  }
};
