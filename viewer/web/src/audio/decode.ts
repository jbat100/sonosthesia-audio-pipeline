// Decoding (viewer/spec/audio.md, sections 1 and 2; PLAN.md, section 4.5):
// the header read first, the browser's decoder at the file's own rate, the
// length set right, the part analysed kept, the file hashed. The alignment
// is judged after (align.ts) and the buffer played is built from its result
// (`playable`).

import { fixed } from "../model/pyfmt";
import { sniff, type Sniffed } from "./sniff";

/** Audio longer than this is not decoded (audio.md, section 1). */
export const MAX_SECONDS = 45 * 60;
/** An Ogg Vorbis file decoded short of its header's length by less than
 * this is padded with silence (PLAN.md, section 8). */
export const OGG_PAD_LIMIT = 2048;

export class AudioError extends Error {
  override name = "AudioError";
}

/** The part of the file analysed: `source.start` and `source.duration`. */
export interface Part {
  start: number;
  duration: number | null;
}

export interface Decoded {
  /** Every channel of the part kept (section 1), sample n of each the n-th kept. */
  channels: Float32Array[];
  rate: number;
  /** Channels of the file. */
  fileChannels: number;
  sniffed: Sniffed;
  sha256: string;
  /** What was done to the length, for the notes of PLAN.md, section 9. */
  fixed: "" | "mp3 delay removed" | "ogg padded";
  decodeMs: number;
  /** The browser's buffer, played as it is when nothing was changed. */
  buffer: AudioBuffer | null;
}

export async function sha256(bytes: ArrayBuffer | Uint8Array): Promise<string> {
  const d = new Uint8Array(await crypto.subtle.digest("SHA-256", bytes as BufferSource));
  return Array.from(d, (x) => x.toString(16).padStart(2, "0")).join("");
}

/** The length limit's message, or null. `seconds` from the XAS file when there is one. */
export function tooLong(name: string, seconds: number | null): string | null {
  if (seconds === null || !(seconds > MAX_SECONDS)) return null;
  return `${name} is ${fixed(seconds / 60, 0)} minutes long. The viewer holds the audio in memory and does not load more than ${MAX_SECONDS / 60} minutes.`;
}

/** The length in seconds the header gives, or null. */
export function headerSeconds(s: Sniffed): number | null {
  if (s.frames !== null && s.sampleRate > 0) return s.frames / s.sampleRate;
  if (s.seconds !== undefined) return s.seconds;
  if (s.mp3 && s.sampleRate > 0 && s.mp3.frames > 0) return (s.mp3.frames * s.mp3.samplesPerFrame) / s.sampleRate;
  return null;
}

/**
 * Step 3 of PLAN.md, section 4.5, on the channels as decoded: an MP3 that
 * came back in whole frames loses the encoder's delay and padding; an Ogg
 * file short by less than a block of Vorbis is padded with silence.
 */
export function fixLength(channels: Float32Array[], s: Sniffed): { channels: Float32Array[]; fixed: Decoded["fixed"] } {
  const n = channels.length ? channels[0].length : 0;
  if (s.format === "mp3" && s.mp3 && s.mp3.frames > 0 && (s.mp3.delay || s.mp3.padding)) {
    const whole = s.mp3.frames * s.mp3.samplesPerFrame;
    if (n === whole) {
      const end = whole - s.mp3.padding;
      return { channels: channels.map((c) => c.subarray(s.mp3!.delay, end)), fixed: "mp3 delay removed" };
    }
  }
  if (s.format === "ogg" && s.frames !== null && n < s.frames && s.frames - n < OGG_PAD_LIMIT) {
    const out = channels.map((c) => {
      const p = new Float32Array(s.frames!);
      p.set(c);
      return p;
    });
    return { channels: out, fixed: "ogg padded" };
  }
  return { channels, fixed: "" };
}

/** The part analysed (section 1): `trunc(start * rate)` and `trunc(duration * rate)` samples from there. */
export function keepPart(channels: Float32Array[], rate: number, part: Part | null): Float32Array[] {
  if (!part) return channels;
  const n = channels.length ? channels[0].length : 0;
  const first = Math.min(n, Math.max(0, Math.trunc((part.start || 0) * rate)));
  const end = part.duration === null || part.duration === undefined ? n : Math.min(n, first + Math.max(0, Math.trunc(part.duration * rate)));
  if (first === 0 && end === n) return channels;
  return channels.map((c) => c.subarray(first, end));
}

/**
 * Decodes an audio file. `expectedSeconds` is the XAS file's duration when
 * there is one (the length limit is judged on it). Throws AudioError with
 * the message to show.
 */
export async function decodeAudio(
  bytes: ArrayBuffer,
  name: string,
  part: Part | null,
  expectedSeconds: number | null,
): Promise<Decoded> {
  const view = new Uint8Array(bytes);
  const s = sniff(view);
  const long = tooLong(name, expectedSeconds ?? headerSeconds(s));
  if (long) throw new AudioError(long);
  // the digest copies the bytes when called, before decodeAudioData detaches them
  const hash = sha256(bytes);
  const rate = s.sampleRate > 0 ? s.sampleRate : 48000;
  const start = performance.now();
  let buffer: AudioBuffer;
  try {
    const ctx = new OfflineAudioContext(2, 1, rate);
    buffer = await ctx.decodeAudioData(bytes);
  } catch (e) {
    await hash.catch(() => "");
    throw new AudioError(`${name}: ${e instanceof Error && e.message ? e.message : "the browser cannot decode this file"}`);
  }
  const decodeMs = performance.now() - start;
  const decoded: Float32Array[] = [];
  for (let c = 0; c < buffer.numberOfChannels; c++) decoded.push(buffer.getChannelData(c));
  const { channels, fixed } = fixLength(decoded, s);
  const kept = keepPart(channels, buffer.sampleRate, part);
  return {
    channels: kept,
    buffer: kept[0]?.length === buffer.length ? buffer : null,
    rate: buffer.sampleRate,
    fileChannels: buffer.numberOfChannels,
    sniffed: s,
    sha256: await hash,
    fixed,
    decodeMs,
  };
}

/**
 * Step 5: the buffer in which sample n is tick n. `offset` is d* of the
 * alignment check when trusted (sample n + d of the decoded audio is tick
 * n), else 0. The first two channels, or the one of a mono file (played on
 * both by the output's up-mix). The length is that of the part kept.
 */
export function playable(d: Decoded, offset: number): AudioBuffer {
  const played = d.channels.slice(0, 2);
  if (offset === 0 && d.buffer && d.buffer.numberOfChannels <= 2) return d.buffer;
  const length = Math.max(1, played.length ? played[0].length : 0);
  const out = new AudioBuffer({ length, numberOfChannels: Math.max(1, played.length), sampleRate: d.rate });
  played.forEach((c, i) => {
    const data = c as Float32Array<ArrayBuffer>;
    if (offset >= 0) out.copyToChannel(data.subarray(offset), i, 0);
    else out.copyToChannel(data.subarray(0, Math.max(0, c.length + offset)), i, -offset);
  });
  return out;
}
