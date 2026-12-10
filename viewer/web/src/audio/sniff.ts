// Reads the header of an audio file before decoding it (PLAN.md, section 4.5,
// step 1): the format, the sample rate, the channels, and the length in
// samples as the reference decoder returns it. For an MP3, the encoder's delay
// and padding from its LAME tag. Imports nothing of the browser.
//
// M4A: the rate and the channels of its first sound track, and its length
// in seconds (the decoder decides the length in samples, and the checks judge).

export type AudioFormat = "wav" | "aiff" | "flac" | "mp3" | "ogg" | "m4a" | "unknown";

export interface Sniffed {
  format: AudioFormat;
  sampleRate: number;
  channels: number;
  /** Length in samples once decoded gaplessly; null when the header does not say. */
  frames: number | null;
  /** Length in seconds when only that is known (M4A). */
  seconds?: number;
  /** MP3 only: samples in whole frames, before delay and padding are removed. */
  mp3?: { frames: number; samplesPerFrame: number; delay: number; padding: number; tag: string };
}

function ascii(b: Uint8Array, o: number, n: number): string {
  let s = "";
  for (let i = 0; i < n && o + i < b.length; i++) s += String.fromCharCode(b[o + i]);
  return s;
}

export function sniff(bytes: Uint8Array): Sniffed {
  const head = ascii(bytes, 0, 4);
  if ((head === "RIFF" || head === "RF64") && ascii(bytes, 8, 4) === "WAVE") return sniffWav(bytes);
  if (head === "FORM" && (ascii(bytes, 8, 4) === "AIFF" || ascii(bytes, 8, 4) === "AIFC")) return sniffAiff(bytes);
  if (head === "fLaC") return sniffFlac(bytes);
  if (head === "OggS") return sniffOgg(bytes);
  if (ascii(bytes, 4, 4) === "ftyp") return sniffM4a(bytes);
  const mp3 = sniffMp3(bytes);
  if (mp3) return mp3;
  return { format: "unknown", sampleRate: 0, channels: 0, frames: null };
}

function sniffWav(b: Uint8Array): Sniffed {
  const v = new DataView(b.buffer, b.byteOffset, b.byteLength);
  let o = 12;
  let rate = 0;
  let channels = 0;
  let blockAlign = 0;
  let frames: number | null = null;
  let ds64Data: number | null = null;
  while (o + 8 <= b.length) {
    const id = ascii(b, o, 4);
    const size = v.getUint32(o + 4, true);
    if (id === "ds64") ds64Data = Number(v.getBigUint64(o + 16, true));
    if (id === "fmt ") {
      channels = v.getUint16(o + 10, true);
      rate = v.getUint32(o + 12, true);
      blockAlign = v.getUint16(o + 20, true);
    }
    if (id === "data") {
      const bytes = size === 0xffffffff && ds64Data !== null ? ds64Data : size;
      frames = blockAlign ? Math.floor(bytes / blockAlign) : null;
      break;
    }
    o += 8 + size + (size & 1);
  }
  return { format: "wav", sampleRate: rate, channels, frames };
}

function extended80(b: Uint8Array, o: number): number {
  const exp = ((b[o] & 0x7f) << 8) | b[o + 1];
  let mant = 0;
  for (let i = 0; i < 8; i++) mant = mant * 256 + b[o + 2 + i];
  return mant * 2 ** (exp - 16383 - 63);
}

function sniffAiff(b: Uint8Array): Sniffed {
  const v = new DataView(b.buffer, b.byteOffset, b.byteLength);
  let o = 12;
  while (o + 8 <= b.length) {
    const id = ascii(b, o, 4);
    const size = v.getUint32(o + 4, false);
    if (id === "COMM") {
      return {
        format: "aiff",
        channels: v.getUint16(o + 8, false),
        frames: v.getUint32(o + 10, false),
        sampleRate: Math.round(extended80(b, o + 16)),
      };
    }
    o += 8 + size + (size & 1);
  }
  return { format: "aiff", sampleRate: 0, channels: 0, frames: null };
}

function sniffFlac(b: Uint8Array): Sniffed {
  // STREAMINFO is the first metadata block: header of 4 bytes at 4.
  const o = 8;
  const rate = (b[o + 10] << 12) | (b[o + 11] << 4) | (b[o + 12] >> 4);
  const channels = ((b[o + 12] >> 1) & 0x7) + 1;
  const total = (b[o + 13] & 0x0f) * 2 ** 32 + ((b[o + 14] << 24) >>> 0) + (b[o + 15] << 16) + (b[o + 16] << 8) + b[o + 17];
  return { format: "flac", sampleRate: rate, channels, frames: total || null };
}

function sniffOgg(b: Uint8Array): Sniffed {
  // First page: the identification header of Vorbis (or Opus).
  const segments = b[26];
  const body = 27 + segments;
  let rate = 0;
  let channels = 0;
  let codec = "";
  if (b[body] === 1 && ascii(b, body + 1, 6) === "vorbis") {
    const v = new DataView(b.buffer, b.byteOffset, b.byteLength);
    channels = b[body + 11];
    rate = v.getUint32(body + 12, true);
    codec = "vorbis";
  } else if (ascii(b, body, 8) === "OpusHead") {
    channels = b[body + 9];
    rate = 48000;
    codec = "opus";
  }
  // Last page: its granule position is the length (less Opus's pre-skip).
  let frames: number | null = null;
  for (let o = b.length - 27; o >= 0; o--) {
    if (b[o] === 0x4f && b[o + 1] === 0x67 && b[o + 2] === 0x67 && b[o + 3] === 0x53) {
      const v = new DataView(b.buffer, b.byteOffset, b.byteLength);
      const granule = Number(v.getBigInt64(o + 6, true));
      if (granule >= 0) {
        frames = granule;
        if (codec === "opus") frames -= new DataView(b.buffer, b.byteOffset).getUint16(body + 10, true);
      }
      break;
    }
  }
  return { format: "ogg", sampleRate: rate, channels, frames };
}

const MP3_RATES = [
  [11025, 12000, 8000], // MPEG 2.5
  [0, 0, 0],
  [22050, 24000, 16000], // MPEG 2
  [44100, 48000, 32000], // MPEG 1
];
const MP3_BITRATES_V1_L3 = [0, 32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320];
const MP3_BITRATES_V2_L3 = [0, 8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 144, 160];

function sniffMp3(b: Uint8Array): Sniffed | null {
  let o = 0;
  if (ascii(b, 0, 3) === "ID3") {
    const size = ((b[6] & 0x7f) << 21) | ((b[7] & 0x7f) << 14) | ((b[8] & 0x7f) << 7) | (b[9] & 0x7f);
    o = 10 + size + (b[5] & 0x10 ? 10 : 0);
  }
  // The first frame header: sync, layer III, a valid rate and bitrate.
  for (; o + 4 <= b.length && o < 1 << 20; o++) {
    if (b[o] !== 0xff || (b[o + 1] & 0xe0) !== 0xe0) continue;
    const version = (b[o + 1] >> 3) & 3;
    const layer = (b[o + 1] >> 1) & 3;
    const bitrateIndex = b[o + 2] >> 4;
    const rateIndex = (b[o + 2] >> 2) & 3;
    if (version === 1 || layer !== 1 || bitrateIndex === 0 || bitrateIndex === 15 || rateIndex === 3) continue;
    const rate = MP3_RATES[version][rateIndex];
    const mpeg1 = version === 3;
    const mode = b[o + 3] >> 6;
    const channels = mode === 3 ? 1 : 2;
    const samplesPerFrame = mpeg1 ? 1152 : 576;
    const padded = (b[o + 2] >> 1) & 1;
    const kbps = (mpeg1 ? MP3_BITRATES_V1_L3 : MP3_BITRATES_V2_L3)[bitrateIndex];
    const frameBytes = Math.floor(((mpeg1 ? 144 : 72) * kbps * 1000) / rate) + padded;
    // Xing or Info tag in the first frame, after the side information.
    const side = mpeg1 ? (channels === 1 ? 17 : 32) : channels === 1 ? 9 : 17;
    const x = o + 4 + side;
    const tag = ascii(b, x, 4);
    if (tag === "Xing" || tag === "Info") {
      const v = new DataView(b.buffer, b.byteOffset, b.byteLength);
      const flags = v.getUint32(x + 4, false);
      let p = x + 8;
      let frames = 0;
      if (flags & 1) {
        frames = v.getUint32(p, false);
        p += 4;
      }
      if (flags & 2) p += 4;
      if (flags & 4) p += 100;
      if (flags & 8) p += 4;
      // LAME extension: 9 bytes of version, then 12 bytes, then delay and padding.
      let delay = 0;
      let padding = 0;
      const encoder = ascii(b, p, 4);
      if (encoder === "LAME" || encoder === "Lavf" || encoder === "Lavc" || encoder === "L3.9") {
        const d = p + 21;
        delay = (b[d] << 4) | (b[d + 1] >> 4);
        padding = ((b[d + 1] & 0x0f) << 8) | b[d + 2];
      }
      const total = frames * samplesPerFrame;
      return {
        format: "mp3",
        sampleRate: rate,
        channels,
        frames: frames ? total - delay - padding : null,
        mp3: { frames, samplesPerFrame, delay, padding, tag },
      };
    }
    // No tag: count the frames from their headers (a CBR estimate is enough
    // for the length limit; the alignment check judges the rest).
    const estimate = frameBytes > 0 ? Math.floor((b.length - o) / frameBytes) * samplesPerFrame : null;
    return { format: "mp3", sampleRate: rate, channels, frames: null, mp3: { frames: estimate ? estimate / samplesPerFrame : 0, samplesPerFrame, delay: 0, padding: 0, tag: "" } };
  }
  return null;
}

/** The boxes inside [start, end): type, start of the body, end. */
function* boxes(b: Uint8Array, start: number, end: number): Generator<[string, number, number]> {
  const v = new DataView(b.buffer, b.byteOffset, b.byteLength);
  let o = start;
  while (o + 8 <= end) {
    let size = v.getUint32(o, false);
    let body = o + 8;
    if (size === 1) {
      size = Number(v.getBigUint64(o + 8, false));
      body = o + 16;
    } else if (size === 0) size = end - o;
    if (size < 8 || o + size > end) return;
    yield [ascii(b, o + 4, 4), body, o + size];
    o += size;
  }
}

function child(b: Uint8Array, start: number, end: number, type: string): [number, number] | null {
  for (const [t, s, e] of boxes(b, start, end)) if (t === type) return [s, e];
  return null;
}

function sniffM4a(b: Uint8Array): Sniffed {
  const none: Sniffed = { format: "m4a", sampleRate: 0, channels: 0, frames: null };
  const v = new DataView(b.buffer, b.byteOffset, b.byteLength);
  const moov = child(b, 0, b.length, "moov");
  if (!moov) return none;
  for (const [type, s, e] of boxes(b, moov[0], moov[1])) {
    if (type !== "trak") continue;
    const mdia = child(b, s, e, "mdia");
    if (!mdia) continue;
    const hdlr = child(b, mdia[0], mdia[1], "hdlr");
    if (!hdlr || ascii(b, hdlr[0] + 8, 4) !== "soun") continue;
    const mdhd = child(b, mdia[0], mdia[1], "mdhd");
    let seconds: number | undefined;
    if (mdhd) {
      const version = b[mdhd[0]];
      const timescale = v.getUint32(mdhd[0] + (version === 1 ? 20 : 12), false);
      const duration = version === 1 ? Number(v.getBigUint64(mdhd[0] + 24, false)) : v.getUint32(mdhd[0] + 16, false);
      if (timescale > 0) seconds = duration / timescale;
    }
    const minf = child(b, mdia[0], mdia[1], "minf");
    const stbl = minf && child(b, minf[0], minf[1], "stbl");
    const stsd = stbl && child(b, stbl[0], stbl[1], "stsd");
    if (!stsd) return { ...none, seconds };
    // a full box: version and flags, the count, then the sample entries
    for (const [, es] of boxes(b, stsd[0] + 8, stsd[1])) {
      // 6 reserved, the reference index, 8 reserved, then channels, size, 4 reserved, rate in 16.16
      const channels = v.getUint16(es + 16, false);
      const rate = v.getUint32(es + 24, false) >>> 16;
      return { format: "m4a", sampleRate: rate, channels, frames: null, seconds };
    }
    return { ...none, seconds };
  }
  return none;
}
