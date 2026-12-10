// W4, the parts of the audio that need no browser: the alignment check on
// synthetic audio (audio.md, section 3), the length set right and the part
// kept (sections 1 and 2; PLAN.md, section 4.5), the length limit, and the
// header of an M4A file.
import { describe, expect, it } from "vitest";
import { PeakMatcher, align, alignmentCheck, framesUsed, type Peaks } from "../../src/audio/align";
import { MAX_SECONDS, fixLength, headerSeconds, keepPart, tooLong } from "../../src/audio/decode";
import { sniff, type Sniffed } from "../../src/audio/sniff";

const HOP = 512;
const RATE = 44100;

/** Noise with a level that wanders, like music: frames of every height. */
function audio(n: number, seed = 1): Float32Array[] {
  let s = seed;
  const rnd = () => ((s = (s * 1103515245 + 12345) % 2 ** 31) / 2 ** 31) * 2 - 1;
  const left = new Float32Array(n);
  const right = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    const level = 0.05 + 0.45 * (0.5 + 0.5 * Math.sin(i / 3000));
    left[i] = level * rnd();
    right[i] = level * rnd() * 0.5;
  }
  return [left, right];
}

/** mix.peak as the analysis writes it: the highest magnitude around each frame, in dB. */
function peaks(x: Float32Array[], frames: number): Peaks {
  const values = new Float32Array(frames);
  for (let i = 0; i < frames; i++) {
    let m = 0;
    for (let n = i * HOP - HOP / 2; n < i * HOP + HOP / 2; n++) {
      if (n < 0 || n >= x[0].length) continue;
      for (const c of x) m = Math.max(m, Math.abs(c[n]));
    }
    values[i] = 20 * Math.log10(Math.max(m, 1e-4));
  }
  return { hop: HOP, values };
}

describe("the alignment check (audio.md, section 3)", () => {
  const x = audio(400 * HOP);
  const p = peaks(x, 400);

  it("matches every frame at the right offset, fewer one sample away", () => {
    const m = new PeakMatcher(x, p, -2, 2);
    m.work();
    expect(m.match(0)).toBe(1);
    expect(m.match(1)).toBeLessThan(1);
    expect(m.match(1)).toBeGreaterThan(0.9);
    expect(m.match(-1)).toBeLessThan(1);
  });

  it("finds the offset of audio that comes late or early", () => {
    for (const k of [0, 37, -250, 1105]) {
      const moved = x.map((c) => {
        const y = new Float32Array(c.length);
        if (k >= 0) y.set(c.subarray(0, c.length - k), k);
        else y.set(c.subarray(-k));
        return y;
      });
      const a = align(moved, p, RATE);
      expect(a.offset, `k ${k}`).toBe(k);
      expect(a.trusted).toBe(true);
    }
  });

  it("does not trust audio that is another file", () => {
    const a = align(audio(400 * HOP, 7), p, RATE);
    expect(a.trusted).toBe(false);
  });

  it("is the same whether worked at once or in slices", () => {
    const whole = new PeakMatcher(x, p, -300, 300);
    whole.work();
    const sliced = new PeakMatcher(x, p, -300, 300);
    let t = 0;
    let steps = 0;
    while (!sliced.work(1, () => t++)) steps++;
    expect(steps).toBeGreaterThan(1);
    expect(Array.from(sliced.counts)).toEqual(Array.from(whole.counts));
  });

  it("uses the frames above -60 dB, at most 2000, spread evenly", () => {
    const v = new Float32Array(5000).fill(-20);
    v[0] = -70;
    const used = framesUsed(v);
    expect(used.length).toBe(2000);
    expect(used[0]).toBe(1);
    expect(used[1999]).toBeGreaterThan(4990);
    expect(framesUsed(new Float32Array([-70, -10, -59.9, -60]))).toEqual(Int32Array.from([1, 2]));
  });

  it("prefers the smaller offset of equal matches", () => {
    const silent: Float32Array[] = [new Float32Array(1000)];
    const m = new PeakMatcher(silent, { hop: HOP, values: new Float32Array([-10]) }, -3, 3);
    m.work();
    expect(m.best().offset).toBe(0);
  });

  it("words its result as section 3.3 says", () => {
    expect(alignmentCheck({ offset: 0, match: 1, trusted: true }, RATE)).toEqual({ key: "alignment", ok: true, message: "Sample 0 of the audio is tick 0 of the file." });
    expect(alignmentCheck({ offset: 1105, match: 1, trusted: true }, RATE).message).toBe(
      "This decoder places the audio 1105 samples (25.1 ms) later than the analysis did; the viewer has moved it to match.");
    expect(alignmentCheck({ offset: -529, match: 0.95, trusted: true }, RATE).message).toBe(
      "This decoder places the audio 529 samples (12.0 ms) earlier than the analysis did; the viewer has moved it to match.");
    expect(alignmentCheck({ offset: 3, match: 0.4626, trusted: false }, RATE)).toEqual({
      key: "alignment", ok: false,
      message: "The audio does not line up with the analysis (46% of the frames agree at best); times cannot be trusted.",
    });
  });
});

describe("the length and the part kept (audio.md, sections 1 and 2)", () => {
  const ch = (n: number) => [Float32Array.from({ length: n }, (_, i) => i)];
  const mp3: Sniffed = { format: "mp3", sampleRate: RATE, channels: 1, frames: 1152 * 10 - 576 - 1000, mp3: { frames: 10, samplesPerFrame: 1152, delay: 576, padding: 1000, tag: "Info" } };

  it("an MP3 returned in whole frames loses the delay and the padding", () => {
    const r = fixLength(ch(11520), mp3);
    expect(r.fixed).toBe("mp3 delay removed");
    expect(r.channels[0].length).toBe(11520 - 576 - 1000);
    expect(r.channels[0][0]).toBe(576);
  });

  it("a gapless MP3 is left as it is", () => {
    const r = fixLength(ch(9944), mp3);
    expect(r.fixed).toBe("");
    expect(r.channels[0].length).toBe(9944);
  });

  it("an Ogg file short by less than 2048 samples is padded with silence", () => {
    const ogg: Sniffed = { format: "ogg", sampleRate: RATE, channels: 2, frames: 44237 };
    const r = fixLength([...ch(44109), ...ch(44109)], ogg);
    expect(r.fixed).toBe("ogg padded");
    expect(r.channels.map((c) => c.length)).toEqual([44237, 44237]);
    expect(r.channels[0][44108]).toBe(44108);
    expect(r.channels[0][44200]).toBe(0);
    expect(fixLength(ch(40000), ogg).fixed).toBe("");
    expect(fixLength(ch(44237), ogg).fixed).toBe("");
  });

  it("keeps trunc(start * rate) and trunc(duration * rate) samples from there", () => {
    const x = ch(1000);
    expect(keepPart(x, 100, null)[0].length).toBe(1000);
    const a = keepPart(x, 100, { start: 1.239, duration: 2.019 })[0];
    expect([a[0], a.length]).toEqual([123, 201]);
    const b = keepPart(x, 100, { start: 9, duration: null })[0];
    expect([b[0], b.length]).toEqual([900, 100]);
    expect(keepPart(x, 100, { start: 9, duration: 5 })[0].length).toBe(100);
  });

  it("refuses more than 45 minutes", () => {
    expect(tooLong("a.wav", MAX_SECONDS)).toBeNull();
    expect(tooLong("a.wav", null)).toBeNull();
    expect(tooLong("long.flac", 50.5 * 60)).toBe(
      "long.flac is 50 minutes long. The viewer holds the audio in memory and does not load more than 45 minutes.");
    expect(tooLong("long.flac", 47.5 * 60)).toBe(
      "long.flac is 48 minutes long. The viewer holds the audio in memory and does not load more than 45 minutes.");
  });

  it("takes the length in seconds from the header", () => {
    expect(headerSeconds({ format: "wav", sampleRate: 48000, channels: 2, frames: 96000 })).toBe(2);
    expect(headerSeconds({ format: "m4a", sampleRate: 0, channels: 0, frames: null, seconds: 3.5 })).toBe(3.5);
    expect(headerSeconds({ format: "unknown", sampleRate: 0, channels: 0, frames: null })).toBeNull();
  });
});

describe("the header of an M4A file", () => {
  /** A box: size, type, body. */
  const box = (type: string, ...body: Uint8Array[]): Uint8Array => {
    const size = 8 + body.reduce((s, b) => s + b.length, 0);
    const out = new Uint8Array(size);
    new DataView(out.buffer).setUint32(0, size);
    for (let i = 0; i < 4; i++) out[4 + i] = type.charCodeAt(i);
    let o = 8;
    for (const b of body) {
      out.set(b, o);
      o += b.length;
    }
    return out;
  };
  const bytes = (n: number, f: (v: DataView) => void) => {
    const b = new Uint8Array(n);
    f(new DataView(b.buffer));
    return b;
  };
  const mdhd = bytes(24, (v) => {
    v.setUint32(12, 48000); // timescale
    v.setUint32(16, 48000 * 3); // duration
  });
  const hdlr = bytes(24, (v) => "soun".split("").forEach((c, i) => v.setUint8(8 + i, c.charCodeAt(0))));
  const mp4a = box("mp4a", bytes(28, (v) => {
    v.setUint16(16, 2);
    v.setUint16(18, 16);
    v.setUint32(24, 48000 * 65536);
  }));
  const stsd = box("stsd", bytes(8, (v) => v.setUint32(4, 1)), mp4a);
  const file = new Uint8Array([
    ...box("ftyp", new TextEncoder().encode("M4A \0\0\0\0")),
    ...box("moov", box("trak", box("mdia", box("mdhd", mdhd), box("hdlr", hdlr), box("minf", box("stbl", stsd))))),
  ]);

  it("gives the rate and the channels of the sound track, and its length in seconds", () => {
    const s = sniff(file);
    expect(s).toEqual({ format: "m4a", sampleRate: 48000, channels: 2, frames: null, seconds: 3 });
  });
});
