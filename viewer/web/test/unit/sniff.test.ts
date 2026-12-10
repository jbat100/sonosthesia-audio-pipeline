import { describe, expect, it } from "vitest";
import { sniff } from "../../src/audio/sniff";
import { fixtureBytes, fixtureJson } from "./fixtures";

interface Expected {
  files: { file: string; sampleRate: number; channels: number; frames: number }[];
}

describe("sniffing the header (W0, step 1 of PLAN.md section 4.5)", () => {
  const expected = fixtureJson<Expected>("audio/audio.expected.json");
  for (const f of expected.files) {
    it(f.file, () => {
      const s = sniff(fixtureBytes(`audio/${f.file}`));
      expect(s.sampleRate).toBe(f.sampleRate);
      expect(s.channels).toBe(f.channels);
      expect(s.frames).toBe(f.frames);
    });
  }
  it("drums.mp3", () => {
    const s = sniff(fixtureBytes("track/drums.mp3"));
    expect([s.sampleRate, s.channels, s.frames]).toEqual([44100, 1, 617400]);
  });
});
