import { describe, expect, it } from "vitest";
import { audibleTick, contextTimeNow } from "../../src/audio/clock";

describe("C13 playhead arithmetic (audio.md, section 5)", () => {
  const run = { startTick: 48000, startTime: 10 };
  it("follows the context time less latency and offset", () => {
    expect(audibleTick(run, 11, 0.02, 0.01, 48000, 1e9)).toBeCloseTo(48000 + 0.97 * 48000, 6);
  });
  it("is never before the start of the run", () => {
    expect(audibleTick(run, 10.01, 0.05, 0, 48000, 1e9)).toBe(48000);
  });
  it("is never past the end of the track", () => {
    expect(audibleTick(run, 100, 0, 0, 48000, 96000)).toBe(96000);
  });
  it("moves back when the offset is raised", () => {
    expect(audibleTick(run, 12, 0, 0.5, 48000, 1e9)).toBeLessThan(audibleTick(run, 12, 0, 0, 48000, 1e9));
  });
  it("carries an output timestamp to the frame's time", () => {
    expect(contextTimeNow({ contextTime: 5, performanceTime: 1000 }, 1250)).toBeCloseTo(5.25, 9);
  });
});
