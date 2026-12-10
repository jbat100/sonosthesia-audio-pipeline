// Follow modes (window.md, section 6), Left and Right (section 7) and the
// settings (section 8), without a browser.
import { describe, expect, it } from "vitest";
import { followRange, nextFollow, stepTarget } from "../../src/model/follow";
import { DEFAULTS, parseSettings } from "../../src/ui/settings";

describe("follow modes", () => {
  it("cycles off, page, centred", () => {
    expect(nextFollow("off")).toBe("page");
    expect(nextFollow("page")).toBe("centred");
    expect(nextFollow("centred")).toBe("off");
  });

  it("page jumps when the playhead leaves [t0, t1), keeping the width", () => {
    expect(followRange("page", 10, 20, 15)).toBeNull();
    expect(followRange("page", 10, 20, 20)).toEqual([20, 30]);
    expect(followRange("page", 10, 20, 9.5)).toEqual([9.5, 19.5]);
    expect(followRange("off", 10, 20, 50)).toBeNull();
  });

  it("centred keeps the playhead in the middle", () => {
    expect(followRange("centred", 10, 20, 12)).toEqual([7, 17]);
  });
});

describe("Left and Right", () => {
  const times = [Float64Array.from([1, 2, 3]), Float64Array.from([2.5])];

  it("go to the last time before t - 0.0001 or the first after t + 0.0001", () => {
    expect(stepTarget(times, 2, 1, 10)).toBe(2.5);
    expect(stepTarget(times, 2, -1, 10)).toBe(1);
    expect(stepTarget(times, 2.00005, -1, 10)).toBe(1); // 2 is within 0.0001
    expect(stepTarget(times, 2.00005, 1, 10)).toBe(2.5);
    expect(stepTarget(times, 1.9998, 1, 10)).toBe(2);
  });

  it("move by 5 seconds when there is no target, kept within the track", () => {
    expect(stepTarget(times, 3, 1, 10)).toBe(8);
    expect(stepTarget(times, 3, 1, 6)).toBe(6);
    expect(stepTarget(times, 0.5, -1, 10)).toBe(0);
    expect(stepTarget([], 7, -1, 10)).toBe(2);
  });
});

describe("settings", () => {
  it("default as window.md, section 8, says", () => {
    expect(parseSettings(null)).toEqual(DEFAULTS);
    expect(DEFAULTS).toMatchObject({ volume: 1, latencyMs: 0, follow: "off", normalised: false, grid: false, notesOverSpectrogram: true });
  });

  it("keep what is valid and replace the rest by the default", () => {
    const s = parseSettings(JSON.stringify({ volume: 0.5, follow: "centred", grid: "yes", normalised: true, pageList: 9999, extra: 1 }));
    expect(s.volume).toBe(0.5);
    expect(s.follow).toBe("centred");
    expect(s.grid).toBe(false);
    expect(s.normalised).toBe(true);
    expect(s.pageList).toBe(600);
    expect(parseSettings("{not json")).toEqual(DEFAULTS);
    expect(parseSettings(JSON.stringify({ follow: "sideways", volume: 7 }))).toMatchObject({ follow: "off", volume: 1 });
  });
});
