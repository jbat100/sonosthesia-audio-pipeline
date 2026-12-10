// The ruler and the grid (drawing.md, sections 6 and 7), the range on view
// (window.md, section 3) and the stacking of lanes (drawing.md, section 1).
import { describe, expect, it } from "vitest";
import { barStep, MedianSpacing, numbered, timeStep, timeText } from "../../src/model/ruler";
import { TimeRange } from "../../src/model/range";
import { CAPTION, GAP, stackLanes } from "../../src/ui/layout";

describe("ruler", () => {
  it("writes times as the Qt viewer's axis does", () => {
    expect(timeText(0, 30)).toBe("0:00");
    expect(timeText(75, 5)).toBe("1:15");
    expect(timeText(62.5, 1)).toBe("1:02"); // half to even
    expect(timeText(63.5, 1)).toBe("1:04");
    expect(timeText(-5, 5)).toBe("-0:05");
    expect(timeText(61.25, 0.5)).toBe("1:01.2"); // 61.25 is exact: half to even
    expect(timeText(3.25, 0.1)).toBe("0:03.2");
    expect(timeText(3.0625, 0.05)).toBe("0:03.062"); // exact: half to even
    expect(timeText(3.0125, 0.05)).toBe("0:03.013"); // the double is above the tie
    expect(timeText(600, 60)).toBe("10:00");
  });

  it("puts time labels at least 72 pixels apart on round steps", () => {
    expect(timeStep(1)).toBe(120); // 120 px
    expect(timeStep(5)).toBe(15); // 75 px
    expect(timeStep(1000)).toBe(0.1);
    expect(timeStep(1e6)).toBe(0.001);
    expect(timeStep(1e-6)).toBe(3600);
  });

  it("numbers every step-th bar, the step doubling until 38 pixels", () => {
    expect(barStep(40)).toBe(1);
    expect(barStep(38)).toBe(1);
    expect(barStep(37.9)).toBe(2);
    expect(barStep(9.4)).toBe(8);
    expect([1, 2, 3, 4, 5, 9, 17].filter((n) => numbered(n, 4))).toEqual([1, 5, 9, 17]);
    expect([0, 1, 2, 3].filter((n) => numbered(n, 1))).toEqual([0, 1, 2, 3]);
    expect([-3, -1, 0, 1].filter((n) => numbered(n, 2))).toEqual([-3, -1, 1]); // Python's mod
  });

  it("takes the median spacing of the times on view and the one before", () => {
    const m = new MedianSpacing();
    const t = [0, 1, 2, 4, 7, 8, 9];
    // on view 2..4 (indices 2 to 4): spacings from index 1 to 5: 1, 2, 3, 1
    expect(m.of(t, 2, 5)).toBe(1.5);
    expect(m.of(t, 0, 7)).toBe(1); // 1 1 2 3 1 1 -> sorted 1 1 1 1 2 3
    expect(m.of(t, 0, 3)).toBe(1);
    expect(m.of([5], 0, 1)).toBeNull();
    const many = Array.from({ length: 1001 }, (_, i) => i * i);
    expect(m.of(many, 0, 1001)).toBe(1000); // spacings 1, 3, …, 1999: the middle is 1000
  });
});

describe("range on view", () => {
  it("is shown whole for a new track and kept within its limits", () => {
    const r = new TimeRange();
    r.reset(100);
    expect([r.t0, r.t1]).toEqual([0, 100]);
    r.set(-50, 500); // wider than duration + 2 pad
    expect(r.width).toBeCloseTo(104, 9);
    expect(r.t0).toBeCloseTo(-2, 9);
    r.set(50, 50.001);
    expect(r.width).toBeCloseTo(0.01, 12);
    r.set(200, 210);
    expect(r.t1).toBeCloseTo(102, 9);
    r.set(-30, -20);
    expect(r.t0).toBeCloseTo(-2, 9);
  });

  it("zooms about the time under the pointer", () => {
    const r = new TimeRange();
    r.reset(100);
    r.set(10, 30);
    r.zoom(0.75, 15);
    expect(r.width).toBeCloseTo(15, 9);
    expect((15 - r.t0) / r.width).toBeCloseTo(0.25, 9);
    r.pan(5);
    expect(r.t0).toBeCloseTo(16.25, 9);
    expect(r.whole()).toBe(true);
    expect([r.t0, r.t1]).toEqual([0, 100]);
  });
});

describe("stacking lanes", () => {
  it("scrolls when the page is taller than the column", () => {
    const { boxes, total } = stackLanes([100, 50], 100);
    expect(boxes).toEqual([
      { top: 0, plotTop: CAPTION, plotHeight: 100 },
      { top: 100 + CAPTION + GAP, plotTop: 100 + 2 * CAPTION + GAP, plotHeight: 50 },
    ]);
    expect(total).toBe(150 + 2 * CAPTION + GAP);
  });

  it("grows lanes in proportion to their heights to fill the column", () => {
    const natural = 100 + 50 + 2 * CAPTION + GAP;
    const { boxes, total } = stackLanes([100, 50], natural + 101);
    expect(total).toBe(natural + 101);
    const rows = boxes.map((b) => b.plotHeight + CAPTION);
    expect(rows[0] - (100 + CAPTION)).toBe(Math.floor((101 * (100 + CAPTION)) / (150 + 2 * CAPTION)));
    expect(rows[0] + rows[1] + GAP).toBe(total);
  });
});
