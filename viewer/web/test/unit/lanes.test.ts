import { describe, expect, it } from "vitest";
import { formatLabel, pick, planLane, short, valueTicks, type LanePlan } from "../../src/model/lanes";
import { buildPages, freshState } from "../../src/model/pages";
import { conformanceModel } from "./model";

const OPTS = { normalised: false, notesOverSpectrogram: true };

describe("lane plans", () => {
  const model = conformanceModel();
  const state = { ...freshState(), ticked: model.list.map((s) => s.name) };
  const pages = buildPages(model, state);

  it("plan every lane of every page, and every signal on its own", () => {
    let lanes = 0;
    for (const page of pages) {
      for (const lane of page.lanes) {
        const plan = planLane(model, lane, OPTS);
        expect(plan.axis[1], lane.key).toBeGreaterThan(plan.axis[0]);
        expect(plan.caption[0].text).toBe(lane.title);
        lanes++;
      }
    }
    expect(lanes).toBeGreaterThan(80);
  });

  it("names the signals of a lane in its caption", () => {
    const overview = pages[0];
    const loudness = planLane(model, overview.lanes.find((l) => l.title === "loudness")!, OPTS);
    expect(loudness.caption.map((p) => p.text)).toEqual(["loudness", "mix.loudness (LUFS)", "[estimated]"]);
    expect(loudness.caption[1].square).not.toBeNull();
  });

  it("gives a lane of rows a row per channel or label, from the top", () => {
    const all = pages.find((p) => p.name === "All")!;
    const hits = planLane(model, all.lanes.find((l) => l.title === "drums.hits")!, OPTS);
    expect(hits.kind).toBe("rows");
    expect(hits.rows).toBeGreaterThan(1);
    expect(hits.ticks[0].at).toBeCloseTo(hits.rows - 0.5);
    const stems = hits.items.find((i) => i.type === "rects");
    expect(stems && stems.type === "rects" && stems.mode).toBe("stem");
  });

  it("selects a segment under the pointer, else the stream", () => {
    const sections = planLane(model, pages.find((p) => p.name === "All")!.lanes.find((l) => l.title === "structure.sections")!, OPTS);
    const seg = sections.pickers.find((p) => p.type === "segments")!;
    expect(seg.type).toBe("segments");
    if (seg.type !== "segments") return;
    const mid = (seg.start[0] + seg.end[0]) / 2;
    expect(pick(sections, mid, 10, 70, 100)).toEqual({ signal: "structure.sections", place: seg.place[0] });
    const empty: LanePlan = { ...sections, pickers: [] };
    expect(pick(empty, mid, 10, 70, 100)).toEqual({ signal: "structure.sections", place: null });
  });
});

describe("drawing helpers", () => {
  it("formats label patterns as Python's str.format, falling back to the label", () => {
    expect(formatLabel("{number:.0f}", "x", { number: 12.5 })).toBe("12");
    expect(formatLabel("{number:.0f}  {label}", "A", { number: 3 })).toBe("3  A");
    expect(formatLabel("{tempo:.2f} /min", "", { tempo: 121.456 })).toBe("121.46 /min");
    expect(formatLabel("{missing:.0f}", "plain", {})).toBe("plain");
    expect(formatLabel("{label:.0f}", "plain", {})).toBe("plain");
    expect(formatLabel("{number}", "x", { number: 4 })).toBe("4.0");
  });
  it("cuts row names to 15 characters", () => {
    expect(short("abcdefghijklmnopqrstuvwxyz")).toBe("abcdefghijklmn…");
    expect(short("fifteen chars!!")).toBe("fifteen chars!!");
  });
  it("puts value ticks at round steps", () => {
    expect(valueTicks(0, 1, 90).map((t) => t.text)).toEqual(["0.0", "0.5", "1.0"]);
    expect(valueTicks(-60, 0, 120).map((t) => t.text)).toEqual(["-60", "-40", "-20", "0"]);
  });
});
