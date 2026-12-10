import { describe, expect, it } from "vitest";
import { buildPages, freshState } from "../../src/model/pages";
import { cursorRows, selectionRows } from "../../src/model/panels";
import { clockText, dumps, fixed, floatRepr, general, percent, repr, signed } from "../../src/model/pyfmt";
import { Metre, nowRows } from "../../src/model/time";
import { parsePy } from "../../src/xas/pyjson";
import { fixtureJson } from "./fixtures";
import { conformanceModel } from "./model";

interface TimeCase {
  t: number;
  clock: string;
  position: (number | null)[] | null;
  text: string;
  tempo: number | null;
  now: [string, string][];
}

type Values = { t: number } & Record<string, { raw: number[]; normalised: number[] }>;

const fixture = fixtureJson<{ cases: TimeCase[]; values: Values[] }>("viewer/time.json");

const close = (a: number, b: number, tol = 1e-5) => Math.abs(a - b) <= Math.max(tol, tol * Math.abs(b));

describe("C5 musical time", () => {
  const model = conformanceModel();
  const metre = new Metre(model);

  it.each(fixture.cases.map((c) => [c.t, c] as const))("at %f s", (t, c) => {
    expect(clockText(t)).toBe(c.clock);
    expect(metre.at(t)).toEqual(c.position);
    expect(metre.text(t)).toBe(c.text);
    const tempo = metre.tempo(t);
    if (c.tempo === null) expect(tempo).toBeNull();
    else expect(close(tempo!, c.tempo)).toBe(true);
    expect(nowRows(model, t)).toEqual(c.now);
  });

  it.each(fixture.values.map((v) => [v.t, v] as const))("values at %f s", (t, v) => {
    for (const [name, want] of Object.entries(v)) {
      if (name === "t") continue;
      const { raw, normalised } = want as { raw: number[]; normalised: number[] };
      const gotRaw = model.reader.sampleAll(name, t);
      const gotNorm = model.reader.normalisedAll(name, t);
      raw.forEach((x, i) => expect(close(gotRaw[i], x), `${name}[${i}] ${gotRaw[i]} against ${x}`).toBe(true));
      normalised.forEach((x, i) => expect(close(gotNorm[i], x), `${name}[${i}] normalised`).toBe(true));
    }
  });
});

describe("Python formatting", () => {
  it("rounds half to even on the exact value", () => {
    expect(fixed(0.5, 0)).toBe("0");
    expect(fixed(1.5, 0)).toBe("2");
    expect(fixed(2.5, 0)).toBe("2");
    expect(fixed(0.125, 2)).toBe("0.12");
    expect(fixed(0.375, 2)).toBe("0.38");
    expect(fixed(1.005, 2)).toBe("1.00");
    expect(fixed(-0.001, 2)).toBe("-0.00");
    expect(fixed(123456.789, 1)).toBe("123456.8");
    expect(signed(0.25, 2)).toBe("+0.25");
    expect(signed(-1, 2)).toBe("-1.00");
    expect(percent(0.125, 0)).toBe("12%");
    expect(percent(0.995, 0)).toBe("100%");
  });
  it("writes g as Python does", () => {
    expect(general(0)).toBe("0");
    expect(general(12.5)).toBe("12.5");
    expect(general(1e-5)).toBe("1e-05");
    expect(general(0.0001)).toBe("0.0001");
    expect(general(123456789)).toBe("1.23457e+08");
    expect(general(-32.036878, 4)).toBe("-32.04");
    expect(general(9.99996, 4)).toBe("10");
    expect(general(99999.5, 5)).toBe("1e+05");
    expect(general(0.000123456, 5)).toBe("0.00012346");
  });
  it("writes repr as Python does", () => {
    expect(floatRepr(240)).toBe("240.0");
    expect(floatRepr(0.1)).toBe("0.1");
    expect(floatRepr(1e16)).toBe("1e+16");
    expect(floatRepr(1e15)).toBe("1000000000000000.0");
    expect(floatRepr(1e-5)).toBe("1e-05");
    expect(floatRepr(0.0001)).toBe("0.0001");
    expect(floatRepr(-1.5e-7)).toBe("-1.5e-07");
    expect(repr(parsePy('["4/4", 1, 2.0, true, null, {"a": "it\'s"}]'))).toBe(
      `['4/4', 1, 2.0, True, None, {'a': "it's"}]`,
    );
  });
  it("dumps as Python's json does", () => {
    const v = parsePy('{"tempo": 240.0, "s": "Café ♪ \\"q\\" \\\\ \\n", "e": {}, "l": [], "n": NaN, "i": 3}');
    expect(dumps(v)).toBe('{"tempo": 240.0, "s": "Café ♪ \\"q\\" \\\\ \\n", "e": {}, "l": [], "n": NaN, "i": 3}');
    expect(dumps(parsePy('{"a": [1, {"b": 2.5}], "c": []}'), 1)).toBe(
      '{\n "a": [\n  1,\n  {\n   "b": 2.5\n  }\n ],\n "c": []\n}',
    );
  });
});

describe("panels", () => {
  const model = conformanceModel();
  it("gives a row per signal of the lanes under the pointer", () => {
    const pages = buildPages(model, freshState());
    const lanes = pages[0].lanes;
    const rows = cursorRows(model, lanes, 3.21);
    const loudness = rows.find((r) => r[0] === "mix.loudness")!;
    expect(loudness).toEqual(["mix.loudness", "-32.04 LUFS", "0.07"]);
    for (const r of rows) expect(r.length).toBe(3);
  });
  it("shows a record and a stream", () => {
    const record = selectionRows(model, "structure.sections", 0);
    expect(record[0]).toEqual(["stream", "structure.sections"]);
    expect(record[1][1]).toMatch(/^1 of \d+$/);
    expect(record.at(-1)![0]).toBe("source");
    const stream = selectionRows(model, "mix.loudness", null);
    expect(stream.map((r) => r[0]).slice(0, 6)).toEqual(["stream", "signal", "kind", "source", "analyser", "frames"]);
    expect(stream.find((r) => r[0] === "range")![1]).toMatch(/^\[-?\d+\.\d+, -?\d+\.\d+\]$/);
  });
});
