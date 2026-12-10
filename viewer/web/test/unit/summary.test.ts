import { describe, expect, it } from "vitest";
import {
  analyserRows,
  checkRows,
  checksumsCheck,
  fileRows,
  headerRows,
  metadataRows,
  runChecks,
  streamRows,
} from "../../src/model/summary";
import { fixtureJson } from "./fixtures";
import { conformanceModel } from "./model";

const expected = fixtureJson<{
  header: [string, string][];
  metadata: [string, string][];
  analysers: string[][];
  streams: string[][];
}>("viewer/summary.json");

describe("C6 summary", () => {
  const model = conformanceModel();
  it("has the rows of the file", () => expect(headerRows(model)).toEqual(expected.header));
  it("has the rows of the metadata", () => expect(metadataRows(model)).toEqual(expected.metadata));
  it("has the rows of the analysers", () => expect(analyserRows(model)).toEqual(expected.analysers));
  it("has the rows of the streams", () => expect(streamRows(model)).toEqual(expected.streams));
  it("ends the File tab with the time it was read", () => {
    const rows = fileRows(model);
    expect(rows.at(-1)![0]).toBe("Read");
    expect(rows.at(-1)![1]).toMatch(/^\d\d:\d\d:\d\d$/);
  });
});

describe("checks", () => {
  const model = conformanceModel();
  it("passes and fails with the messages of data.md, section 4", () => {
    const ok = runChecks(model, { sha256: "x", rate: model.rate, length: model.durationTicks });
    expect(ok.map((c) => c.key)).toEqual(model.source.sha256 ? ["hash", "rate", "length"] : ["rate", "length"]);
    expect(ok.find((c) => c.key === "rate")!.message).toBe(`Sample rate ${model.rate} Hz, as analysed.`);
    const bad = runChecks(model, { sha256: "x", rate: 44100, length: 5 });
    expect(bad.find((c) => c.key === "rate")!.message).toBe(
      `The analysis used another sample rate (${model.rate} Hz, the audio decodes at 44100 Hz); the file is shown but times cannot be trusted.`,
    );
    expect(bad.find((c) => c.key === "length")!.message).toBe(
      `The audio decodes to a different length here than where it was analysed (5 samples against ${model.durationTicks}).`,
    );
    const tab = checkRows([...bad, checksumsCheck("chunk CRC mismatch (stream 3)")], true, { present: true, error: "", pending: false });
    expect(tab.title).toBe(`Checks (${bad.filter((c) => !c.ok).length + 1} failed)`);
    expect(tab.rows.at(-1)).toEqual(["checksums", "FAILED: The XAS file is damaged: chunk CRC mismatch (stream 3)."]);
    expect(checkRows([], true, { present: false, error: "", pending: true }).rows).toEqual([["audio", "being decoded"]]);
  });
});
