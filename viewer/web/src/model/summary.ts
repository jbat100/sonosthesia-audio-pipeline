// The summary of the overview page (data.md, section 10), worded as
// `sonosthesia-audio inspect` words it.

import { PyFloat, pyGet, type Py, type PyDict } from "../xas/pyjson";
import { dumps, fixed, general, percent, repr, signed, str } from "./pyfmt";
import { truthy } from "./panels";
import type { XasModel } from "./signals";

export type Row = [label: string, value: string];

/** The descriptor as Python reads it, or an empty dict. */
function descriptor(model: XasModel): PyDict {
  return model.py instanceof Map ? model.py : new Map();
}

/** `d.get(key)` as Python's str. */
function got(d: Py | undefined, key: string): string {
  const v = pyGet(d, key);
  return v === undefined ? "None" : str(v);
}

/** Rows of the File tab before the metadata. */
export function headerRows(model: XasModel): Row[] {
  const d = descriptor(model);
  const h = model.file.header;
  const tool = d.get("tool");
  const rows: Row[] = [
    ["File", model.fileName],
    ["Format", `XAS ${h.majorVersion}.${h.minorVersion}`],
    ["Duration", `${fixed(model.duration, 2)} s`],
    ["Sample rate", `${model.rate} Hz`],
    ["Streams", `${model.descriptor.streams.length} in ${h.chunkCount} chunks, ${fixed(model.size / 1024, 0)} KiB`],
    ["Tool", `${got(tool, "name")} ${got(tool, "version")}`],
    ["Profile", got(d, "profile")],
    ["Licence mode", got(d, "licenceMode")],
  ];
  const stems = d.get("stems");
  if (truthy(stems)) {
    const model = pyGet(stems, "model");
    const names = pyGet(stems, "names");
    const list = truthy(names) && Array.isArray(names) ? names.map(str) : [];
    rows.push(["Stems", `${got(stems, "mode")}${truthy(model) ? `, ${str(model!)}` : ""}: ${list.join(", ")}`]);
  }
  const source = d.get("source");
  const file = pyGet(source, "file");
  if (truthy(file)) {
    const start = pyGet(source, "start");
    const duration = pyGet(source, "duration");
    let part = "";
    if (truthy(start) || truthy(duration)) {
      part = ` from ${general(truthy(start) ? num(start) : 0)} s`;
      if (truthy(duration)) part += ` for ${general(num(duration))} s`;
    }
    rows.push(["Audio analysed", `${str(file!)}${part}`]);
  }
  const subset = d.get("subset");
  if (subset instanceof Map) {
    const of = pyGet(subset, "of");
    rows.push(["Subset", `${got(pyGet(subset, "kept"), "signals")} of ${got(of, "signals")} signals of ${got(of, "file")}`]);
  }
  return rows;
}

// The wordings throw where Python's would raise: the entry is then shown as JSON.

class Unworded extends Error {}

function need(d: Py | undefined, key: string): Py {
  if (!(d instanceof Map)) throw new Unworded();
  const v = d.get(key);
  if (v === undefined) throw new Unworded();
  return v;
}

function num(v: Py | undefined): number {
  if (v instanceof PyFloat) return v.value;
  if (typeof v === "number") return v;
  if (typeof v === "boolean") return v ? 1 : 0;
  throw new Unworded();
}

function len(v: Py): number {
  if (Array.isArray(v)) return v.length;
  if (typeof v === "string") return Array.from(v).length;
  if (v instanceof Map) return v.size;
  throw new Unworded();
}

function getOr(d: Py, key: string, fallback: Py): Py {
  if (!(d instanceof Map)) throw new Unworded();
  return d.has(key) ? d.get(key)! : fallback;
}

const WORDED: [string, (v: Py) => string | null][] = [
  ["metre", (mt) => {
    if (getOr(mt, "source", "none") === "none") return null;
    const metres = need(mt, "metres");
    return `${str(need(mt, "main"))} (${str(need(mt, "source"))})  ${str(need(mt, "tempo"))} pulses/min  ` +
      `${str(need(mt, "bars"))} bars  ${str(need(mt, "regions"))} tempo region(s)` +
      (len(metres) < 2 ? "" : `  ${str(metres)}`);
  }],
  ["structure", (st) =>
    `${str(need(st, "form"))} (${str(need(st, "source"))})  ${str(need(st, "phrases"))} phrases  ` +
    `${str(need(st, "drops"))} drop(s)  ${str(need(st, "builds"))} build(s)`],
  ["harmony", (hm) =>
    `${str(need(hm, "key"))} (${str(need(hm, "source"))}, or ${str(need(hm, "alternative"))})  ` +
    `${str(need(hm, "chords"))} chord(s)  clarity ${fixed(num(need(hm, "clarity")), 2)}  tuning ${signed(num(need(hm, "tuning")), 2)}`],
  ["mood", (md) => {
    const valence = md instanceof Map && md.has("valence") ? `  valence ${signed(num(md.get("valence")), 2)}` : "";
    return `arousal ${signed(num(need(md, "arousal")), 2)}${valence}`;
  }],
  ["semantic", (sm) => {
    const axes = need(sm, "axes");
    if (!(axes instanceof Map)) throw new Unworded();
    let text = [...axes].map(([k, v]) => `${k} ${signed(num(need(v, "mean")), 2)}`).join("  ");
    const tags = getOr(sm, "tags", null);
    if (truthy(tags)) {
      if (!(tags instanceof Map)) throw new Unworded();
      for (const [group, best] of tags) {
        if (!Array.isArray(best)) throw new Unworded();
        text += `\n${group}: ` + best.map((pair) => {
          if (!Array.isArray(pair) || pair.length !== 2) throw new Unworded();
          return `${str(pair[0])} ${percent(num(pair[1]), 0)}`;
        }).join(", ");
      }
    }
    return text;
  }],
  ["lyrics", (ly) => `${str(need(ly, "lines"))} line(s), ${str(need(ly, "words"))} timed word(s) (${str(need(ly, "source"))})`],
  ["alignment", (al) => {
    if (al instanceof Map && al.has("matched")) {
      return `${str(need(al, "level"))}  matched ${percent(num(al.get("matched")), 0)}  residual ${fixed(num(need(al, "residual")) * 1000, 1)} ms` +
        `  unaligned spans ${repr(getOr(al, "unaligned", []))}`;
    }
    return `${str(need(al, "level"))}  ${str(getOr(al, "reason", ""))}`;
  }],
];

function plainText(v: Py): string {
  const text = dumps(v);
  const points = Array.from(text);
  return points.length <= 400 ? text : points.slice(0, 397).join("") + "...";
}

/** [key, text] for each metadata entry; a text may hold several lines. */
export function metadataRows(model: XasModel): Row[] {
  const meta = descriptor(model).get("metadata");
  if (!(meta instanceof Map)) return [];
  const rows: Row[] = [];
  for (const [key, wording] of WORDED) {
    if (!meta.has(key)) continue;
    let text: string | null;
    try {
      text = wording(meta.get(key)!);
    } catch (e) {
      if (!(e instanceof Unworded)) throw e;
      text = plainText(meta.get(key)!);
    }
    if (text) rows.push([key, text]);
  }
  for (const [key, value] of meta) if (!WORDED.some(([k]) => k === key)) rows.push([key, plainText(value)]);
  return rows;
}

/** A row per line, the label on the first only. */
export function splitLines(rows: Row[]): Row[] {
  return rows.flatMap(([label, text]) => text.split("\n").map((line, i): Row => [i ? "" : label, line]));
}

/** `HH:MM:SS`, local time. */
export function localTime(ms: number): string {
  const d = new Date(ms);
  return [d.getHours(), d.getMinutes(), d.getSeconds()].map((x) => String(x).padStart(2, "0")).join(":");
}

/** Every row of the File tab. */
export function fileRows(model: XasModel): Row[] {
  return [...headerRows(model), ...splitLines(metadataRows(model)), ["Read", localTime(model.readAt)]];
}

/** The File tab without an XAS file. */
export function fileRowsWithoutXas(
  xasError: string,
  audio: { fileName: string; duration: number; rate: number } | null,
): Row[] {
  const rows: Row[] = [["XAS file", xasError || "none"]];
  if (audio) {
    rows.push(["Audio", audio.fileName]);
    rows.push(["Duration", `${fixed(audio.duration, 2)} s`]);
    rows.push(["Sample rate", `${audio.rate} Hz`]);
  }
  return rows;
}

// ---------------------------------------------------------------- checks

export type CheckKey = "hash" | "rate" | "length" | "alignment" | "checksums";

export interface Check {
  key: CheckKey;
  ok: boolean;
  message: string;
}

/** What the audio side gives the checks. */
export interface AudioFacts {
  sha256: string;
  rate: number;
  /** Decoded length in samples. */
  length: number;
}

/** The checks of data.md, section 4, but alignment and checksums, which
 * come later and are added by their own functions. */
export function runChecks(model: XasModel | null, audio: AudioFacts | null): Check[] {
  if (!model || !audio) return [];
  const checks: Check[] = [];
  const wanted = model.source.sha256;
  if (typeof wanted === "string" && wanted) {
    const same = wanted === audio.sha256;
    checks.push({
      key: "hash", ok: same,
      message: same ? "The audio is the file that was analysed." : "The analysis was made from another version of this audio.",
    });
  }
  const rateOk = audio.rate === model.rate;
  checks.push({
    key: "rate", ok: rateOk,
    message: rateOk
      ? `Sample rate ${audio.rate} Hz, as analysed.`
      : `The analysis used another sample rate (${model.rate} Hz, the audio decodes at ${audio.rate} Hz); the file is shown but times cannot be trusted.`,
  });
  const ticks = model.durationTicks;
  const lengthOk = audio.length === ticks;
  checks.push({
    key: "length", ok: lengthOk,
    message: lengthOk
      ? `${audio.length} samples, as analysed.`
      : `The audio decodes to a different length here than where it was analysed (${audio.length} samples against ${ticks}).`,
  });
  return checks;
}

/** The checksums check from the reader's message, or null when every one is right. */
export function checksumsCheck(error: string | null): Check {
  return error === null
    ? { key: "checksums", ok: true, message: "Every checksum of the XAS file is right." }
    : { key: "checksums", ok: false, message: `The XAS file is damaged: ${error}.` };
}

/** Rows of the Checks tab and its title. */
export function checkRows(
  checks: Check[],
  xas: boolean,
  audio: { present: boolean; error: string; pending: boolean },
): { title: string; rows: Row[] } {
  const rows: Row[] = checks.map((c): Row => [c.key, `${c.ok ? "ok: " : "FAILED: "}${c.message}`]);
  if (xas && !audio.present) rows.unshift(["audio", audio.error || (audio.pending ? "being decoded" : "not loaded")]);
  const failed = checks.filter((c) => !c.ok).length;
  return { title: failed ? `Checks (${failed} failed)` : "Checks", rows };
}

export type AnalyserRow = [capability: string, name: string, version: string, licence: string, model: string];

export function analyserRows(model: XasModel): AnalyserRow[] {
  const list = descriptor(model).get("analysers");
  if (!truthy(list) || !Array.isArray(list)) return [];
  return list.map((a): AnalyserRow => {
    const g = (k: string) => {
      const v = pyGet(a, k);
      return v === undefined ? "" : str(v);
    };
    const m = pyGet(a, "model");
    return [g("capability"), g("name"), `v${g("version")}`, g("licence"), truthy(m) ? str(m!) : ""];
  });
}

export type StreamRow = [name: string, kind: string, content: string, size: string, source: string];

export function streamRows(model: XasModel): StreamRow[] {
  const rate = model.rate;
  return model.descriptor.streams.map((s): StreamRow => {
    let size = 0;
    for (const e of model.file.index.get(s.id) ?? []) size += e.payloadSize;
    let kind: string;
    let what: string;
    if (s.kind === "continuous") {
      kind = "continuous";
      what = `${s.components.length} component(s), a frame every ${s.periodTicks} ticks (${fixed((s.periodTicks / rate) * 1000, 1)} ms)`;
    } else {
      kind = s.semantics ?? "point";
      what = `${s.count ?? "?"} ${kind === "segment" ? "segments" : "events"}`;
      if (s.channels?.length) what += `, channels ${s.channels.join(", ")}`;
    }
    return [s.name, kind, what, `${fixed(size / 1024, 1)} KiB`, typeof s.source === "string" ? s.source : ""];
  });
}
