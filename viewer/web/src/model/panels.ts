// The Cursor and Selection panels (data.md, sections 8 and 9).

import { PyFloat, pyGet, type Py } from "../xas/pyjson";
import type { Lane } from "./pages";
import { clockText, dumps, fixed, general, percent, str } from "./pyfmt";
import type { XasModel } from "./signals";

/** Python's truth of a value read from JSON. */
export function truthy(v: Py | undefined): boolean {
  if (v === undefined || v === null || v === false || v === 0 || v === "") return false;
  if (v instanceof PyFloat) return v.value !== 0;
  if (Array.isArray(v)) return v.length > 0;
  if (v instanceof Map) return v.size > 0;
  return true;
}

/** Python's `text[:n]` on code points. */
function cut(text: string, keep: number, limit: number, tail: string): string {
  const points = Array.from(text);
  return points.length < limit ? text : points.slice(0, keep).join("") + tail;
}

export type CursorRow = [name: string, value: string, normalised: string];

/** The time row of the Cursor panel. */
export function cursorTime(t: number | null): CursorRow {
  return ["time", t === null ? "" : `${fixed(t, 3)} s`, ""];
}

/** A row per signal of the lanes at t (data.md, section 8). */
export function cursorRows(model: XasModel, lanes: Lane[], t: number): CursorRow[] {
  const out: CursorRow[] = [];
  const reader = model.reader;
  for (const lane of lanes) {
    for (const layer of lane.layers) {
      const name = layer.signal;
      const s = name ? model.get(name) : undefined;
      if (!name || !s) continue;
      if (s.kind === "continuous") {
        const raw = reader.sampleAll(name, t);
        const unit = s.unit ? ` ${s.unit}` : "";
        if (raw.length === 1) {
          out.push([name, `${general(raw[0], 4)}${unit}`, fixed(reader.normalised(name, t), 2)]);
        } else {
          const shown = raw.slice(0, 3).map((v) => fixed(v, 2)).join(", ");
          out.push([name, `${shown}${raw.length > 3 ? "…" : ""}${unit}`, ""]);
        }
      } else if (s.kind === "segment" && s.count > 0) {
        const channels = s.events!.descriptor.channels ?? [];
        for (const channel of channels.length > 1 ? channels : [undefined]) {
          const r = reader.segmentAt(name, t, channel);
          const label = !r ? "" : typeof r.label === "string" ? r.label : `#${r.index + 1}`;
          out.push([channel === undefined ? name : `${name} ${channel}`, label, r ? percent(r.progress, 0) : ""]);
        }
      }
    }
  }
  return out;
}

export type Row = [name: string, value: string];

/** What the Selection panel shows: a record (its place in the stream) or,
 * with `place` null or a continuous signal, the stream (data.md, section 9). */
export function selectionRows(model: XasModel, name: string, place: number | null): Row[] {
  const s = model.get(name);
  if (!s) return [];
  const entry = s.pyEntry;
  if (place === null || s.kind === "continuous") {
    const analyser = pyGet(s.pyStreamEntry, "analyser");
    const rows: Row[] = [
      ["stream", s.stream], ["signal", name], ["kind", s.kind], ["source", s.badge],
      ["analyser", analyser === undefined ? "" : str(analyser)],
    ];
    if (s.kind === "continuous") {
      const period = s.component!.period;
      rows.push(["frames", `${s.count}, one every ${fixed(period * 1000, 2)} ms`]);
      for (const key of ["unit", "range", "codec", "interpolation", "period", "dimension", "monotonic", "window", "alignment", "live"]) {
        const v = pyGet(entry, key);
        if (v !== undefined) rows.push([key, str(v)]);
      }
      const recipe = pyGet(entry, "recipe");
      if (truthy(recipe)) {
        for (const line of dumps(recipe!, 1).split("\n").slice(1, -1)) rows.push(["recipe", line.trim().replace(/,+$/, "")]);
      }
    } else {
      rows.push(["records", String(s.count)]);
      for (const key of ["channels", "labels", "attributes", "live"]) {
        const v = pyGet(entry, key);
        if (!truthy(v)) continue;
        const text = Array.isArray(v) ? v.map(str).join(", ") : str(v!);
        rows.push([key, cut(text, 197, 200, "…")]);
      }
    }
    return rows;
  }
  const e = s.events!;
  const d = e.descriptor;
  const i = place;
  const start = e.start[i] / model.rate;
  const duration = e.duration[i] / model.rate;
  const rows: Row[] = [
    ["stream", name], ["record", `${i + 1} of ${e.count}`],
    ["start", `${fixed(start, 4)} s  (${clockText(start)})`], ["tick", String(e.start[i])],
  ];
  if (duration > 0) rows.push(["duration", `${fixed(duration, 4)} s`]);
  const channels = d.channels ?? [];
  const labels = d.labels ?? [];
  if (channels.length) rows.push(["channel", channels[e.channel[i]] ?? String(e.channel[i])]);
  if (labels.length && e.label[i] < labels.length) rows.push(["label", labels[e.label[i]]]);
  (d.attributes ?? []).forEach((key, a) => rows.push([key, general(e.attributes[a][i], 5)]));
  rows.push(["source", s.badge]);
  return rows;
}
