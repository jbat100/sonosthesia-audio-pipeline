// Musical time and the Now panel (data.md, sections 6 and 7).

import type { Events } from "../xas/ops";
import { fixed, percent } from "./pyfmt";
import type { XasModel } from "./signals";

const E = 1e-6;

export type Position = [bar: number, beat: number | null, pulse: number | null];

/** Bar, beat and pulse at a time; the tempo from `pulse.tempo`. */
export class Metre {
  readonly bars: Events | null;
  readonly beats: Events | null;
  readonly pulses: Events | null;
  private readonly numbers: Float32Array | null;
  readonly hasTempo: boolean;

  constructor(readonly model: XasModel | null) {
    const get = (name: string): Events | null => {
      const s = model?.get(name);
      if (!s || s.kind === "continuous" || s.count === 0) return null;
      return model!.reader.events(name);
    };
    this.bars = get("bar.bars");
    this.beats = get("beat.beats");
    this.pulses = get("pulse.pulses");
    const attributes = this.bars?.data.descriptor.attributes ?? [];
    const n = attributes.indexOf("number");
    this.numbers = this.bars && n >= 0 ? this.bars.data.attributes[n] : null;
    this.hasTempo = model?.get("pulse.tempo")?.kind === "continuous";
  }

  get available(): boolean {
    return this.bars !== null;
  }

  barNumber(k: number): number {
    if (!this.numbers) return k + 1;
    const x = this.numbers[this.bars!.place[k]];
    return Math.abs(x % 1) === 0.5 ? 2 * Math.round(x / 2) : Math.round(x);
  }

  /** [bar, beat, pulse] from 1, or null before the first bar or without bars. */
  at(t: number): Position | null {
    const bars = this.bars;
    if (!bars) return null;
    const k = bars.after(t + E) - 1;
    if (k < 0) return null;
    const barStart = bars.start[k];
    let beat: number | null = null;
    let pulse: number | null = null;
    let since = barStart;
    if (this.beats) {
      const j = this.beats.after(t + E) - 1;
      const first = this.beats.from(barStart - E);
      if (j >= first) {
        beat = j - first + 1;
        since = this.beats.start[j];
      }
    }
    if (this.pulses) {
      const a = this.pulses.from(since - E);
      const z = this.pulses.after(t + E);
      if (z > a) pulse = z - a;
    }
    return [this.barNumber(k), beat, pulse];
  }

  text(t: number): string {
    const p = this.at(t);
    return p ? p.filter((x) => x !== null).join(".") : "";
  }

  /** Pulses per minute at t, or null without `pulse.tempo`. */
  tempo(t: number): number | null {
    return this.hasTempo ? this.model!.reader.sample("pulse.tempo", t) : null;
  }
}

export const NOW_STREAMS: [string, string][] = [
  ["section", "structure.sections"], ["role", "structure.roles"], ["phrase", "structure.phrases"],
  ["key", "harmony.key"], ["chord", "harmony.chords"], ["bar", "bar.bars"], ["feel", "beat.feel"],
  ["pattern", "drums.patterns"], ["line", "vocals.lines"],
];

/** Rows [name, text] of the Now panel at t. */
export function nowRows(model: XasModel, t: number): [string, string][] {
  const rows: [string, string][] = [];
  const reader = model.reader;
  for (const [title, name] of NOW_STREAMS) {
    const s = model.get(name);
    if (!s || s.kind !== "segment" || s.count === 0) continue;
    const r = reader.segmentAt(name, t);
    if (!r) {
      rows.push([title, ""]);
      continue;
    }
    let label = typeof r.label === "string" ? r.label : "";
    if (name === "bar.bars" && "number" in r.attributes) {
      label = `${fixed(r.attributes.number, 0)}  ${label}`.trim();
    } else if (name === "structure.phrases") {
      label = `${fixed((r.attributes.index ?? r.index) + 1, 0)}  (${percent(r.progress, 0)})`;
    } else if (!label) {
      label = `${r.index + 1}`;
    }
    rows.push([title, label]);
  }
  const gates = model.list.filter((s) => s.kind === "continuous" && s.name.endsWith(".active"));
  if (gates.length) {
    const active = gates.filter((s) => reader.sample(s.name, t) >= 0.5).map((s) => s.name.slice(0, -".active".length));
    rows.push(["layers", active.length ? active.join(", ") : "none"]);
  }
  return rows;
}
