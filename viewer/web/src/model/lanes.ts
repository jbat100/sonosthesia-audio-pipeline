// What a lane draws (drawing.md, sections 1 to 5 and 9), as a plan without
// the graphics processor: its kind and vertical axis, its rows, the items it
// draws with their colours and the arrays they are made from, its caption
// and what a click in it selects. gl/lane.ts uploads and draws a plan. The
// Qt viewer's ui/lanes.py is the reference for behaviour.

import { hex, INK, SECONDARY, series, WARNING, type RGBA } from "../gl/theme";
import { pyGet, pyNumber } from "../xas/pyjson";
import { BAKED, markerRows, roundHalfEven, type Lane, type LaneKind, type Layer } from "./pages";
import { fixed, floatRepr } from "./pyfmt";
import type { Signal, XasModel } from "./signals";

export const DEFAULT_PITCH_RANGE: [number, number] = [23.5, 131.5];
export const MAX_FLAGS = 6000;
export const HEIGHT_ATTRIBUTES = ["strength", "velocity", "level"];
export const NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"];

export interface Tick {
  /** In the units of the axis. */
  at: number;
  text: string;
}

export interface CaptionPart {
  text: string;
  /** The colour of a square before the text, or null. */
  square: RGBA | null;
  /** "title" in the ink, "badges" in the secondary ink, else plain. */
  role: "title" | "entry" | "note" | "badges";
}

export type PlanItem =
  | {
      type: "curve";
      key: string;
      values: () => Float32Array;
      breaks?: () => Uint8Array;
      firstTick: number;
      periodTicks: number;
      step: boolean;
      fitted: boolean;
      fit: [number, number];
      dest: [number, number];
      colour: RGBA;
      width: number;
      /** A gate: the area from `base` to the line at 0.25 opacity. */
      fill: { base: number; colour: RGBA } | null;
    }
  | {
      type: "strip";
      key: string;
      /** A column per frame: one byte (cyclic map) or four (RGBA). */
      image: () => Uint8Array;
      rgba: boolean;
      columns: number;
      firstTick: number;
      periodTicks: number;
      /** Bottom and top, in the units of the axis. */
      lo: number;
      hi: number;
    }
  | { type: "heat"; key: string; image: () => Uint8Array; rows: number; columns: number; firstTick: number; periodTicks: number }
  | {
      type: "rects";
      key: string;
      palette: "series" | "text";
      mode: "band" | "stem" | "flag" | "note";
      start: Float64Array;
      end: Float64Array;
      row: Float32Array;
      height: Float32Array;
      colour: Float32Array;
      alpha: Float32Array;
    }
  | { type: "labels"; key: string; start: Float64Array; end: Float64Array; row: Float32Array; texts: string[]; cut: boolean }
  | { type: "line"; at: number }
  | { type: "spans"; pairs: number[] }
  | { type: "spectrogram" }
  | { type: "waveform" };

export type Picker =
  | { type: "points"; row: number; signal: string; place: Int32Array; start: Float64Array }
  | { type: "segments"; row: number; signal: string; place: Int32Array; start: Float64Array; end: Float64Array }
  | { type: "notes"; signal: string; place: Int32Array; start: Float64Array; end: Float64Array; pitch: Float32Array; longest: number };

export interface LanePlan {
  lane: Lane;
  kind: LaneKind;
  /** Values at the bottom and the top (rows: 0 and the number of rows). */
  axis: [number, number];
  /** Rows of a lane of rows, from the top. */
  rows: number;
  /** Ticks of the axis; for a lane of values, made at layout from its height. */
  ticks: Tick[];
  caption: CaptionPart[];
  items: PlanItem[];
  pickers: Picker[];
  /** The pitch range follows the spectrogram once it is there. */
  autoPitch: boolean;
  /** Starts of every event drawn, in ticks, for Left and Right. */
  recordTimes: Float64Array[];
}

export interface PlanOptions {
  normalised: boolean;
  notesOverSpectrogram: boolean;
}

/** `name` cut to 15 characters with an ellipsis. */
export function short(name: string, limit = 15): string {
  const p = Array.from(name);
  return p.length <= limit ? name : p.slice(0, limit - 1).join("") + "…";
}

/** `structure.sections` gives `sections`. */
export function tail(name: string): string {
  const dot = name.indexOf(".");
  return dot >= 0 ? name.slice(dot + 1) : name;
}

const DIM: RGBA = hex(SECONDARY, 0.6);

function pen(index: number, layer: Layer): { colour: RGBA; width: number } {
  if (layer.options.dim) return { colour: DIM, width: 1 };
  if (layer.options.strong) return { colour: series(0), width: 2 };
  return { colour: series(index), width: 1 };
}

/**
 * A label pattern (drawing.md, section 5): `{name}` or `{name:.<n>f}`, with
 * `label` the label and any other name an attribute. Anything the record
 * does not have, or a format that does not apply, gives the plain label.
 */
export function formatLabel(pattern: string, label: string, attributes: Record<string, number>): string {
  const fail = Symbol();
  try {
    const out = pattern.replace(/\{\{|\}\}|\{([^{}:!]*)(?::([^{}]*))?\}/g, (all, name: string | undefined, spec: string | undefined) => {
      if (all === "{{") return "{";
      if (all === "}}") return "}";
      const isLabel = name === "label";
      if (!isLabel && !(name! in attributes)) throw fail;
      if (spec === undefined || spec === "") return isLabel ? label : floatRepr(attributes[name!]);
      const m = /^\.(\d+)f$/.exec(spec);
      if (!m || isLabel) throw fail;
      return fixed(attributes[name!], Number(m[1]));
    });
    return out;
  } catch (e) {
    if (e === fail) return label;
    throw e;
  }
}

/**
 * Ticks of a value axis about every 30 pixels: round steps of 1, 2 or 5,
 * finer when that would leave fewer than two on the axis.
 */
export function valueTicks(lo: number, hi: number, heightPx: number): Tick[] {
  const span = hi - lo;
  if (!(span > 0) || heightPx <= 0) return [];
  const want = Math.max(2, Math.floor(heightPx / 30));
  for (let more = 0; more < 4; more++) {
    const out = ticksOfStep(lo, hi, span / (want + more));
    if (out.length >= 2 || more === 3) return out;
  }
  return [];
}

function ticksOfStep(lo: number, hi: number, raw: number): Tick[] {
  const span = hi - lo;
  const mag = 10 ** Math.floor(Math.log10(raw));
  const step = [1, 2, 5, 10].map((m) => m * mag).find((s) => s >= raw) ?? 10 * mag;
  const places = Math.max(0, -Math.floor(Math.log10(step) + 1e-9));
  const out: Tick[] = [];
  for (let k = Math.ceil(lo / step); k * step <= hi + 1e-9 * span; k++) {
    const at = k * step;
    out.push({ at, text: fixed(Math.abs(at) < step * 1e-9 ? 0 : at, places) });
  }
  return out;
}

function pitchTicks(): Tick[] {
  const out: Tick[] = [];
  for (let m = 12; m < 140; m += 12) {
    out.push({ at: m, text: `${NOTE_NAMES[0]}${Math.floor(m / 12) - 1}  ${fixed(440 * 2 ** ((m - 69) / 12), 0)}` });
  }
  return out;
}

/** Values of a continuous signal, element `e`, frame by frame. */
function element(s: Signal, e: number): Float32Array {
  const c = s.component!.data;
  if (c.dimension === 1) return c.values;
  const n = s.count;
  const out = new Float32Array(n);
  for (let i = 0; i < n; i++) out[i] = c.values[i * c.dimension + e];
  return out;
}

export function timing(s: Signal): { firstTick: number; periodTicks: number } {
  const d = s.component!.stream.descriptor;
  return { firstTick: d.firstTick, periodTicks: d.periodTicks };
}

const normalise = (v: number, lo: number, hi: number) => Math.min(Math.max((v - lo) / Math.max(hi - lo, 1e-12), 0), 1);

class Builder {
  readonly items: PlanItem[] = [];
  readonly pickers: Picker[] = [];
  readonly legend: [name: string, colour: RGBA | null, extra: string][] = [];
  readonly recordTimes: Float64Array[] = [];

  constructor(
    readonly model: XasModel,
    readonly lane: Lane,
    readonly kind: LaneKind,
  ) {}

  /** A continuous signal between `low` and `high` of the lane (lanes.py, `_draw_value`). */
  value(index: number, layer: Layer, s: Signal, low: number, high: number, fitted: boolean): void {
    const { colour, width } = pen(index, layer);
    const span = high - low;
    const t = timing(s);
    const [lo, hi] = s.range;
    const base = { ...t, step: false, fitted, dest: [low, high] as [number, number], colour, width, fill: null };
    let legendColour: RGBA | null = colour;
    switch (layer.renderer) {
      case "position": {
        this.items.push({
          ...base, type: "curve", key: `position:${s.name}`, fit: [0, 1],
          values: () => Float32Array.from(element(s, 0), (v) => v - Math.floor(v)),
          breaks: () => {
            const v = element(s, 0);
            const out = new Uint8Array(v.length);
            for (let i = 0; i + 1 < v.length; i++) {
              const a = v[i] - Math.floor(v[i]);
              const b = v[i + 1] - Math.floor(v[i + 1]);
              if (b - a < -0.5) out[i] = 1;
            }
            return out;
          },
        });
        break;
      }
      case "wrap": {
        const period = s.period || 1;
        this.items.push({
          ...base, type: "curve", key: `wrap:${s.name}`, fit: [0, period],
          values: () => element(s, 0),
          breaks: () => {
            const v = element(s, 0);
            const out = new Uint8Array(v.length);
            for (let i = 0; i + 1 < v.length; i++) if (Math.abs(v[i + 1] - v[i]) > 0.5 * period) out[i] = 1;
            return out;
          },
        });
        if (!fitted || this.kind === "value") {
          this.items.push({
            type: "strip", key: `hue:${s.name}`, rgba: false, columns: s.count, ...t,
            lo: low - 0.16 * span, hi: low - 0.04 * span,
            image: () => Uint8Array.from(element(s, 0), (v) => roundHalfEven((v / period) * 255) & 255),
          });
        }
        break;
      }
      case "trajectory": {
        for (let d = 0; d < s.dimension; d++) {
          this.items.push({ ...base, type: "curve", key: `curve:${s.name}:${d}`, fit: [lo, hi], colour: series(d), width: 1, values: () => element(s, d) });
        }
        if (s.dimension === 3 && (!fitted || this.kind === "value")) {
          this.items.push({
            type: "strip", key: `rgb:${s.name}`, rgba: true, columns: s.count, ...t,
            lo: low - 0.16 * span, hi: low - 0.04 * span,
            image: () => {
              const v = s.component!.data.values;
              const out = new Uint8Array(s.count * 4);
              for (let i = 0; i < s.count; i++) {
                for (let c = 0; c < 3; c++) out[i * 4 + c] = roundHalfEven(normalise(v[i * 3 + c], lo, hi) * 255);
                out[i * 4 + 3] = 255;
              }
              return out;
            },
          });
        }
        legendColour = null;
        break;
      }
      case "step": {
        const gate = lo === 0 && hi === 1;
        this.items.push({
          ...base, type: "curve", key: `curve:${s.name}:0`, fit: [lo, hi], step: true, values: () => element(s, 0),
          fill: gate ? { base: fitted ? low : 0, colour: [colour[0], colour[1], colour[2], 0.25] } : null,
        });
        break;
      }
      default:
        this.items.push({ ...base, type: "curve", key: `curve:${s.name}:0`, fit: [lo, hi], values: () => element(s, 0) });
    }
    this.legend.push([s.name, legendColour, s.unit]);
  }
}

function signalsOf(model: XasModel, lane: Lane): [Layer, Signal][] {
  const out: [Layer, Signal][] = [];
  for (const l of lane.layers) {
    const s = l.signal ? model.get(l.signal) : undefined;
    if (s) out.push([l, s]);
  }
  return out;
}

function valueExtent(layers: [Layer, Signal][]): [number, number] {
  const low: number[] = [];
  const high: number[] = [];
  for (const [l, s] of layers) {
    if (s.kind !== "continuous") continue;
    if (l.renderer === "position") {
      low.push(0);
      high.push(1);
    } else if (l.renderer === "wrap") {
      low.push(0);
      high.push(s.period || 1);
    } else {
      low.push(s.range[0]);
      high.push(s.range[1]);
    }
  }
  if (!low.length) return [0, 1];
  const lo = Math.min(...low);
  const hi = Math.max(...high);
  return hi > lo ? [lo, hi] : [lo, lo + 1];
}

function buildValue(b: Builder, opts: PlanOptions): Pick<LanePlan, "axis" | "ticks"> {
  const { model, lane } = b;
  const layers = signalsOf(model, lane);
  const fitAll = opts.normalised || layers.every(([l]) => l.options.fit);
  const [low, high] = fitAll ? [0, 1] : valueExtent(layers.filter(([l]) => !l.options.fit));
  const span = high - low;
  const strip = layers.some(([l, s]) => l.renderer === "wrap" || (l.renderer === "trajectory" && s.dimension === 3));
  layers.forEach(([layer, s], i) => {
    const fitted = fitAll || !!layer.options.fit;
    b.value(i, layer, s, low, high, fitted);
    const line = layer.options.line;
    if (typeof line === "number") {
      let at = line;
      if (fitted) at = low + span * normalise(at, s.range[0], s.range[1]);
      b.items.push({ type: "line", at });
    }
  });
  const spans = lane.options.spans;
  if (Array.isArray(spans) && spans.length === 2) {
    const list = pyGet(pyGet(pyGet(model.py, "metadata"), String(spans[0])), String(spans[1]));
    const pairs: number[] = [];
    if (Array.isArray(list)) {
      for (const pair of list) {
        if (!Array.isArray(pair) || pair.length < 2) continue;
        const a = pyNumber(pair[0]);
        const z = pyNumber(pair[1]);
        if (a !== undefined && z !== undefined) pairs.push(a * model.rate, z * model.rate);
      }
    }
    if (pairs.length) b.items.unshift({ type: "spans", pairs });
  }
  const pad = 0.06 * span;
  return { axis: [low - (strip ? 0.2 * span : pad), high + pad], ticks: [] };
}

type RowPlan = [name: string, kind: "label" | "channel" | "attribute" | "all", value: number];

function buildRows(b: Builder): Pick<LanePlan, "axis" | "ticks" | "rows"> {
  const { model, lane } = b;
  const layers = signalsOf(model, lane);
  const plans: [Layer, Signal, RowPlan[], number][] = [];
  let total = 0;
  for (const [layer, s] of layers) {
    let rows: RowPlan[];
    if (layer.renderer === "markers" && s.events) rows = markerRows(s, layer.options);
    else if ((layer.renderer === "bands" || layer.renderer === "text") && s.events) {
      const channels = s.events.descriptor.channels ?? [];
      rows = channels.length > 1 ? channels.map((c, i): RowPlan => [c, "channel", i]) : [[tail(s.name), "all", 0]];
    } else if (layer.renderer === "gates") {
      const dot = s.name.lastIndexOf(".");
      rows = [[dot >= 0 ? s.name.slice(0, dot) : s.name, "all", 0]];
    } else rows = [];
    plans.push([layer, s, rows, total]);
    total += rows.length;
  }
  total = Math.max(total, 1);
  const ticks: Tick[] = [];
  let gate = 0;
  plans.forEach(([layer, s, rows, first], index) => {
    // Rows from the top; the axis runs from 0 at the bottom to `total`.
    rows.forEach(([name], r) => ticks.push({ at: total - (first + r) - 0.5, text: short(name) }));
    if ((layer.renderer === "bands" || layer.renderer === "text") && s.events) segmentRows(b, index, layer, s, rows, first);
    else if (layer.renderer === "gates" && s.kind === "continuous") gateRow(b, gate++, layer, s, first);
    else if (layer.renderer === "markers" && s.events) markers(b, index, layer, s, rows, first);
    else if (s.kind === "continuous") b.value(index, layer, s, 0, total, true);
  });
  return { axis: [0, total], ticks, rows: total };
}

function segmentRows(b: Builder, index: number, layer: Layer, s: Signal, rows: RowPlan[], first: number): void {
  const e = s.events!;
  const d = e.descriptor;
  const labels = d.labels ?? [];
  const names = d.attributes ?? [];
  const text = layer.renderer === "text";
  const alpha = layer.options.dim ? 0.22 : 0.62;
  const pattern = typeof layer.options.label === "string" && layer.options.label ? layer.options.label : null;
  const all: { start: number; end: number; row: number; colour: number; alpha: number; place: number }[] = [];
  const texts: string[] = [];
  const labelled: boolean[] = [];
  rows.forEach(([, kind, value], r) => {
    const place: number[] = [];
    for (let i = 0; i < e.count; i++) if (kind === "all" || e.channel[i] === value) place.push(i);
    const rowTexts: string[] = [];
    place.forEach((i, n) => {
      let label = e.label[i] < labels.length ? labels[e.label[i]] : "";
      let colour: number;
      let a = alpha;
      if (text) {
        colour = n % 2;
        a = 1;
      } else if (labels.length) colour = e.label[i];
      else {
        colour = index;
        a = n % 2 ? alpha : 0.7 * alpha;
      }
      if (pattern) {
        const attributes: Record<string, number> = {};
        names.forEach((k, j) => (attributes[k] = e.attributes[j][i]));
        label = formatLabel(pattern, label, attributes);
      }
      rowTexts.push(label);
      all.push({ start: e.start[i], end: e.start[i] + e.duration[i], row: first + r, colour, alpha: a, place: i });
    });
    const any = rowTexts.some((t) => t);
    for (const t of rowTexts) {
      texts.push(t);
      labelled.push(any);
    }
    const p = Int32Array.from(place);
    const start = Float64Array.from(place, (i) => e.start[i]);
    b.pickers.push({ type: "segments", row: first + r, signal: s.name, place: p, start, end: Float64Array.from(place, (i) => e.start[i] + e.duration[i]) });
    b.recordTimes.push(start);
  });
  // Sorted by start for the binary search of a frame (rows interleave).
  const order = all.map((_, k) => k).sort((x, y) => all[x].start - all[y].start || x - y);
  const key = `${b.lane.key}|${layer.signal}|${b.lane.layers.indexOf(layer)}`;
  b.items.push({
    type: "rects", key: `bands:${key}`, palette: text ? "text" : "series", mode: "band",
    start: Float64Array.from(order, (k) => all[k].start), end: Float64Array.from(order, (k) => all[k].end),
    row: Float32Array.from(order, (k) => all[k].row), height: new Float32Array(order.length),
    colour: Float32Array.from(order, (k) => all[k].colour), alpha: Float32Array.from(order, (k) => all[k].alpha),
  });
  const withText = order.filter((k) => labelled[k] && texts[k]);
  if (withText.length) {
    b.items.push({
      type: "labels", key: `labels:${key}`, cut: text,
      start: Float64Array.from(withText, (k) => all[k].start), end: Float64Array.from(withText, (k) => all[k].end),
      row: Float32Array.from(withText, (k) => all[k].row), texts: withText.map((k) => texts[k]),
    });
  }
  b.legend.push([s.name, null, ""]);
}

function gateRow(b: Builder, index: number, layer: Layer, s: Signal, row: number): void {
  const v = element(s, 0);
  const { firstTick, periodTicks } = timing(s);
  const start: number[] = [];
  const end: number[] = [];
  let on = false;
  for (let i = 0; i < v.length; i++) {
    const now = v[i] >= 0.5;
    if (now && !on) start.push(firstTick + i * periodTicks);
    if (!now && on) end.push(firstTick + i * periodTicks);
    on = now;
  }
  if (on) end.push(firstTick + v.length * periodTicks);
  const n = start.length;
  b.items.push({
    type: "rects", key: `gates:${b.lane.key}|${s.name}|${index}|${row}`, palette: "series", mode: "band",
    start: Float64Array.from(start), end: Float64Array.from(end), row: new Float32Array(n).fill(row),
    height: new Float32Array(n), colour: new Float32Array(n).fill(index), alpha: new Float32Array(n).fill(0.62),
  });
  b.legend.push([s.name, null, ""]);
}

function markers(b: Builder, index: number, layer: Layer, s: Signal, rows: RowPlan[], first: number): void {
  const e = s.events!;
  const names = e.descriptor.attributes ?? [];
  const attr = (name: string) => e.attributes[names.indexOf(name)];
  const keep = new Uint8Array(e.count).fill(1);
  const filter = layer.options.filter;
  if (Array.isArray(filter) && typeof filter[0] === "string" && names.includes(filter[0])) {
    const values = attr(filter[0]);
    const least = Number(filter[1]);
    for (let i = 0; i < e.count; i++) if (!(values[i] >= least)) keep[i] = 0;
  }
  const chosen = layer.options.height;
  let attribute: string | null;
  if (chosen === "none") attribute = null;
  else if (typeof chosen === "string" && names.includes(chosen)) attribute = chosen;
  else attribute = HEIGHT_ATTRIBUTES.find((a) => names.includes(a)) ?? null;
  const height = new Float32Array(e.count).fill(1);
  if (attribute !== null && keep.some((k) => k)) {
    const values = attr(attribute);
    let low = Infinity;
    let high = -Infinity;
    for (let i = 0; i < e.count; i++) {
      if (!keep[i]) continue;
      low = Math.min(low, values[i]);
      high = Math.max(high, values[i]);
    }
    if (low >= 0) low = 0;
    for (let i = 0; i < e.count; i++) height[i] = 0.15 + 0.85 * normalise(values[i], low, high);
  }
  const by = typeof layer.options.rows === "string" ? layer.options.rows : "";
  const stems: { start: number; end: number; row: number; h: number; colour: number }[] = [];
  const flags: typeof stems = [];
  rows.forEach(([, kind, value], r) => {
    const place: number[] = [];
    for (let i = 0; i < e.count; i++) {
      if (!keep[i]) continue;
      if (kind === "label" && e.label[i] !== value) continue;
      if (kind === "channel" && e.channel[i] !== value) continue;
      if (kind === "attribute" && roundHalfEven(attr(by)[i]) !== value) continue;
      place.push(i);
    }
    const colour = kind === "label" || kind === "channel" ? value : index;
    const withFlags = place.length <= MAX_FLAGS && place.some((i) => e.duration[i] > 0);
    for (const i of place) {
      const item = { start: e.start[i], end: e.start[i] + e.duration[i], row: first + r, h: height[i], colour };
      stems.push(item);
      if (withFlags && e.duration[i] > 0) flags.push(item);
    }
    const start = Float64Array.from(place, (i) => e.start[i]);
    b.pickers.push({ type: "points", row: first + r, signal: s.name, place: Int32Array.from(place), start });
    b.recordTimes.push(start);
  });
  const key = `${b.lane.key}|${layer.signal}|${b.lane.layers.indexOf(layer)}|${JSON.stringify(layer.options)}`;
  for (const [mode, list] of [["stem", stems], ["flag", flags]] as const) {
    if (!list.length) continue;
    list.sort((x, y) => x.start - y.start);
    b.items.push({
      type: "rects", key: `${mode}:${key}`, palette: "series", mode,
      start: Float64Array.from(list, (x) => x.start), end: Float64Array.from(list, (x) => x.end),
      row: Float32Array.from(list, (x) => x.row), height: Float32Array.from(list, (x) => x.h),
      colour: Float32Array.from(list, (x) => x.colour), alpha: new Float32Array(list.length).fill(1),
    });
  }
  b.legend.push([s.name, null, attribute ? `height: ${attribute}` : ""]);
}

function buildPitch(b: Builder, opts: PlanOptions): Pick<LanePlan, "axis" | "ticks" | "autoPitch"> {
  const { model, lane } = b;
  let notesLow: number | null = null;
  let notesHigh: number | null = null;
  let index = 0;
  for (const layer of lane.layers) {
    const s = layer.signal ? model.get(layer.signal) : undefined;
    if (layer.renderer === "spectrogram") {
      if (layer.options.toggle && !opts.notesOverSpectrogram) continue;
      b.items.push({ type: "spectrogram" });
    } else if (!s) {
      continue;
    } else if (layer.renderer === "pianoroll" && s.events) {
      const e = s.events;
      const names = e.descriptor.attributes ?? [];
      const p = names.indexOf("pitch");
      if (p < 0 || e.count === 0) {
        b.legend.push([s.name, null, ""]);
        continue;
      }
      const pitch = e.attributes[p];
      const v = names.indexOf("velocity");
      const shades = [0.4, 0.6, 0.8, 1.0];
      const order = Array.from({ length: e.count }, (_, i) => i);
      b.items.push({
        type: "rects", key: `notes:${s.name}`, palette: "series", mode: "note",
        start: Float64Array.from(order, (i) => e.start[i]), end: Float64Array.from(order, (i) => e.start[i] + e.duration[i]),
        row: Float32Array.from(order, (i) => roundHalfEven(pitch[i])), height: new Float32Array(e.count),
        colour: new Float32Array(e.count).fill(2),
        alpha: Float32Array.from(order, (i) => (v < 0 ? 1 : shades[Math.min(3, Math.max(0, roundHalfEven(e.attributes[v][i] * 3)))])),
      });
      let lo = Infinity;
      let hi = -Infinity;
      for (const x of pitch) {
        lo = Math.min(lo, x);
        hi = Math.max(hi, x);
      }
      notesLow = lo;
      notesHigh = hi;
      const start = Float64Array.from(e.start);
      let longest = 0;
      for (const d of e.duration) longest = Math.max(longest, d);
      b.pickers.push({
        type: "notes", signal: s.name, place: Int32Array.from(order), start, longest,
        end: Float64Array.from(order, (i) => e.start[i] + e.duration[i]), pitch: Float32Array.from(pitch, (x) => roundHalfEven(x)),
      });
      b.recordTimes.push(start);
      b.legend.push([s.name, series(2), ""]);
    } else if (s.kind === "continuous") {
      const voiced = typeof layer.options.voiced === "string" ? model.get(layer.options.voiced) : undefined;
      const colour: RGBA = "voiced" in layer.options ? hex(INK, 0.9) : series(index + 1);
      b.items.push({
        type: "curve", key: `pitch:${s.name}:${voiced?.name ?? ""}`, ...timing(s), step: false, fitted: false,
        fit: [0, 1], dest: [0, 1], colour, width: 1, fill: null,
        values: () => {
          const v = element(s, 0);
          const hz = s.unit === "Hz";
          const out = new Float32Array(v.length);
          const gate = voiced && voiced.kind === "continuous" && voiced.count === v.length ? element(voiced, 0) : null;
          for (let i = 0; i < v.length; i++) {
            const x = v[i];
            out[i] = x <= 0 || (gate && gate[i] < 0.5) ? NaN : hz ? 69 + 12 * Math.log2(Math.max(x, 1e-9) / 440) : x;
          }
          return out;
        },
      });
      b.legend.push([s.name, colour, s.unit]);
      index++;
    }
  }
  const wanted = lane.options.pitch_range;
  let axis: [number, number];
  if (Array.isArray(wanted) && wanted.length === 2) axis = [Number(wanted[0]), Number(wanted[1])];
  else if (notesLow !== null) axis = [Math.max(notesLow - 6, DEFAULT_PITCH_RANGE[0]), Math.min(notesHigh! + 6, DEFAULT_PITCH_RANGE[1])];
  else axis = [...DEFAULT_PITCH_RANGE];
  return { axis, ticks: pitchTicks(), autoPitch: !Array.isArray(wanted) && notesLow === null };
}

function buildHeat(b: Builder): Pick<LanePlan, "axis" | "ticks"> {
  let axis: [number, number] = [0, 1];
  let ticks: Tick[] = [];
  for (const [layer, s] of signalsOf(b.model, b.lane)) {
    if (layer.renderer !== "heatmap" || s.kind !== "continuous") continue;
    const rows = s.dimension;
    const [lo, hi] = s.range;
    b.items.push({
      type: "heat", key: `heat:${s.name}`, rows, columns: s.count, ...timing(s),
      image: () => {
        const v = s.component!.data.values;
        const n = s.count;
        const out = new Uint8Array(rows * n);
        for (let i = 0; i < n; i++) for (let r = 0; r < rows; r++) out[r * n + i] = roundHalfEven(normalise(v[i * rows + r], lo, hi) * 255);
        return out;
      },
    });
    axis = [0, rows];
    if (rows === 12) ticks = NOTE_NAMES.map((name, i) => ({ at: i + 0.5, text: name }));
    else {
      const step = Math.max(1, Math.floor(rows / 6));
      ticks = [];
      for (let i = 0; i < rows; i += step) ticks.push({ at: i + 0.5, text: String(i + 1) });
    }
    b.legend.push([s.name, null, s.unit]);
  }
  return { axis, ticks };
}

function caption(b: Builder): CaptionPart[] {
  const parts: CaptionPart[] = [{ text: b.lane.title, square: null, role: "title" }];
  const named = b.legend.filter(([, c]) => c !== null);
  if (named.length > 1 || (named.length && named[0][0] !== b.lane.title)) {
    for (const [name, colour, unit] of named) parts.push({ text: unit ? `${name} (${unit})` : name, square: colour, role: "entry" });
  } else if (named.length && named[0][2]) {
    parts.push({ text: named[0][2], square: null, role: "note" });
  }
  const extras: string[] = [];
  for (const [, colour, extra] of b.legend) if (colour === null && extra && !extras.includes(extra)) extras.push(extra);
  for (const extra of extras) parts.push({ text: extra, square: null, role: "note" });
  const badges: string[] = [];
  for (const l of b.lane.layers) {
    const s = l.signal ? b.model.get(l.signal) : undefined;
    if (s && s.badge && !badges.includes(s.badge)) badges.push(s.badge);
  }
  if (badges.length) parts.push({ text: `[${badges.join(", ")}]`, square: null, role: "badges" });
  return parts;
}

/** The plan of a lane for a file (null for a track without an XAS file). */
export function planLane(model: XasModel | null, lane: Lane, opts: PlanOptions): LanePlan {
  const plan: LanePlan = {
    lane, kind: lane.kind, axis: [0, 1], rows: 0, ticks: [], caption: [], items: [], pickers: [], autoPitch: false, recordTimes: [],
  };
  if (!model) {
    if (lane.kind === "wave") {
      plan.items.push({ type: "waveform" });
      plan.axis = [-1, 1];
      plan.ticks = [{ at: -1, text: "-1" }, { at: 0, text: "0" }, { at: 1, text: "1" }];
    } else {
      plan.items.push({ type: "spectrogram" });
      plan.axis = [...DEFAULT_PITCH_RANGE];
      plan.ticks = pitchTicks();
      plan.autoPitch = true;
    }
    plan.caption = [{ text: lane.title, square: null, role: "title" }];
    return plan;
  }
  const b = new Builder(model, lane, lane.kind);
  switch (lane.kind) {
    case "value":
      Object.assign(plan, buildValue(b, opts));
      break;
    case "rows":
      Object.assign(plan, buildRows(b));
      break;
    case "pitch":
      Object.assign(plan, buildPitch(b, opts));
      break;
    case "heat":
      Object.assign(plan, buildHeat(b));
      break;
    case "wave":
      b.items.push({ type: "waveform" });
      plan.axis = [-1, 1];
      plan.ticks = [{ at: -1, text: "-1" }, { at: 0, text: "0" }, { at: 1, text: "1" }];
      break;
  }
  plan.items = b.items.length ? b.items : plan.items;
  plan.pickers = b.pickers;
  plan.recordTimes = b.recordTimes;
  plan.caption = caption(b);
  return plan;
}

export type Picked = { signal: string; place: number | null } | null;

/**
 * What a click selects (drawing.md, section 9), at `t` ticks and `y` pixels
 * from the top of a plot `h` pixels tall; `tolerance` is 6 pixels in ticks.
 */
export function pick(plan: LanePlan, t: number, y: number, h: number, tolerance: number): Picked {
  const rowOf = plan.rows > 0 ? Math.floor((y / h) * plan.rows) : -1;
  for (const p of plan.pickers) {
    if (p.type !== "points" || p.row !== rowOf || p.start.length === 0) continue;
    let i = upper(p.start, t);
    if (i > 0 && (i === p.start.length || Math.abs(p.start[i - 1] - t) <= Math.abs(p.start[i] - t))) i -= 1;
    if (Math.abs(p.start[i] - t) <= tolerance) return { signal: p.signal, place: p.place[i] };
  }
  for (const p of plan.pickers) {
    if (p.type !== "segments" || p.row !== rowOf) continue;
    const i = upper(p.start, t) - 1;
    if (i >= 0 && t <= p.end[i]) return { signal: p.signal, place: p.place[i] };
  }
  const pitch = plan.axis[1] - (y / h) * (plan.axis[1] - plan.axis[0]);
  for (const p of plan.pickers) {
    if (p.type !== "notes") continue;
    for (let i = upper(p.start, t) - 1; i >= 0 && t - p.start[i] <= p.longest; i--) {
      if (t <= p.end[i] && Math.abs(pitch - p.pitch[i]) <= 0.5) return { signal: p.signal, place: p.place[i] };
    }
  }
  const names = plan.lane.layers.filter((l) => l.signal).map((l) => l.signal!);
  if (!names.length) return null;
  return { signal: plan.lane.key.startsWith(BAKED) ? names[names.length - 1] : names[0], place: null };
}

/** The first index whose value is above t. */
function upper(a: Float64Array, t: number): number {
  let lo = 0;
  let hi = a.length;
  while (lo < hi) {
    const mid = (lo + hi) >>> 1;
    if (a[mid] <= t) lo = mid + 1;
    else hi = mid;
  }
  return lo;
}

/** The warning colour of spans, at 0.18. */
export const SPAN_COLOUR: RGBA = hex(WARNING, 0.18);
