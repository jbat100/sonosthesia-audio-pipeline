// A selection and what it keeps of a file (export.md, sections 2 and 3.4),
// as pure code: it runs on the page while the user ticks, and in the load
// worker before the subset is written.

import type { Descriptor, IndexEntry, StreamDescriptor } from "../xas/reader";
import { globToRegExp } from "./pattern";

export const SELECTION_FORMAT = "sonosthesia-xas-selection";
export const SELECTION_VERSION = 1;
export const SELECTION_EXTENSION = ".xsel.json";

/** The signals of musical time, kept by default (section 2.3), in the order of the specification. */
export const MUSICAL_TIME = [
  "bar.bars", "beat.beats", "pulse.pulses", "pulse.tempo", "beat.tempo",
  "pulse.position", "beat.position", "bar.position", "phrase.position", "section.position",
];
const POSITIONS = new Set(MUSICAL_TIME.filter((n) => n.endsWith(".position")));

export interface Selection {
  /** Patterns of signals to keep; absent: every signal. */
  keep?: string[];
  /** Patterns of signals to leave out; `drop` wins. */
  drop?: string[];
  musicalTime: boolean;
  note?: string;
}

/** A refusal: a selection file, or a selection that keeps nothing. */
export class SelectionError extends Error {
  override name = "SelectionError";
}

const strings = (v: unknown): v is string[] => Array.isArray(v) && v.every((x) => typeof x === "string");

/** A selection file (section 2.1). Throws SelectionError with the messages of the specification. */
export function parseSelection(name: string, text: string): Selection {
  const not = () => new SelectionError(`${name}: not a selection file`);
  let o: unknown;
  try {
    o = JSON.parse(text);
  } catch {
    throw not();
  }
  if (typeof o !== "object" || o === null || Array.isArray(o)) throw not();
  const r = o as Record<string, unknown>;
  if (r.format !== SELECTION_FORMAT) throw not();
  const v = r.version;
  if (typeof v !== "number" || !Number.isInteger(v) || v < 1) throw not();
  if (v > SELECTION_VERSION) throw new SelectionError(`${name}: this selection is version ${v}; this viewer reads version ${SELECTION_VERSION}`);
  if (r.keep !== undefined && !strings(r.keep)) throw not();
  if (r.drop !== undefined && !strings(r.drop)) throw not();
  if (r.musicalTime !== undefined && typeof r.musicalTime !== "boolean") throw not();
  const s: Selection = { musicalTime: r.musicalTime ?? true };
  if (r.keep !== undefined) s.keep = r.keep;
  if (r.drop !== undefined) s.drop = r.drop;
  if (typeof r.note === "string") s.note = r.note;
  return s;
}

/** The text of a selection file. */
export function selectionText(s: Selection): string {
  const o: Record<string, unknown> = { format: SELECTION_FORMAT, version: SELECTION_VERSION };
  if (s.keep !== undefined) o.keep = s.keep;
  if (s.drop !== undefined) o.drop = s.drop;
  o.musicalTime = s.musicalTime;
  if (s.note !== undefined) o.note = s.note;
  return JSON.stringify(o, null, 2) + "\n";
}

// ------------------------------------------------------------------ signals

const CODEC_SIZE: Record<string, number> = { float32: 4, uint16: 2, uint8: 1 };

/** A signal of a file (data.md, section 3): a component of a continuous stream, or an event stream whole. */
export interface SignalRef {
  name: string;
  stream: StreamDescriptor;
  /** Index of the component, or -1 for an event stream. */
  component: number;
  /** Bytes it takes in a frame (a component), or of a record (an event stream). */
  width: number;
  /** Its offset in the frame; 0 for an event stream. */
  offset: number;
}

export function signalsOf(d: Descriptor): SignalRef[] {
  const out: SignalRef[] = [];
  for (const s of d.streams) {
    if (s.kind === "continuous") {
      let offset = 0;
      s.components.forEach((c, i) => {
        const width = (CODEC_SIZE[c.codec] ?? 0) * (c.dimension ?? 1);
        out.push({ name: c.name, stream: s, component: i, width, offset });
        offset += width;
      });
    } else out.push({ name: s.name, stream: s, component: -1, width: s.recordSize, offset: 0 });
  }
  return out;
}

/** The names a recipe was made from: every name in its `source`, `a` and `b`, recipes within included. */
export function recipeNames(recipe: unknown, out: string[] = []): string[] {
  if (typeof recipe === "string") {
    if (!out.includes(recipe)) out.push(recipe);
  } else if (typeof recipe === "object" && recipe !== null && !Array.isArray(recipe)) {
    const r = recipe as Record<string, unknown>;
    for (const k of ["source", "a", "b"]) if (r[k] !== undefined) recipeNames(r[k], out);
  }
  return out;
}

// ---------------------------------------------------------------- resolving

/** What a stream becomes in the subset. */
export interface StreamPlan {
  stream: StreamDescriptor;
  /** Every component kept (or an event stream): its chunks are copied. */
  whole: boolean;
  /** The components kept, by index, in order. */
  components: number[];
  /** The bytes of a frame or record in the subset. */
  frameSize: number;
}

export interface Resolved {
  /** The signals kept, in the order of the file. */
  kept: string[];
  /** The patterns of `keep` and `drop` that matched nothing. */
  unmatched: string[];
  /** The notes of section 2.4, in the order of its table. */
  notes: string[];
  /** The streams kept, in the order of the file. */
  streams: StreamPlan[];
  /** Signals of the file. */
  signals: number;
}

export function resolve(d: Descriptor, s: Selection): Resolved {
  const all = signalsOf(d);
  const keep = (s.keep ?? []).map((p) => ({ p, re: globToRegExp(p), hit: false }));
  const drop = (s.drop ?? []).map((p) => ({ p, re: globToRegExp(p), hit: false }));
  const names = new Set(all.map((x) => x.name));
  const chosen = new Set<string>();
  for (const x of all) {
    let take = s.keep === undefined;
    for (const k of keep) {
      if (k.re.test(x.name)) {
        k.hit = true;
        take = true;
      }
    }
    if (s.musicalTime && MUSICAL_TIME.includes(x.name)) take = true;
    for (const k of drop) {
      if (k.re.test(x.name)) {
        k.hit = true;
        take = false;
      }
    }
    if (take) chosen.add(x.name);
  }
  const kept = all.filter((x) => chosen.has(x.name));
  const unmatched = [...keep, ...drop].filter((k) => !k.hit).map((k) => k.p);

  const notes = unmatched.map((p) => `${p} matches no signal of this file.`);
  for (const x of kept) {
    if (x.component < 0 || x.stream.kind !== "continuous") continue;
    const c = x.stream.components[x.component];
    if (c.baked !== true || c.recipe === undefined) continue;
    const without = recipeNames(c.recipe).filter((n) => !chosen.has(n));
    if (without.length) notes.push(`${x.name} is kept without ${without.join(", ")}, which it was made from.`);
  }
  const lost = all.filter((x) => POSITIONS.has(x.name) && !chosen.has(x.name)).map((x) => x.name);
  if (lost.length) notes.push(`Not kept: ${lost.join(", ")}. A reader cannot use durations in those units.`);
  if (names.has("mix.peak") && !chosen.has("mix.peak")) {
    notes.push("mix.peak is not kept: a viewer cannot check that the audio lines up with this file.");
  }

  const streams: StreamPlan[] = [];
  for (const st of d.streams) {
    const mine = kept.filter((x) => x.stream === st);
    if (!mine.length) continue;
    if (st.kind === "event") streams.push({ stream: st, whole: true, components: [], frameSize: st.recordSize });
    else {
      streams.push({
        stream: st,
        whole: mine.length === st.components.length,
        components: mine.map((x) => x.component),
        frameSize: mine.reduce((n, x) => n + x.width, 0),
      });
    }
  }
  return { kept: kept.map((x) => x.name), unmatched, notes, streams, signals: all.length };
}

// --------------------------------------------------------------------- size

export const pad8 = (n: number) => (n + 7) & ~7;

/** The payload of a chunk in the subset. */
export function payloadOf(plan: StreamPlan, e: IndexEntry): number {
  return plan.whole ? e.payloadSize : e.recordCount * plan.frameSize;
}

/**
 * The size of the subset (section 3.4), with `descriptorBytes` for its
 * descriptor: that of the source while choosing, the true one once written.
 */
export function subsetSize(r: Resolved, index: Map<number, IndexEntry[]>, descriptorBytes: number): number {
  let size = 64 + pad8(descriptorBytes) + 32;
  for (const plan of r.streams) {
    for (const e of index.get(plan.stream.id) ?? []) size += 48 + pad8(payloadOf(plan, e)) + 48;
  }
  return size;
}
