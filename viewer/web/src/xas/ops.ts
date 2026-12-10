// Reader operations at the basic level (schemas/xas2.md, sections 6.1 to
// 6.3), in seconds, with the arithmetic of the reference reader so that
// answers agree to the last bit where they can.

import type { ComponentData, ContinuousData, EventData, XasFile } from "./reader";

/** A record of an event stream, as the reference reader gives it. */
export interface EventRecord {
  /** Place in the stream, after the channel filter. */
  index: number;
  /** Place in the stream, before it. */
  place: number;
  start: number;
  duration: number;
  /** Name of the channel, or its number when the stream names none. */
  channel: string | number;
  /** Text of the label, or its number when the stream has no labels. */
  label: string | number;
  attributes: Record<string, number>;
}

export interface Segment extends EventRecord {
  progress: number;
}

/** Records of an event stream in seconds, for one channel or all. */
export class Events {
  readonly count: number;
  readonly start: Float64Array;
  readonly end: Float64Array;
  /** Place of each record in the whole stream. */
  readonly place: Int32Array;

  constructor(
    readonly data: EventData,
    readonly rate: number,
    channel?: number,
  ) {
    const all = data.count;
    let n = 0;
    for (let i = 0; i < all; i++) if (channel === undefined || data.channel[i] === channel) n++;
    this.count = n;
    this.start = new Float64Array(n);
    this.end = new Float64Array(n);
    this.place = new Int32Array(n);
    for (let i = 0, k = 0; i < all; i++) {
      if (channel !== undefined && data.channel[i] !== channel) continue;
      const s = data.start[i] / rate;
      this.start[k] = s;
      this.end[k] = s + data.duration[i] / rate;
      this.place[k++] = i;
    }
  }

  /** The first k with start[k] > t (`searchsorted(side="right")`). */
  after(t: number): number {
    let lo = 0;
    let hi = this.count;
    while (lo < hi) {
      const mid = (lo + hi) >>> 1;
      if (this.start[mid] <= t) lo = mid + 1;
      else hi = mid;
    }
    return lo;
  }

  /** The first k with start[k] >= t (`searchsorted(side="left")`). */
  from(t: number): number {
    let lo = 0;
    let hi = this.count;
    while (lo < hi) {
      const mid = (lo + hi) >>> 1;
      if (this.start[mid] < t) lo = mid + 1;
      else hi = mid;
    }
    return lo;
  }

  record(k: number): EventRecord {
    const d = this.data;
    const s = d.descriptor;
    const i = this.place[k];
    const attributes: Record<string, number> = {};
    (s.attributes ?? []).forEach((name, a) => (attributes[name] = d.attributes[a][i]));
    return {
      index: k,
      place: i,
      start: this.start[k],
      duration: d.duration[i] / this.rate,
      channel: s.channels?.length ? (s.channels[d.channel[i]] ?? d.channel[i]) : d.channel[i],
      label: s.labels?.length ? (s.labels[d.label[i]] ?? d.label[i]) : d.label[i],
      attributes,
    };
  }

  /** Places (after the filter) of the records with start <= t1 and end >= t0. */
  within(t0: number, t1: number): number[] {
    const out: number[] = [];
    const stop = this.after(t1);
    for (let k = 0; k < stop; k++) if (this.end[k] >= t0) out.push(k);
    return out;
  }

  /** The segment active at t (start <= t < end), or -1. */
  segmentIndex(t: number): number {
    const k = this.after(t) - 1;
    return k >= 0 && t < this.end[k] ? k : -1;
  }

  progress(k: number, t: number): number {
    const d = Math.max(this.end[k] - this.start[k], 1e-9);
    return Math.min(Math.max((t - this.start[k]) / d, 0), 1);
  }
}

/** A component of a continuous stream with its timing. */
export interface Component {
  data: ComponentData;
  stream: ContinuousData;
  start: number;
  period: number;
}

function floorMod(a: number, w: number): number {
  const r = a % w;
  return r !== 0 && (r < 0) !== (w < 0) ? r + w : r;
}

/** Value of element `e` of a component at t (6.1). */
export function sampleAt(c: Component, t: number, e = 0): number {
  const n = c.stream.frames;
  if (n === 0) return 0;
  const dim = c.data.dimension;
  const v = c.data.values;
  const p = Math.min(Math.max((t - c.start) / c.period, 0), n - 1);
  const i0 = Math.floor(p);
  const i1 = Math.min(i0 + 1, n - 1);
  const f = p - i0;
  const a = v[i0 * dim + e];
  const b = v[i1 * dim + e];
  const interpolation = c.data.descriptor.interpolation ?? "linear";
  if (interpolation === "step") return a;
  if (interpolation === "wrap") {
    const w = c.data.descriptor.period || 1;
    const d = floorMod(b - a + 0.5 * w, w) - 0.5 * w;
    return floorMod(a + d * f, w);
  }
  return a + (b - a) * f;
}

/** The range a component is normalised with (6.2). */
export function rangeOf(c: Component): [number, number] {
  const r = c.data.descriptor.range;
  return r ? [r[0], r[1]] : [0, 1];
}

/** sampleAt mapped to 0..1 through the component's range (6.2). */
export function normalisedAt(c: Component, t: number, e = 0): number {
  const [lo, hi] = rangeOf(c);
  const x = (sampleAt(c, t, e) - lo) / Math.max(hi - lo, 1e-12);
  return Math.min(Math.max(x, 0), 1);
}

/** The basic reader over a file read whole. */
export class Reader {
  readonly rate: number;
  readonly duration: number;
  private readonly components = new Map<string, Component>();
  private readonly eventStreams = new Map<string, EventData>();
  private readonly filtered = new Map<string, Events>();

  constructor(readonly file: XasFile) {
    this.rate = file.header.ticksPerSecond;
    this.duration = file.header.durationTicks / this.rate;
    for (const s of file.streams) {
      if (s.kind === "continuous") {
        const start = s.descriptor.firstTick / this.rate;
        const period = s.descriptor.periodTicks / this.rate;
        for (const data of s.components) this.components.set(data.descriptor.name, { data, stream: s, start, period });
      } else {
        this.eventStreams.set(s.descriptor.name, s);
      }
    }
  }

  component(name: string): Component {
    const c = this.components.get(name);
    if (!c) throw new Error(`no continuous signal ${name}`);
    return c;
  }

  hasComponent(name: string): boolean {
    return this.components.has(name);
  }

  hasEvents(name: string): boolean {
    return this.eventStreams.has(name);
  }

  sample(name: string, t: number, element = 0): number {
    return sampleAt(this.component(name), t, element);
  }

  /** Every element of a component at t. */
  sampleAll(name: string, t: number): number[] {
    const c = this.component(name);
    return Array.from({ length: c.data.dimension }, (_, e) => sampleAt(c, t, e));
  }

  normalised(name: string, t: number, element = 0): number {
    return normalisedAt(this.component(name), t, element);
  }

  normalisedAll(name: string, t: number): number[] {
    const c = this.component(name);
    return Array.from({ length: c.data.dimension }, (_, e) => normalisedAt(c, t, e));
  }

  /** The records of a stream, of one channel (by name) or all. */
  events(name: string, channel?: string): Events {
    const key = channel === undefined ? name : `${name}\u0000${channel}`;
    let e = this.filtered.get(key);
    if (!e) {
      const data = this.eventStreams.get(name);
      if (!data) throw new Error(`no event signal ${name}`);
      let number: number | undefined;
      if (channel !== undefined) {
        number = (data.descriptor.channels ?? []).indexOf(channel);
        if (number < 0) throw new Error(`${name} has no channel ${channel}`);
      }
      e = new Events(data, this.rate, number);
      this.filtered.set(key, e);
    }
    return e;
  }

  /** Events overlapping [t0, t1] (6.3). */
  eventsIn(name: string, t0: number, t1: number, channel?: string): EventRecord[] {
    const e = this.events(name, channel);
    return e.within(t0, t1).map((k) => e.record(k));
  }

  /** The segment active at t, with its progress (6.3), or null. */
  segmentAt(name: string, t: number, channel?: string): Segment | null {
    const e = this.events(name, channel);
    const k = e.segmentIndex(t);
    if (k < 0) return null;
    return { ...e.record(k), progress: e.progress(k, t) };
  }
}
