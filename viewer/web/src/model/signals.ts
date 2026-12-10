// The XAS side of a track: its signals, stems and tuning (data.md,
// section 3), over the basic reader.

import { Reader, type Component } from "../xas/ops";
import { parsePy, pyGet, PyFloat, type Py } from "../xas/pyjson";
import type {
  ComponentDescriptor,
  EventData,
  EventStreamDescriptor,
  StreamData,
  StreamDescriptor,
  XasFile,
} from "../xas/reader";

export type SignalKind = "continuous" | "point" | "segment";

export interface Signal {
  name: string;
  kind: SignalKind;
  stream: string;
  source: string;
  badge: string;
  /** Its descriptor entry: the component, or the event stream. */
  entry: ComponentDescriptor | EventStreamDescriptor;
  /** The same entry as Python reads it, for text. */
  pyEntry: Py;
  streamEntry: StreamDescriptor;
  pyStreamEntry: Py;
  dimension: number;
  interpolation: string;
  monotonic: boolean;
  unit: string;
  period: number;
  range: [number, number];
  /** Frames of a continuous signal, records of an event signal. */
  count: number;
  /** Order in the file. */
  index: number;
  data: StreamData;
  /** A continuous signal: the component with its timing. */
  component?: Component;
  /** An event signal: its records. */
  events?: EventData;
}

export const MIX = "mix";

export class XasModel {
  readonly reader: Reader;
  readonly signals = new Map<string, Signal>();
  readonly list: Signal[] = [];
  readonly py: Py;
  readonly stems: string[];
  readonly tuning: number;

  constructor(
    readonly file: XasFile,
    /** Name of the file, for the summary. */
    readonly fileName: string,
    /** Size of the file in bytes. */
    readonly size: number,
    /** When it was read (ms since the epoch). */
    readonly readAt: number = Date.now(),
  ) {
    this.reader = new Reader(file);
    this.py = parsePy(file.descriptorText);
    const pyStreams = pyGet(this.py, "streams");
    file.descriptor.streams.forEach((s, si) => {
      const data = file.streams[si];
      const pyStream = Array.isArray(pyStreams) ? pyStreams[si] : null;
      const source = typeof s.source === "string" ? s.source : "";
      if (s.kind === "continuous" && data.kind === "continuous") {
        const pyComponents = pyGet(pyStream, "components");
        s.components.forEach((c, ci) => {
          const component = this.reader.component(c.name);
          this.add({
            name: c.name, kind: "continuous", stream: s.name, source,
            badge: c.baked ? "baked" : source,
            entry: c, pyEntry: Array.isArray(pyComponents) ? pyComponents[ci] : null,
            streamEntry: s, pyStreamEntry: pyStream,
            dimension: c.dimension ?? 1, interpolation: c.interpolation ?? "linear",
            monotonic: !!c.monotonic, unit: c.unit ?? "", period: c.period ?? 1,
            range: c.range ? [c.range[0], c.range[1]] : [0, 1],
            count: data.frames, index: this.list.length, data, component,
          });
        });
      } else if (s.kind === "event" && data.kind === "event") {
        this.add({
          name: s.name, kind: s.semantics === "segment" ? "segment" : "point", stream: s.name, source,
          badge: s.baked ? "baked" : source,
          entry: s, pyEntry: pyStream, streamEntry: s, pyStreamEntry: pyStream,
          dimension: 1, interpolation: "linear", monotonic: false, unit: "", period: 1, range: [0, 1],
          count: data.count, index: this.list.length, data, events: data,
        });
      }
    });

    const d = file.descriptor as { stems?: { names?: unknown } };
    const names = Array.isArray(d.stems?.names) ? (d.stems.names as unknown[]).map(String) : [];
    for (const name of this.signals.keys()) {
      const dot = name.indexOf(".");
      if (dot < 0 || name.slice(dot + 1) !== "loudness") continue;
      const prefix = name.slice(0, dot);
      if (!names.includes(prefix) && prefix !== MIX && prefix !== "baked") names.push(prefix);
    }
    this.stems = names;

    const tuning = pyGet(pyGet(pyGet(this.py, "metadata"), "harmony"), "tuning");
    this.tuning = tuning instanceof PyFloat ? tuning.value : typeof tuning === "number" ? tuning : 0;
    if (!Number.isFinite(this.tuning)) this.tuning = 0;
  }

  private add(s: Signal): void {
    // A name given twice keeps its first place and its last entry, as a
    // Python dict does.
    const before = this.signals.get(s.name);
    if (before) {
      Object.assign(before, s, { index: before.index });
      return;
    }
    this.signals.set(s.name, s);
    this.list.push(s);
  }

  get(name: string): Signal | undefined {
    return this.signals.get(name);
  }

  get rate(): number {
    return this.file.header.ticksPerSecond;
  }

  get durationTicks(): number {
    return this.file.header.durationTicks;
  }

  get duration(): number {
    return this.durationTicks / this.rate;
  }

  get descriptor() {
    return this.file.descriptor;
  }

  /** `source` of the descriptor, or an empty object. */
  get source(): { file?: unknown; sha256?: unknown; start?: unknown; duration?: unknown } {
    const s = this.file.descriptor.source;
    return s && typeof s === "object" ? s : {};
  }
}

/** Labels of an event stream that its records use. */
export function usedLabels(events: EventData): number {
  return new Set(events.label).size;
}

/** The records' label text, or undefined. */
export function labelText(s: EventStreamDescriptor, label: number): string | undefined {
  const labels = s.labels;
  return labels && label < labels.length ? labels[label] : undefined;
}
