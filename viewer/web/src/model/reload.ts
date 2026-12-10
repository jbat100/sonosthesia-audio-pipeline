// Reload on change (data.md, section 5), as pure code with a clock of the
// caller's own: after a change wait a little, then try to read the file,
// and keep trying until the reader accepts it or time runs out. The
// pipeline writes the header last, so a file still being written is
// refused by the reader.

import { localTime } from "./summary";

export const SETTLE = 0.3;
export const RETRY = 0.25;
export const GIVE_UP = 10;

/** What tells that a file changed: its time of modification and size. */
export interface Stamp {
  modified: number;
  size: number;
}

const same = (a: Stamp | null, b: Stamp | null) =>
  a === b || (a !== null && b !== null && a.modified === b.modified && a.size === b.size);

export type Poll<T> =
  | { state: "idle" }
  | { state: "wait" }
  | { state: "loaded"; data: T }
  | { state: "failed"; error: string };

export class Reloader<T> {
  private seen: Stamp | null;
  private next: number | null = null;
  private deadline: number | null = null;
  error = "";

  constructor(
    seen: Stamp | null,
    /** Reads the file; throws with the reader's message when refused. */
    private readonly load: () => Promise<{ data: T; stamp: Stamp | null }>,
    /** Seconds, rising. */
    private readonly clock: () => number,
  ) {
    this.seen = seen;
  }

  get pending(): boolean {
    return this.next !== null;
  }

  /** When the next try is due, on the clock given; null when none is pending. */
  get due(): number | null {
    return this.next;
  }

  /** Notes the stamp seen now. Returns whether the file differs from the
   * one last loaded; a change starts the waits again. */
  changed(now: Stamp | null): boolean {
    if (same(now, this.seen)) return false;
    this.seen = now;
    const t = this.clock();
    this.next = t + SETTLE;
    this.deadline = t + GIVE_UP;
    return true;
  }

  /** Call often (ten times a second will do) while pending. */
  async poll(): Promise<Poll<T>> {
    if (this.next === null) return { state: "idle" };
    const now = this.clock();
    if (now < this.next) return { state: "wait" };
    try {
      const { data, stamp } = await this.load();
      this.seen = stamp;
      this.next = this.deadline = null;
      this.error = "";
      return { state: "loaded", data };
    } catch (e) {
      this.error = e instanceof Error ? e.message : String(e);
      if (now >= this.deadline!) {
        this.next = this.deadline = null;
        return { state: "failed", error: this.error };
      }
      this.next = now + RETRY;
      return { state: "wait" };
    }
  }
}

export type Replaced = "xas" | "everything";

/** Only the XAS side when both files were made from the same audio. */
export function whatToReload(oldSha: unknown, newSha: unknown): Replaced {
  return typeof oldSha === "string" && oldSha !== "" && oldSha === newSha ? "xas" : "everything";
}

/** What a reload keeps (data.md, section 5). */
export interface Kept {
  audio: boolean;
  waveform: boolean;
  spectrogram: boolean;
  range: boolean;
  playhead: boolean;
  page: boolean;
  stems: boolean;
  heights: boolean;
  ticks: boolean;
  selection: boolean;
  playing: boolean;
}

export function kept(how: Replaced | "by hand"): Kept {
  const xas = how === "xas";
  return {
    audio: xas, waveform: xas, spectrogram: xas, range: true, playhead: true, page: true,
    stems: xas, heights: xas, ticks: xas || how === "by hand", selection: false, playing: xas,
  };
}

export function reloadedText(ms: number): string {
  return `reloaded at ${localTime(ms)}`;
}

export function failedText(error: string): string {
  return `The file changed and could not be read again: ${error}`;
}
