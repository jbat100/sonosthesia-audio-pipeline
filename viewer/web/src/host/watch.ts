// Reload on change in the browser (data.md, section 5; window.md, section
// 9): the XAS file on view is read again through its handle when its time
// of modification or size changes. A browser tells a page nothing when a
// file changes, so the handle is looked at every LOOK_MS: the spec asks
// for once a second at least, and P12 (0.5 s from the file complete to the
// new side on view, 0.3 s of it the wait) leaves 0.2 s for noticing and
// reading. Each try is made when it is due, not on the next look.

import { Reloader, type Stamp } from "../model/reload";
import { stampOf } from "./files";

export const LOOK_MS = 100;

export interface WatchEvents<T> {
  loaded(data: T): void;
  failed(error: string): void;
}

const clock = () => performance.now() / 1000;

export class Watcher<T> {
  private timer: ReturnType<typeof setInterval> | null = null;
  private due: ReturnType<typeof setTimeout> | null = null;
  private busy = false;
  private readonly reloader: Reloader<T>;

  constructor(
    private readonly handle: FileSystemFileHandle,
    seen: Stamp,
    /** Reads the file; throws with the reader's message when refused. */
    read: (file: File) => Promise<T>,
    private readonly on: WatchEvents<T>,
  ) {
    this.reloader = new Reloader<T>(
      seen,
      async () => {
        const file = await handle.getFile();
        return { data: await read(file), stamp: stampOf(file) };
      },
      clock,
    );
  }

  start(): void {
    this.timer ??= setInterval(() => void this.look(), LOOK_MS);
  }

  stop(): void {
    if (this.timer !== null) clearInterval(this.timer);
    if (this.due !== null) clearTimeout(this.due);
    this.timer = this.due = null;
  }

  get watching(): boolean {
    return this.timer !== null;
  }

  /** Looks at the stamp; a change (again) sets when the next try is due. */
  private async look(): Promise<void> {
    if (this.busy) return;
    let now: Stamp | null;
    try {
      now = stampOf(await this.handle.getFile());
    } catch {
      now = null; // gone, or being replaced
    }
    if (this.timer === null || this.busy) return;
    if (this.reloader.changed(now)) this.schedule();
  }

  /** Arranges the next try for when it is due. */
  private schedule(): void {
    if (this.due !== null) clearTimeout(this.due);
    this.due = null;
    const at = this.reloader.due;
    if (at === null || this.timer === null) return;
    this.due = setTimeout(() => void this.attempt(), Math.max(0, (at - clock()) * 1000));
  }

  private async attempt(): Promise<void> {
    this.due = null;
    if (this.busy || this.timer === null) return;
    this.busy = true;
    try {
      const r = await this.reloader.poll();
      if (this.timer === null) return;
      if (r.state === "loaded") this.on.loaded(r.data);
      else if (r.state === "failed") this.on.failed(r.error);
    } finally {
      this.busy = false;
    }
    this.schedule();
  }
}
