// The tracks of a folder granted or dropped (window.md, section 9): a
// folder may hold many tracks, so the window lists them and opens the one
// chosen; its other side is looked for in its own folder.

import type { FolderTrack } from "../host/files";
import { el } from "./dom";

export class TrackChooser {
  readonly el: HTMLDialogElement;
  private readonly title: HTMLHeadingElement;
  private readonly list: HTMLDivElement;
  private readonly note: HTMLParagraphElement;

  constructor(private readonly open: (t: FolderTrack) => void) {
    this.el = el("dialog", "tracks-dialog");
    this.title = el("h2");
    this.list = el("div", "track-list");
    this.note = el("p", "version");
    const close = el("button", "close", "Close");
    close.addEventListener("click", () => this.el.close());
    this.el.append(this.title, this.list, this.note, close);
    this.el.addEventListener("click", (e) => {
      if (e.target === this.el) this.el.close();
    });
  }

  show(folder: string, tracks: FolderTrack[], watched: boolean): void {
    this.title.textContent = `Tracks in ${folder}`;
    this.list.replaceChildren(
      ...tracks.map((t) => {
        const b = el("button", "track");
        const kinds = [t.xas ? "XAS" : "", ...t.audio.map((a) => a.source.name.slice(a.source.name.lastIndexOf(".") + 1))].filter(Boolean);
        b.append(el("span", "track-label", t.label), el("span", "track-kinds", kinds.join(", ")));
        b.addEventListener("click", () => {
          this.el.close();
          this.open(t);
        });
        return b;
      }),
    );
    this.note.textContent = tracks.length
      ? watched ? "" : "this browser cannot watch the file"
      : "No XAS or audio file in this folder.";
    if (!this.el.open) this.el.showModal();
  }
}
