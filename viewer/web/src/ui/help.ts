// The list of mouse actions and keys, with the version of the viewer
// (window.md, section 7, F1).

import pkg from "../../package.json";
import { el } from "./dom";

export const VERSION: string = pkg.version;

export const MOUSE: [string, string][] = [
  ["Wheel over a lane or the ruler", "Zoom about the time under the pointer"],
  ["Horizontal scroll", "Pan"],
  ["Drag in a lane", "Pan"],
  ["Click in the ruler or the navigator", "Seek"],
  ["Drag the playhead", "Scrub while paused, seek while playing"],
  ["Click in a lane", "Select the record or the stream"],
  ["Move over a lane", "The Cursor panel follows"],
  ["Drag the frame of the navigator, or an edge of it", "Move or zoom the view"],
  ["Drop files on the window", "Open them"],
];

export const KEYS: [string, string][] = [
  ["Space", "Play or pause"],
  ["Home", "Seek to the start"],
  ["Left, Right", "The previous or the next record of the lane under the pointer"],
  ["N", "Normalised, on or off"],
  ["B", "Bar lines, on or off"],
  ["F", "The next follow mode: off, page, centred"],
  ["Ctrl+0", "The whole track"],
  ["Ctrl+=, Ctrl+-", "Halve or double the width of the range"],
  ["F5", "Load the files again"],
  ["Ctrl+O", "Open"],
  ["Ctrl+E", "Export subset"],
  ["Ctrl+Shift+E", "Export again"],
  ["F1", "This list"],
];

export class Help {
  readonly el: HTMLDialogElement;

  constructor() {
    this.el = el("dialog", "help");
    const table = (rows: [string, string][]) => {
      const t = el("table", "rows");
      for (const [k, v] of rows) {
        const tr = el("tr");
        tr.append(el("th", "", k), el("td", "", v));
        t.append(tr);
      }
      return t;
    };
    const close = el("button", "close", "Close");
    close.addEventListener("click", () => this.el.close());
    this.el.append(
      el("h2", "", "Keys and mouse"),
      el("h3", "", "Mouse"), table(MOUSE),
      el("h3", "", "Keys"), table(KEYS),
      el("p", "version", `Sonosthesia XAS viewer for the browser, version ${VERSION}. On macOS the Command key stands for Ctrl.`),
      close,
    );
    this.el.addEventListener("click", (e) => {
      if (e.target === this.el) this.el.close();
    });
  }

  toggle(): void {
    if (this.el.open) this.el.close();
    else this.el.showModal();
  }
}
