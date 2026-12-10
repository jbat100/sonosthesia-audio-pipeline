// The small parts of the window: the banner (window.md, section 5), the
// header of a page (section 4), the side panel (data.md, sections 7 to 9)
// and the status bar (data.md, sections 2 and 5).

import type { Page } from "../model/pages";
import type { XasModel } from "../model/signals";
import { el, noFocus, RowsTable, setText } from "./dom";

export class Banner {
  readonly el = el("div", "banner");
  private shown = "";

  constructor() {
    this.el.hidden = true;
  }

  /** A line per problem; hidden when there is none. */
  update(problems: string[]): void {
    const key = problems.join("\n");
    if (key === this.shown) return;
    this.shown = key;
    this.el.replaceChildren(...problems.map((p) => el("div", "problem", `⚠ ${p}`)));
    this.el.hidden = problems.length === 0;
  }
}

export interface HeaderActions {
  stem(stem: string): void;
  /** "" for automatic. */
  height(laneKey: string, attribute: string): void;
  notes(on: boolean): void;
}

export const AUTOMATIC = "automatic";
export const NONE = "none";

export class PageHeader {
  readonly el = el("div", "page-header");
  private shown = "";

  constructor(private readonly a: HeaderActions) {
    this.el.hidden = true;
  }

  /** Shown when the page has something to choose. */
  update(page: Page | null, model: XasModel | null, heights: Record<string, string>, notes: boolean): void {
    const choices = page && model ? page.lanes.filter((l) => l.options.choice) : [];
    const key = JSON.stringify([page?.name, page?.stem, page?.stems, choices.map((l) => [l.key, heights[l.key]]), page?.notes && notes]);
    if (key === this.shown) return;
    this.shown = key;
    const parts: HTMLElement[] = [];
    if (page && page.stems.length) {
      const select = noFocus(el("select", "stem"));
      select.tabIndex = -1;
      for (const s of page.stems) select.append(new Option(s, s, false, s === page.stem));
      select.addEventListener("change", () => this.a.stem(select.value));
      const label = el("label", "", "Stem ");
      label.append(select);
      parts.push(label);
    }
    for (const lane of choices) {
      const layer = lane.layers.find((l) => l.renderer === "markers" && l.signal);
      const s = layer?.signal ? model!.get(layer.signal) : undefined;
      const attributes = s?.events?.descriptor.attributes ?? [];
      const select = noFocus(el("select", "height"));
      const chosen = heights[lane.key] ?? "";
      select.append(new Option(AUTOMATIC, "", false, chosen === ""));
      for (const a of attributes) select.append(new Option(a, a, false, chosen === a));
      select.append(new Option(NONE, NONE, false, chosen === NONE));
      select.addEventListener("change", () => this.a.height(lane.key, select.value));
      const label = el("label", "", `Height of ${lane.title} `);
      label.append(select);
      parts.push(label);
    }
    if (page?.notes) {
      const label = el("label", "switch");
      const box = noFocus(el("input"));
      box.type = "checkbox";
      box.checked = notes;
      box.addEventListener("change", () => this.a.notes(box.checked));
      label.append(box, document.createTextNode("Spectrogram under the notes"));
      parts.push(label);
    }
    this.el.replaceChildren(...parts);
    this.el.hidden = parts.length === 0;
  }
}

/** Now, Cursor and Selection: three tables of a name and a value. */
export class SidePanel {
  readonly el = el("div", "side");
  readonly now = new RowsTable("now");
  readonly cursor = new RowsTable("cursor");
  readonly selection = new RowsTable("selection");

  constructor() {
    this.el.append(
      el("h3", "", "Now"), this.now.el,
      el("h3", "", "Cursor"), this.cursor.el,
      el("h3", "", "Selection"), this.selection.el,
    );
  }
}

export class StatusBar {
  readonly el = el("div", "status-bar");
  private readonly message = el("span", "message");
  private readonly reloaded = el("span", "reloaded");

  constructor() {
    this.el.append(this.message, this.reloaded);
  }

  update(message: string, reloaded: string): void {
    setText(this.message, message);
    setText(this.reloaded, reloaded);
  }
}
