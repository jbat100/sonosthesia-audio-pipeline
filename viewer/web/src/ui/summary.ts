// The summary under the lanes of the overview (data.md, section 10): File,
// Analysers, Streams and Checks, each a table, in tabs.

import { rendererFor, streamTree } from "../model/pages";
import type { XasModel } from "../model/signals";
import {
  analyserRows, checkRows, fileRows, fileRowsWithoutXas, streamRows, type Check,
} from "../model/summary";
import { el, noFocus, RowsTable, setText } from "./dom";

export interface SummaryInput {
  model: XasModel | null;
  /** The XAS file's error, when it was refused. */
  xasError: string | null;
  checks: Check[];
  audio: { present: boolean; error: string; pending: boolean; fileName: string; duration: number; rate: number };
}

const TABS = ["File", "Analysers", "Streams", "Checks"] as const;
type Tab = (typeof TABS)[number];

export class Summary {
  readonly el = el("div", "summary");
  private readonly buttons = new Map<Tab, HTMLButtonElement>();
  private readonly tables: Record<Tab, RowsTable> = {
    File: new RowsTable("file"),
    Analysers: new RowsTable("analysers", ["Capability", "Name", "Version", "Licence", "Model"]),
    Streams: new RowsTable("streams", ["Stream", "Kind", "Content", "Size", "Source"]),
    Checks: new RowsTable("checks"),
  };
  private tab: Tab = "File";
  private readonly body = el("div", "summary-body");

  constructor() {
    const bar = el("div", "tabs");
    for (const t of TABS) {
      const b = noFocus(el("button", "tab", t));
      b.addEventListener("click", () => this.show(t));
      this.buttons.set(t, b);
      bar.append(b);
    }
    this.el.append(bar, this.body);
    this.show("File");
  }

  show(t: Tab): void {
    this.tab = t;
    for (const [k, b] of this.buttons) b.classList.toggle("current", k === t);
    this.body.replaceChildren(this.tables[t].el);
  }

  update(s: SummaryInput): void {
    const m = s.model;
    if (m) this.tables.File.set(fileRows(m));
    else this.tables.File.set(fileRowsWithoutXas(s.xasError ?? "", s.audio.present ? s.audio : null));
    this.tables.Analysers.set(m ? analyserRows(m) : []);
    this.tables.Streams.set(m ? streamRows(m) : []);
    const { title, rows } = checkRows(s.checks, m !== null, s.audio);
    this.tables.Checks.set(rows);
    setText(this.buttons.get("Checks")!, title);
  }

  /** The text of a tab, for tests. */
  text(t: Tab): string {
    return this.tables[t].text();
  }

  get current(): Tab {
    return this.tab;
  }
}

/** The tree of the "All" page (pages.md, section 6). */
export class StreamTree {
  readonly el = el("div", "tree");
  private shown: XasModel | null = null;
  private readonly boxes = new Map<string, HTMLInputElement>();
  private readonly streams: [HTMLInputElement, string[]][] = [];

  constructor(private readonly changed: (ticked: string[]) => void) {}

  update(model: XasModel | null, ticked: string[]): void {
    if (model !== this.shown) this.build(model);
    const set = new Set(ticked);
    for (const [name, box] of this.boxes) box.checked = set.has(name);
    for (const [box, names] of this.streams) {
      const n = names.filter((x) => set.has(x)).length;
      box.checked = n === names.length;
      box.indeterminate = n > 0 && n < names.length;
    }
  }

  private build(model: XasModel | null): void {
    this.shown = model;
    this.boxes.clear();
    this.streams.length = 0;
    const rows: HTMLElement[] = [];
    if (model) {
      for (const [stream, names] of streamTree(model)) {
        const first = model.get(names[0])!;
        if (first.kind !== "continuous") {
          rows.push(this.line(stream, rendererFor(first), names[0], "stream"));
          continue;
        }
        const head = el("label", "node stream");
        const box = noFocus(el("input"));
        box.type = "checkbox";
        box.addEventListener("change", () => {
          const set = new Set(this.ticked());
          for (const n of names) {
            if (box.checked) set.add(n);
            else set.delete(n);
          }
          this.emit(set);
        });
        head.append(box, el("span", "name", stream), el("span", "count", ` (${names.length})`));
        this.streams.push([box, names]);
        rows.push(head);
        for (const n of names) rows.push(this.line(n, rendererFor(model.get(n)!), n, "component"));
      }
    }
    this.el.replaceChildren(...rows);
  }

  private line(text: string, renderer: string, name: string, cls: string): HTMLElement {
    const label = el("label", `node ${cls}`);
    const box = noFocus(el("input"));
    box.type = "checkbox";
    box.addEventListener("change", () => {
      const set = new Set(this.ticked());
      if (box.checked) set.add(name);
      else set.delete(name);
      this.emit(set);
    });
    this.boxes.set(name, box);
    label.append(box, el("span", "name", text), el("span", "renderer", renderer));
    return label;
  }

  private ticked(): string[] {
    return [...this.boxes].filter(([, b]) => b.checked).map(([n]) => n);
  }

  /** In the order of the tree. */
  private emit(set: Set<string>): void {
    this.changed([...this.boxes.keys()].filter((n) => set.has(n)));
  }
}
