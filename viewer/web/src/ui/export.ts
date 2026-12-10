// The export panel (export.md, section 4.1): a tree of the file with a tick
// per signal, the buttons that set the ticks, *Keep musical time*, the
// total, the notes, and *Export…*. The ticks are the selection; the window
// writes the subset.

import { globToRegExp } from "../model/pattern";
import { fixed } from "../model/pyfmt";
import {
  MUSICAL_TIME, parseSelection, resolve, selectionText, SelectionError, signalsOf, subsetSize,
  type Resolved, type Selection, type SignalRef,
} from "../model/selection";
import type { XasModel } from "../model/signals";
import { el } from "./dom";

export interface ExportActions {
  /** The signals ticked on the "All" page. */
  allPage(): string[];
  /** The signals the page on view draws, stems chosen included. */
  thisPage(): string[];
  /** A selection file chosen by the user, or null. */
  loadSelection(): Promise<{ name: string; text: string } | null>;
  /** Saves the text of a selection file. */
  saveSelection(text: string): Promise<void>;
  /** Writes the subset of this selection. */
  exportNow(selection: Selection): void;
}

export const kib = (bytes: number) => fixed(bytes / 1024, 0);

/** The total line: `<n> of <m> signals, <size> of <size> KiB (<p>%)`. */
export function totalText(r: Resolved, size: number, sourceSize: number): string {
  return `${r.kept.length} of ${r.signals} signals, ${kib(size)} of ${kib(sourceSize)} KiB (${fixed((100 * size) / sourceSize, 1)}%)`;
}

interface Line {
  el: HTMLElement;
  box: HTMLInputElement;
  /** The signals of the line: one, or the components of a continuous stream. */
  names: string[];
  /** The names the filter looks at. */
  match: string[];
}

export class ExportPanel {
  readonly el: HTMLDialogElement;
  private readonly filter: HTMLInputElement;
  private readonly tree: HTMLDivElement;
  private readonly musical: HTMLInputElement;
  private readonly total: HTMLParagraphElement;
  private readonly notes: HTMLUListElement;
  private readonly exportButton: HTMLButtonElement;
  private model: XasModel | null = null;
  private signals: SignalRef[] = [];
  private lines: Line[] = [];
  private ticked = new Set<string>();
  /** Notes of a selection file loaded (its patterns that matched nothing), until the ticks change. */
  private loaded: string[] = [];
  private resolved: Resolved | null = null;

  constructor(private readonly a: ExportActions) {
    this.el = el("dialog", "export-dialog");
    this.filter = el("input", "filter");
    this.filter.type = "search";
    this.filter.placeholder = "Filter: a pattern such as mix.* or *.position";
    this.filter.addEventListener("input", () => this.applyFilter());
    this.tree = el("div", "export-tree");
    const button = (text: string, f: () => void) => {
      const b = el("button", "", text);
      b.addEventListener("click", f);
      return b;
    };
    this.musical = el("input");
    this.musical.type = "checkbox";
    this.musical.checked = true;
    this.musical.addEventListener("change", () => this.changed());
    const musicalLabel = el("label", "musical");
    musicalLabel.append(this.musical, document.createTextNode(" Keep musical time"));
    this.total = el("p", "total");
    this.notes = el("ul", "notes");
    this.exportButton = button("Export…", () => {
      const s = this.selection();
      if (this.resolved?.kept.length) this.a.exportNow(s);
    });
    const buttons = el("div", "export-buttons");
    buttons.append(
      button("All", () => this.setTicks(this.signals.map((x) => x.name))),
      button("None", () => this.setTicks([])),
      button("As ticked on the \"All\" page", () => this.setTicks(this.a.allPage())),
      button("The signals of this page", () => this.setTicks(this.a.thisPage())),
      button("Load a selection…", () => void this.load()),
      button("Save the selection…", () => void this.a.saveSelection(selectionText(this.selection()))),
    );
    const end = el("div", "export-end");
    end.append(this.exportButton, button("Close", () => this.el.close()));
    this.el.append(el("h2", "", "Export a subset"), this.filter, this.tree, buttons, musicalLabel, this.total, this.notes, end);
  }

  /** Opens the panel on a file; the ticks stay while it is the same file. */
  show(model: XasModel): void {
    if (model !== this.model) this.build(model);
    this.changed();
    if (!this.el.open) this.el.showModal();
  }

  /** The selection the ticks make: a keep list in the order of the file, and musical time as ticked. */
  selection(): Selection {
    return { keep: this.signals.map((x) => x.name).filter((n) => this.ticked.has(n)), musicalTime: this.musical.checked };
  }

  /** The panel's notes (a pattern unmatched, then those of section 2.4), for the tests. */
  noteTexts(): string[] {
    return Array.from(this.notes.children, (li) => li.textContent ?? "");
  }

  private build(model: XasModel): void {
    this.model = model;
    const d = model.file.descriptor;
    this.signals = signalsOf(d);
    this.ticked = new Set();
    this.loaded = [];
    this.lines = [];
    const rows: HTMLElement[] = [];
    d.streams.forEach((s, si) => {
      const entries = model.file.index.get(s.id) ?? [];
      const stored = entries.reduce((n, e) => n + e.storedSize, 0);
      if (s.kind === "event") {
        rows.push(this.line(s.name, s.semantics ?? "point", stored, [s.name], "stream").el);
        return;
      }
      const names = s.components.map((c) => c.name);
      rows.push(this.line(s.name, "continuous", stored, names, "stream", [s.name, ...names]).el);
      const data = model.file.streams[si];
      const frames = data.kind === "continuous" ? data.frames : 0;
      for (const x of this.signals.filter((y) => y.stream === s)) rows.push(this.line(x.name, "component", frames * x.width, [x.name], "component").el);
    });
    this.tree.replaceChildren(...rows);
    this.filter.value = "";
  }

  private line(name: string, kind: string, bytes: number, names: string[], cls: string, match = names): Line {
    const row = el("label", `node ${cls}`);
    const box = el("input");
    box.type = "checkbox";
    box.addEventListener("change", () => {
      for (const n of names) {
        if (box.checked) this.ticked.add(n);
        else this.ticked.delete(n);
      }
      this.loaded = [];
      this.changed();
    });
    row.append(box, el("span", "name", name), el("span", "kind", kind), el("span", "size", `${fixed(bytes / 1024, 1)} KiB`));
    const line = { el: row, box, names, match };
    this.lines.push(line);
    return line;
  }

  private setTicks(names: string[]): void {
    const present = new Set(this.signals.map((x) => x.name));
    this.ticked = new Set(names.filter((n) => present.has(n)));
    this.loaded = [];
    this.changed();
  }

  private async load(): Promise<void> {
    if (!this.model) return;
    let notes: string[];
    try {
      const f = await this.a.loadSelection();
      if (!f) return;
      const s = parseSelection(f.name, f.text);
      const r = resolve(this.model.file.descriptor, s);
      this.ticked = new Set(r.kept);
      this.musical.checked = s.musicalTime;
      notes = r.unmatched.map((p) => `${p} matches no signal of this file.`);
    } catch (e) {
      notes = [e instanceof SelectionError || e instanceof Error ? e.message : String(e)];
    }
    this.changed();
    this.loaded = notes;
    this.showNotes();
  }

  /** The ticks shown, the total and the notes, after any change. */
  private changed(): void {
    const model = this.model;
    if (!model) return;
    const forced = this.musical.checked ? new Set(MUSICAL_TIME) : new Set<string>();
    for (const line of this.lines) {
      const on = line.names.filter((n) => this.ticked.has(n) || forced.has(n)).length;
      line.box.checked = on > 0 && on === line.names.length;
      line.box.indeterminate = on > 0 && on < line.names.length;
      line.box.disabled = line.names.every((n) => forced.has(n));
    }
    const r = resolve(model.file.descriptor, this.selection());
    this.resolved = r;
    // while choosing, the descriptor of the source stands for that of the subset (section 3.4)
    const size = subsetSize(r, model.file.index, model.file.header.descriptorSize);
    this.total.textContent = totalText(r, size, model.size);
    this.exportButton.disabled = r.kept.length === 0;
    this.showNotes();
  }

  private showNotes(): void {
    const r = this.resolved;
    // the panel's keep list names signals, so its own patterns always match: only a file's can miss
    const notes = [...this.loaded, ...(r ? r.notes : [])];
    if (r && r.kept.length === 0) notes.unshift("Nothing is selected.");
    this.notes.replaceChildren(...notes.map((n) => el("li", "", `⚠ ${n}`)));
  }

  private applyFilter(): void {
    const p = this.filter.value.trim();
    let re: RegExp | null = null;
    try {
      re = p ? globToRegExp(p) : null;
    } catch {
      re = null;
    }
    for (const line of this.lines) line.el.hidden = re !== null && !line.match.some((n) => re.test(n));
  }
}
