// Small helpers for making the DOM.

export function el<K extends keyof HTMLElementTagNameMap>(tag: K, cls = "", text = ""): HTMLElementTagNameMap[K] {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  if (text) e.textContent = text;
  return e;
}

/** Sets the text of an element only when it changed. */
export function setText(e: HTMLElement, text: string): void {
  if (e.textContent !== text) e.textContent = text;
}

/** A control that never keeps the keyboard (window.md, section 2): Space stays the window's. */
export function noFocus<E extends HTMLElement>(e: E): E {
  e.tabIndex = -1;
  e.addEventListener("mousedown", (ev) => {
    if (!(e instanceof HTMLInputElement && e.type === "range")) ev.preventDefault();
  });
  e.addEventListener("change", () => e.blur());
  e.addEventListener("pointerup", () => setTimeout(() => e.blur(), 0));
  return e;
}

/**
 * A table of rows of text whose cells are kept and written only when their
 * text changes, so that a panel refreshed ten times a second costs little.
 */
export class RowsTable {
  readonly el: HTMLTableElement;
  private readonly body: HTMLTableSectionElement;

  constructor(cls: string, head?: string[]) {
    this.el = el("table", `rows ${cls}`);
    if (head) {
      const thead = el("thead");
      const tr = el("tr");
      for (const h of head) tr.append(el("th", "", h));
      thead.append(tr);
      this.el.append(thead);
    }
    this.body = el("tbody");
    this.el.append(this.body);
  }

  /** Rows of cells; the first cell of a row is its name. */
  set(rows: readonly (readonly string[])[]): void {
    const body = this.body;
    while (body.rows.length > rows.length) body.deleteRow(-1);
    rows.forEach((cells, r) => {
      let tr = body.rows[r];
      if (!tr) {
        tr = body.insertRow();
      }
      while (tr.cells.length > cells.length) tr.deleteCell(-1);
      cells.forEach((text, c) => {
        let cell = tr.cells[c];
        if (!cell) {
          cell = c === 0 ? el("th") : el("td");
          tr.append(cell);
        }
        setText(cell, text);
      });
    });
  }

  /** The text of the table, a line per row, cells separated by tabs. */
  text(): string {
    return Array.from(this.body.rows, (r) => Array.from(r.cells, (c) => c.textContent ?? "").join("\t")).join("\n");
  }
}
