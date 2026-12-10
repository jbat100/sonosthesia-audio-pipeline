// The menu of the page (window.md, sections 7 and 9): a browser has no menu
// bar of the system, so the page has its own, reaching everything the keys
// do.

import { el } from "./dom";

export interface MenuItem {
  /** The text, or a function giving it when the menu opens. */
  label: string | (() => string);
  /** The keys, as shown. */
  keys?: string;
  action: () => void;
  checked?: () => boolean;
  enabled?: () => boolean;
  /** Left out of the menu when this returns false. */
  visible?: () => boolean;
}

export type MenuEntry = MenuItem | "-";

export class Menu {
  readonly el: HTMLDivElement;
  private open: { button: HTMLButtonElement; list: HTMLDivElement } | null = null;

  constructor(menus: [string, MenuEntry[]][]) {
    this.el = el("div", "menu");
    for (const [title, entries] of menus) {
      const button = el("button", "menu-title", title);
      button.tabIndex = -1;
      button.addEventListener("mousedown", (e) => e.preventDefault());
      button.addEventListener("click", () => (this.open?.button === button ? this.close() : this.show(button, entries)));
      button.addEventListener("mouseenter", () => {
        if (this.open && this.open.button !== button) this.show(button, entries);
      });
      this.el.append(button);
    }
    document.addEventListener("pointerdown", (e) => {
      if (this.open && !this.el.contains(e.target as Node)) this.close();
    });
    window.addEventListener("keydown", (e) => {
      if (this.open && e.key === "Escape") this.close();
    });
  }

  private show(button: HTMLButtonElement, entries: MenuEntry[]): void {
    this.close();
    const list = el("div", "menu-list");
    for (const entry of entries) {
      if (entry === "-") {
        list.append(el("div", "menu-separator"));
        continue;
      }
      if (entry.visible && !entry.visible()) continue;
      const item = el("button", "menu-item");
      item.tabIndex = -1;
      const enabled = entry.enabled ? entry.enabled() : true;
      item.disabled = !enabled;
      const check = el("span", "menu-check", entry.checked ? (entry.checked() ? "✓" : "") : "");
      item.append(check, el("span", "menu-label", typeof entry.label === "string" ? entry.label : entry.label()), el("span", "menu-keys", entry.keys ?? ""));
      item.addEventListener("mousedown", (e) => e.preventDefault());
      item.addEventListener("click", () => {
        this.close();
        entry.action();
      });
      list.append(item);
    }
    const r = button.getBoundingClientRect();
    const parent = this.el.getBoundingClientRect();
    list.style.left = `${r.left - parent.left}px`;
    this.el.append(list);
    button.classList.add("open");
    this.open = { button, list };
  }

  close(): void {
    if (!this.open) return;
    this.open.button.classList.remove("open");
    this.open.list.remove();
    this.open = null;
  }
}
