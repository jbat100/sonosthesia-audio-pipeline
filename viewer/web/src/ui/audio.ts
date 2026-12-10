// The output device and the latency offset (window.md, sections 7 to 9;
// audio.md, sections 5 and 6): the *Playback* menu's two last items open
// this dialog. The device can be chosen where the browser lets the page
// choose: a list where it sends a context to a device (setSinkId), the
// browser's own chooser where it has one.

import { askDevice, canChooseDevice, hasChooser, listDevices } from "../audio/output";
import { el } from "./dom";

export const LATENCY_MIN = -500;
export const LATENCY_MAX = 2000;

export interface AudioDialogActions {
  device(id: string): void;
  latency(ms: number): void;
}

export class AudioDialog {
  readonly el: HTMLDialogElement;
  private readonly select: HTMLSelectElement;
  private readonly latency: HTMLInputElement;
  private readonly note: HTMLParagraphElement;

  constructor(private readonly a: AudioDialogActions) {
    this.el = el("dialog", "audio-dialog");
    this.select = el("select", "device");
    this.select.addEventListener("change", () => this.a.device(this.select.value));
    const choose = el("button", "choose", "Choose…");
    choose.addEventListener("click", () => {
      askDevice()
        .then((d) => {
          if (!d) return;
          this.add(d.id, d.label);
          this.select.value = d.id;
          this.a.device(d.id);
        })
        .catch((e: unknown) => this.say(e instanceof Error ? e.message : String(e)));
    });
    // a device chosen is of use only where the audio can be sent to it
    choose.hidden = !(hasChooser() && canChooseDevice());
    this.latency = el("input", "latency");
    this.latency.type = "number";
    this.latency.min = String(LATENCY_MIN);
    this.latency.max = String(LATENCY_MAX);
    this.latency.step = "5";
    this.latency.addEventListener("change", () => {
      const v = Number(this.latency.value);
      const ms = Number.isFinite(v) ? Math.min(LATENCY_MAX, Math.max(LATENCY_MIN, v)) : 0;
      this.latency.value = String(ms);
      this.a.latency(ms);
    });
    this.note = el("p", "version");
    const close = el("button", "close", "Close");
    close.addEventListener("click", () => this.el.close());
    const row = (label: string, ...parts: HTMLElement[]) => {
      const p = el("p", "audio-row");
      p.append(el("span", "audio-label", label), ...parts);
      return p;
    };
    this.el.append(
      el("h2", "", "Audio output"),
      row("Output device", this.select, choose),
      row("Latency offset, in ms", this.latency),
      el("p", "version", "By how much the sound comes later than the device says. Raise it when the playhead runs ahead of what you hear (Bluetooth)."),
      this.note,
      close,
    );
    this.el.addEventListener("click", (e) => {
      if (e.target === this.el) this.el.close();
    });
  }

  private add(id: string, label: string): void {
    if (Array.from(this.select.options).some((o) => o.value === id)) return;
    const o = el("option", "", label);
    o.value = id;
    this.select.append(o);
  }

  private say(text: string): void {
    this.note.textContent = text;
  }

  /** Opens the dialog with the current values; `focus` is the field to start in. */
  show(device: string, latencyMs: number, focus: "device" | "latency"): void {
    this.select.replaceChildren();
    this.add("", "System default");
    this.say(canChooseDevice() ? "" : "This browser plays on the system's default output only.");
    this.select.disabled = !canChooseDevice();
    if (device) this.add(device, "the device chosen before");
    this.select.value = device;
    this.latency.value = String(latencyMs);
    listDevices()
      .then((list) => {
        for (const d of list) {
          const known = Array.from(this.select.options).find((o) => o.value === d.id);
          if (known) known.textContent = d.label;
          else this.add(d.id, d.label);
        }
        this.select.value = device;
        if (canChooseDevice() && !hasChooser() && list.length === 0) {
          this.say("The browser lists its outputs only to a page allowed to use a microphone: the system's default is used.");
        }
      })
      .catch(() => {});
    if (!this.el.open) this.el.showModal();
    (focus === "device" ? this.select : this.latency).focus();
  }
}
