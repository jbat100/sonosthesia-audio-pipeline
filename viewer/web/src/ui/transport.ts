// The transport (window.md, section 2): back to the start, play or pause,
// stop, the position, the tempo, Normalised, Bar lines, Follow, the volume
// and the state of the audio output. Its controls never keep the keyboard.

import type { FollowMode } from "../model/follow";
import { el, noFocus, setText } from "./dom";

export interface TransportActions {
  start(): void;
  playPause(): void;
  stop(): void;
  normalised(on: boolean): void;
  grid(on: boolean): void;
  follow(): void;
  volume(v: number): void;
}

export interface TransportState {
  canPlay: boolean;
  playing: boolean;
  /** The clock text, `bar …` and `… /min`, each "" when there is none. */
  position: string;
  bar: string;
  tempo: string;
  normalised: boolean;
  grid: boolean;
  follow: FollowMode;
  volume: number;
  /** The state of the audio output, in the secondary ink. */
  output: string;
}

export class Transport {
  readonly el: HTMLDivElement;
  private readonly startB: HTMLButtonElement;
  private readonly playB: HTMLButtonElement;
  private readonly stopB: HTMLButtonElement;
  private readonly position: HTMLSpanElement;
  private readonly bar: HTMLSpanElement;
  private readonly tempo: HTMLSpanElement;
  private readonly normalisedBox: HTMLInputElement;
  private readonly gridBox: HTMLInputElement;
  private readonly followB: HTMLButtonElement;
  private readonly volume: HTMLInputElement;
  private readonly volumeText: HTMLSpanElement;
  private readonly output: HTMLSpanElement;

  constructor(a: TransportActions) {
    this.el = el("div", "transport");
    const button = (cls: string, text: string, title: string, f: () => void) => {
      const b = noFocus(el("button", `tb ${cls}`, text));
      b.title = title;
      b.addEventListener("click", f);
      return b;
    };
    this.startB = button("start", "⏮", "Back to the start (Home)", () => a.start());
    this.playB = button("play", "▶", "Play or pause (Space)", () => a.playPause());
    this.stopB = button("stop", "⏹", "Stop", () => a.stop());
    this.position = el("span", "position");
    this.bar = el("span", "bar");
    this.tempo = el("span", "tempo");
    const box = (text: string, title: string, f: (on: boolean) => void): [HTMLLabelElement, HTMLInputElement] => {
      const label = el("label", "switch");
      label.title = title;
      const input = noFocus(el("input"));
      input.type = "checkbox";
      input.addEventListener("change", () => f(input.checked));
      label.append(input, document.createTextNode(text));
      return [label, input];
    };
    const [normalisedLabel, normalisedBox] = box("Normalised", "Normalised (N)", (on) => a.normalised(on));
    const [gridLabel, gridBox] = box("Bar lines", "Bar lines (B)", (on) => a.grid(on));
    this.normalisedBox = normalisedBox;
    this.gridBox = gridBox;
    this.followB = button("follow", "Follow: off", "Follow mode (F)", () => a.follow());
    const vol = el("label", "volume");
    vol.title = "Volume";
    this.volume = noFocus(el("input"));
    this.volume.type = "range";
    this.volume.min = "0";
    this.volume.max = "100";
    this.volume.step = "1";
    this.volume.addEventListener("input", () => a.volume(Number(this.volume.value) / 100));
    this.volumeText = el("span", "volume-text");
    vol.append(this.volume, this.volumeText);
    this.output = el("span", "output");
    this.el.append(
      this.startB, this.playB, this.stopB, this.position, this.bar, this.tempo,
      el("span", "spacer"), normalisedLabel, gridLabel, this.followB, vol, this.output,
    );
  }

  update(s: TransportState): void {
    this.startB.disabled = this.playB.disabled = this.stopB.disabled = !s.canPlay;
    setText(this.playB, s.playing ? "⏸" : "▶");
    setText(this.position, s.position);
    setText(this.bar, s.bar ? `bar ${s.bar}` : "");
    setText(this.tempo, s.tempo);
    if (this.normalisedBox.checked !== s.normalised) this.normalisedBox.checked = s.normalised;
    if (this.gridBox.checked !== s.grid) this.gridBox.checked = s.grid;
    setText(this.followB, `Follow: ${s.follow}`);
    const v = String(Math.round(s.volume * 100));
    if (this.volume.value !== v) this.volume.value = v;
    setText(this.volumeText, `${v}%`);
    setText(this.output, s.output);
  }

  /** Only the position, bar and tempo: what changes while playing. */
  position3(position: string, bar: string, tempo: string): void {
    setText(this.position, position);
    setText(this.bar, bar ? `bar ${bar}` : "");
    setText(this.tempo, tempo);
  }
}
