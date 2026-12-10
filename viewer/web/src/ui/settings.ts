// Settings kept between runs (window.md, section 8): one JSON value in the
// browser's local storage. A value of the wrong type is replaced by its
// default, so that a setting written by another version cannot break a run.

import { FOLLOW_MODES, type FollowMode } from "../model/follow";
import { PAGE_LIST, SIDE_PANEL } from "./layout";

export interface Settings {
  /** 0 to 1. */
  volume: number;
  latencyMs: number;
  /** The output device's id, "" for the default. */
  device: string;
  follow: FollowMode;
  normalised: boolean;
  grid: boolean;
  notesOverSpectrogram: boolean;
  /** Widths and heights of the parts, in logical pixels. */
  pageList: number;
  side: number;
  summary: number;
  tree: number;
}

export const DEFAULTS: Settings = {
  volume: 1,
  latencyMs: 0,
  device: "",
  follow: "off",
  normalised: false,
  grid: false,
  notesOverSpectrogram: true,
  pageList: PAGE_LIST,
  side: SIDE_PANEL,
  summary: 240,
  tree: 260,
};

export const STORAGE_KEY = "sonosthesia-xas-viewer.settings";

/** Settings from their JSON text (null when there is none). */
export function parseSettings(text: string | null): Settings {
  const out: Settings = { ...DEFAULTS };
  if (!text) return out;
  let v: unknown;
  try {
    v = JSON.parse(text);
  } catch {
    return out;
  }
  if (!v || typeof v !== "object") return out;
  const o = v as Record<string, unknown>;
  const num = (k: keyof Settings, lo: number, hi: number) => {
    const x = o[k];
    if (typeof x === "number" && Number.isFinite(x)) (out[k] as number) = Math.min(Math.max(x, lo), hi);
  };
  const bool = (k: keyof Settings) => {
    if (typeof o[k] === "boolean") (out[k] as boolean) = o[k];
  };
  num("volume", 0, 1);
  num("latencyMs", -1000, 1000);
  if (typeof o.device === "string") out.device = o.device;
  if (typeof o.follow === "string" && (FOLLOW_MODES as readonly string[]).includes(o.follow)) out.follow = o.follow as FollowMode;
  bool("normalised");
  bool("grid");
  bool("notesOverSpectrogram");
  num("pageList", 60, 600);
  num("side", 120, 900);
  num("summary", 60, 2000);
  num("tree", 120, 900);
  return out;
}

export function loadSettings(storage: Pick<Storage, "getItem"> | null): Settings {
  try {
    return parseSettings(storage?.getItem(STORAGE_KEY) ?? null);
  } catch {
    return { ...DEFAULTS };
  }
}

export function saveSettings(storage: Pick<Storage, "setItem"> | null, s: Settings): void {
  try {
    storage?.setItem(STORAGE_KEY, JSON.stringify(s));
  } catch {
    // storage full or refused: settings are then kept for this run only
  }
}
