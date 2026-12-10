// The page table resolved against a file (pages.md).

import table from "../../../spec/pages.json";
import { MIX, usedLabels, type Signal, type XasModel } from "./signals";

export type Renderer =
  | "curve" | "step" | "wrap" | "position" | "heatmap" | "trajectory"
  | "markers" | "pianoroll" | "bands" | "text" | "gates"
  | "waveform" | "spectrogram";

export type LaneKind = "pitch" | "rows" | "heat" | "wave" | "value";

export type Options = Record<string, unknown>;

export interface LayerSpec {
  pattern: string;
  renderer?: Renderer;
  options?: Options;
}

export interface LaneSpec {
  title: string;
  height?: number;
  layers: LayerSpec[];
  options?: Options;
  eachStem?: boolean;
  split?: boolean;
}

export interface PageSpec {
  name: string;
  perStem?: boolean;
  lanes: LaneSpec[];
}

export interface PageTable {
  version: number;
  pages: PageSpec[];
}

export const PAGE_TABLE = table as PageTable;

export interface Layer {
  renderer: Renderer;
  /** null for the waveform and the spectrogram. */
  signal: string | null;
  options: Options;
}

export interface Lane {
  key: string;
  title: string;
  layers: Layer[];
  height: number;
  options: Options;
  kind: LaneKind;
}

export interface Page {
  name: string;
  lanes: Lane[];
  /** The stems offered by a per-stem page. */
  stems: string[];
  /** The stem in hand, "" on a page that is not per stem. */
  stem: string;
  /** The overview shows the summary. */
  summary: boolean;
  /** "All" shows the tree of streams. */
  tree: boolean;
  /** A layer has the option `toggle`: "Spectrogram under the notes". */
  notes: boolean;
}

/** What the user chose, kept over a reload. */
export interface ViewState {
  page: string;
  /** Page name to the stem chosen on it. */
  stems: Record<string, string>;
  /** Streams ticked on the "All" page. */
  ticked: string[];
  /** Lane key to the attribute that sets the height of its markers. */
  heights: Record<string, string>;
}

export function freshState(): ViewState {
  return { page: OVERVIEW, stems: {}, ticked: [], heights: {} };
}

export const OVERVIEW = "Overview";
export const BAKED = "Baked";
export const ALL = "All";
export const ROW_RENDERERS: readonly Renderer[] = ["markers", "bands", "text", "gates"];

/** The renderer by rule (pages.md, section 2). */
export function rendererFor(s: Signal): Renderer {
  if (s.kind === "continuous") {
    if (s.dimension > 3) return "heatmap";
    if (s.dimension > 1) return "trajectory";
    if (s.monotonic) return "position";
    if (s.interpolation === "step") return "step";
    if (s.interpolation === "wrap") return "wrap";
    return "curve";
  }
  const entry = s.events!.descriptor;
  const labels = entry.labels ?? [];
  if (s.kind === "segment") {
    const count = s.count;
    const used = labels.length ? usedLabels(s.events!) : 0;
    let chars = 0;
    for (const l of labels) chars += [...l].length;
    if (used >= 8 && 2 * used >= count && chars >= 4 * labels.length) return "text";
    return "bands";
  }
  if ((entry.attributes ?? []).includes("pitch") && labels.length === 0) return "pianoroll";
  return "markers";
}

/** The kind of a lane, which sets its vertical axis (drawing.md, section 3). */
export function laneKind(layers: Layer[]): LaneKind {
  const r = layers.map((l) => l.renderer);
  if (r.includes("spectrogram") || r.includes("pianoroll") || layers.some((l) => l.options.on_pitch)) return "pitch";
  if (r.some((x) => ROW_RENDERERS.includes(x))) return "rows";
  if (r.includes("heatmap")) return "heat";
  if (r.length && r.every((x) => x === "waveform")) return "wave";
  return "value";
}

/** A shell pattern as fnmatchcase reads it: `*` matches full stops too. */
export function globToRegExp(pattern: string): RegExp {
  let out = "";
  for (let i = 0; i < pattern.length; i++) {
    const c = pattern[i];
    if (c === "*") out += "[\\s\\S]*";
    else if (c === "?") out += "[\\s\\S]";
    else if (c === "[") {
      let j = i + 1;
      if (pattern[j] === "!") j++;
      if (pattern[j] === "]") j++;
      while (j < pattern.length && pattern[j] !== "]") j++;
      if (j >= pattern.length) {
        out += "\\[";
        continue;
      }
      let body = pattern.slice(i + 1, j).replace(/\\/g, "\\\\");
      i = j;
      if (body.startsWith("!")) body = "^" + body.slice(1);
      else if (body.startsWith("^")) body = "\\" + body;
      out += `[${body}]`;
    } else out += c.replace(/[.*+?^${}()|[\]\\/]/g, "\\$&");
  }
  return new RegExp(`^${out}$`);
}

function match(pattern: string, stem: string, names: string[]): string[] {
  const wanted = pattern.replaceAll("<stem>", stem);
  if (/[*?[]/.test(wanted)) {
    const re = globToRegExp(wanted);
    return names.filter((n) => re.test(n));
  }
  return names.includes(wanted) ? [wanted] : [];
}

export type MarkerRow = [name: string, kind: "label" | "channel" | "attribute" | "all", index: number];

/** Python's round(): half to even. */
export function roundHalfEven(x: number): number {
  const r = Math.round(x);
  return Math.abs(x % 1) === 0.5 ? 2 * Math.round(x / 2) : r;
}

/** How the events of a point stream are spread over rows (pages.md, section 5). */
export function markerRows(s: Signal, options: Options): MarkerRow[] {
  const entry = s.events!.descriptor;
  const attributes = entry.attributes ?? [];
  const by = options.rows;
  if (typeof by === "string" && by && attributes.includes(by)) {
    const values = s.events!.attributes[attributes.indexOf(by)];
    const distinct = [...new Set(Array.from(values, (v) => roundHalfEven(v)))].sort((a, b) => b - a);
    const rows = distinct.map((v): MarkerRow => [`${by} ${v}`, "attribute", v]);
    return rows.length ? rows : [[s.name, "all", 0]];
  }
  const labels = entry.labels ?? [];
  const channels = entry.channels ?? [];
  if (labels.length > 1 && labels.length <= 16) return labels.map((n, i): MarkerRow => [n, "label", i]);
  if (channels.length > 1) return channels.map((n, i): MarkerRow => [n, "channel", i]);
  return [[s.name, "all", 0]];
}

function rowHeight(model: XasModel, layers: Layer[]): number {
  let rows = 0;
  for (const layer of layers) {
    const s = layer.signal ? model.get(layer.signal) : undefined;
    if (!s || !ROW_RENDERERS.includes(layer.renderer)) continue;
    if (layer.renderer === "markers") rows += 2 * markerRows(s, layer.options).length;
    else rows += Math.max(1, (s.events?.descriptor.channels ?? []).length);
  }
  return rows === 0 ? 0 : 14 + 22 * rows;
}

function lane(key: string, title: string, layers: Layer[], height: number, options: Options): Lane {
  return { key, title, layers, height, options, kind: laneKind(layers) };
}

const AUDIO = ["@waveform", "@spectrogram"];

function resolveLane(
  spec: LaneSpec, model: XasModel, names: string[], stem: string, key: string, state: ViewState,
): Lane | null {
  const layers: Layer[] = [];
  for (const l of spec.layers) {
    const options = l.options ?? {};
    if (options.mix_only && stem !== MIX) continue;
    if (AUDIO.includes(l.pattern)) {
      layers.push({ renderer: l.pattern.slice(1) as Renderer, signal: null, options: { ...options } });
      continue;
    }
    for (const name of match(l.pattern, stem, names)) {
      const opts: Options = { ...options };
      if (typeof opts.voiced === "string") opts.voiced = opts.voiced.replaceAll("<stem>", stem);
      layers.push({ renderer: l.renderer ?? rendererFor(model.get(name)!), signal: name, options: opts });
    }
  }
  if (!layers.some((l) => l.signal) && !spec.layers.every((l) => AUDIO.includes(l.pattern))) return null;
  const options = spec.options ?? {};
  if (options.choice) {
    const chosen = state.heights[key];
    if (chosen) for (const l of layers) if (l.renderer === "markers") l.options.height = chosen;
  }
  const height = Math.max(spec.height ?? 80, rowHeight(model, layers));
  return lane(key, spec.title.replaceAll("<stem>", stem), layers, height, { ...options });
}

function resolvePage(spec: PageSpec, model: XasModel, names: string[], stem: string, state: ViewState): Lane[] {
  const lanes: Lane[] = [];
  spec.lanes.forEach((ls, i) => {
    if (ls.eachStem) {
      for (const each of model.stems) {
        const l = resolveLane(ls, model, names, each, `${spec.name}/${i}/${each}`, state);
        if (l) lanes.push(l);
      }
    } else if (ls.split) {
      const first = ls.layers[0];
      for (const name of match(first.pattern, stem, names)) {
        const one: LaneSpec = { ...ls, title: name, layers: [{ ...first, pattern: name }] };
        const l = resolveLane(one, model, names, stem, `${spec.name}/${i}/${name}`, state);
        if (l) lanes.push(l);
      }
    } else {
      const l = resolveLane(ls, model, names, stem, `${spec.name}/${i}`, state);
      if (l) lanes.push(l);
    }
  });
  return lanes;
}

const hasSignals = (lanes: Lane[]) => lanes.some((l) => l.layers.some((y) => y.signal));

/** The stream a recipe is made from (pages.md, section 6). */
export function recipeSource(recipe: unknown): string | null {
  if (typeof recipe === "string") return recipe;
  if (recipe && typeof recipe === "object" && !Array.isArray(recipe)) {
    for (const key of ["source", "a", "b"]) {
      const found = recipeSource((recipe as Record<string, unknown>)[key]);
      if (found) return found;
    }
  }
  return null;
}

function bakedPage(model: XasModel): Page {
  const page = emptyPage(BAKED);
  for (const s of model.list) {
    if (s.kind !== "continuous" || !(s.entry as { baked?: unknown }).baked) continue;
    const layers: Layer[] = [];
    const source = model.get(recipeSource((s.entry as { recipe?: unknown }).recipe) ?? "");
    if (source && source.name !== s.name) {
      const r = rendererFor(source);
      if (r !== "heatmap" && r !== "pianoroll") layers.push({ renderer: r, signal: source.name, options: { fit: true, dim: true } });
    }
    layers.push({ renderer: rendererFor(s), signal: s.name, options: { fit: true, strong: true } });
    page.lanes.push(lane(`${BAKED}/${s.name}`, s.name, layers, Math.max(70, rowHeight(model, layers)), {}));
  }
  return page;
}

/** A lane of its own for one signal: a line of the "All" page. */
export function laneFor(model: XasModel, name: string): Lane {
  const r = rendererFor(model.get(name)!);
  const layers: Layer[] = [{ renderer: r, signal: name, options: {} }];
  const height = r === "heatmap" ? 110 : r === "pianoroll" ? 240 : r === "trajectory" ? 100 : 70;
  return lane(`${ALL}/${name}`, name, layers, Math.max(height, rowHeight(model, layers)), {});
}

function emptyPage(name: string): Page {
  return { name, lanes: [], stems: [], stem: "", summary: false, tree: false, notes: false };
}

/**
 * The pages to list for a file, in order. `state` supplies the stem chosen
 * on each per-stem page and the ticks of the "All" page, and is corrected
 * where the file no longer has what was chosen.
 */
export function buildPages(model: XasModel | null, state: ViewState, specs: PageSpec[] = PAGE_TABLE.pages): Page[] {
  if (!model) {
    const only = { ...emptyPage(OVERVIEW), summary: true };
    only.lanes = [
      lane(`${OVERVIEW}/0`, "waveform", [{ renderer: "waveform", signal: null, options: {} }], 90, {}),
      lane(`${OVERVIEW}/1`, "spectrogram", [{ renderer: "spectrogram", signal: null, options: {} }], 260, {}),
    ];
    return [only];
  }
  const names = model.list.map((s) => s.name);
  const pages: Page[] = [];
  for (const spec of specs) {
    const page = { ...emptyPage(spec.name), summary: spec.name === OVERVIEW };
    if (spec.perStem) {
      page.stems = [MIX, ...model.stems].filter((stem) => hasSignals(resolvePage(spec, model, names, stem, state)));
      if (!page.stems.length) continue;
      const chosen = state.stems[spec.name];
      page.stem = chosen && page.stems.includes(chosen) ? chosen : page.stems[0];
      state.stems[spec.name] = page.stem;
    }
    page.lanes = resolvePage(spec, model, names, page.stem || MIX, state);
    page.notes = page.lanes.some((l) => l.layers.some((y) => y.options.toggle));
    if (hasSignals(page.lanes) || spec.name === OVERVIEW) pages.push(page);
  }
  const baked = bakedPage(model);
  if (baked.lanes.length) pages.push(baked);
  const all = { ...emptyPage(ALL), tree: true };
  state.ticked = state.ticked.filter((n) => model.signals.has(n));
  all.lanes = state.ticked.map((n) => laneFor(model, n));
  pages.push(all);
  return pages;
}

/** The tree of the "All" page: [stream, [signal names]]. */
export function streamTree(model: XasModel): [string, string[]][] {
  const groups = new Map<string, string[]>();
  for (const s of model.list) {
    const g = groups.get(s.stream);
    if (g) g.push(s.name);
    else groups.set(s.stream, [s.name]);
  }
  return [...groups];
}

/** The page on view after the pages changed: kept when still listed. */
export function pageOnView(pages: Page[], wanted: string): Page {
  return pages.find((p) => p.name === wanted) ?? pages[0];
}
