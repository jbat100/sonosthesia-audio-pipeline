// Pairing an audio file and an XAS file (data.md, section 1), as pure
// code: the host says which files were handed over and which lie beside
// a file (window.md, section 9).

export const AUDIO_EXTENSIONS = [".wav", ".flac", ".mp3", ".ogg", ".aif", ".aiff", ".m4a"];
export const XAS_EXTENSION = ".xas";

export class PairingError extends Error {
  override name = "PairingError";
}

export interface Named {
  /** The file's name, without folders. */
  name: string;
}

export interface Pair<T extends Named> {
  audio: T | null;
  xas: T | null;
  /** Why a side is missing, or "". */
  note: string;
}

/** The extension as Python's Path.suffix gives it, in lower case. */
export function suffix(name: string): string {
  const dot = name.lastIndexOf(".");
  return dot > 0 && dot < name.length - 1 ? name.slice(dot).toLowerCase() : "";
}

/** The name without its extension. */
export function stem(name: string): string {
  const s = suffix(name);
  return s ? name.slice(0, name.length - s.length) : name;
}

export const isXas = (name: string) => suffix(name) === XAS_EXTENSION;
export const isAudio = (name: string) => AUDIO_EXTENSIONS.includes(suffix(name));

/**
 * Sorts one or two files into audio and XAS by their extension. `missing`
 * gives the path of a file that does not exist (desktop only).
 */
export function classify<T extends Named>(files: T[], missing?: (f: T) => string | null): Pair<T> {
  if (files.length > 2) throw new PairingError("give an audio file, an XAS file, or one of each");
  const pair: Pair<T> = { audio: null, xas: null, note: "" };
  for (const f of files) {
    if (isXas(f.name)) {
      if (pair.xas) throw new PairingError("two XAS files given; the viewer shows one");
      pair.xas = f;
    } else if (isAudio(f.name)) {
      if (pair.audio) throw new PairingError("two audio files given; the viewer plays one");
      pair.audio = f;
    } else {
      throw new PairingError(`${f.name}: neither an XAS file nor a known audio format`);
    }
  }
  for (const f of files) {
    const path = missing?.(f);
    if (path) throw new PairingError(`not found: ${path}`);
  }
  return pair;
}

/** The last path component of a name written by any system. */
export function baseName(path: string): string {
  const parts = path.split(/[\\/]/);
  return parts[parts.length - 1];
}

export interface Lookup<T extends Named> {
  /** The file of that name beside `of` (in its folder, or among what was
   * handed over with it), or null. */
  beside(of: T, name: string): T | null;
  /** `source.file` of an XAS file's descriptor; null when it has none or
   * cannot be read (the load reports the reader's error). */
  sourceFile(xas: T): Promise<string | null>;
}

/** The pair to load for the files given (data.md, section 1). */
export async function resolvePair<T extends Named>(
  files: T[], lookup: Lookup<T>, missing?: (f: T) => string | null,
): Promise<Pair<T>> {
  const pair = classify(files, missing);
  if (pair.audio && !pair.xas) {
    const wanted = stem(pair.audio.name) + XAS_EXTENSION;
    pair.xas = lookup.beside(pair.audio, wanted);
    if (!pair.xas) pair.note = `No ${wanted} beside the audio. Open the XAS file of this track.`;
  } else if (pair.xas && !pair.audio) {
    let named: string | null;
    try {
      named = await lookup.sourceFile(pair.xas);
    } catch {
      named = null;
    }
    if (named) pair.audio = lookup.beside(pair.xas, baseName(named));
    for (const extension of AUDIO_EXTENSIONS) {
      if (pair.audio) break;
      pair.audio = lookup.beside(pair.xas, stem(pair.xas.name) + extension);
    }
    if (!pair.audio) {
      pair.note = `The audio ${named || "of this file"} is not beside the XAS file. Open it to hear the track and see its waveform.`;
    }
  }
  return pair;
}

/**
 * One file given while the track on view lacks that kind completes the
 * track: the pair is the new file with the one already shown. Returns that
 * pair, or null when the open replaces the track.
 */
export function completes<T extends Named>(given: Pair<T>, onView: { audio: T | null; xas: T | null }): Pair<T> | null {
  if (given.audio && !given.xas && !onView.audio && onView.xas) return { audio: given.audio, xas: onView.xas, note: "" };
  if (given.xas && !given.audio && !onView.xas && onView.audio) return { audio: onView.audio, xas: given.xas, note: "" };
  return null;
}
