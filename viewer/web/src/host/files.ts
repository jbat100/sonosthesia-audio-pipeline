// The browser host's files (PLAN.md, section 4.6; data.md, section 1;
// window.md, section 9). A file comes as a handle where the browser gives
// one (it can then be read again and watched), else as a `File`, read once.
// "Beside" means among the files handed over together, or in the folder
// granted.

import { isAudio, isXas, stem, type Lookup } from "../model/pairing";
import type { Stamp } from "../model/reload";

/** A file handed over: its `File` as first read, and its handle where there is one. */
export interface Source {
  name: string;
  file: File;
  handle: FileSystemFileHandle | null;
}

export function sourceOf(file: File, handle: FileSystemFileHandle | null = null): Source {
  return { name: file.name, file, handle };
}

export async function sourceOfHandle(handle: FileSystemFileHandle): Promise<Source> {
  return { name: handle.name, file: await handle.getFile(), handle };
}

/** The file as it is now: read again through its handle, or the `File` handed over. */
export async function current(s: Source): Promise<File> {
  if (!s.handle) return s.file;
  s.file = await s.handle.getFile();
  return s.file;
}

export function stampOf(file: File): Stamp {
  return { modified: file.lastModified, size: file.size };
}

/** `source.file` of an XAS file, from its header and descriptor alone; null when it cannot be read. */
export async function sourceFileOf(file: Blob): Promise<string | null> {
  try {
    const head = new DataView(await file.slice(0, 64).arrayBuffer());
    if (head.byteLength < 64 || head.getUint32(0, true) !== 0x32534158) return null; // "XAS2"
    const offset = head.getUint32(24, true);
    const size = head.getUint32(28, true);
    if (offset + size > file.size) return null;
    const text = await file.slice(offset, offset + size).text();
    const source = (JSON.parse(text) as { source?: { file?: unknown } }).source;
    return source && typeof source.file === "string" && source.file ? source.file : null;
  } catch {
    return null;
  }
}

/** The lookup over the files handed over with the one given, and those beside it in a folder. */
export function lookupAmong(sources: Source[], beside: Source[] = []): Lookup<Source> {
  return {
    beside: (_of, name) => sources.find((f) => f.name === name) ?? beside.find((f) => f.name === name) ?? null,
    sourceFile: (xas) => sourceFileOf(xas.file),
  };
}

// ------------------------------------------------------------------ folders

/** A file found in a folder: its path below the folder, folders separated by "/". */
export interface FolderFile {
  path: string;
  source: Source;
}

/** How deep a folder is looked into, and how many files at most. */
export const FOLDER_DEPTH = 3;
export const FOLDER_FILES = 5000;

/** The XAS and audio files of a folder and its folders, to FOLDER_DEPTH. */
export async function listFolder(dir: FileSystemDirectoryHandle): Promise<FolderFile[]> {
  const out: FolderFile[] = [];
  const walk = async (d: FileSystemDirectoryHandle, prefix: string, depth: number): Promise<void> => {
    const subs: [string, FileSystemDirectoryHandle][] = [];
    for await (const h of d.values()) {
      if (out.length >= FOLDER_FILES) return;
      if (h.kind === "directory") subs.push([h.name, h as FileSystemDirectoryHandle]);
      else if (isXas(h.name) || isAudio(h.name)) {
        try {
          out.push({ path: prefix + h.name, source: await sourceOfHandle(h as FileSystemFileHandle) });
        } catch {
          // a file that cannot be read is left out
        }
      }
    }
    if (depth >= FOLDER_DEPTH) return;
    subs.sort((a, b) => a[0].localeCompare(b[0]));
    for (const [name, sub] of subs) await walk(sub, `${prefix}${name}/`, depth + 1);
  };
  await walk(dir, "", 1);
  return out;
}

/** The folder part of a path below a folder: "" or "a/b/". */
export function folderOf(path: string): string {
  const i = path.lastIndexOf("/");
  return i < 0 ? "" : path.slice(0, i + 1);
}

/** A track of a folder: the files of one stem in one folder. */
export interface FolderTrack {
  /** Its folder and stem, as shown: "Jonquilla/ES_jonquilla". */
  label: string;
  xas: FolderFile | null;
  audio: FolderFile[];
}

/** The tracks of a folder's files, sorted by label: XAS files and audio files grouped by folder and stem. */
export function tracksOf(files: FolderFile[]): FolderTrack[] {
  const byKey = new Map<string, FolderTrack>();
  for (const f of files) {
    const label = folderOf(f.path) + stem(f.source.name);
    let t = byKey.get(label);
    if (!t) byKey.set(label, (t = { label, xas: null, audio: [] }));
    if (isXas(f.source.name)) t.xas = f;
    else t.audio.push(f);
  }
  return [...byKey.values()].sort((a, b) => a.label.localeCompare(b.label));
}

/** The files of a folder beside the one at `path`: those in the same folder. */
export function besidePath(files: FolderFile[], path: string): Source[] {
  const folder = folderOf(path);
  return files.filter((f) => folderOf(f.path) === folder).map((f) => f.source);
}

/** The file to open for a track: its XAS file, which finds its audio, else its first audio file. */
export function openerOf(t: FolderTrack): FolderFile {
  return t.xas ?? t.audio[0];
}
