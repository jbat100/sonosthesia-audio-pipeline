// What the browser offers for files (PLAN.md, section 4.6): the pickers of
// the File System Access API in Chrome and Edge, handles from a drop, and a
// folder remembered in IndexedDB. Elsewhere, files come as `File` objects
// from the file input or a drop, and a folder dropped is read through the
// older entries API.

import { AUDIO_EXTENSIONS, isAudio, isXas, XAS_EXTENSION } from "../model/pairing";
import { FOLDER_DEPTH, FOLDER_FILES, sourceOf, sourceOfHandle, type FolderFile, type Source } from "./files";

interface PickerOptions {
  multiple?: boolean;
  types?: { description: string; accept: Record<string, string[]> }[];
  excludeAcceptAllOption?: boolean;
  id?: string;
  startIn?: FileSystemHandle;
  mode?: "read" | "readwrite";
}

interface Pickers {
  showOpenFilePicker?: (o?: PickerOptions) => Promise<FileSystemFileHandle[]>;
  showDirectoryPicker?: (o?: PickerOptions) => Promise<FileSystemDirectoryHandle>;
}

interface Permissions {
  queryPermission?: (o: { mode: "read" }) => Promise<PermissionState>;
  requestPermission?: (o: { mode: "read" }) => Promise<PermissionState>;
}

const pickers = () => window as unknown as Pickers;

/** Whether files can be opened as handles, to be read again and watched. */
export const canPickFiles = () => typeof pickers().showOpenFilePicker === "function";
/** Whether a folder can be granted. */
export const canPickFolder = () => typeof pickers().showDirectoryPicker === "function";

const isAbort = (e: unknown) => e instanceof DOMException && e.name === "AbortError";

/** One or two files from the picker, as handles; null when the user cancels. */
export async function pickFiles(startIn?: FileSystemHandle): Promise<Source[] | null> {
  try {
    const handles = await pickers().showOpenFilePicker!({
      multiple: true,
      id: "track",
      ...(startIn ? { startIn } : {}),
      types: [{ description: "XAS and audio files", accept: { "application/octet-stream": [XAS_EXTENSION, ...AUDIO_EXTENSIONS] } }],
    });
    return await Promise.all(handles.map(sourceOfHandle));
  } catch (e) {
    if (isAbort(e)) return null;
    throw e;
  }
}

/** A folder granted for reading; null when the user cancels. */
export async function pickFolder(): Promise<FileSystemDirectoryHandle | null> {
  try {
    return await pickers().showDirectoryPicker!({ id: "folder", mode: "read" });
  } catch (e) {
    if (isAbort(e)) return null;
    throw e;
  }
}

/**
 * Whether a handle may be read, asking the user when `ask` (on a gesture).
 * A handle with no permission API (the origin's private files) may always be.
 */
export async function mayRead(h: FileSystemHandle, ask: boolean): Promise<boolean> {
  const p = h as unknown as Permissions;
  if (typeof p.queryPermission !== "function") return true;
  if ((await p.queryPermission({ mode: "read" })) === "granted") return true;
  if (!ask || typeof p.requestPermission !== "function") return false;
  return (await p.requestPermission({ mode: "read" })) === "granted";
}

/** The path of a handle below a folder, "/"-separated, or null when it is not in it. */
export async function pathIn(dir: FileSystemDirectoryHandle, h: FileSystemHandle): Promise<string | null> {
  try {
    const parts = await dir.resolve(h);
    return parts ? parts.join("/") : null;
  } catch {
    return null;
  }
}

// --------------------------------------------------------------------- drop

/** What a drop handed over: files, or one folder. */
export type Dropped =
  | { kind: "files"; sources: Source[] }
  | { kind: "folder"; name: string; handle: FileSystemDirectoryHandle | null; files: FolderFile[] }
  | { kind: "none" };

interface HandleItem {
  getAsFileSystemHandle?: () => Promise<FileSystemHandle | null>;
}

/**
 * Reads a drop. Must be called within the drop event: the items are read
 * at once, before the event returns, as the browser requires.
 */
export function readDrop(dt: DataTransfer, listFolder: (dir: FileSystemDirectoryHandle) => Promise<FolderFile[]>): Promise<Dropped> {
  const items = Array.from(dt.items).filter((i) => i.kind === "file");
  const handles = items.map((i) => {
    const get = (i as unknown as HandleItem).getAsFileSystemHandle;
    return typeof get === "function" ? get.call(i).catch(() => null) : Promise.resolve(null);
  });
  const entries = items.map((i) => (typeof i.webkitGetAsEntry === "function" ? i.webkitGetAsEntry() : null));
  const files = items.map((i) => i.getAsFile());
  return (async (): Promise<Dropped> => {
    const hs = await Promise.all(handles);
    // a folder, through its handle where there is one
    const dirAt = hs.findIndex((h) => h?.kind === "directory");
    if (dirAt >= 0) {
      const dir = hs[dirAt] as FileSystemDirectoryHandle;
      return { kind: "folder", name: dir.name, handle: dir, files: await listFolder(dir) };
    }
    const entryAt = entries.findIndex((e) => e?.isDirectory);
    if (entryAt >= 0) {
      const dir = entries[entryAt] as FileSystemDirectoryEntry;
      return { kind: "folder", name: dir.name, handle: null, files: await listEntries(dir) };
    }
    const sources: Source[] = [];
    for (let k = 0; k < items.length; k++) {
      const h = hs[k];
      const f = files[k];
      if (h?.kind === "file") sources.push(await sourceOfHandle(h as FileSystemFileHandle));
      else if (f) sources.push(sourceOf(f));
    }
    return sources.length ? { kind: "files", sources } : { kind: "none" };
  })();
}

/** The XAS and audio files of a folder dropped where there are no handles (Firefox), to the same depth. */
async function listEntries(dir: FileSystemDirectoryEntry): Promise<FolderFile[]> {
  const out: FolderFile[] = [];
  const readAll = (d: FileSystemDirectoryEntry) =>
    new Promise<FileSystemEntry[]>((resolve) => {
      const reader = d.createReader();
      const all: FileSystemEntry[] = [];
      const next = () =>
        reader.readEntries(
          (batch) => {
            if (!batch.length) resolve(all);
            else {
              all.push(...batch);
              next();
            }
          },
          () => resolve(all),
        );
      next();
    });
  const fileOf = (e: FileSystemFileEntry) => new Promise<File | null>((resolve) => e.file(resolve, () => resolve(null)));
  const walk = async (d: FileSystemDirectoryEntry, prefix: string, depth: number): Promise<void> => {
    const entries = await readAll(d);
    const subs: FileSystemDirectoryEntry[] = [];
    for (const e of entries) {
      if (out.length >= FOLDER_FILES) return;
      if (e.isDirectory) subs.push(e as FileSystemDirectoryEntry);
      else if (isXas(e.name) || isAudio(e.name)) {
        const f = await fileOf(e as FileSystemFileEntry);
        if (f) out.push({ path: prefix + e.name, source: sourceOf(f) });
      }
    }
    if (depth >= FOLDER_DEPTH) return;
    subs.sort((a, b) => a.name.localeCompare(b.name));
    for (const s of subs) await walk(s, `${prefix}${s.name}/`, depth + 1);
  };
  await walk(dir, "", 1);
  return out;
}

// --------------------------------------------------------- remembered folder

const DB = "sonosthesia-xas-viewer";
const STORE = "handles";
const FOLDER_KEY = "folder";

function openDb(): Promise<IDBDatabase> {
  return new Promise((resolve, reject) => {
    const req = indexedDB.open(DB, 1);
    req.onupgradeneeded = () => req.result.createObjectStore(STORE);
    req.onsuccess = () => resolve(req.result);
    req.onerror = () => reject(req.error ?? new Error("IndexedDB"));
  });
}

async function withStore<T>(mode: IDBTransactionMode, f: (s: IDBObjectStore) => IDBRequest<T>): Promise<T> {
  const db = await openDb();
  try {
    return await new Promise<T>((resolve, reject) => {
      const req = f(db.transaction(STORE, mode).objectStore(STORE));
      req.onsuccess = () => resolve(req.result);
      req.onerror = () => reject(req.error ?? new Error("IndexedDB"));
    });
  } finally {
    db.close();
  }
}

/** Remembers the folder granted, for the next visit. */
export async function rememberFolder(dir: FileSystemDirectoryHandle): Promise<void> {
  try {
    await withStore("readwrite", (s) => s.put(dir, FOLDER_KEY));
  } catch {
    // a browser that keeps nothing (a private window) remembers nothing
  }
}

/** The folder granted on an earlier visit, or null. */
export async function recallFolder(): Promise<FileSystemDirectoryHandle | null> {
  try {
    const h = await withStore<unknown>("readonly", (s) => s.get(FOLDER_KEY));
    return h instanceof FileSystemDirectoryHandle ? h : null;
  } catch {
    return null;
  }
}
