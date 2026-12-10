// W6: the files of a folder as tracks, and pairing in a track's own folder
// (data.md, section 1; window.md, section 9).
import { describe, expect, it } from "vitest";
import { besidePath, folderOf, lookupAmong, openerOf, sourceOf, tracksOf, type FolderFile } from "../../src/host/files";
import { resolvePair } from "../../src/model/pairing";

const at = (path: string): FolderFile => ({ path, source: sourceOf(new File([], path.slice(path.lastIndexOf("/") + 1))) });

const FOLDER = [
  at("a.xas"),
  at("Jonquilla/ES_jonquilla.mp3"),
  at("Jonquilla/ES_jonquilla.xas"),
  at("Anubis/Anubis.xas"),
  at("Anubis/Anubis.wav"),
  at("Anubis/Anubis.mp3"),
  at("Anubis/old/Anubis.xas"),
  at("b.MP3"),
];

describe("a folder's tracks", () => {
  it("are its files grouped by folder and stem, sorted", () => {
    const tracks = tracksOf(FOLDER);
    expect(tracks.map((t) => t.label)).toEqual(["a", "Anubis/Anubis", "Anubis/old/Anubis", "b", "Jonquilla/ES_jonquilla"]);
    const anubis = tracks[1];
    expect(anubis.xas?.path).toBe("Anubis/Anubis.xas");
    expect(anubis.audio.map((f) => f.path)).toEqual(["Anubis/Anubis.wav", "Anubis/Anubis.mp3"]);
    expect(openerOf(anubis).path).toBe("Anubis/Anubis.xas");
    expect(openerOf(tracks[3]).path).toBe("b.MP3");
  });

  it("folders of paths", () => {
    expect(folderOf("a.xas")).toBe("");
    expect(folderOf("x/y/a.xas")).toBe("x/y/");
  });

  it("a track's other side is looked for in its own folder only", async () => {
    const opener = openerOf(tracksOf(FOLDER).find((t) => t.label === "Anubis/old/Anubis")!);
    const beside = besidePath(FOLDER, opener.path);
    expect(beside.map((s) => s.name)).toEqual(["Anubis.xas"]);
    const pair = await resolvePair([opener.source], lookupAmong([opener.source], beside));
    expect(pair.audio).toBeNull();
    expect(pair.note).toMatch(/^The audio of this file is not beside the XAS file\./);

    const top = openerOf(tracksOf(FOLDER).find((t) => t.label === "Anubis/Anubis")!);
    const paired = await resolvePair([top.source], lookupAmong([top.source], besidePath(FOLDER, top.path)));
    // no descriptor to read: the first audio extension of data.md, section 1, that is there
    expect(paired.audio?.name).toBe("Anubis.wav");
  });

  it("the files handed over come before the folder's", async () => {
    const given = [sourceOf(new File([], "t.mp3"))];
    const folder = [sourceOf(new File([], "t.xas")), sourceOf(new File([], "t.mp3"))];
    const pair = await resolvePair(given, lookupAmong(given, folder));
    expect(pair.audio).toBe(given[0]);
    expect(pair.xas).toBe(folder[0]);
  });
});
