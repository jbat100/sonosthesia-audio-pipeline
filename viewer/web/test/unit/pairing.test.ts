import { describe, expect, it } from "vitest";
import { completes, resolvePair, type Lookup, type Named } from "../../src/model/pairing";
import {
  failedText,
  GIVE_UP,
  kept,
  Reloader,
  whatToReload,
  type Stamp,
} from "../../src/model/reload";
import { readXas } from "../../src/xas/reader";
import { fixtureBytes } from "./fixtures";

interface F extends Named {
  folder: string;
}

/** Folders of names, as a host would hand them over. */
function host(folders: Record<string, string[]>, sources: Record<string, string | null> = {}): Lookup<F> & { file(path: string): F } {
  return {
    file(path) {
      const [folder, name] = path.split("/");
      return { folder, name };
    },
    beside(of, name) {
      return folders[of.folder]?.includes(name) ? { folder: of.folder, name } : null;
    },
    async sourceFile(xas) {
      const s = sources[`${xas.folder}/${xas.name}`];
      if (s === undefined) throw new Error("unreadable");
      return s;
    },
  };
}

describe("C11 pairing", () => {
  const drumsSource = (readXas(fixtureBytes("track/drums.xas")).descriptor.source?.file ?? null) as string | null;
  const track = host({ track: ["drums.mp3", "drums.xas", "track.expected.json"] }, { "track/drums.xas": drumsSource });

  it("refuses with the messages of data.md, section 1", async () => {
    const f = track.file.bind(track);
    await expect(resolvePair([f("a/x.xas"), f("a/y.wav"), f("a/z.mp3")], track)).rejects.toThrow(
      "give an audio file, an XAS file, or one of each",
    );
    await expect(resolvePair([f("a/x.xas"), f("a/y.XAS")], track)).rejects.toThrow("two XAS files given; the viewer shows one");
    await expect(resolvePair([f("a/x.wav"), f("a/y.mp3")], track)).rejects.toThrow("two audio files given; the viewer plays one");
    await expect(resolvePair([f("a/notes.txt")], track)).rejects.toThrow("notes.txt: neither an XAS file nor a known audio format");
    await expect(resolvePair([f("a/x.wav")], track, (g) => `/music/${g.name}`)).rejects.toThrow("not found: /music/x.wav");
  });

  it("finds drums.xas from drums.mp3 and the reverse", async () => {
    const f = track.file.bind(track);
    expect(await resolvePair([f("track/drums.mp3")], track)).toEqual({
      audio: f("track/drums.mp3"), xas: f("track/drums.xas"), note: "",
    });
    expect(await resolvePair([f("track/drums.xas")], track)).toEqual({
      audio: f("track/drums.mp3"), xas: f("track/drums.xas"), note: "",
    });
  });

  it("finds the audio by the name of the XAS file without source.file", async () => {
    const h = host({ d: ["Song.xas", "Song.flac", "Song.ogg"] }, { "d/Song.xas": null });
    expect((await resolvePair([h.file("d/Song.xas")], h)).audio).toEqual(h.file("d/Song.flac"));
    const unreadable = host({ d: ["Song.xas", "Song.wav"] });
    expect((await resolvePair([unreadable.file("d/Song.xas")], unreadable)).audio).toEqual(unreadable.file("d/Song.wav"));
    const renamed = host({ d: ["Song.xas", "Song.mp3"] }, { "d/Song.xas": "C:\\music\\Original.wav" });
    expect((await resolvePair([renamed.file("d/Song.xas")], renamed)).audio).toEqual(renamed.file("d/Song.mp3"));
  });

  it("gives the two notes", async () => {
    const h = host({ d: ["Song.wav", "Other.xas"] }, { "d/Other.xas": "/x/Other Song.wav" });
    expect((await resolvePair([h.file("d/Song.wav")], h)).note).toBe(
      "No Song.xas beside the audio. Open the XAS file of this track.",
    );
    expect((await resolvePair([h.file("d/Other.xas")], h)).note).toBe(
      "The audio /x/Other Song.wav is not beside the XAS file. Open it to hear the track and see its waveform.",
    );
    const none = host({ d: ["Lone.xas"] }, { "d/Lone.xas": null });
    expect((await resolvePair([none.file("d/Lone.xas")], none)).note).toBe(
      "The audio of this file is not beside the XAS file. Open it to hear the track and see its waveform.",
    );
  });

  it("completes the track on view with a single file", async () => {
    const h = host({ d: ["Song.wav"], e: ["Song.xas"] }, { "e/Song.xas": null });
    const xasAlone = { audio: null, xas: h.file("e/Song.xas") };
    const given = await resolvePair([h.file("d/Song.wav")], h);
    expect(completes(given, xasAlone)).toEqual({ audio: h.file("d/Song.wav"), xas: h.file("e/Song.xas"), note: "" });
    const audioAlone = { audio: h.file("d/Song.wav"), xas: null };
    const xasGiven = await resolvePair([h.file("e/Song.xas")], h);
    expect(completes(xasGiven, audioAlone)).toEqual({ audio: h.file("d/Song.wav"), xas: h.file("e/Song.xas"), note: "" });
    expect(completes(given, { audio: h.file("d/Song.wav"), xas: h.file("e/Song.xas") })).toBeNull();
    expect(completes(given, { audio: null, xas: null })).toBeNull();
  });
});

describe("C12 reload", () => {
  function setup(results: (() => string)[]) {
    let now = 100;
    let calls = 0;
    const tries: number[] = [];
    const r = new Reloader<string>(
      { modified: 1, size: 10 },
      async () => {
        tries.push(now - 100);
        const make = results[Math.min(calls++, results.length - 1)];
        return { data: make(), stamp: { modified: 2, size: 12 } };
      },
      () => now,
    );
    return { r, tries, advance: (s: number) => (now += s) };
  }
  const refuse = (m: string) => () => {
    throw new Error(m);
  };
  const stamp: Stamp = { modified: 2, size: 12 };

  it("ignores a stamp that has not changed", async () => {
    const { r } = setup([() => "x"]);
    expect(r.changed({ modified: 1, size: 10 })).toBe(false);
    expect((await r.poll()).state).toBe("idle");
  });

  it("does not try before 0.3 s", async () => {
    const { r, tries, advance } = setup([() => "new"]);
    expect(r.changed(stamp)).toBe(true);
    advance(0.29);
    expect((await r.poll()).state).toBe("wait");
    expect(tries).toEqual([]);
    advance(0.01);
    expect(await r.poll()).toEqual({ state: "loaded", data: "new" });
    expect(r.changed(stamp)).toBe(false);
  });

  it("tries a refused file again every 0.25 s and gives up at 10 s", async () => {
    const { r, tries, advance } = setup([refuse("XAS file is not finalized")]);
    r.changed(stamp);
    let result = await r.poll();
    for (let i = 0; i < 2000 && result.state === "wait"; i++) {
      advance(0.01);
      result = await r.poll();
    }
    expect(result).toEqual({ state: "failed", error: "XAS file is not finalized" });
    expect(tries[0]).toBeCloseTo(0.3, 6);
    for (let i = 1; i < tries.length - 1; i++) expect(tries[i] - tries[i - 1]).toBeCloseTo(0.25, 1);
    expect(tries.at(-1)!).toBeGreaterThanOrEqual(GIVE_UP);
    expect(tries.at(-1)!).toBeLessThan(GIVE_UP + 0.25 + 0.011);
    expect(failedText("XAS file is not finalized")).toBe(
      "The file changed and could not be read again: XAS file is not finalized",
    );
    expect((await r.poll()).state).toBe("idle");
  });

  it("loads a file the reader accepts after refusing it", async () => {
    const { r, advance } = setup([refuse("XAS file is not finalized"), () => "done"]);
    r.changed(stamp);
    advance(0.3);
    expect((await r.poll()).state).toBe("wait");
    advance(0.2);
    expect((await r.poll()).state).toBe("wait");
    advance(0.05);
    expect(await r.poll()).toEqual({ state: "loaded", data: "done" });
  });

  it("replaces only the XAS side when source.sha256 is unchanged", () => {
    expect(whatToReload("abc", "abc")).toBe("xas");
    expect(whatToReload("abc", "abd")).toBe("everything");
    expect(whatToReload(undefined, undefined)).toBe("everything");
    expect(whatToReload("", "")).toBe("everything");
    expect(kept("xas")).toEqual({
      audio: true, waveform: true, spectrogram: true, range: true, playhead: true, page: true,
      stems: true, heights: true, ticks: true, selection: false, playing: true,
    });
    expect(kept("everything")).toEqual({
      audio: false, waveform: false, spectrogram: false, range: true, playhead: true, page: true,
      stems: false, heights: false, ticks: false, selection: false, playing: false,
    });
    expect(kept("by hand").ticks).toBe(true);
  });
});
