"""Stage 4: harmony."""
import importlib.util
import tempfile
import unittest
from pathlib import Path

import numpy as np

import synth
from sonosthesia_audio_pipeline import analysers  # noqa: F401
from sonosthesia_audio_pipeline import config
from sonosthesia_audio_pipeline.__main__ import main
from sonosthesia_audio_pipeline.analysers import harmony
from sonosthesia_audio_pipeline.cache import ArtifactCache
from sonosthesia_audio_pipeline.reader import XasFile
from sonosthesia_audio_pipeline.registry import AnalysisError, Context, run_analysers

HAVE_BEAT_THIS = importlib.util.find_spec("beat_this") is not None


def chroma_of(classes, level=1.0, floor=0.0):
    out = np.full(12, floor)
    out[list(classes)] = level
    return out


def turn_distance(a, b):
    d = np.abs(np.asarray(a) - np.asarray(b)) % 1.0
    return np.minimum(d, 1.0 - d)


class Functions(unittest.TestCase):
    def test_keys(self):
        c_major = chroma_of(harmony.MAJOR_SCALE, 1.0) + chroma_of((0, 4, 7), 1.0)
        a_minor = chroma_of([(9 + s) % 12 for s in (0, 2, 3, 5, 7, 8, 10)], 1.0) + chroma_of((9, 0, 4), 1.0)
        scores = harmony.key_scores(np.array([c_major, a_minor, np.roll(c_major, 7)]))
        self.assertEqual(scores.shape, (3, 24))
        self.assertEqual([harmony.key_name(int(k)) for k in scores.argmax(axis=1)],
                         ["C major", "A minor", "G major"])
        self.assertTrue(np.all(harmony.key_scores(np.zeros((2, 12))) == 0.0))

    def test_key_names(self):
        for text, index in (("D minor", 14), ("F# major", 6), ("Bb minor", 22), ("am", 21), ("C", 0),
                            ("eb major", 3), ("G-minor", 19)):
            self.assertEqual(harmony.parse_key(text), index, text)
            self.assertEqual(harmony.parse_key(harmony.key_name(index)), index)
        for text in ("H minor", "D dorian", "", "D minor key"):
            with self.assertRaises(AnalysisError):
                harmony.parse_key(text)

    def test_viterbi_ignores_blips_and_follows_changes(self):
        scores = np.zeros((40, 3))
        scores[:20, 0] = 1.0
        scores[20:, 2] = 1.0
        scores[7, 1] = 2.0                      # one step in favour of another state
        path = harmony.viterbi(scores, 2.5)
        np.testing.assert_array_equal(path, [0] * 20 + [2] * 20)
        np.testing.assert_array_equal(harmony.viterbi(scores, 0.0)[[6, 7, 8]], [0, 1, 0])
        self.assertEqual(len(harmony.viterbi(np.zeros((0, 3)), 1.0)), 0)

    def test_chords(self):
        units = np.array([chroma_of(synth.chord_notes(name), 1.0, 0.1) for name in ("C", "Am", "F#", "D#m")]
                         + [np.ones(12), np.zeros(12)])
        similarity = harmony.chord_similarity(units)
        best = similarity.argmax(axis=1)
        self.assertEqual([harmony.chord_name(int(c)) for c in best[:5]], ["C", "Am", "F#", "D#m", "N"])
        self.assertTrue(np.all(similarity[5] == 0.0))
        clarity = harmony.clarity_of(similarity)
        self.assertGreater(clarity[:4].min(), 0.9)
        self.assertEqual(clarity[4], 0.0)
        # a root and its fifth alone fit the major and the minor triad alike
        power = harmony.chord_similarity(chroma_of((4, 11))[None, :])[0]
        self.assertAlmostEqual(power[4], power[16])
        self.assertEqual(int(np.argmax(power[:12])), 4)

    def test_diatonic_chords(self):
        names = lambda key: {harmony.chord_name(i) for i in np.flatnonzero(harmony.diatonic(key))}  # noqa: E731
        self.assertEqual(names(0), {"C", "F", "G", "Dm", "Em", "Am"})
        self.assertEqual(names(12 + 9), {"Am", "Dm", "Em", "C", "F", "G", "E"})     # with the raised seventh

    def test_circle_of_fifths(self):
        self.assertEqual(harmony.fifths_of(0, False), 0.0)
        self.assertAlmostEqual(harmony.fifths_of(7, False), 1 / 12)
        self.assertAlmostEqual(harmony.fifths_of(5, False), 11 / 12)
        self.assertEqual(harmony.fifths_of(9, True), 0.0)                 # A minor sits with C major
        self.assertAlmostEqual(harmony.fifths_distance(0.0, 0.5), 1.0)
        self.assertAlmostEqual(harmony.fifths_distance(11 / 12, 1 / 12), 1 / 3)
        angle, strength = harmony.fifths_angle(np.array([chroma_of([7]), chroma_of((0, 4, 7)),
                                                         chroma_of((6, 10, 1)), np.ones(12), np.zeros(12)]))
        self.assertAlmostEqual(float(angle[0]), 1 / 12)
        self.assertAlmostEqual(float(strength[0]), 1.0)
        self.assertAlmostEqual(float(turn_distance(angle[1], angle[2])), 0.5, places=6)
        self.assertLess(turn_distance(angle[1], 1.5 / 12), 0.05)          # between C, G and (further) E
        np.testing.assert_allclose(strength[3:], 0.0, atol=1e-9)

    def test_notes_outside_the_key(self):
        units = np.array([chroma_of((0, 4, 7)), chroma_of((6, 10, 1)), chroma_of((0, 6)), np.zeros(12)])
        outside = harmony.out_of_key(units, np.array([0, 0, 0, 0]))
        np.testing.assert_allclose(outside, [0.0, 1.0, 0.5, 0.0])
        # G sharp belongs to A minor (its raised seventh), not to C major
        np.testing.assert_allclose(harmony.out_of_key(np.array([chroma_of([8])] * 2), np.array([21, 0])),
                                   [0.0, 1.0])

    def test_bass(self):
        pitch = np.array([40.0] * 10 + [45.1] * 10 + [47.0] * 10)
        voiced = np.array([True] * 20 + [False] * 10)
        low = np.zeros((30, 12))
        low[:, 2] = 1.0
        spans = [(0, 10), (10, 20), (20, 30), (5, 12)]
        self.assertEqual(harmony.bass_classes(pitch, voiced, spans, low), [4, 9, -1, 4])
        self.assertEqual(harmony.bass_classes(None, None, spans, low), [2, 2, 2, 2])
        self.assertEqual(harmony.bass_classes(None, None, spans[:1], np.zeros((30, 12))), [-1])

    def test_runs(self):
        self.assertEqual(harmony.merge(np.array([3, 3, 5, 5, 5, 3])), [(0, 2, 3), (2, 5, 5), (5, 6, 3)])
        self.assertEqual(harmony.merge(np.array([], dtype=np.int64)), [])

    def test_chromagram(self):
        sr, hop = 44100, 512
        for name in ("C", "F#m"):
            notes = synth.chord_notes(name)
            y = sum(synth.tone(synth.midi_hz(60 + pc), 3.0, sr, 0.2, 0.2) for pc in notes)
            y = y + synth.tone(synth.midi_hz(36 + notes[0]), 3.0, sr, 0.3)
            frames = len(y) // hop
            chroma, low, tuning = harmony.chromagram(y, sr, hop, frames)
            self.assertEqual(chroma.shape, (12, frames))
            self.assertLess(abs(tuning), 0.1)
            mean = chroma[:, 20:-20].mean(axis=1)
            self.assertEqual(set(np.argsort(-mean)[:3].tolist()), set(notes))
            self.assertEqual(int(np.argmax(low[:, 20:-20].mean(axis=1))), notes[0])
        # a quarter of a semitone sharp is heard as that, and still folded onto the right classes
        y = sum(synth.tone(synth.midi_hz(60.25 + pc), 3.0, sr, 0.2, 0.2) for pc in (0, 4, 7))
        chroma, _, tuning = harmony.chromagram(y, sr, hop, len(y) // hop)
        self.assertAlmostEqual(tuning, 0.25, delta=0.1)
        self.assertEqual(set(np.argsort(-chroma[:, 20:-20].mean(axis=1))[:3].tolist()), {0, 4, 7})


@unittest.skipUnless(HAVE_BEAT_THIS, "beat_this is not installed")
class Pipeline(unittest.TestCase):
    LOOP = ["C", "G", "Am", "F"]
    CHORDS = LOOP * 4 + ["F#", "C#", "F#", "C#"] + LOOP * 3

    @classmethod
    def setUpClass(cls):
        cls._dir = tempfile.TemporaryDirectory()
        cls.dir = Path(cls._dir.name)
        cls.cache = ArtifactCache(cls.dir / "cache")
        y, cls.truth = synth.progression(cls.CHORDS)
        cls.audio = cls.dir / "chords.wav"
        synth.write(cls.audio, y)
        cls.ctx = run_analysers(Context(cls.audio, config.load(cls.audio, verbose=False, stems="none"),
                                        cls.cache))

    @classmethod
    def tearDownClass(cls):
        cls._dir.cleanup()

    def bar_mean(self, name, bars):
        _, values = self.ctx.component(name)
        lines = self.truth["bars"]
        frame = lambda t: int(round(t / self.ctx.period))      # noqa: E731
        return np.array([values[frame(lines[b] + 0.2):frame(lines[b + 1] - 0.2)].mean(axis=0) for b in bars])

    def bars_of(self, name):
        return [b for b, chord in enumerate(self.CHORDS) if chord == name]

    def test_key(self):
        meta = self.ctx.metadata()["harmony"]
        self.assertEqual((meta["key"], meta["tonic"], meta["mode"]), ("C major", 0, "major"))
        self.assertLess(abs(meta["tuning"]), 0.1)
        self.assertGreater(meta["clarity"], 0.5)
        keys = self.ctx.events("harmony.key")
        self.assertEqual(keys.semantics, "segment")
        self.assertEqual(keys.label_names()[0], "C major")
        self.assertAlmostEqual(float(keys.start[0]), 0.0)
        self.assertAlmostEqual(float(keys.end[-1]), self.ctx.duration, delta=0.01)
        self.assertEqual(float(keys.attributes["fifths"][0]), 0.0)

    def test_chords(self):
        chords = self.ctx.events("harmony.chords")
        names = chords.label_names()
        lines = self.truth["bars"]
        heard = []
        for b in range(len(self.CHORDS)):
            middle = 0.5 * (lines[b] + lines[b + 1])
            i = int(np.searchsorted(chords.start, middle, side="right") - 1)
            heard.append(names[i])
        right = sum(a == b for a, b in zip(heard, self.CHORDS))
        self.assertGreaterEqual(right, len(self.CHORDS) - 1, heard)
        # a chord a bar: the changes are on the bar lines
        inner = chords.select((chords.start > lines[1] - 0.3) & (chords.start < lines[-2] + 0.3))
        np.testing.assert_allclose(inner.start, lines[1:-1], atol=0.3)
        i = int(np.searchsorted(chords.start, lines[2] + 1.0, side="right") - 1)      # an A minor bar
        self.assertEqual(names[i], "Am")
        self.assertEqual((chords.attributes["root"][i], chords.attributes["major"][i],
                          chords.attributes["bass"][i]), (9, 0, 9))
        self.assertEqual(float(chords.attributes["fifths"][i]), 0.0)
        self.assertGreater(float(chords.attributes["confidence"][i]), 0.5)
        np.testing.assert_allclose(self.bar_mean("harmony.rate", range(1, 15)), 1.0, atol=0.01)

    def test_chroma(self):
        track = self.ctx.track("harmony.chroma")
        self.assertEqual(track.components[0].dimension, 12)
        self.assertEqual(track.values.shape, (self.ctx.frames, 12))
        self.assertTrue(0.0 <= track.values.min() and track.values.max() <= 1.0)
        for name in ("C", "Am", "F#"):
            mean = self.bar_mean("harmony.chroma", self.bars_of(name)).mean(axis=0)
            self.assertEqual(set(np.argsort(-mean)[:3].tolist()), set(synth.chord_notes(name)), name)

    def test_position_majorness_and_tension(self):
        fifths = lambda name: self.bar_mean("harmony.fifths", self.bars_of(name)[:1])[0]   # noqa: E731
        self.assertGreater(turn_distance(fifths("C"), fifths("F#")), 0.4)
        self.assertLess(turn_distance(fifths("C"), fifths("G")), 0.15)
        major = self.bar_mean("harmony.majorness", self.bars_of("C")).mean()
        minor = self.bar_mean("harmony.majorness", self.bars_of("Am")).mean()
        self.assertGreater(major, 0.1)
        self.assertLess(minor, -0.1)
        home = self.bar_mean("harmony.tension", [b for b in range(len(self.CHORDS)) if b not in range(15, 21)])
        away = self.bar_mean("harmony.tension", self.bars_of("F#") + self.bars_of("C#"))
        self.assertLess(home.max(), 0.3)
        self.assertGreater(away.min(), 0.7)
        self.assertLess(self.bar_mean("harmony.tension", self.bars_of("C")).max(), 0.05)
        self.assertGreater(self.bar_mean("harmony.clarity", range(1, len(self.CHORDS) - 1)).min(), 0.5)
        # the director's tension takes it in
        self.assertIn("harmony", self.ctx.metadata()["director"]["tension"])
        tension = self.bar_mean("director.tension", range(len(self.CHORDS)))
        self.assertGreater(tension[16:20].mean(), tension[:16].mean() + 0.1)

    def test_file(self):
        out = self.dir / "chords.xas"
        args = ["-o", str(out), "--stems", "none", "-q", "--cache", str(self.cache.root)]
        self.assertEqual(main(["analyse", str(self.audio)] + args), 0)
        x = XasFile(out)
        self.assertEqual(x.descriptor["metadata"]["harmony"]["key"], "C major")
        lines = self.truth["bars"]
        self.assertEqual(x.segment_at("harmony.chords", lines[1] + 1.0)["label"], "G")
        self.assertEqual(x.segment_at("harmony.key", lines[5])["label"], "C major")
        chroma = x.sample("harmony.chroma", lines[0] + 1.0)
        self.assertEqual(np.asarray(chroma).shape[-1], 12)
        self.assertEqual(set(np.argsort(-np.asarray(chroma).reshape(-1, 12)[0])[:3].tolist()), {0, 4, 7})
        self.assertLess(float(x.sample("harmony.tension", lines[2] + 1.0)), 0.3)
        self.assertGreater(float(x.sample("harmony.tension", lines[17] + 1.0)), 0.7)


    def test_responses_and_corrected_key(self):
        out = self.dir / "responses.xas"
        args = ["-o", str(out), "--stems", "none", "-q", "--cache", str(self.cache.root)]
        self.assertEqual(main(["analyse", str(self.audio), "--responses", "standard"] + args), 0)
        x = XasFile(out)
        lines = self.truth["bars"]
        self.assertGreater(float(x.sample("baked.chord.change", lines[3] + 0.02)), 0.7)
        self.assertLess(float(x.sample("baked.chord.change", lines[3] + 1.8)), 0.1)
        smooth = x.sample("baked.harmony.tension", np.array([lines[8], lines[18]]))
        self.assertGreater(float(smooth[1]), float(smooth[0]) + 0.5)
        # the key, given in the corrections file, is taken as it is
        draft = self.dir / "chords.xan.toml"
        self.assertEqual(main(["corrections", str(self.audio)] + args[2:] + ["-o", str(draft)]), 0)
        self.assertIn('# key = "C major"', draft.read_text(encoding="utf-8"))
        draft.write_text("\n".join(["[harmony]", 'key = "A minor"', ""]), encoding="utf-8")
        try:
            self.assertEqual(main(["analyse", str(self.audio)] + args), 0)
            x = XasFile(out)
            meta = x.descriptor["metadata"]["harmony"]
            self.assertEqual((meta["key"], meta["source"], meta["keys"]), ("A minor", "corrected", 1))
            self.assertEqual(x.segment_at("harmony.key", lines[18])["label"], "A minor")
            self.assertEqual(x.segment_at("harmony.chords", lines[2] + 1.0)["label"], "Am")
        finally:
            draft.unlink()


class WithoutBeats(unittest.TestCase):
    def test_a_pad_without_percussion(self):
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            y, truth = synth.progression(["D", "A", "Bm", "G"] * 3, drums=False)
            audio = folder / "pad.wav"
            synth.write(audio, y)
            ctx = run_analysers(Context(audio, config.load(audio, verbose=False, stems="none"),
                                        ArtifactCache(folder / "cache")))
            self.assertEqual(ctx.metadata()["harmony"]["key"], "D major")
            chords = ctx.events("harmony.chords")
            names = set(chords.label_names())
            self.assertTrue({"D", "A", "Bm", "G"} <= names, names)
            self.assertLessEqual(len(names - {"D", "A", "Bm", "G", "N"}), 1, names)


if __name__ == "__main__":
    unittest.main()
