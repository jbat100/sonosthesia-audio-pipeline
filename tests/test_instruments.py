"""Stage 2: stems and instruments. Pure functions, then the pipeline on a
synthetic band with supplied stems."""
import importlib.util
import tempfile
import unittest
from pathlib import Path

import numpy as np

import synth
from sonosthesia_audio_pipeline import analysers  # noqa: F401
from sonosthesia_audio_pipeline import config
from sonosthesia_audio_pipeline.__main__ import main
from sonosthesia_audio_pipeline.analysers import drums, layers, onsets, pitch, rhythm, separation, spectral
from sonosthesia_audio_pipeline.cache import ArtifactCache
from sonosthesia_audio_pipeline.reader import XasFile
from sonosthesia_audio_pipeline.registry import Config, Context, run_analysers

HAVE_BEAT_THIS = importlib.util.find_spec("beat_this") is not None
SR, N_FFT, HOP = 44100, 2048, 512


def found(truth, estimate, tolerance=0.02) -> int:
    truth, estimate = np.asarray(truth), np.asarray(estimate)
    if len(truth) == 0 or len(estimate) == 0:
        return 0
    return int((np.abs(truth[:, None] - estimate[None, :]).min(axis=1) <= tolerance).sum())


def grid(kick=(), snare=(), hat=(), tom=(), cells=16):
    g = np.zeros((rhythm.ROWS, cells))
    for row, at in enumerate((kick, snare, hat, tom)):
        g[row, list(at)] = 0.8
    return g


ROCK = dict(kick=(0, 8), snare=(4, 12), hat=range(0, 16, 2))


class Functions(unittest.TestCase):
    def test_roles(self):
        self.assertEqual([separation.role(n) for n in ("drums", "Bass", "vocals", "melody", "other",
                                                       "instruments", "percussion")],
                         ["drums", "bass", "melody", "melody", "other", "other", "drums"])

    def test_interval_rate(self):
        hits = np.array([1.0, 1.5, 2.0, 2.25, 2.5, 6.0, 6.1])
        rate = drums.interval_rate(hits, np.array([0.5, 1.2, 2.1, 2.3, 3.0, 6.05, 7.0]))
        np.testing.assert_allclose(rate, [0, 2, 4, 4, 0, 10, 0])       # no rate across the long gap

    def test_blasts(self):
        kicks = np.concatenate([np.arange(0, 8, 0.5), 10 + 0.15 * np.arange(20)])
        snares = np.concatenate([0.25 + np.arange(0, 8, 0.5), 10.075 + 0.15 * np.arange(20)])
        spans = drums.blasts(kicks, snares)
        self.assertEqual(len(spans), 1)
        self.assertAlmostEqual(spans[0][0], 10.075, places=3)
        self.assertAlmostEqual(spans[0][1], 12.85, places=3)
        self.assertAlmostEqual(spans[0][2], 13.3, delta=0.5)            # hits per second

    def test_classify_a_blast(self):
        rng = np.random.default_rng(2)
        y = (0.0002 * rng.standard_normal(4 * SR)).astype(np.float32)
        kicks, snares = 1.0 + 0.16 * np.arange(10), 1.08 + 0.16 * np.arange(10)
        for t in kicks:
            synth.place(y, synth.burst("kick", SR, rng, 0.07), t, SR, 0.9)
        for t in snares:
            synth.place(y, synth.burst("snare", SR, rng, 0.07), t, SR, 0.6)
        basis, centres = spectral.mel_basis(SR, N_FFT)
        mel = basis @ spectral.stft_power(y, N_FFT, HOP)
        times, classes, velocity = drums.classify(mel, centres, HOP / SR, N_FFT / SR,
                                                  onsets.reference_power(mel))
        self.assertEqual(found(kicks, times[classes == drums.KICK]), len(kicks))
        self.assertEqual(found(snares, times[classes == drums.SNARE]), len(snares))
        self.assertLessEqual((classes == drums.KICK).sum(), len(kicks) + 1)
        self.assertEqual(len(drums.blasts(times[classes == drums.KICK], times[classes == drums.SNARE])), 1)

    def test_gate_and_gaps(self):
        loud = np.array([-70, -20, -24, -27, -40, -70, -70, -20, -70, -70, -70, -70, -20, -20.0])
        g = layers.gate(loud, -22.0, 6.0)
        np.testing.assert_array_equal(g.astype(int), [0, 1, 1, 1, 0, 0, 0, 1, 0, 0, 0, 0, 1, 1])
        closed = layers.close_gaps(g, 4)
        np.testing.assert_array_equal(closed.astype(int), [0, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 1, 1])
        np.testing.assert_array_equal(layers.drop_short(g, 2).astype(int),
                                      [0, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1])
        self.assertIsNone(layers.threshold_of(np.full(100, -70.0), 30.0, -55.0))
        self.assertEqual(layers.threshold_of(np.linspace(-40, -10, 100), 30.0, -55.0), -41.5)

    def test_patterns_and_runs(self):
        a, b = grid(**ROCK), grid(kick=(0, 6, 10), snare=(4, 12), hat=range(0, 16, 2))
        empty = grid()
        labels, centroids = rhythm.cluster([a, a, b, a, b, empty, a, a])
        np.testing.assert_array_equal(labels, [0, 0, 1, 0, 1, -1, 0, 0])
        self.assertEqual(len(centroids), 2)
        self.assertEqual([rhythm.pattern_name(k) for k in (-1, 0, 25, 26)], ["none", "A", "Z", "AA"])
        runs = rhythm.pattern_runs([0, 0, 0, 0, 1, 2, 1, 2, 1, 2, 3, 3, -1, -1])
        self.assertEqual(runs, [(0, 4, 1), (4, 10, 2), (10, 12, 1), (12, 14, 1)])
        # a fill in a run does not break it
        self.assertEqual(rhythm.pattern_runs([0, 0, 0, 5, 0, 0, 0, 0], wild={3}), [(0, 8, 1)])

    def test_fill(self):
        groove = grid(**ROCK)
        fill = grid(kick=(0,), snare=(4, 8, 9, 10, 11, 12, 13, 14, 15), hat=range(0, 8, 2))
        other = grid(kick=(0, 3, 6, 10), snare=(12,), hat=range(0, 16, 4))
        bars = [groove] * 7 + [fill] + [groove] * 4 + [other] * 4
        labels, centroids = rhythm.cluster(bars)
        fills = rhythm.find_fills(bars, labels, centroids, 4)
        self.assertEqual([(b, p) for b, p, _ in fills], [(7, 2)])       # bar 7, from its third pulse
        self.assertGreater(fills[0][2], 0.3)

    def test_syncopation_and_density(self):
        straight = grid(**ROCK)
        self.assertEqual(rhythm.syncopation(straight, (1, 1, 1, 1), 4, True), 0.0)
        self.assertAlmostEqual(rhythm.density(straight), 0.5)
        pushed = grid(kick=(0, 7), snare=(4, 11))        # two strokes a sixteenth early, nothing after
        self.assertAlmostEqual(rhythm.syncopation(pushed, (1, 1, 1, 1), 4, True), 0.5)
        np.testing.assert_array_equal(rhythm.cell_ranks((2, 2, 3), 2),
                                      [4, 1, 2, 1, 3, 1, 2, 1, 3, 1, 2, 1, 2, 1])

    def test_feel(self):
        self.assertEqual(rhythm.bar_feel(grid(**ROCK), 4), "normal")
        self.assertEqual(rhythm.bar_feel(grid(kick=(0,), snare=(8,)), 4), "half-time")
        self.assertEqual(rhythm.bar_feel(grid(kick=(0, 4, 8, 12), snare=(2, 6, 10, 14)), 4), "double-time")
        self.assertIsNone(rhythm.bar_feel(grid(kick=(0,)), 4))
        self.assertIsNone(rhythm.bar_feel(grid(snare=(4,), cells=14), 2))        # 7/8: no backbeat to read
        self.assertEqual(rhythm.smooth_labels([None, "normal", "normal", "half-time", "normal", None,
                                               "half-time", "half-time"]),
                         ["normal"] * 6 + ["half-time"] * 2)

    def test_notes_and_hold(self):
        period = 512 / 44100
        p = np.concatenate([np.full(40, 40.0), np.full(40, 43.1), np.full(20, 43.0), np.full(30, 50.0)])
        voiced = np.ones(len(p), dtype=bool)
        voiced[100:110] = False
        p[60] = 47.0                                              # a glitch of one frame
        got = pitch.notes(p, voiced, np.ones(len(p)), period, onsets_at=[20 * period])
        self.assertEqual([(a, b, round(q)) for a, b, q in got],
                         [(0, 20, 40), (20, 40, 40), (40, 100, 43), (110, 130, 50)])
        held = pitch.hold(np.array([1.0, 2, 3, 4, 5]), np.array([False, True, False, False, True]))
        np.testing.assert_array_equal(held, [2, 2, 2, 2, 5])


class Pipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._dir = tempfile.TemporaryDirectory()
        cls.dir = Path(cls._dir.name)
        cls.cache = ArtifactCache(cls.dir / "cache")
        stems, cls.truth = synth.band(bars=24, fill_bar=11, bass_from=4, melody_bars=(8, 16),
                                      double_from=16)
        (cls.dir / "band").mkdir()
        cls.audio = synth.write_band(cls.dir / "band", "song", stems)
        # the last part can be heard at twice the tempo: say which pulse is meant
        (cls.dir / "band" / "song.xan.toml").write_text("[tempo]\npulse_bpm = 120\n", encoding="utf-8")
        cls.ctx = run_analysers(Context(cls.audio, config.load(cls.audio, verbose=False), cls.cache))

    @classmethod
    def tearDownClass(cls):
        cls._dir.cleanup()

    def test_drum_hits(self):
        hits = self.ctx.events("drums.hits")
        truth = self.truth
        for name in ("kick", "snare", "hat", "cymbal"):
            got = hits.start[hits.label == drums.CLASSES.index(name)]
            # a hat struck while the crash still rings is masked by it
            least = 0.8 * len(truth[name]) if name == "hat" else len(truth[name]) - 1
            self.assertGreaterEqual(found(truth[name], got), least, name)
            self.assertLessEqual(len(got), len(truth[name]) + 2, name)
        self.assertTrue(np.all((hits.attributes["velocity"] > 0) & (hits.attributes["velocity"] <= 1)))
        t, rate = self.ctx.component("drums.kick.rate")
        frame = int(3.2 / self.ctx.period)                 # between kicks 1.25 s apart
        self.assertAlmostEqual(float(rate[frame]), 0.8, delta=0.05)
        frame = int((self.truth["bars"][20] + 0.7) / self.ctx.period)
        self.assertAlmostEqual(float(rate[frame]), 2.0, delta=0.1)
        self.assertEqual(len(self.ctx.events("drums.blast")), 0)

    def test_layers(self):
        bars = self.truth["bars"]
        changes = self.ctx.events("layers.changes")
        got = [(changes.channels[int(c)], changes.labels[int(l)], float(t))
               for t, c, l in zip(changes.start, changes.channel, changes.label)]
        expected = {("bass", "in"): bars[4], ("melody", "in"): bars[8], ("melody", "out"): bars[16] - 0.1}
        for (stem, way), at in expected.items():
            times = [t for s, w, t in got if (s, w) == (stem, way)]
            self.assertEqual(len(times), 1, (stem, way, got))
            self.assertAlmostEqual(times[0], at, delta=0.08)
        _, count = self.ctx.component("layers.count")
        frames = lambda t: int(t / self.ctx.period)        # noqa: E731
        self.assertEqual([int(count[frames(bars[b] + 1.0)]) for b in (1, 5, 10, 18)], [1, 2, 3, 2])
        _, active = self.ctx.component("bass.active")
        self.assertEqual((int(active[frames(bars[2])]), int(active[frames(bars[6])])), (0, 1))
        _, drums_on = self.ctx.component("drums.active")
        self.assertGreater(drums_on[frames(bars[0] + 0.1):frames(bars[-1] - 0.1)].mean(), 0.99)

    def test_pitch_and_notes(self):
        for stem in ("bass", "melody"):
            truth = self.truth[stem]
            notes = self.ctx.events(f"{stem}.notes")
            self.assertAlmostEqual(len(notes), len(truth), delta=2)
            right = 0
            for at, length, note in truth:
                k = int(np.argmin(np.abs(notes.start - at)))
                if abs(notes.start[k] - at) < 0.04 and int(notes.attributes["pitch"][k]) == note \
                        and abs(notes.duration[k] - length) < 0.08:
                    right += 1
            self.assertGreaterEqual(right, len(truth) - 2, stem)
            _, p = self.ctx.component(f"{stem}.pitch")
            _, v = self.ctx.component(f"{stem}.voicing")
            at, length, note = truth[5]
            frame = int((at + length / 2) / self.ctx.period)
            self.assertAlmostEqual(float(p[frame]), note, delta=0.3)
            self.assertGreater(float(v[frame]), 0.5)
            self.assertEqual(float(v[int((truth[0][0] - 0.5) / self.ctx.period)]), 0.0)

    @unittest.skipUnless(HAVE_BEAT_THIS, "beat_this is not installed")
    def test_patterns_fills_and_feel(self):
        bars = self.truth["bars"]
        fills = self.ctx.events("drums.fills")
        self.assertEqual(len(fills), 1)
        self.assertAlmostEqual(float(fills.start[0]), self.truth["fill"][0], delta=0.03)
        self.assertAlmostEqual(float(fills.start[0] + fills.duration[0]), self.truth["fill"][1], delta=0.03)
        patterns = self.ctx.events("drums.patterns")
        main = [(float(s), float(s + d), patterns.labels[int(l)])
                for s, d, l in zip(patterns.start, patterns.duration, patterns.label) if d > 4.0]
        self.assertEqual(len(main), 2)                     # the groove through the fill, then the faster one
        self.assertAlmostEqual(main[0][1], bars[16], delta=0.05)
        self.assertNotEqual(main[0][2], main[1][2])
        feel = self.ctx.events("beat.feel")
        got = [(feel.labels[int(l)], round(float(s), 1)) for s, l in zip(feel.start, feel.label)]
        self.assertEqual([g[0] for g in got], ["normal", "double-time"])
        self.assertAlmostEqual(got[1][1], bars[16], delta=0.05)
        _, sync = self.ctx.component("drums.syncopation")
        self.assertLess(float(sync[int(bars[3] / self.ctx.period / 16)]), 0.05)

    def test_file(self):
        out = self.dir / "song.xas"
        self.assertEqual(main(["analyse", str(self.audio), "-o", str(out), "-q", "--cache",
                               str(self.cache.root), "--responses", "standard"]), 0)
        x = XasFile(out)
        kicks = x.events("drums.hits", label="kick")
        self.assertGreaterEqual(found(self.truth["kick"], kicks.start), len(self.truth["kick"]) - 1)
        if HAVE_BEAT_THIS:                                  # hits know where they are in the bar
            first = kicks.select((kicks.start > 1.0) & (kicks.start < self.truth["bars"][16] - 0.1))
            on_line = np.abs(first.start[:, None] - self.truth["bars"][None, :]).min(axis=1) < 0.02
            self.assertTrue(np.all(first.attributes["weight"][on_line] == 3))
            self.assertTrue(np.all(first.attributes["weight"][~on_line] == 0))
            np.testing.assert_allclose(first.attributes["pulse"][~on_line], 2.5, atol=0.05)
        envelope = x.sample("baked.drums.kick", self.truth["kick"][3:20] + 0.005)
        self.assertTrue(np.all(envelope > 0.4))
        self.assertTrue(np.all(x.sample("baked.drums.kick", self.truth["kick"][3:12] + 0.4) < 0.05))
        self.assertEqual(float(x.sample("melody.active", self.truth["bars"][10] + 0.2)), 1.0)
        self.assertEqual(float(x.sample("melody.active", self.truth["bars"][20])), 0.0)
        meta = x.descriptor["metadata"]
        self.assertEqual(meta["drums"]["source"], "estimated")
        self.assertIn("bass", meta["pitch"])

    def test_no_stems_no_instruments(self):
        ctx = run_analysers(Context(self.audio, Config(verbose=False, stems="none"), self.cache))
        self.assertIsNone(ctx.events("drums.hits"))
        self.assertIsNone(ctx.events("layers.changes"))
        self.assertIsNone(ctx.events("bass.notes"))
        self.assertNotIn("drums", [p["capability"] for p in ctx.provenance])


if __name__ == "__main__":
    unittest.main()
