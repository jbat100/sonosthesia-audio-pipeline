"""Stage 1: musical time. Pure functions first, then the pipeline on
synthetic drum tracks with known pulses and bar lines."""
import importlib.util
import tempfile
import unittest
from pathlib import Path

import numpy as np

import synth
from sonosthesia_audio_pipeline import analysers  # noqa: F401
from sonosthesia_audio_pipeline import metre as mm
from sonosthesia_audio_pipeline import ops
from sonosthesia_audio_pipeline.__main__ import main
from sonosthesia_audio_pipeline.analysers.metre import get_map
from sonosthesia_audio_pipeline.cache import ArtifactCache
from sonosthesia_audio_pipeline.reader import XasFile
from sonosthesia_audio_pipeline.registry import Config, Context, run_analysers

HAVE_BEAT_THIS = importlib.util.find_spec("beat_this") is not None
HAVE_MIDO = importlib.util.find_spec("mido") is not None
ODD = [(7, 8)] * 4 + [(4, 4)] * 2 + [(5, 8)] * 2 + [(7, 8)] * 4 + [(4, 4)] * 4 + [(7, 8)] * 4 \
    + [(5, 8)] * 4 + [(4, 4)] * 4


def found(truth, estimate, tolerance=0.025) -> int:
    """How many of the true times have an estimate within the tolerance."""
    return int((np.abs(np.asarray(truth)[:, None] - np.asarray(estimate)[None, :]).min(axis=1)
                <= tolerance).sum())


class Grid(unittest.TestCase):
    def test_fit_recovers_tempo_through_gaps_and_jitter(self):
        rng = np.random.default_rng(0)
        true = 0.37 + 0.4286 * np.arange(200)
        seen = np.delete(true, [20, 21, 77, 150]) + rng.normal(0, 0.004, 196)
        seen[60] += 0.11                                   # one stray pulse
        grid, period, residual, share = mm.fit_grid(seen)
        self.assertAlmostEqual(period, 0.4286, delta=0.0001)
        self.assertEqual(len(grid), 200)                   # the gaps are filled
        self.assertLess(np.abs(grid - true).max(), 0.004)
        self.assertLess(residual, 0.006)
        self.assertGreater(share, 0.98)

    def test_tempo_change_splits_but_skipped_pulses_do_not(self):
        a = 0.5 * np.arange(40)
        b = a[-1] + 0.4 * np.arange(1, 41)
        # pulse 39 is the last of the old tempo and the first of the new one
        self.assertEqual(mm.tempo_regions(np.concatenate([a, b])), [(0, 39), (39, 80)])
        gappy = np.delete(0.5 * np.arange(80), [30, 31, 50])
        self.assertEqual(mm.tempo_regions(gappy), [(0, 77)])

    def test_phase_slip_is_found(self):
        a = 0.5 * np.arange(60)
        b = a[-1] + 0.5 + 0.06 + 0.5 * np.arange(60)       # same tempo, 60 ms late
        spans = mm.split_regions(np.concatenate([a, b]), np.ones(120))
        self.assertEqual(spans, [(0, 60), (60, 120)])
        self.assertEqual(mm.split_regions(0.5 * np.arange(120), np.ones(120)), [(0, 120)])

    def test_snap(self):
        times, hit, strength = mm.snap_to_onsets([1.0, 2.0, 3.0], np.array([1.02, 1.5, 2.2, 2.97, 3.01]),
                                                 np.array([1.0, 1.0, 1.0, 0.2, 1.0]), 0.035)
        np.testing.assert_allclose(times, [1.02, 2.0, 3.01])
        np.testing.assert_array_equal(hit, [True, False, True])


class Bars(unittest.TestCase):
    def evidence(self, lengths, strength=0.75, miss=()):
        e = np.full(sum(lengths) + 1, -0.25)
        lines = np.concatenate([[0], np.cumsum(lengths)])
        for k, i in enumerate(lines):
            e[i] = -0.25 if k in miss else strength
        return e, lines

    def test_regular_bars_survive_a_missed_downbeat(self):
        e, lines = self.evidence([4] * 24, miss=(9, 10))
        np.testing.assert_array_equal(mm.free_bars(e), lines)

    def test_odd_bar_needs_evidence(self):
        e, lines = self.evidence([4] * 8 + [7] + [4] * 8)
        np.testing.assert_array_equal(mm.free_bars(e), lines)          # strong: followed
        weak = np.where(e > 0, 0.05, -0.02)
        self.assertTrue(np.all(np.diff(mm.free_bars(weak, usual=4)) == 4))   # weak: stays regular

    def test_metre_change(self):
        e, lines = self.evidence([4] * 8 + [3] * 8 + [5] * 6)
        np.testing.assert_array_equal(mm.free_bars(e), lines)

    def test_guided_follows_the_score(self):
        lengths = [7, 7, 8, 5, 5, 7, 8, 8, 7]
        e, lines = self.evidence(lengths, strength=0.6)
        shifted = np.concatenate([np.zeros(5), e])                    # the audio starts earlier
        got, bars, edits = mm.guided_bars(shifted, lengths + [8] * 4, lead=len(shifted))
        np.testing.assert_array_equal(got[:len(lines)], lines + 5)
        np.testing.assert_array_equal(bars[:len(lengths)], np.arange(len(lengths)))
        self.assertEqual(edits, 0)

    def test_guided_skips_and_repeats(self):
        played = [7, 7, 8, 5, 7, 8, 8, 7, 7]
        e, lines = self.evidence(played, strength=0.9)
        # the score goes on after the audio ends, so the last line has a bar to start
        with_extra = [7, 7, 8, 5, 5, 7, 8, 8, 7, 7, 8, 8]             # the score has a bar more
        got, bars, edits = mm.guided_bars(e, with_extra, 1.0, lead=0)
        np.testing.assert_array_equal(got[:len(lines)], lines)
        self.assertEqual(edits, 1)
        self.assertEqual(len({3, 4} - set(bars.tolist())), 1)         # one of the two 5s is skipped
        shorter = [7, 7, 8, 5, 7, 8, 7, 7, 8, 8]                      # the audio repeats a bar
        got, bars, edits = mm.guided_bars(e, shorter, 1.0, lead=0)
        np.testing.assert_array_equal(got[:len(lines)], lines)
        self.assertEqual(edits, 1)
        self.assertEqual(bars.tolist().count(5), 2)

    def test_pins(self):
        e = np.zeros(60)
        got, bars, _ = mm.guided_bars(e, [4] * 20, None, pins={3: 14}, lead=4)
        self.assertEqual(int(got[bars.tolist().index(3)]), 14)

    def test_grouping(self):
        self.assertEqual(mm.default_grouping(7, 8, 8), (2, 2, 3))
        self.assertEqual(mm.default_grouping(6, 8, 8), (3, 3))
        self.assertEqual(mm.default_grouping(5, 8, 8), (2, 3))
        self.assertEqual(mm.default_grouping(4, 4, 8), (2, 2, 2, 2))
        self.assertEqual(mm.default_grouping(4, 4, 4), (1, 1, 1, 1))
        self.assertEqual(mm.parse_grouping("3+2+2"), (3, 2, 2))


class Positions(unittest.TestCase):
    def test_one_per_bar_through_a_metre_change(self):
        pulses = np.concatenate([0.5 * np.arange(8), 4.0 + 0.25 * np.arange(15)])
        m = mm.MetreMap(pulses, [0, 4, 8, 15, 22], [(1, 1, 1, 1)] * 2 + [(2, 2, 3)] * 2,
                        [(4, 4), (4, 4), (7, 8), (7, 8)], 8)
        np.testing.assert_allclose(m.position("bar", [0.0, 1.0, 2.0, 4.0, 4.875, 5.75]),
                                   [0, 0.5, 1, 2, 2.5, 3])
        np.testing.assert_allclose(m.position("beat", [4.0, 4.5, 5.0, 5.75]), [8, 9, 10, 11])
        np.testing.assert_allclose(m.position("pulse", [2.0, 4.25]), [4, 9])
        np.testing.assert_array_equal(m.pulse_weights()[8:15], [3, 1, 2, 1, 2, 1, 1])
        self.assertEqual(m.describe_bar(2), "7/8 2+2+3")
        self.assertEqual(m.describe_bar(0), "4/4")

    def test_musical_spans(self):
        # 2 bars per second for 10 s, then 1 bar per second
        t = np.arange(0, 20, 0.01)
        position = np.where(t < 10, 2 * t, 20 + (t - 10))
        back = ops.span_seconds(position, 0.0, 0.01, [5.0, 15.0, 10.5], 2.0, "back")
        np.testing.assert_allclose(back, [1.0, 2.0, 1.25], atol=0.02)
        ahead = ops.span_seconds(position, 0.0, 0.01, [5.0, 9.5], 2.0, "forward")
        np.testing.assert_allclose(ahead, [1.0, 1.5], atol=0.02)
        centred = ops.span_seconds(position, 0.0, 0.01, [5.0], 2.0, "centre")
        np.testing.assert_allclose(centred, [1.0], atol=0.02)


@unittest.skipUnless(HAVE_MIDO, "mido is not installed")
class Scores(unittest.TestCase):
    def test_reads_bars_tempo_and_notes(self):
        from sonosthesia_audio_pipeline import score as score_io
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "s.mid"
            sigs = [(7, 8), (7, 8), (4, 4), (5, 8)]
            synth.write_midi(path, sigs, 120, drums=True, bass=True, tempo_change=(2, 60.0),
                             markers={2: "chorus"})
            score = score_io.load(path)
        bars = score.bars()
        self.assertEqual([(b.numerator, b.denominator) for b in bars], sigs)
        np.testing.assert_allclose([b.time for b in bars], [0.0, 1.75, 3.5, 7.5], atol=1e-6)
        self.assertEqual(score.unit(), 8)
        self.assertAlmostEqual(score.duration, 10.0, places=5)
        self.assertEqual(score.markers, [(3.5, "chorus")])
        drums = [t for t in score.tracks if t.drums][0]
        self.assertEqual(len([p for p in drums.pitch if p == 36]), 4)       # a kick per bar
        self.assertEqual([t.name for t in score.tracks if not t.drums], ["Bass"])


@unittest.skipUnless(HAVE_BEAT_THIS, "beat_this is not installed")
class Pipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._dir = tempfile.TemporaryDirectory()
        cls.dir = Path(cls._dir.name)
        cls.cache = ArtifactCache(cls.dir / "cache")
        y, cls.steady_truth = synth.drum_track([(4, 4)] * 24, 0.5, unit=4, lead_in=0.8)
        cls.steady = cls.dir / "steady.wav"
        synth.write(cls.steady, y)
        y, cls.odd_truth = synth.drum_track(ODD, 0.2, unit=8, lead_in=1.3)
        cls.odd = cls.dir / "odd.wav"
        synth.write(cls.odd, y)

    @classmethod
    def tearDownClass(cls):
        cls._dir.cleanup()

    def analyse(self, path, **config):
        config.setdefault("stems", "none")
        return run_analysers(Context(path, Config(verbose=False, **config), self.cache))

    def test_steady_track_gets_one_rigid_grid(self):
        ctx = self.analyse(self.steady)
        m = get_map(ctx)
        truth = self.steady_truth
        self.assertEqual(m.source, "estimated")
        self.assertEqual(len(m.regions), 1)
        self.assertTrue(m.regions[0]["rigid"])
        self.assertAlmostEqual(60 / m.regions[0]["period"], 120.0, delta=0.05)
        self.assertEqual(found(truth["bars"], m.bar_times(), 0.012), len(truth["bars"]))
        self.assertEqual(found(truth["pulses"], m.pulses, 0.012), len(truth["pulses"]))
        inside = (m.bar_times()[:-1] >= 0.5) & (m.bar_times()[:-1] < truth["bars"][-1] - 0.1)
        self.assertTrue(np.all(np.diff(m.bar_lines)[inside] == 4))
        meta = ctx.metadata()["metre"]
        self.assertEqual((meta["main"], meta["rigid"]), ("4", True))

    def test_file_streams(self):
        out = self.dir / "steady.xas"
        code = main(["analyse", str(self.steady), "-o", str(out), "--stems", "none", "-q",
                     "--cache", str(self.cache.root), "--responses", "standard"])
        self.assertEqual(code, 0)
        x = XasFile(out)
        truth = self.steady_truth
        bars = x.events("bar.bars")
        self.assertEqual(found(truth["bars"][:-1], bars.start, 0.012), len(truth["bars"]) - 1)
        # positions rise by one per bar, beat and pulse, and never fall
        at = truth["bars"][2:-2]
        for level, per_bar in (("bar", 1), ("beat", 4), ("pulse", 4)):
            p = x.sample(f"{level}.position", at)
            np.testing.assert_allclose(np.diff(p), per_bar, atol=0.03)
            dense = x.sample(f"{level}.position", np.linspace(0, x.duration, 3000))
            self.assertTrue(np.all(np.diff(dense) >= -1e-6))
        self.assertAlmostEqual(float(x.sample("pulse.tempo", 5.0)), 120.0, delta=0.1)
        # onsets know where they are in the bar
        onsets = x.events("mix.onsets", channel="full")
        kicks = onsets.select(np.abs(onsets.start[:, None] - at[None, :]).min(axis=1) < 0.01)
        self.assertTrue(np.all(kicks.attributes["weight"] == 3))
        self.assertTrue(np.all(kicks.attributes["pulse"] == 0))
        self.assertGreater(np.mean(onsets.attributes["weight"] >= 2), 0.9)
        # musical responses: baked values equal what the reader computes
        t = np.linspace(2.0, x.duration - 2.0, 400)
        got = x.sample("baked.bar.until_next", t)
        want = x.until_next("bar.bars", t)
        self.assertLess(np.median(np.abs(got - want)), 0.003)
        approach = x.sample("baked.bar.approach", at - np.array([[1.0], [0.5], [0.02]]))
        self.assertTrue(np.all(approach[0] < approach[1]) and np.all(approach[1] < approach[2]))
        self.assertTrue(np.all(approach[2] > 0.9))
        self.assertTrue(np.all(x.sample("baked.bar.arrive", at) > 0.95))
        np.testing.assert_allclose(x.until_next("bar.bars", at[:3] + 0.5, unit="beat"), 3.0, atol=0.05)
        two_bars = x.window("mix.loudness", [10.0], "2 bars", "centred")
        seconds = x.window("mix.loudness", [10.0], 4.0, "centred")
        np.testing.assert_allclose(two_bars, seconds, atol=0.05)

    def test_corrections_round_trip(self):
        target = self.dir / "steady.xan.toml"
        self.assertEqual(main(["corrections", str(self.steady), "-o", str(target), "--stems", "none",
                               "-q", "--cache", str(self.cache.root)]), 0)
        text = target.read_text(encoding="utf-8")
        self.assertIn('pattern = "4/4"', text)
        import tomllib
        corrections = tomllib.loads(text)
        ctx = self.analyse(self.steady, corrections={k: v for k, v in corrections.items() if v})
        m = get_map(ctx)
        self.assertEqual(m.source, "corrected")
        self.assertEqual(found(self.steady_truth["bars"], m.bar_times(), 0.012),
                         len(self.steady_truth["bars"]))
        self.assertEqual(m.describe_bar(3), "4/4")
        # a shift of the bar line by one pulse
        ctx = self.analyse(self.steady, corrections={"tempo": {"downbeat_shift": 1}})
        shifted = get_map(ctx).bar_times()
        self.assertEqual(found(self.steady_truth["bars"][:-1] + 0.5, shifted, 0.012),
                         len(self.steady_truth["bars"]) - 1)

    def test_odd_metres_need_counting(self):
        truth = self.odd_truth
        # estimation alone hears quarter notes in four: honest, and wrong
        m = get_map(self.analyse(self.odd))
        self.assertLess(found(truth["bars"], m.bar_times()), 20)
        # the counting written by hand
        pattern = " ".join(f"{n}/{d}" for n, d in ODD)
        m = get_map(self.analyse(self.odd, corrections={
            "tempo": {"pulse_bpm": 300}, "meter": [{"from_bar": 1, "pattern": pattern}]}))
        self.assertEqual(found(truth["bars"], m.bar_times()), len(truth["bars"]))
        self.assertEqual(found(truth["pulses"], m.pulses, 0.012), len(truth["pulses"]))
        first = int(np.argmin(np.abs(m.bar_times() - truth["bars"][0])))
        self.assertEqual(m.describe_bar(first), "7/8 2+2+3")
        self.assertEqual(m.describe_bar(first + 4), "4/4")
        self.assertEqual(m.groupings[first + 4], (2, 2, 2, 2))
        self.assertEqual(m.describe_bar(first + 6), "5/8 2+3")

    @unittest.skipUnless(HAVE_MIDO, "mido is not installed")
    def test_score_guides_metre_whatever_its_tempo(self):
        truth = self.odd_truth
        cases = [("tempo and signatures only, 2% slow", dict(quarter_bpm=147.0), "none"),
                 ("same tempo, drums", dict(quarter_bpm=150.0, drums=True), "offset"),
                 ("12% slow, drums", dict(quarter_bpm=132.0, drums=True), "scale"),
                 ("a tempo change the audio lacks", dict(quarter_bpm=150.0, drums=True, bass=True,
                                                         tempo_change=(14, 135.0)), "bars")]
        for name, options, level in cases:
            midi = self.dir / "odd.mid"
            synth.write_midi(midi, ODD, **options)
            ctx = self.analyse(self.odd, score=str(midi))
            m = get_map(ctx)
            self.assertEqual(m.source, "score-guided", name)
            self.assertEqual(found(truth["bars"], m.bar_times()), len(truth["bars"]), name)
            self.assertEqual(m.edits, 0, name)
            report = ctx.metadata()["alignment"]
            self.assertEqual(report["level"], level, name)
            if level != "none":
                hits = ctx.events("score.hits")
                kicks = hits.select(hits.label == hits.labels.index("kick")).start
                self.assertEqual(len(kicks), len(ODD), name)
                self.assertEqual(found(kicks, truth["bars"], 0.01), len(kicks), name)
                self.assertEqual(hits.source, "score-aligned")

    @unittest.skipUnless(HAVE_MIDO, "mido is not installed")
    def test_score_with_a_bar_the_audio_lacks(self):
        truth = self.odd_truth
        extra = ODD[:9] + [(5, 8)] + ODD[9:]
        midi = self.dir / "extra.mid"
        synth.write_midi(midi, extra, 150.0)
        m = get_map(self.analyse(self.odd, score=str(midi)))
        self.assertGreaterEqual(m.edits, 1)
        self.assertGreaterEqual(found(truth["bars"], m.bar_times()), len(truth["bars"]) - 2)


class Fallback(unittest.TestCase):
    def test_librosa_tracker_gives_a_grid_without_downbeats(self):
        with tempfile.TemporaryDirectory() as d:
            y, truth = synth.drum_track([(4, 4)] * 24, 0.5, unit=4, lead_in=0.8)
            path = Path(d) / "steady.wav"
            synth.write(path, y)
            cfg = Config(verbose=False, stems="none", preferences={"beats": ["beats.librosa"]})
            ctx = run_analysers(Context(path, cfg, ArtifactCache(enabled=False)))
            m = get_map(ctx)
        self.assertEqual(ctx.provenance[2]["name"], "beats.librosa")
        self.assertAlmostEqual(60 / m.regions[0]["period"], 120.0, delta=0.2)
        self.assertGreaterEqual(found(truth["pulses"], m.pulses, 0.015), len(truth["pulses"]) - 2)
        # bars come from accents alone: kick and harmony change on the bar line
        self.assertGreaterEqual(found(truth["bars"], m.bar_times(), 0.015), len(truth["bars"]) - 2)
        self.assertTrue(np.all(m.bar_confidence <= 0.3))


if __name__ == "__main__":
    unittest.main()
