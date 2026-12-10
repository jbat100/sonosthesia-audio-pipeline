"""Stage 3: structure and direction."""
import importlib.util
import tempfile
import unittest
from pathlib import Path

import numpy as np

import synth
from sonosthesia_audio_pipeline import analysers  # noqa: F401
from sonosthesia_audio_pipeline import config
from sonosthesia_audio_pipeline.__main__ import main
from sonosthesia_audio_pipeline.analysers import director, structure
from sonosthesia_audio_pipeline.cache import ArtifactCache
from sonosthesia_audio_pipeline.reader import XasFile
from sonosthesia_audio_pipeline.registry import Context, run_analysers

HAVE_BEAT_THIS = importlib.util.find_spec("beat_this") is not None


def blocks(kinds, noise=0.05, seed=0):
    """A distance matrix of bars of the given kinds: near 0 within a kind,
    near 1 across."""
    rng = np.random.default_rng(seed)
    kinds = np.asarray(kinds)
    points = np.eye(int(kinds.max()) + 1)[kinds] + noise * rng.standard_normal((len(kinds), int(kinds.max()) + 1))
    return structure.pairwise(points)


class Functions(unittest.TestCase):
    def test_novelty_peaks_where_the_material_changes(self):
        kinds = [0] * 16 + [1] * 16 + [0] * 8 + [2] * 12
        curve, contrast = structure.novelty(blocks(kinds))
        self.assertEqual(structure.pick_boundaries(curve), [0, 16, 32, 40])
        self.assertEqual(curve[0], 0.0)
        self.assertLess(curve[8], 0.2 * curve[16])
        self.assertGreater(contrast[16], 3.0)
        self.assertLess(contrast[8], 1.2)

    def test_a_small_change_beside_a_large_one(self):
        rng = np.random.default_rng(5)
        points = np.zeros((48, 3))
        points[16:, 0] = 10.0                    # a large change at bar 16
        points[32:, 1] = 0.5                     # and a small, clean one at bar 32
        points += 0.02 * rng.standard_normal(points.shape)
        curve, contrast = structure.novelty(structure.pairwise(points))
        self.assertEqual(structure.pick_boundaries(curve, contrast=contrast), [0, 16, 32])
        self.assertGreater(curve[16], 10 * curve[32])
        self.assertGreater(contrast[32], 2.0)

    def test_no_boundary_in_uniform_material(self):
        rng = np.random.default_rng(1)
        curve, contrast = structure.novelty(structure.pairwise(rng.standard_normal((40, 6))))
        self.assertLessEqual(len(structure.pick_boundaries(curve, contrast=contrast)), 3)
        self.assertLess(contrast[4:-4].max(), 1.3)
        self.assertEqual(structure.pick_boundaries(np.zeros(30)), [0])

    def test_forced_and_long_sections(self):
        curve = np.zeros(80)
        curve[20], curve[50] = 1.0, 0.015
        curve[1:] += 0.03                        # the threshold is twice this
        self.assertEqual(structure.pick_boundaries(curve[:60], forced={33}), [0, 20, 33])
        # a section of 47 bars is split at the bar line that stands out, below the threshold
        self.assertEqual(structure.pick_boundaries(curve, forced={33}), [0, 20, 33, 50])

    def test_sections_that_return_share_a_letter(self):
        kinds = [0] * 8 + [1] * 8 + [0] * 8 + [2] * 8 + [1] * 8
        d = blocks(kinds)
        self.assertEqual(structure.cluster_sections(d, [0, 8, 16, 24, 32], 40), [0, 1, 0, 2, 1])
        self.assertEqual([structure.letter(k) for k in (0, 1, 2)], ["A", "B", "C"])

    def test_roles(self):
        level = np.array([0.1, 0.5, 1.0, 0.3, 0.6, 1.0, 0.2])
        slope = np.array([0.0, 0.4, 0.0, 0.0, 0.3, 0.0, -0.5])
        got = structure.roles(level, slope, np.array([8, 8, 16, 8, 4, 16, 8]))
        self.assertEqual(got, ["intro", "build", "peak", "break", "build", "peak", "outro"])

    def test_phrases(self):
        got = structure.phrases([0, 16, 22, 27], 36)
        self.assertEqual(got, [(0, 8, 0), (8, 16, 1), (16, 20, 0), (20, 22, 1), (22, 27, 0),
                               (27, 31, 0), (31, 36, 1)])

    def test_positions(self):
        p = structure.position_series(np.array([2.0, 6.0, 8.0]), np.array([0.0, 2.0, 4.0, 6.0, 7.0, 9.0]))
        np.testing.assert_allclose(p, [-0.5, 0.0, 0.5, 1.0, 1.5, 2.5])

    def test_drop_and_build(self):
        low = np.array([-40.0] * 16 + [-10.0] * 16)
        loud = np.array([-20.0] * 16 + [-8.0] * 16)
        rising = np.concatenate([np.zeros(8), np.linspace(0, 3, 8), np.zeros(16)])
        drops = structure.find_drops(low, loud)
        self.assertEqual([b for b, _ in drops], [16])
        self.assertGreater(drops[0][1], 0.9)
        first, strength = structure.find_build(rising, low, 16)
        self.assertIn(first, (5, 6, 7, 8, 9))
        self.assertGreater(strength, 0.5)
        self.assertIsNone(structure.find_build(np.zeros(32), low, 16))
        self.assertEqual(structure.find_drops(low[:16], loud[:16]), [])

    def test_accent_levels(self):
        rng = np.random.default_rng(3)
        scores = rng.random(400)
        levels = director.accent_levels(scores, 180.0)
        counts = np.bincount(levels.astype(int), minlength=6)
        self.assertEqual(counts.tolist(), [122, 120, 100, 40, 12, 6])
        self.assertTrue(scores[levels == 5].min() > scores[levels == 4].max())
        self.assertEqual(len(director.accent_levels(np.zeros(0), 10.0)), 0)
        s = director.accent_scores(np.array([1.0, 1.0, 1.0]), np.array([0, 3, 3]),
                                   np.array([0, 0, 1.0]), np.array([0, 0, 1.0]), np.zeros(3))
        np.testing.assert_allclose(s, [1.0, 2.5, 4.0])

    def test_climaxes(self):
        loud = np.array([-30.0] * 8 + [-12.0] * 8 + [-20.0] * 8 + [-10.0] * 8 + [-11.0] * 8)
        got = director.find_climaxes(loud)
        self.assertEqual([b for b, _ in got], [8, 24])
        self.assertAlmostEqual(got[0][1], 18.0, delta=0.1)


@unittest.skipUnless(HAVE_BEAT_THIS, "beat_this is not installed")
class Pipeline(unittest.TestCase):
    FORM = [("quiet", 8), ("full", 16), ("quiet", 8), ("other", 8), ("full", 16), ("quiet", 4)]

    @classmethod
    def setUpClass(cls):
        cls._dir = tempfile.TemporaryDirectory()
        cls.dir = Path(cls._dir.name)
        cls.cache = ArtifactCache(cls.dir / "cache")
        y, cls.truth = synth.song(cls.FORM)
        cls.audio = cls.dir / "song.wav"
        synth.write(cls.audio, y)
        cls.ctx = run_analysers(Context(cls.audio, config.load(cls.audio, verbose=False, stems="none"),
                                        cls.cache))

    @classmethod
    def tearDownClass(cls):
        cls._dir.cleanup()

    def boundary_times(self):
        return self.truth["bars"][self.truth["starts"][1:]]

    def test_sections(self):
        sections = self.ctx.events("structure.sections")
        np.testing.assert_allclose(sections.start[1:], self.boundary_times(), atol=0.05)
        letters = [sections.labels[int(l)] for l in sections.label]
        # the quiet passages are one kind and the full ones another; whether the
        # third groove counts as new material or as a variation is left open
        self.assertEqual([letters[i] for i in (0, 1, 2, 4, 5)], ["A", "B", "A", "B", "A"])
        self.assertIn(letters[3], ("B", "C"))
        np.testing.assert_array_equal(sections.attributes["occurrence"][[0, 2, 5]], [1, 2, 3])
        np.testing.assert_array_equal(sections.attributes["bars"][1:5], [16, 8, 8, 16])
        self.assertGreater(sections.attributes["intensity"][1], sections.attributes["intensity"][2])
        roles = self.ctx.events("structure.roles")
        names = [roles.labels[int(l)] for l in roles.label]
        self.assertEqual((names[0], names[1], names[-1]), ("intro", "peak", "outro"))
        self.assertEqual(self.ctx.metadata()["structure"]["form"], " ".join(letters))

    def test_phrases_and_positions(self):
        phrases = self.ctx.events("structure.phrases")
        bars = self.truth["bars"]
        inner = (phrases.start > bars[8] - 0.1) & (phrases.start < bars[24] - 0.1)
        np.testing.assert_allclose(phrases.start[inner], bars[[8, 16]], atol=0.05)   # two phrases of 8
        np.testing.assert_array_equal(phrases.attributes["index"][inner], [0, 1])
        _, position = self.ctx.component("phrase.position")
        self.assertTrue(np.all(np.diff(position) >= -1e-6))
        frame = lambda t: int(round(t / self.ctx.period))       # noqa: E731
        self.assertAlmostEqual(float(position[frame(bars[16])] - position[frame(bars[8])]), 1.0, delta=0.02)
        _, section = self.ctx.component("section.position")
        self.assertAlmostEqual(float(section[frame(bars[24])] - section[frame(bars[8])]), 1.0, delta=0.02)
        loud = phrases.attributes["loudness"]
        self.assertGreater(loud[inner].min(), loud[0] + 6.0)

    def test_drops_builds_and_climaxes(self):
        bars = self.truth["bars"]
        drops = self.ctx.events("structure.drops")
        np.testing.assert_allclose(drops.start, bars[[8, 32]], atol=0.05)
        climaxes = self.ctx.events("director.climaxes")
        self.assertEqual(found(bars[[8, 32]], climaxes.start, 0.05), 2)
        np.testing.assert_array_equal(climaxes.attributes["rank"], np.arange(1, len(climaxes) + 1))

    def test_accents(self):
        accents = self.ctx.events("director.accents")
        level = accents.attributes["level"]
        top = accents.start[level == 5]
        self.assertLessEqual(len(top), 6)
        # the downbeats that open the full sections are among the handful
        self.assertEqual(found(self.truth["bars"][[8, 40]], top, 0.03), 2)
        self.assertGreater((level == 0).sum(), (level == 4).sum())
        _, tension = self.ctx.component("director.tension")
        self.assertTrue(0.0 <= tension.min() and tension.max() <= 1.0)

    def test_file_corrections_and_cues(self):
        out = self.dir / "song.xas"
        args = ["-o", str(out), "--stems", "none", "-q", "--cache", str(self.cache.root)]
        self.assertEqual(main(["analyse", str(self.audio), "--responses", "standard"] + args), 0)
        x = XasFile(out)
        bars = self.truth["bars"]
        at = bars[8] + np.array([0.0, 8.0, 16.0, 31.9])       # the section of 16 bars is 32 s long
        np.testing.assert_allclose(x.sample("baked.section.progress", at + 0.03), [0, 0.25, 0.5, 1.0],
                                   atol=0.03)
        self.assertGreater(float(x.sample("baked.section.arrive", bars[8])), 0.95)
        self.assertLess(float(x.sample("baked.section.arrive", bars[12])), 0.05)
        np.testing.assert_allclose(x.until_next("structure.sections", [bars[10]], unit="bar"), 14.0,
                                   atol=0.1)
        records = x.events("bar.bars")
        quiet, full = records.select(records.start < bars[7]), \
            records.select((records.start > bars[9]) & (records.start < bars[20]))
        self.assertGreater(full.attributes["loudness"].min(), quiet.attributes["loudness"].max() + 6.0)
        self.assertIn("weight", x.events("director.accents").attributes)
        # the draft corrections file lists the sections; edited, it replaces them
        draft = self.dir / "song.xan.toml"
        self.assertEqual(main(["corrections", str(self.audio)] + args[2:] + ["-o", str(draft)]), 0)
        text = draft.read_text(encoding="utf-8")
        self.assertEqual(text.count("[[section]]"), 6)
        first = int(records.attributes["number"][int(np.argmin(np.abs(records.start - bars[0])))])
        edited = "\n".join([
            "[[section]]", f"start_bar = {first}", 'label = "intro"',
            "[[section]]", f"start_bar = {first + 8}", 'label = "chorus"',
            "[[section]]", f"start_bar = {first + 40}", 'label = "chorus"',
            "[[cue]]", 'name = "lights_out"', f"bar = {first + 24}",
            "[[cue]]", 'name = "flash"', "time = 3.25", ""])
        draft.write_text(edited, encoding="utf-8")
        self.assertEqual(main(["analyse", str(self.audio)] + args), 0)
        x = XasFile(out)
        sections = x.events("structure.sections")
        self.assertEqual([sections.labels[int(l)] for l in sections.label], ["intro", "chorus", "chorus"])
        np.testing.assert_allclose(sections.start[1:], bars[[8, 40]], atol=0.05)
        np.testing.assert_array_equal(sections.attributes["occurrence"], [1, 1, 2])
        self.assertEqual(x.descriptor["metadata"]["structure"]["source"], "corrected")
        cues = x.events("cues")
        self.assertEqual([cues.labels[int(l)] for l in cues.label], ["flash", "lights_out"])
        np.testing.assert_allclose(cues.start, [3.25, bars[24]], atol=0.05)
        draft.unlink()


def found(truth, estimate, tolerance=0.02) -> int:
    truth, estimate = np.asarray(truth), np.asarray(estimate)
    if len(truth) == 0 or len(estimate) == 0:
        return 0
    return int((np.abs(truth[:, None] - estimate[None, :]).min(axis=1) <= tolerance).sum())


if __name__ == "__main__":
    unittest.main()
