"""Phase 5: semantic axes and tags from a text-audio embedding."""
import importlib.util
import tempfile
import unittest
from pathlib import Path

import numpy as np

import synth
from sonosthesia_audio_pipeline import analysers  # noqa: F401
from sonosthesia_audio_pipeline import config
from sonosthesia_audio_pipeline.__main__ import main
from sonosthesia_audio_pipeline.analysers import semantic
from sonosthesia_audio_pipeline.cache import ArtifactCache
from sonosthesia_audio_pipeline.reader import XasFile
from sonosthesia_audio_pipeline.registry import AnalysisError, Context, run_analysers

HAVE_BEAT_THIS = importlib.util.find_spec("beat_this") is not None


def model_at_hand() -> bool:
    """True when the model can be used without downloading anything."""
    if importlib.util.find_spec("transformers") is None:
        return False
    try:
        from huggingface_hub import try_to_load_from_cache
        return isinstance(try_to_load_from_cache(semantic.CHECKPOINT, "config.json"), str)
    except Exception:
        return False


def unit(v):
    v = np.asarray(v, dtype=np.float64)
    return v / np.linalg.norm(v)


class Functions(unittest.TestCase):
    def test_axes_from_configuration(self):
        self.assertEqual(semantic.read_axes(None), semantic.AXES)
        self.assertEqual(semantic.read_axes({}), semantic.AXES)
        given = {"warm_cold": [" warm analogue sound ", "cold digital sound"]}
        self.assertEqual(semantic.read_axes(given), {"warm_cold": ["warm analogue sound", "cold digital sound"]})
        for bad in ({"a": ["only one"]}, {"a": "calm"}, {"a": ["x", ""]}, {"two words": ["x", "y"]},
                    {"a": ["x", 3]}):
            with self.assertRaises(AnalysisError):
                semantic.read_axes(bad)

    def test_tags_from_configuration(self):
        self.assertEqual(semantic.read_tags(None), semantic.TAGS)
        groups = semantic.read_tags({"genre": ["gabber", " breakcore "], "mood": [], "place": ["cave", "hall"]})
        self.assertEqual(groups["genre"], ["gabber", "breakcore"])
        self.assertNotIn("mood", groups)                       # an empty list switches a group off
        self.assertEqual(groups["place"], ["cave", "hall"])
        self.assertEqual(groups["instrument"], semantic.TAGS["instrument"])
        with self.assertRaises(AnalysisError):
            semantic.read_tags({"genre": "techno"})

    def test_axis_values(self):
        negative, positive = unit([1, 0, 0]), unit([0, 1, 0])
        audio = np.array([negative, positive, unit([1, 1, 0]), unit([0, 0, 1]), unit([1, 2, 0])])
        values = semantic.axis_values(audio, negative, positive)
        self.assertLess(values[0], -0.99)
        self.assertGreater(values[1], 0.99)
        np.testing.assert_allclose(values[2:4], 0.0, atol=1e-9)
        self.assertTrue(0.0 < values[4] < values[1])
        soft = semantic.axis_values(audio, negative, positive, sharpness=1.0)
        self.assertLess(abs(soft[4]), abs(values[4]))

    def test_tag_scores(self):
        texts = np.array([unit([1, 0, 0]), unit([0, 1, 0]), unit([0, 0, 1])])
        scores = semantic.tag_scores(unit([3, 1, 0]), texts, 10.0)
        self.assertAlmostEqual(float(scores.sum()), 1.0)
        self.assertTrue(scores[0] > scores[1] > scores[2])
        np.testing.assert_allclose(semantic.tag_scores(unit([1, 1, 1]), texts, 10.0), 1 / 3)
        np.testing.assert_allclose(semantic.tag_scores(unit([3, 1, 0]), texts, 0.0), 1 / 3)

    def test_positions(self):
        rng = np.random.default_rng(3)
        centres = np.array([unit([1, 0, 0, 0, 0, 0]), unit([0, 1, 0, 0, 0, 0]), unit([0, 0, 1, 0, 0, 0])])
        kinds = [0] * 20 + [1] * 20 + [0] * 20 + [2] * 20
        vectors = centres[kinds] + 0.01 * rng.standard_normal((80, 6))
        sounding = np.ones(80, dtype=bool)
        sounding[75:] = False
        where, share = semantic.positions(vectors, sounding)
        self.assertEqual(where.shape, (80, 3))
        self.assertTrue(0.0 <= where.min() and where.max() <= 1.0)
        centre = lambda a, z: where[a:z].mean(axis=0)          # noqa: E731
        self.assertLess(np.linalg.norm(centre(0, 20) - centre(40, 60)), 0.05)
        self.assertGreater(np.linalg.norm(centre(0, 20) - centre(20, 40)), 0.3)
        self.assertGreater(np.linalg.norm(centre(0, 20) - centre(60, 75)), 0.3)
        np.testing.assert_allclose(where[75:] - where[74], 0.0, atol=1e-12)
        self.assertGreater(share[:2].sum(), 0.9)
        np.testing.assert_allclose(semantic.positions(vectors, np.zeros(80, dtype=bool))[0], 0.5)


@unittest.skipUnless(HAVE_BEAT_THIS and model_at_hand(),
                     "needs beat_this, transformers and the CLAP model in the local cache")
class Pipeline(unittest.TestCase):
    FORM = [("quiet", 8), ("full", 12), ("quiet", 6)]

    @classmethod
    def setUpClass(cls):
        cls._dir = tempfile.TemporaryDirectory()
        cls.dir = Path(cls._dir.name)
        cls.cache = ArtifactCache(cls.dir / "cache")
        y, cls.truth = synth.song(cls.FORM)
        cls.audio = cls.dir / "song.wav"
        synth.write(cls.audio, y)
        cls.ctx = cls.run_full()

    @classmethod
    def run_full(cls):
        cfg = config.load(cls.audio, verbose=False, stems="none", profile="full")
        return run_analysers(Context(cls.audio, cfg, cls.cache))

    @classmethod
    def tearDownClass(cls):
        cls._dir.cleanup()

    def test_axes_position_and_tags(self):
        track = self.ctx.track("mood.axes")
        self.assertEqual([c.name for c in track.components], [f"mood.axis.{k}" for k in semantic.AXES])
        self.assertAlmostEqual(track.period, 2.0, delta=0.02)
        self.assertTrue(-1.0 <= track.values.min() and track.values.max() <= 1.0)
        self.assertGreater(float(np.ptp(track.values, axis=0).max()), 0.1)      # something moves
        position = self.ctx.track("semantic.position")
        self.assertEqual(position.values.shape, (track.frames, 3))
        lines = self.truth["bars"]
        at = lambda b: position.values[int(round(lines[b] / position.period))]      # noqa: E731
        self.assertLess(np.linalg.norm(at(4) - at(23)), np.linalg.norm(at(4) - at(14)))   # quiet, quiet, full
        meta = self.ctx.metadata()["semantic"]
        self.assertEqual(meta["model"], semantic.CHECKPOINT)
        self.assertEqual(set(meta["tags"]), set(semantic.TAGS))
        for group, best in meta["tags"].items():
            self.assertEqual(len(best), 3)
            self.assertIn(best[0][0], semantic.TAGS[group])
            self.assertTrue(best[0][1] >= best[1][1] >= best[2][1] > 0.0)
        # the embeddings stay in the cache and out of the file
        self.assertFalse(self.ctx.track("embedding.clap").export)
        self.assertNotIn("checkpoint", self.ctx.metadata())

    def test_file_and_axes_of_the_track(self):
        out = self.dir / "song.xas"
        args = ["-o", str(out), "--stems", "none", "-q", "--cache", str(self.cache.root), "--profile", "full"]
        self.assertEqual(main(["analyse", str(self.audio)] + args), 0)
        x = XasFile(out)
        names = [s["name"] for s in x.signals()]
        self.assertIn("mood.axis.calm_aggressive", names)
        self.assertFalse([n for n in names if n.startswith("embedding")])
        self.assertEqual(np.asarray(x.sample("semantic.position", 5.0)).reshape(-1).shape, (3,))
        self.assertIn("semantic", x.descriptor["metadata"])
        # axes written beside the track replace the built-in ones; the embeddings are not made again
        corrections = self.dir / "song.xan.toml"
        corrections.write_text("\n".join([
            "[axes]", 'low_high = ["deep low bass notes", "high pitched notes"]', "",
            "[tags]", 'genre = ["drum loop", "orchestra"]', "mood = []", ""]), encoding="utf-8")
        try:
            ctx = self.run_full()
            self.assertEqual(ctx.keys["embedding"], self.ctx.keys["embedding"])
            self.assertNotEqual(ctx.keys["semantic"], self.ctx.keys["semantic"])
            self.assertEqual([c.name for c in ctx.track("mood.axes").components], ["mood.axis.low_high"])
            meta = ctx.metadata()["semantic"]
            self.assertEqual(meta["axes"]["low_high"]["positive"], "high pitched notes")
            self.assertEqual({t for t, _ in meta["tags"]["genre"]}, {"drum loop", "orchestra"})
            self.assertNotIn("mood", meta["tags"])
        finally:
            corrections.unlink()


if __name__ == "__main__":
    unittest.main()
