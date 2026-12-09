"""Phase 5: affect proxies and the timbre trajectory."""
import importlib.util
import tempfile
import unittest
from pathlib import Path

import numpy as np

import synth
from sonosthesia_audio_pipeline import analysers  # noqa: F401
from sonosthesia_audio_pipeline import config
from sonosthesia_audio_pipeline.__main__ import main
from sonosthesia_audio_pipeline.analysers import mood
from sonosthesia_audio_pipeline.cache import ArtifactCache
from sonosthesia_audio_pipeline.reader import XasFile
from sonosthesia_audio_pipeline.registry import Context, run_analysers

HAVE_BEAT_THIS = importlib.util.find_spec("beat_this") is not None


class Functions(unittest.TestCase):
    def test_unit(self):
        np.testing.assert_allclose(mood.unit([50, 60, 120, 180, 300], 60, 180), [0, 0, 0.5, 1, 1])
        np.testing.assert_allclose(mood.unit([500, 1000, 2000, 4000], 500, 4000, log=True),
                                   [0, 1 / 3, 2 / 3, 1], atol=1e-9)

    def test_mix_parts(self):
        ones, zeros = np.ones(4), np.zeros(4)
        weights = {"a": 0.5, "b": 0.3, "c": 0.2}
        np.testing.assert_allclose(mood.mix_parts({"a": ones, "b": ones, "c": ones}, weights), 1.0)
        np.testing.assert_allclose(mood.mix_parts({"a": zeros, "b": zeros, "c": zeros}, weights), -1.0)
        np.testing.assert_allclose(mood.mix_parts({"a": ones, "b": zeros, "c": zeros}, weights), 0.0)
        # a missing part is left out, and the others keep their ratios
        np.testing.assert_allclose(mood.mix_parts({"a": ones, "b": zeros}, weights), 2 * 0.5 / 0.8 - 1)

    def test_smooth(self):
        x = np.zeros(400)
        x[200:] = 1.0
        y = mood.smooth(x, 0.1, 8.0)
        self.assertAlmostEqual(float(y[200]), 0.5, delta=0.02)
        self.assertLess(y[150], 0.01)
        self.assertGreater(y[250], 0.99)
        self.assertTrue(np.all(np.diff(y) >= -1e-9))
        # with weights, frames without weight do not count
        values = np.where(np.arange(400) % 2 == 0, 10.0, 0.0)
        weight = (np.arange(400) % 2 == 0).astype(float)
        np.testing.assert_allclose(mood.smooth(values, 0.1, 8.0, weight=weight), 10.0)
        np.testing.assert_allclose(mood.smooth(values, 0.1, 8.0, weight=np.zeros(400)), 0.0)

    def test_principal_axes(self):
        rng = np.random.default_rng(2)
        points = rng.standard_normal((500, 5)) * np.array([10.0, 3.0, 1.0, 0.1, 0.1])
        axes, share = mood.principal_axes(points)
        np.testing.assert_allclose(np.abs(axes), np.eye(5)[:3], atol=0.06)
        self.assertTrue(np.all(axes[np.arange(3), np.arange(3)] > 0))      # the largest loading is positive
        self.assertTrue(share[0] > share[1] > share[2])
        self.assertAlmostEqual(float(share.sum()), 1.0, delta=0.01)
        again, _ = mood.principal_axes(points[::-1])
        np.testing.assert_allclose(again, axes, atol=1e-6)

    def test_timbre_returns_to_the_same_place(self):
        rng = np.random.default_rng(4)
        bands = np.arange(24)
        dark, bright, hollow = -2.0 * bands, -0.5 * bands, -np.abs(bands - 12.0) * 2.0
        kinds = [dark] * 40 + [bright] * 40 + [dark] * 40 + [hollow] * 40
        spectrum = np.array(kinds) + 0.3 * rng.standard_normal((160, 24))
        spectrum[40:80] += 12.0                         # the level does not count
        sounding = np.ones(160, dtype=bool)
        sounding[150:] = False
        positions, share, reach = mood.timbre_positions(spectrum, sounding)
        self.assertEqual(positions.shape, (160, 3))
        self.assertTrue(0.0 <= positions.min() and positions.max() <= 1.0)
        centre = lambda a, z: positions[a:z].mean(axis=0)          # noqa: E731
        self.assertLess(np.linalg.norm(centre(0, 40) - centre(80, 120)), 0.05)
        self.assertGreater(np.linalg.norm(centre(0, 40) - centre(40, 80)), 0.3)
        self.assertGreater(np.linalg.norm(centre(0, 40) - centre(120, 150)), 0.3)
        np.testing.assert_allclose(positions[150:] - positions[149], 0.0, atol=1e-12)   # held in silence
        self.assertGreater(share[:2].sum(), 0.9)
        self.assertTrue(reach[0] > reach[1] > 0)
        still, _, _ = mood.timbre_positions(spectrum, np.zeros(160, dtype=bool))
        np.testing.assert_allclose(still, 0.5)


@unittest.skipUnless(HAVE_BEAT_THIS, "beat_this is not installed")
class Pipeline(unittest.TestCase):
    FORM = [("quiet", 8), ("full", 16), ("quiet", 8), ("full", 8)]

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

    def section_mean(self, name, index, margin=4.0):
        track, values = self.ctx.component(name)
        lines = self.truth["bars"]
        starts = self.truth["starts"] + [len(lines) - 1]
        a = int((lines[starts[index]] + margin) / track.period)
        z = int((lines[starts[index + 1]] - margin) / track.period)
        return values[a:z].mean(axis=0)

    def test_arousal_follows_the_sections(self):
        track, arousal = self.ctx.component("mood.arousal")
        self.assertAlmostEqual(track.period, self.ctx.period * 16)
        self.assertTrue(-1.0 <= arousal.min() and arousal.max() <= 1.0)
        quiet = [self.section_mean("mood.arousal", i) for i in (0, 2)]
        full = [self.section_mean("mood.arousal", i) for i in (1, 3)]
        self.assertGreater(min(full), max(quiet) + 0.3)
        self.assertAlmostEqual(quiet[0], quiet[1], delta=0.1)
        meta = self.ctx.metadata()["mood"]
        self.assertEqual(set(meta["parts"]["arousal"]), {"loudness", "density", "brightness", "tempo"})
        self.assertEqual(set(meta["parts"]["valence"]), {"majorness", "consonance", "brightness", "tempo"})
        self.assertAlmostEqual(meta["arousal"], float(arousal.mean()), delta=0.1)

    def test_timbre_position(self):
        track = self.ctx.track("timbre.position")
        self.assertEqual(track.components[0].dimension, 3)
        self.assertTrue(0.0 <= track.values.min() and track.values.max() <= 1.0)
        quiet = [self.section_mean("timbre.position", i) for i in (0, 2)]
        full = [self.section_mean("timbre.position", i) for i in (1, 3)]
        self.assertLess(np.linalg.norm(quiet[0] - quiet[1]), 0.1)
        self.assertLess(np.linalg.norm(full[0] - full[1]), 0.1)
        self.assertGreater(np.linalg.norm(quiet[0] - full[0]), 0.4)
        timbre = self.ctx.metadata()["timbre"]
        self.assertEqual(len(timbre["explained"]), 3)
        self.assertGreater(timbre["explained"][0], timbre["explained"][2])

    def test_file(self):
        out = self.dir / "song.xas"
        args = ["-o", str(out), "--stems", "none", "-q", "--cache", str(self.cache.root)]
        self.assertEqual(main(["analyse", str(self.audio)] + args), 0)
        x = XasFile(out)
        lines = self.truth["bars"]
        quiet, full = (float(x.sample("mood.arousal", lines[b])) for b in (4, 16))
        self.assertGreater(full, quiet + 0.3)
        position = np.asarray(x.sample("timbre.position", lines[16])).reshape(-1)
        self.assertEqual(position.shape, (3,))
        np.testing.assert_allclose(position, self.section_mean("timbre.position", 1), atol=0.15)
        self.assertIn("mood", x.descriptor["metadata"])


@unittest.skipUnless(HAVE_BEAT_THIS, "beat_this is not installed")
class Valence(unittest.TestCase):
    def test_major_against_minor(self):
        found = {}
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            for name, chords in (("major", ["C", "G", "F", "C"] * 5), ("minor", ["Am", "Dm", "Em", "Am"] * 5)):
                y, _ = synth.progression(chords)
                audio = folder / f"{name}.wav"
                synth.write(audio, y)
                ctx = run_analysers(Context(audio, config.load(audio, verbose=False, stems="none"),
                                            ArtifactCache(folder / "cache")))
                _, valence = ctx.component("mood.valence")
                self.assertTrue(-1.0 <= valence.min() and valence.max() <= 1.0)
                found[name] = float(np.median(valence))
        self.assertGreater(found["major"], found["minor"] + 0.3, found)


if __name__ == "__main__":
    unittest.main()
