"""Phase 0: descriptors, onsets, the cache, the CLI and baked responses,
checked on synthetic audio with known content."""
import contextlib
import io
import tempfile
import unittest
from pathlib import Path

import numpy as np

import synth
from sonosthesia_audio_pipeline import analysers  # noqa: F401
from sonosthesia_audio_pipeline import config as config_mod
from sonosthesia_audio_pipeline.__main__ import main
from sonosthesia_audio_pipeline.cache import ArtifactCache
from sonosthesia_audio_pipeline.reader import XasFile
from sonosthesia_audio_pipeline.registry import Config, Context, run_analysers

SR = 44100


def analyse(path, cache=None, **config):
    config.setdefault("profile", "fast")
    config.setdefault("stems", "none")
    ctx = Context(path, Config(verbose=False, **config), cache or ArtifactCache(enabled=False))
    return run_analysers(ctx)


def cli(*args) -> str:
    out = io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
        code = main([str(a) for a in args])
    if code:
        raise AssertionError(f"exit {code}: {out.getvalue()}")
    return out.getvalue()


class Workspace(unittest.TestCase):
    def setUp(self):
        self._dir = tempfile.TemporaryDirectory()
        self.dir = Path(self._dir.name)

    def tearDown(self):
        self._dir.cleanup()

    def wav(self, name, y, sr=SR) -> Path:
        path = self.dir / name
        synth.write(path, y, sr)
        return path


class Descriptors(Workspace):
    def test_loudness_calibration(self):
        # BS.1770: a 1 kHz sine at -20 dBFS in both channels reads -20 LUFS
        y = synth.sine(1000, 4.0, SR, 0.1)
        ctx = analyse(self.wav("sine.wav", np.stack([y, y])))
        _, loud = ctx.component("mix.loudness")
        self.assertAlmostEqual(float(np.median(loud[20:-20])), -20.0, delta=0.15)
        self.assertAlmostEqual(ctx.metadata()["integratedLoudness"], -20.0, delta=0.2)
        _, peak = ctx.component("mix.peak")
        self.assertAlmostEqual(float(np.median(peak[20:-20])), -20.0, delta=0.1)

    def test_bands_and_brightness(self):
        y = synth.sine(100, 3.0, SR, 0.2)
        ctx = analyse(self.wav("low.wav", y))
        level = {b: float(np.median(ctx.component(f"mix.band.{b}")[1][20:-20]))
                 for b in ("sub", "bass", "lowmid", "mid", "air")}
        self.assertAlmostEqual(level["bass"], 20 * np.log10(0.2 / np.sqrt(2)), delta=0.3)
        for other in ("lowmid", "mid", "air"):
            self.assertLess(level[other], level["bass"] - 40)
        _, bright = ctx.component("mix.brightness")
        self.assertLess(float(np.median(bright[20:-20])), 200.0)
        high = analyse(self.wav("high.wav", synth.sine(5000, 3.0, SR, 0.2)))
        self.assertAlmostEqual(float(np.median(high.component("mix.brightness")[1][20:-20])),
                               5000.0, delta=150.0)

    def test_stereo(self):
        y = synth.sine(440, 3.0, SR, 0.2)
        left = analyse(self.wav("left.wav", np.stack([y, 0 * y])))
        self.assertLess(float(np.median(left.component("mix.balance")[1][20:-20])), -0.95)
        centre = analyse(self.wav("centre.wav", np.stack([y, y])))
        self.assertLess(float(np.median(centre.component("mix.width")[1][20:-20])), 0.02)
        wide = analyse(self.wav("wide.wav", np.stack([y, -y])))
        self.assertGreater(float(np.median(wide.component("mix.width")[1][20:-20])), 0.98)

    def test_silence_is_quiet_and_finite(self):
        ctx = analyse(self.wav("silence.wav", np.zeros(SR * 2, np.float32)))
        for track in ctx.all_tracks():
            if hasattr(track, "values") and not isinstance(track.values, dict):
                self.assertTrue(np.all(np.isfinite(track.values)), track.name)
        self.assertEqual(len(ctx.events("mix.onsets")), 0)
        self.assertEqual(float(ctx.component("mix.loudness")[1].max()), -70.0)

    def test_noisiness_and_percussiveness(self):
        rng = np.random.default_rng(0)
        noise = analyse(self.wav("noise.wav", (0.1 * rng.standard_normal(SR * 3)).astype(np.float32)))
        tone = analyse(self.wav("tone.wav", synth.sine(440, 3.0, SR, 0.2)))
        med = lambda c, n: float(np.median(c.component(n)[1][20:-20]))
        self.assertGreater(med(noise, "mix.noisiness"), 0.3)
        self.assertLess(med(tone, "mix.noisiness"), 0.01)
        hits = analyse(self.wav("hits.wav", synth.clicks(np.arange(0.5, 3.0, 0.25), 3.5, SR)))
        self.assertLess(med(tone, "mix.percussiveness"), 0.2)
        self.assertGreater(float(hits.component("mix.percussiveness")[1].max()), 0.8)


class OnsetTiming(Workspace):
    def test_onsets_are_on_time(self):
        rng = np.random.default_rng(5)
        times = np.cumsum(rng.uniform(0.3, 0.7, size=30)) + 0.5
        for sr in (44100, 48000):
            for kind in ("noise", "kick", "tone", "snare", "hat"):
                ctx = analyse(self.wav(f"{kind}{sr}.wav",
                                       synth.clicks(times, times[-1] + 1.0, sr, kind), sr))
                found = ctx.events("mix.onsets").of_channel("full").start
                self.assertEqual(len(found), len(times), f"{kind} {sr}")
                err = found - times
                self.assertLess(abs(err.mean()), 0.003, f"{kind} {sr}: bias {err.mean()}")
                self.assertLess(np.abs(err).max(), 0.008, f"{kind} {sr}")

    def test_bands_separate_kick_from_hat(self):
        y = synth.clicks([1.0, 2.0, 3.0], 4.5, SR, "kick") + synth.clicks([1.5, 2.5, 3.5], 4.5, SR, "hat")
        ev = analyse(self.wav("kit.wav", y)).events("mix.onsets")
        np.testing.assert_allclose(ev.of_channel("low").start, [1.0, 2.0, 3.0], atol=0.012)
        np.testing.assert_allclose(ev.of_channel("high").start, [1.5, 2.5, 3.5], atol=0.012)
        full = ev.of_channel("full")
        self.assertEqual(len(full), 6)
        bright = full.attributes["brightness"]
        self.assertTrue(np.all(bright[::2] < 500) and np.all(bright[1::2] > 4000), bright)


class Pipeline(Workspace):
    def setUp(self):
        super().setUp()
        rng = np.random.default_rng(2)
        t = np.arange(SR * 12) / SR
        swell = 0.05 + 0.25 * (0.5 - 0.5 * np.cos(2 * np.pi * t / 6.0))
        y = (swell * np.sin(2 * np.pi * 220 * t)).astype(np.float32)
        y += synth.clicks(np.arange(0.5, 11.5, 0.5), 12.0, SR, "kick")
        self.audio = self.wav("track.wav", np.stack([y, y]))
        # stems beside the track, in the `<Track> STEMS <NAME>` layout
        self.wav("track STEMS DRUMS.wav", synth.clicks(np.arange(0.5, 11.5, 0.5), 12.0, SR, "kick"))
        self.wav("track STEMS BASS.wav", (swell * np.sin(2 * np.pi * 220 * t)).astype(np.float32))
        self.cache = self.dir / "cache"
        self.out = self.dir / "out" / "track.xas"

    def run_cli(self, command="analyse", *extra):
        return cli(command, self.audio, "-o", self.out, "--profile", "fast",
                   "--cache", self.cache, *extra)

    def test_file_matches_analysis(self):
        log = self.run_cli("analyse", "--responses", "standard")
        self.assertIn("supplied (bass, drums)", log)
        x = XasFile(self.out)
        self.assertAlmostEqual(x.duration, 12.0, places=3)
        self.assertEqual(x.descriptor["stems"], {"mode": "supplied", "names": ["bass", "drums"]})
        self.assertEqual(x.descriptor["licenceMode"], "commercial")
        names = {s["name"] for s in x.signals()}
        for wanted in ("mix.loudness", "mix.band.sub", "drums.loudness", "bass.flux", "mix.onsets",
                       "drums.onsets", "mix.spectrum", "baked.energy", "baked.drums.loudness.fast"):
            self.assertIn(wanted, names)
        ctx = analyse(self.audio, stems="auto")
        _, loud = ctx.component("mix.loudness")
        np.testing.assert_allclose(x.track("mix.loudness").get("mix.loudness"), loud, atol=1e-4)
        drums = x.events("drums.onsets")
        np.testing.assert_allclose(drums.start, np.arange(0.5, 11.5, 0.5), atol=0.008)
        # stems are normalised against the mix, so they compare with each other
        described = {s["name"]: s for s in x.signals()}
        self.assertEqual(described["drums.loudness"]["range"], described["mix.loudness"]["range"])
        self.assertEqual(described["baked.bass.loudness.slow"]["range"],
                         described["baked.mix.loudness.slow"]["range"])

    def test_baked_equals_computed(self):
        """A baked response is what a full reader computes from the facts
        with the recipe stored beside it."""
        self.run_cli("analyse", "--responses", "standard")
        x = XasFile(self.out)
        checked = 0
        for s in x.signals():
            recipe = s.get("recipe")
            if not recipe or recipe["op"] != "window" or not isinstance(recipe["source"], str):
                continue
            track = x.track(s["name"])
            t = track.times
            want = x.window(recipe["source"], t, recipe["width"], recipe["alignment"],
                            recipe.get("shape", "box"), recipe.get("statistic", "mean"))
            got = track.get(s["name"])
            span = max(float(want.max() - want.min()), 1e-6)
            self.assertLess(float(np.abs(got - want).max()), span / 20000 + 2e-3, s["name"])
            checked += 1
        self.assertGreaterEqual(checked, 10)
        density = x.track("baked.mix.onset_density")
        onsets = x.events("mix.onsets", channel="full").start
        at = 6.0
        count = np.sum((onsets > at - 0.5) & (onsets <= at + 0.5))
        self.assertAlmostEqual(float(x.sample("baked.mix.onset_density", at)), count, delta=1.01)
        self.assertEqual(density.components[0].recipe["op"], "rate")

    def test_cache_and_rebake(self):
        first = self.run_cli()
        self.assertIn("features.stft (ran)", first)
        second = self.run_cli()
        self.assertIn("features.stft (cached)", second)
        self.assertNotIn("(ran)", second)
        before = XasFile(self.out)
        self.assertFalse(any(s["name"].startswith("baked.") for s in before.signals()))
        # bake reads nothing but the cache, and picks up new recipes
        recipes = self.dir / "recipes.toml"
        recipes.write_text('[[bake.signal]]\nname = "baked.kick_env"\nop = "window"\n'
                           'source = "mix.band.sub"\nwidth = "200 ms"\nalignment = "leading"\n'
                           'statistic = "maximum"\n', encoding="utf-8")
        log = self.run_cli("bake", "--recipes", recipes)
        self.assertNotIn("(ran)", log)
        after = XasFile(self.out)
        self.assertIn("baked.kick_env", {s["name"] for s in after.signals()})

    def test_corrections_file_supplies_recipes(self):
        (self.dir / "track.xan.toml").write_text(
            '[bake]\npreset = "standard"\n\n[[bake.signal]]\nname = "baked.energy"\nop = "window"\n'
            'source = "mix.loudness"\nwidth = "2 s"\nalignment = "trailing"\n', encoding="utf-8")
        cfg = config_mod.load(self.audio)
        energy = [r for r in cfg.recipes if r["name"] == "baked.energy"]
        self.assertEqual(len(energy), 1)                       # the file's recipe replaced the preset's
        self.assertEqual(energy[0]["width"], "2 s")
        self.assertTrue(any(r["name"] == "baked.drums.loudness.fast" for r in cfg.recipes))

    def test_inspect_export_check_recipes(self):
        self.run_cli("analyse", "--responses", "standard")
        text = cli("inspect", self.out, "-v")
        self.assertIn("mix.onsets", text)
        self.assertIn("features.stft", text)
        cli("export", self.out, "-o", self.dir / "dump")
        self.assertTrue((self.dir / "dump" / "mix.features.csv").exists())
        self.assertTrue((self.dir / "dump" / "events.json").exists())
        self.assertIn("commercial-safe", cli("check", self.out, "--licence", "commercial"))
        self.assertIn("licence mode 'any'", cli("check"))
        toml = cli("recipes", "--preset", "standard", "--stems", "drums")
        import tomllib
        parsed = tomllib.loads(toml)
        self.assertTrue(any(r["name"] == "baked.drums.loudness.fast" for r in parsed["bake"]["signal"]))


if __name__ == "__main__":
    unittest.main()
