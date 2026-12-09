import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from sonosthesia_audio_pipeline import conformance
from sonosthesia_audio_pipeline.reader import XasFile
from sonosthesia_audio_pipeline.xas import CODEC_MAX


def _quant_step(xas: XasFile, name: str) -> float:
    """Size of one quantisation step of a component; 0 for float32."""
    for stream in xas.descriptor["streams"]:
        for c in stream.get("components", []):
            if c["name"] == name and c["codec"] in CODEC_MAX:
                lo, hi = c["quant"]
                return (hi - lo) / CODEC_MAX[c["codec"]]
    return 0.0


def _filters(recipe: dict) -> dict:
    minimum = {key[4:]: recipe[key] for key in ("min_level", "min_weight") if key in recipe}
    return {"channel": recipe.get("channel"), "label": recipe.get("label"),
            "minimum": minimum or None}


def _select(xas: XasFile, recipe: dict):
    """The records a recipe keeps. Recipes take lists of labels; the reader
    takes one, so a list is applied here."""
    f = _filters(recipe)
    label = f["label"]
    if isinstance(label, list):
        track = xas._filtered(recipe["source"], f["channel"], None, f["minimum"])
        return track.select(np.isin(track.label, [track.labels.index(l) for l in label]))
    return xas._filtered(recipe["source"], f["channel"], label, f["minimum"])


def _from_reader(xas: XasFile, recipe: dict, t: np.ndarray):
    """What a full reader computes for a recipe at times t, and the error the
    quantisation of its sources allows."""
    op = recipe["op"]
    if op == "window":
        source = recipe["source"]
        value = xas.window(source, t, recipe.get("width", 1.0), recipe.get("alignment", "trailing"),
                           recipe.get("shape", "box"), recipe.get("statistic", "mean"),
                           recipe.get("offset", 0.0))
        return value, _quant_step(xas, source) / 2
    if op in ("difference", "ratio"):
        a, ea = _operand(xas, recipe["a"], t)
        b, eb = _operand(xas, recipe["b"], t)
        if op == "difference":
            return a - b, ea + eb
        ok = np.abs(b) > 1e-9
        return np.where(ok, a / np.where(ok, b, 1.0), 0.0), ea + eb
    if isinstance(recipe.get("label"), list):
        return None, 0.0            # checked through the expected values of single labels
    f = _filters(recipe)
    source = recipe["source"]
    if op == "rate":
        return xas.rate(source, t, recipe.get("width", 1.0), recipe.get("alignment", "trailing"), **f), 0.0
    if op == "envelope":
        curve = recipe.get("curve", "linear")
        return xas.envelope(
            source, t, recipe.get("attack", 0.0), recipe.get("hold", 0.0), recipe.get("decay", "200 ms"),
            recipe.get("lead", 0.0), recipe.get("attack_curve", curve), recipe.get("decay_curve", curve),
            recipe.get("scale_by"), recipe.get("scale_range", (0.0, 1.0)),
            recipe.get("combine", "maximum"), **f), 0.0
    if op == "approach":
        curve = recipe.get("curve", "linear")
        return xas.approach(source, t, recipe.get("length", "1 bar"), curve, recipe.get("release", 0.0),
                            recipe.get("release_curve", curve), **f), 0.0
    if op == "proximity":
        measure = recipe.get("measure", "until_next")
        if measure == "progress":
            return xas.progress(source, t, f["channel"]), 0.0
        fn = xas.since_previous if measure == "since_previous" else xas.until_next
        value = fn(source, t, recipe.get("unit", "seconds"), f["channel"], f["label"])
        if recipe.get("clamp") is not None:
            value = np.minimum(value, recipe["clamp"])
        return value, 0.0
    raise AssertionError(op)


def _operand(xas: XasFile, source, t):
    if isinstance(source, dict):
        return _from_reader(xas, source, t)
    return xas.sample(source, t), _quant_step(xas, source) / 2


class Conformance(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dir = tempfile.TemporaryDirectory()
        cls.result = conformance.write(cls.dir.name, "test")
        cls.xas = XasFile(cls.result["xas"])

    @classmethod
    def tearDownClass(cls):
        cls.dir.cleanup()

    def test_is_deterministic(self):
        with tempfile.TemporaryDirectory() as other:
            again = conformance.write(other, "test")
            for key in ("xas", "expected"):
                self.assertEqual(Path(self.result[key]).read_bytes(), Path(again[key]).read_bytes())

    def test_covers_the_format(self):
        codecs, interpolations, dimensions, semantics = set(), set(), set(), set()
        starts = set()
        for stream in self.xas.descriptor["streams"]:
            if stream["kind"] == "continuous":
                starts.add(stream["firstTick"])
                for c in stream["components"]:
                    codecs.add(c["codec"])
                    interpolations.add(c["interpolation"])
                    dimensions.add(c.get("dimension", 1))
            else:
                semantics.add(stream["semantics"])
        self.assertEqual(codecs, {"float32", "uint16", "uint8"})
        self.assertEqual(interpolations, {"linear", "step", "wrap"})
        self.assertTrue({1, 2, 3, 4, 8} <= dimensions)
        self.assertEqual(semantics, {"point", "segment"})
        self.assertGreater(len(starts), 1)
        baked_ops = {r["op"] for r in conformance.response_recipes()}
        self.assertEqual(baked_ops, {"window", "rate", "envelope", "approach", "proximity",
                                     "difference", "ratio"})
        self.assertEqual(len(self.xas.descriptor["baked"]), len(conformance.response_recipes()))

    def test_events_lie_on_ticks(self):
        tracks, _, _ = conformance.build_tracks()
        for track in tracks:
            if track.kind == "event":
                ticks = np.rint(track.start * conformance.SR)
                np.testing.assert_array_equal(track.start, ticks / conformance.SR, err_msg=track.name)

    def test_expected_values_are_listed(self):
        with open(self.result["expected"], encoding="utf-8") as f:
            expected = json.load(f)
        ops = {case["op"] for case in expected["cases"]}
        self.assertEqual(ops, {"sample", "normalised", "events_in", "segment_at", "since_previous",
                               "until_next", "window", "span", "envelope", "approach", "rate"})
        for case in expected["cases"]:
            self.assertTrue(np.all(np.isfinite(np.asarray(case["expected"], dtype=np.float64))),
                            case["op"])

    def test_baked_streams_equal_the_reader(self):
        """A response computed from the facts in the file equals the stream
        the recipe baked, up to the quantisation of both."""
        checked = 0
        for stream in self.xas.descriptor["streams"]:
            if stream.get("source") != "baked":
                continue
            comp = stream["components"][0]
            track = self.xas.track(comp["name"])
            stored = track.get(comp["name"]).astype(np.float64)
            value, source_error = _from_reader(self.xas, comp["recipe"], track.times)
            if value is None:
                value = self._multi_label(comp["recipe"], track.times)
            tolerance = _quant_step(self.xas, comp["name"]) / 2 + source_error
            tolerance = tolerance * 1.001 + 1e-5 * max(1.0, float(np.abs(stored).max()))
            worst = float(np.abs(value - stored).max())
            self.assertLessEqual(worst, tolerance, comp["name"])
            checked += 1
        self.assertEqual(checked, len(conformance.response_recipes()))

    def _multi_label(self, recipe: dict, t):
        from sonosthesia_audio_pipeline import ops
        track = _select(self.xas, recipe)
        at = track.start
        a = self.xas._seconds(recipe.get("attack", 0.0), at, "back")
        h = self.xas._seconds(recipe.get("hold", 0.0), at, "forward")
        d = self.xas._seconds(recipe.get("decay", "200 ms"), at, "forward")
        l = self.xas._seconds(recipe.get("lead", 0.0), at, "back")
        return ops.envelope_series(t, at, np.ones(len(at)), a, h, d, l)


if __name__ == "__main__":
    unittest.main()
