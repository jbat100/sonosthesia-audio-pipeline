import tempfile
import unittest
from pathlib import Path

import numpy as np

from sonosthesia_audio_pipeline.tracks import (Component, ContinuousTrack, EventTrack, Metadata,
                                               SEGMENT, load_tracks, save_tracks)
from sonosthesia_audio_pipeline.xas import XasContainer, crc32c, write_xas

SR = 48000


def _tracks(frames=5000, events=3000):
    rng = np.random.default_rng(0)
    period = 512 / SR
    a = rng.normal(size=frames)
    b = rng.uniform(-3, 7, size=frames)
    spectrum = rng.uniform(-80, 0, size=(frames, 24))
    cont = ContinuousTrack.from_signals("mix.features", period, [
        (Component("mix.a", "dB", range=[-1.0, 1.0]), a),
        (Component("mix.b", "", "uint16", range=[-3.0, 7.0]), b),
        (Component("mix.spectrum", "dB", "uint8", dimension=24), spectrum)])
    slow = ContinuousTrack.from_signals("baked.slow", period * 64, [
        (Component("baked.slow", codec="uint16", baked=True,
                   recipe={"op": "window", "source": "mix.a", "width": "4 s"}), a[::64])])
    start = np.sort(rng.uniform(0, frames * period, size=events))
    ev = EventTrack("mix.onsets", start, rng.uniform(0, 0.2, size=events),
                    rng.integers(0, 3, size=events), None,
                    {"strength": rng.uniform(size=events), "level": rng.uniform(-60, 0, size=events)},
                    channels=["full", "low", "high"])
    seg = EventTrack("sections", [0.0, 10.0, 25.0], [10.0, 15.0, 20.0], None, [0, 1, 0],
                     {"energy": [0.1, 0.9, 0.2]}, labels=["A", "B"], semantics=SEGMENT)
    return [cont, slow, ev, seg], frames * period


class XasRoundTrip(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.path = Path(self.dir.name) / "test.xas"
        self.tracks, self.duration = _tracks()
        self.result = write_xas(self.path, SR, self.duration, self.tracks,
                                {"tool": {"name": "test"}}, chunk_payload=4096)

    def tearDown(self):
        self.dir.cleanup()

    def test_crc32c_check_value(self):
        self.assertEqual(crc32c(b"123456789"), 0xE3069283)

    def test_header_and_descriptor(self):
        xas = XasContainer(self.path)
        self.assertEqual((xas.major, xas.sample_rate), (2, SR))
        self.assertAlmostEqual(xas.duration, self.duration, places=4)
        self.assertEqual(xas.descriptor["tool"], {"name": "test"})
        self.assertEqual([s["name"] for s in xas.descriptor["streams"]],
                         ["mix.features", "baked.slow", "mix.onsets", "sections"])
        self.assertGreater(xas.chunk_count, 10)
        self.assertEqual(self.path.stat().st_size, self.result["bytes"])

    def test_continuous_values(self):
        cont, slow = XasContainer(self.path).tracks()[:2]
        src = self.tracks[0]
        self.assertEqual(cont.frames, src.frames)
        self.assertAlmostEqual(cont.period, src.period, places=9)
        np.testing.assert_array_equal(cont.get("mix.a"), src.get("mix.a"))           # float32 exact
        self.assertLess(np.abs(cont.get("mix.b") - src.get("mix.b")).max(), 10.0 / 65535)
        self.assertLess(np.abs(cont.get("mix.spectrum") - src.get("mix.spectrum")).max(), 80.0 / 255)
        self.assertEqual(cont.component("mix.spectrum").dimension, 24)
        self.assertEqual(cont.component("mix.b").range, [-3.0, 7.0])
        self.assertTrue(slow.component("baked.slow").baked)
        self.assertEqual(slow.component("baked.slow").recipe["width"], "4 s")
        self.assertAlmostEqual(slow.period, src.period * 64, places=9)

    def test_events(self):
        ev, seg = XasContainer(self.path).tracks()[2:]
        src = self.tracks[2]
        self.assertEqual(len(ev), len(src))
        self.assertLess(np.abs(ev.start - src.start).max(), 0.51 / SR)
        self.assertLess(np.abs(ev.duration - src.duration).max(), 0.51 / SR)
        np.testing.assert_array_equal(ev.channel, src.channel)
        np.testing.assert_array_equal(ev.attributes["level"], src.attributes["level"])
        self.assertEqual(ev.channels, ["full", "low", "high"])
        self.assertEqual(seg.semantics, SEGMENT)
        self.assertEqual(seg.label_names(), ["A", "B", "A"])
        np.testing.assert_allclose(seg.end, [10.0, 25.0, 45.0], atol=1e-4)

    def test_chunks_are_ordered_and_aligned(self):
        xas = XasContainer(self.path)
        entries = sorted((e[2], e[0]) for es in xas.index.values() for e in es)
        firsts = [first for _, first in entries]
        self.assertEqual(firsts, sorted(firsts))               # file order is time order
        self.assertTrue(all(offset % 8 == 0 for offset, _ in entries))

    def test_corruption_is_detected(self):
        data = bytearray(self.path.read_bytes())
        xas = XasContainer(self.path)
        offset = xas.index[0][3][2] + 48 + 5                   # inside a chunk payload
        data[offset] ^= 0xFF
        self.path.write_bytes(bytes(data))
        with self.assertRaises(ValueError):
            XasContainer(self.path).read_stream(0)
        data[2] ^= 0xFF                                        # magic
        self.path.write_bytes(bytes(data))
        with self.assertRaises(ValueError):
            XasContainer(self.path)


class ArtifactRoundTrip(unittest.TestCase):
    def test_save_and_load_tracks(self):
        tracks, _ = _tracks(200, 50)
        tracks.append(Metadata("m", {"a": 1, "b": [1, 2]}))
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "x.npz"
            save_tracks(path, tracks)
            loaded = load_tracks(path)
        self.assertEqual([t.name for t in loaded], [t.name for t in tracks])
        np.testing.assert_array_equal(loaded[0].values, tracks[0].values)
        np.testing.assert_array_equal(loaded[2].start, tracks[2].start)
        self.assertEqual(loaded[3].labels, ["A", "B"])
        self.assertEqual(loaded[4].values, {"a": 1, "b": [1, 2]})
        self.assertEqual(loaded[1].components[0].recipe["op"], "window")


if __name__ == "__main__":
    unittest.main()
