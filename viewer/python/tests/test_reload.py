"""Reload on change: the rules, with a clock of the test's own."""
import os
import shutil
import tempfile
import unittest
from pathlib import Path

import fixtures
from sonosthesia_audio_viewer import document, watcher
from sonosthesia_audio_viewer.watcher import GIVE_UP, RETRY, SETTLE, Reloader


class Now:
    def __init__(self):
        self.t = 100.0

    def __call__(self):
        return self.t


class ReloaderTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.whole = fixtures.fast()[1].read_bytes()

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name) / "drums.xas"
        self.path.write_bytes(self.whole)
        self.now = Now()
        self.reloader = Reloader(self.path, clock=self.now)

    def half_written(self) -> None:
        # the pipeline writes the header last: until then it is zeros
        data = bytearray(self.whole[: len(self.whole) // 2])
        data[:64] = bytes(64)
        self.path.write_bytes(bytes(data))

    def test_nothing_happens_while_the_file_is_as_it_was(self):
        self.assertFalse(self.reloader.changed())
        self.assertFalse(self.reloader.pending)
        self.assertEqual(self.reloader.poll(), Reloader.IDLE)

    def test_a_rewritten_file_is_loaded_after_a_moment(self):
        self.path.write_bytes(self.whole)
        at = self.path.stat().st_mtime_ns + 2_000_000_000            # written later, the same size
        os.utime(self.path, ns=(at, at))
        self.assertTrue(self.reloader.changed())
        self.assertEqual(self.reloader.poll(), Reloader.WAIT)       # too early
        self.now.t += SETTLE
        loaded = self.reloader.poll()
        self.assertIsInstance(loaded, document.XasData)
        self.assertIn("mix.loudness", loaded.signals)
        self.assertFalse(self.reloader.pending)
        self.assertFalse(self.reloader.changed())                   # the file that was loaded

    def test_a_half_written_file_is_tried_again(self):
        self.half_written()
        self.assertTrue(self.reloader.changed())
        self.now.t += SETTLE
        self.assertEqual(self.reloader.poll(), Reloader.WAIT)
        self.assertIn("not an XAS v2 file", self.reloader.error)
        self.assertEqual(self.reloader.poll(), Reloader.WAIT)       # not before the next try
        self.path.write_bytes(self.whole)                           # the writer finishes
        self.reloader.changed()
        self.now.t += max(SETTLE, RETRY)
        self.assertIsInstance(self.reloader.poll(), document.XasData)
        self.assertEqual(self.reloader.error, "")

    def test_it_gives_up_after_ten_seconds(self):
        self.half_written()
        self.reloader.changed()
        tries = 0
        result = Reloader.WAIT
        while result == Reloader.WAIT and tries < 1000:
            self.now.t += RETRY
            # the check that runs every second must not start the wait again
            self.assertFalse(self.reloader.changed())
            result = self.reloader.poll()
            tries += 1
        self.assertIsNone(result)
        self.assertAlmostEqual(self.now.t - 100.0, GIVE_UP, delta=2 * RETRY)
        self.assertIn("not an XAS v2 file", self.reloader.error)
        self.assertEqual(self.reloader.poll(), Reloader.IDLE)
        self.assertFalse(self.reloader.changed())                   # the same broken file
        self.path.write_bytes(self.whole)                           # a new write is a new start
        self.assertTrue(self.reloader.changed())
        self.now.t += SETTLE
        self.assertIsInstance(self.reloader.poll(), document.XasData)

    def test_a_file_that_is_gone_is_waited_for(self):
        self.path.unlink()
        self.assertTrue(self.reloader.changed())
        self.now.t += SETTLE
        self.assertEqual(self.reloader.poll(), Reloader.WAIT)
        self.path.write_bytes(self.whole)
        self.now.t += RETRY
        self.assertIsInstance(self.reloader.poll(), document.XasData)


class WhatToReload(unittest.TestCase):
    def test_only_the_xas_side_when_the_audio_is_the_same(self):
        audio, path = fixtures.fast()
        old = document.load_xas(path)
        with tempfile.TemporaryDirectory() as tmp:
            again = Path(tmp) / "drums.wav"
            shutil.copy(audio, again)
            new = document.load_xas(fixtures.analyse(again, profile="fast", stems="none"))
            self.assertEqual(watcher.what_to_reload(old, new), watcher.XAS_ONLY)
            new.source["sha256"] = "0" * 64
            self.assertEqual(watcher.what_to_reload(old, new), watcher.EVERYTHING)
            self.assertEqual(watcher.what_to_reload(None, new), watcher.EVERYTHING)
            old.source.pop("sha256")
            new.source.pop("sha256")
            self.assertEqual(watcher.what_to_reload(old, new), watcher.EVERYTHING)   # nothing to go by


if __name__ == "__main__":
    unittest.main()
