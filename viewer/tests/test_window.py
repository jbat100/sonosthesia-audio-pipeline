"""The window, without a screen and without an audio device: it builds,
every page builds and is painted, and a rewritten file is loaded again
with the view as it was."""
import os
import shutil
import sys
import tempfile
import time
import unittest
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6 import QtCore, QtWidgets  # noqa: E402

import fixtures  # noqa: E402
from sonosthesia_audio_viewer import document  # noqa: E402
from sonosthesia_audio_viewer.ui import theme  # noqa: E402
from sonosthesia_audio_viewer.ui.window import MainWindow  # noqa: E402


class WindowCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
        theme.apply(cls.app)

    def setUp(self):
        # an exception in a slot or in a paint is printed by Qt, not raised:
        # collect them so that the test fails
        self.errors = []
        self._hook = sys.excepthook
        sys.excepthook = lambda kind, value, trace: self.errors.append(f"{kind.__name__}: {value}")
        self.addCleanup(self._restore_hook)

    def _restore_hook(self):
        sys.excepthook = self._hook
        self.assertEqual(self.errors, [])

    def window(self, watch=False) -> MainWindow:
        window = MainWindow(settings=None, watch=watch, audio_output=False)
        window.resize(1200, 800)
        window.show()
        self.addCleanup(self.close, window)
        return window

    def close(self, window) -> None:
        window.close()
        window.deleteLater()
        self.app.processEvents()

    def spin(self, seconds=0.05, until=None) -> bool:
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline:
            self.app.processEvents(QtCore.QEventLoop.ProcessEventsFlag.AllEvents, 20)
            if until is not None and until():
                return True
        return until is None

    def copy_of(self, made) -> tuple:
        audio, xas = made()
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        folder = Path(tmp.name) / "track"
        shutil.copytree(audio.parent, folder)
        return folder / audio.name, folder / xas.name


class Building(WindowCase):
    def test_an_empty_window(self):
        window = self.window()
        self.assertEqual([page.name for page in window.pages], ["Overview"])
        self.spin()
        window.toggle_play()                    # nothing to play: nothing happens
        window.seek(3.0)
        self.assertEqual(window.position(), 0.0)
        self.assertFalse(window.grab().isNull())

    def test_what_is_not_a_track_is_refused_in_the_status_bar(self):
        window = self.window()
        self.assertFalse(window.open_paths([str(Path(__file__))]))
        self.assertNotEqual(window.statusBar().currentMessage(), "")

    def test_every_page_of_a_standard_file(self):
        audio, xas = fixtures.standard()
        window = self.window()
        self.assertTrue(window.open_paths([str(xas)]))       # the audio is found beside it
        window.wait_for_load()
        doc = window.doc
        self.assertEqual(window.pair.audio, audio)
        self.assertIsNotNone(doc.xas)
        self.assertIsNotNone(doc.audio)
        self.assertIsNotNone(doc.pyramid)
        self.assertIsNotNone(doc.spectrogram)
        self.assertEqual([(c.key, c.ok) for c in doc.checks],
                         [("hash", True), ("rate", True), ("length", True), ("checksums", True)])
        self.assertEqual(doc.problems(), [])
        self.assertTrue(window.banner.isHidden())
        self.assertIsNone(window.watcher)
        names = [page.name for page in window.pages]
        self.assertEqual(names[0], "Overview")
        self.assertIn("Baked", names)
        window.time_range.set(2.0, 12.0)
        for name in names:
            window.show_page(name)
            if name == "All":
                window._ticks_changed(list(doc.xas.signals))
            view = window.page_view
            self.assertEqual(window.state.page, name)
            self.assertEqual(len(view.lanes), len(window.current_page().lanes), name)
            self.assertGreater(len(view.lanes), 0, name)
            window.seek(5.0)
            self.spin()
            self.assertEqual([line.value() for line in view.lines], [5.0] * len(view.lanes), name)
            self.assertFalse(window.grab().isNull())
            span = view.lanes[0].vb.viewRange()[0]
            self.assertAlmostEqual(span[0], 2.0, delta=0.01, msg=name)
            self.assertAlmostEqual(span[1], 12.0, delta=0.01, msg=name)
            view.values_at(5.0)
            self.assertEqual(self.errors, [], name)
        self.assertEqual(len(window.page_view.lanes), len(doc.xas.signals))     # still "All"
        # the summary of the overview is that of the file
        window.show_page("Overview")
        self.assertIsNotNone(window.summary_view)
        self.assertEqual(window.summary_view.count(), 4)
        # raw and normalised, bar lines, zoom and the steps from record to record
        window.show_page("Time")
        window.transport.normalised.setChecked(True)
        window.transport.grid.setChecked(True)
        self.spin()
        self.assertTrue(window.state.normalised and window.state.grid)
        window.zoom(0.5)
        self.assertAlmostEqual(window.time_range.width, 5.0, delta=0.01)
        window.zoom_all()
        self.assertAlmostEqual(window.time_range.width, doc.duration, delta=0.01)
        bars = window.metre.bar_times
        window.seek(float(bars[3]) + 0.1)
        window.step_record(1)
        self.assertAlmostEqual(window.position(), float(bars[4]), places=3)
        window.step_record(-1)
        self.assertAlmostEqual(window.position(), float(bars[3]), places=3)
        window.stop()
        self.assertEqual(window.position(), 0.0)
        self.assertFalse(window.grab().isNull())

    def test_audio_alone_then_its_xas_file(self):
        audio, xas = fixtures.fast()
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        alone = Path(tmp.name) / "a" / audio.name
        apart = Path(tmp.name) / "b" / xas.name
        alone.parent.mkdir()
        apart.parent.mkdir()
        shutil.copy(audio, alone)
        shutil.copy(xas, apart)
        window = self.window()
        window.open_paths([str(alone)])
        window.wait_for_load()
        self.assertIsNone(window.doc.xas)
        self.assertIsNotNone(window.doc.audio)
        self.assertEqual([page.name for page in window.pages], ["Overview"])
        self.assertEqual(len(window.page_view.lanes), 2)             # waveform and spectrogram
        self.assertFalse(window.grab().isNull())
        window.open_paths([str(apart)])                              # completes the track on view
        window.wait_for_load()
        self.assertEqual(window.pair.audio, alone)
        self.assertIsNotNone(window.doc.xas)
        self.assertIsNotNone(window.doc.audio)
        self.assertEqual([page.name for page in window.pages], ["Overview", "Signal", "Onsets", "All"])
        self.assertTrue(all(c.ok for c in window.doc.checks))

    def test_a_file_that_is_not_xas_is_reported(self):
        audio, _ = self.copy_of(fixtures.fast)
        audio.with_suffix(".xas").write_bytes(b"XAS1" + bytes(200))
        window = self.window()
        window.open_paths([str(audio)])
        window.wait_for_load()
        self.assertIsNone(window.doc.xas)
        self.assertIsNotNone(window.doc.audio)                       # the audio is still shown
        self.assertIn("not an XAS v2 file", " ".join(window.doc.problems()))
        self.assertFalse(window.banner.isHidden())


class Reloading(WindowCase):
    def test_a_rewritten_file_keeps_the_view(self):
        audio, xas = self.copy_of(fixtures.fast)
        other = xas.with_name("other.xas")
        fixtures.analyse(audio, out=other, profile="fast", stems="none", responses="standard")
        window = self.window(watch=True)
        window.open_paths([str(audio)])
        window.wait_for_load()
        self.assertIsNotNone(window.watcher)
        before = window.doc
        old_xas, old_audio, old_spectrogram = before.xas, before.audio, before.spectrogram
        self.assertNotIn("Baked", [page.name for page in window.pages])

        window.show_page("All")
        window._ticks_changed(["mix.loudness", "mix.onsets"])
        window.show_page("Onsets")
        window.state.heights["Onsets/onsets"] = "level"
        window.time_range.set(1.0, 3.0)
        window.seek(2.0)
        self.spin()

        xas.write_bytes(other.read_bytes())                          # in place, as `bake` writes
        self.assertTrue(self.spin(15.0, until=lambda: window.doc.xas is not old_xas),
                        "the rewritten file was not loaded")
        window.wait_for_load()
        doc = window.doc
        self.assertGreater(len(doc.xas.descriptor.get("baked", [])), 0)
        self.assertIs(doc.audio, old_audio)                          # not decoded again
        self.assertIs(doc.spectrogram, old_spectrogram)
        self.assertIn("Baked", [page.name for page in window.pages])
        self.assertEqual(window.state.page, "Onsets")
        self.assertEqual(window.page_list.currentItem().text(), "Onsets")
        self.assertEqual((window.time_range.t0, window.time_range.t1), (1.0, 3.0))
        self.assertAlmostEqual(window.position(), 2.0, places=3)
        self.assertEqual(window.state.ticked, ["mix.loudness", "mix.onsets"])
        self.assertEqual(window.state.heights["Onsets/onsets"], "level")
        self.assertTrue(window.reload_label.text().startswith("reloaded at "))
        self.assertTrue(all(c.ok for c in doc.checks))
        self.assertIn("checksums", [c.key for c in doc.checks])
        self.assertFalse(window.grab().isNull())

    def test_a_file_from_other_audio_reloads_everything_and_says_so(self):
        audio, xas = self.copy_of(fixtures.fast)
        window = self.window(watch=True)
        window.open_paths([str(audio)])
        window.wait_for_load()
        old_audio = window.doc.audio
        window.show_page("Signal")
        xas.write_bytes(fixtures.standard()[1].read_bytes())         # another track's analysis
        self.assertTrue(self.spin(15.0, until=lambda: window.doc.audio is not old_audio
                                  and window.doc.audio is not None),
                        "the rewritten file was not loaded")
        window.wait_for_load()
        self.assertEqual(window.state.page, "Signal")
        self.assertIn("hash", [c.key for c in window.doc.checks if not c.ok])
        self.assertFalse(window.banner.isHidden())
        self.assertIn("another version of this audio", window.banner.text())

    def test_reload_by_hand(self):
        audio, xas = self.copy_of(fixtures.fast)
        window = self.window()
        window.open_paths([str(audio), str(xas)])
        window.wait_for_load()
        window.show_page("Signal")
        window.time_range.set(0.5, 2.5)
        first = window.doc.xas
        window.reload()
        window.wait_for_load()
        self.assertIsNot(window.doc.xas, first)
        self.assertEqual(window.state.page, "Signal")
        self.assertEqual((window.time_range.t0, window.time_range.t1), (0.5, 2.5))


if __name__ == "__main__":
    unittest.main()
