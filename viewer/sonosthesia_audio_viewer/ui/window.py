"""The window: transport, navigator, page list, lanes and side panel."""
from __future__ import annotations

import time
from pathlib import Path
from typing import Optional

from PySide6 import QtCore, QtGui, QtWidgets

from sonosthesia_audio_pipeline.audio import AUDIO_EXTENSIONS

from .. import __version__, document, layout, musicaltime, pairing, watcher
from ..engine import DEFAULT_LATENCY, Engine
from . import theme
from .loader import Loader
from .navigator import Navigator
from .pageview import PageView, TimeRange
from .panels import Banner, SidePanel, StreamTree, SummaryView, record_rows
from .transport import FOLLOW_MODES, Transport

FRAME_MS = 16           # the playhead moves at display rate
NOW_MS = 100            # the Now panel is refreshed ten times a second
READOUT_MS = 33


class MainWindow(QtWidgets.QMainWindow):
    def __init__(self, settings: Optional[QtCore.QSettings] = None, device=None,
                 watch: bool = True, audio_output: bool = True):
        """`settings` None keeps nothing between runs. `audio_output` False
        never opens a device (tests)."""
        super().__init__()
        self.settings = settings
        self.device = device if device is not None else self._setting("audio/device", None)
        self.watch = watch
        self.audio_output = audio_output
        self.doc = document.Document()
        self.state = layout.ViewState()
        self.engine = Engine()
        self.metre = musicaltime.Metre(None)
        self.time_range = TimeRange(self)
        self.pair = pairing.Pair()
        self.pages: list = []
        self.page_view: Optional[PageView] = None
        self.page_widget: Optional[QtWidgets.QWidget] = None
        self.summary_view: Optional[SummaryView] = None
        self.stream_tree: Optional[StreamTree] = None
        self.watcher = None
        self.generation = 0
        self._loaders: list = []
        self._position = 0.0            # the playhead when there is no audio to play
        self._shown = None
        self._was_playing = False
        self._scrubbing = False
        self._readout_at = 0.0
        self._selection = None
        self._cursor_time = None
        self.follow = "off"

        self.setWindowTitle("Sonosthesia Audio Viewer")
        self.setAcceptDrops(True)
        self.resize(1500, 950)
        self._build()
        self._menus()
        self._restore()
        self._rebuild_pages()

        self.frame_timer = QtCore.QTimer(self)
        self.frame_timer.setTimerType(QtCore.Qt.TimerType.PreciseTimer)
        self.frame_timer.timeout.connect(self._tick)
        self.frame_timer.start(FRAME_MS)
        self.now_timer = QtCore.QTimer(self)
        self.now_timer.timeout.connect(self._refresh_now)
        self.now_timer.start(NOW_MS)

    # ------------------------------------------------------------ building
    def _build(self) -> None:
        central = QtWidgets.QWidget()
        box = QtWidgets.QVBoxLayout(central)
        box.setContentsMargins(0, 0, 0, 0)
        box.setSpacing(0)
        self.transport = Transport()
        self.navigator = Navigator(self.time_range)
        box.addWidget(self.transport)
        box.addWidget(self.navigator)

        self.page_list = QtWidgets.QListWidget()
        self.page_list.setFocusPolicy(QtCore.Qt.FocusPolicy.NoFocus)
        self.page_list.setFixedWidth(120)
        self.page_list.currentTextChanged.connect(self._page_chosen)
        self.banner = Banner()
        self.page_holder = QtWidgets.QWidget()
        self.page_box = QtWidgets.QVBoxLayout(self.page_holder)
        self.page_box.setContentsMargins(0, 0, 0, 0)
        self.page_box.setSpacing(0)
        self.page_box.addWidget(self.banner)
        self.side = SidePanel()
        self.split = QtWidgets.QSplitter(QtCore.Qt.Orientation.Horizontal)
        self.split.addWidget(self.page_list)
        self.split.addWidget(self.page_holder)
        self.split.addWidget(self.side)
        self.split.setStretchFactor(1, 1)
        self.split.setSizes([120, 1100, 280])
        box.addWidget(self.split, 1)
        self.setCentralWidget(central)

        self.reload_label = QtWidgets.QLabel("")
        self.statusBar().addPermanentWidget(self.reload_label)

        self.transport.playToggled.connect(self.toggle_play)
        self.transport.stopClicked.connect(self.stop)
        self.transport.startClicked.connect(lambda: self.seek(0.0))
        self.transport.volumeChanged.connect(self.engine.set_gain)
        self.transport.followChanged.connect(self._set_follow)
        self.transport.normalisedToggled.connect(self._set_normalised)
        self.transport.gridToggled.connect(self._set_grid)
        self.navigator.seekRequested.connect(self.seek)

    def _menus(self) -> None:
        def action(menu, text, slot, shortcut=None, checkable=False):
            act = QtGui.QAction(text, self)
            if shortcut:
                act.setShortcut(QtGui.QKeySequence(shortcut))
            act.setCheckable(checkable)
            act.triggered.connect(slot)
            menu.addAction(act)
            self.addAction(act)
            return act

        file_menu = self.menuBar().addMenu("&File")
        action(file_menu, "&Open…", self.open_dialog, "Ctrl+O")
        action(file_menu, "&Reload", self.reload, "F5")
        file_menu.addSeparator()
        action(file_menu, "&Quit", self.close, "Ctrl+Q")

        view = self.menuBar().addMenu("&View")
        action(view, "&Normalised", lambda: self.transport.normalised.toggle(), "N")
        action(view, "&Bar and beat lines", lambda: self.transport.grid.toggle(), "B")
        action(view, "&Whole track", self.zoom_all, "Ctrl+0")
        action(view, "Zoom &in", lambda: self.zoom(0.5), "Ctrl+=")
        action(view, "Zoom &out", lambda: self.zoom(2.0), "Ctrl+-")
        action(view, "&Follow: next mode", self._next_follow, "F")

        play = self.menuBar().addMenu("&Playback")
        action(play, "&Play or pause", self.toggle_play, "Space")
        action(play, "Back to the &start", lambda: self.seek(0.0), "Home")
        action(play, "S&top", self.stop)
        action(play, "Pre&vious record", lambda: self.step_record(-1), "Left")
        action(play, "&Next record", lambda: self.step_record(1), "Right")
        play.addSeparator()
        self.device_menu = play.addMenu("Output &device")
        self.device_menu.aboutToShow.connect(self._fill_devices)
        action(play, "Latency &offset…", self._ask_offset)

        about = self.menuBar().addMenu("&Help")
        action(about, "&Keys and mouse", self._show_help, "F1")

    # ------------------------------------------------------------ settings
    def _setting(self, key: str, default):
        return default if self.settings is None else self.settings.value(key, default)

    def _restore(self) -> None:
        if self.settings is None:
            return
        s = self.settings
        geometry = s.value("window/geometry")
        if geometry is not None:
            self.restoreGeometry(geometry)
        sizes = s.value("window/split")
        if sizes:
            try:
                self.split.setSizes([int(v) for v in sizes])
            except (TypeError, ValueError):
                pass
        self.transport.volume.setValue(int(s.value("audio/volume", 100)))
        self.engine.set_offset(float(s.value("audio/offset_ms", 0.0)))
        mode = s.value("view/follow", "off")
        self.transport.follow.setCurrentText(mode if mode in FOLLOW_MODES else "off")
        self.transport.normalised.setChecked(str(s.value("view/normalised", "false")) == "true")
        self.transport.grid.setChecked(str(s.value("view/grid", "false")) == "true")
        self.state.notes_over_spectrogram = str(s.value("view/notes_spectrogram", "true")) == "true"

    def _save(self) -> None:
        if self.settings is None:
            return
        s = self.settings
        s.setValue("window/geometry", self.saveGeometry())
        s.setValue("window/split", self.split.sizes())
        s.setValue("audio/volume", self.transport.volume.value())
        s.setValue("audio/offset_ms", self.engine.offset_ms)
        s.setValue("view/follow", self.follow)
        s.setValue("view/normalised", "true" if self.state.normalised else "false")
        s.setValue("view/grid", "true" if self.state.grid else "false")
        s.setValue("view/notes_spectrogram", "true" if self.state.notes_over_spectrogram else "false")
        if self.device is not None:
            s.setValue("audio/device", self.device)

    def closeEvent(self, event) -> None:
        self._save()
        self.frame_timer.stop()
        self.now_timer.stop()
        if self.watcher is not None:
            self.watcher.stop()
        self.engine.close()
        self.generation += 1
        for loader in list(self._loaders):
            loader.wait(15000)
        super().closeEvent(event)

    # ------------------------------------------------------------- opening
    def open_dialog(self) -> None:
        start = str(self._setting("files/folder", ""))
        patterns = " ".join(f"*{e}" for e in (pairing.XAS_EXTENSION,) + tuple(AUDIO_EXTENSIONS))
        paths, _ = QtWidgets.QFileDialog.getOpenFileNames(
            self, "Open a track", start, f"Tracks ({patterns});;All files (*)")
        if paths:
            if self.settings is not None:
                self.settings.setValue("files/folder", str(Path(paths[0]).parent))
            self.open_paths(paths)

    def dragEnterEvent(self, event) -> None:
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dropEvent(self, event) -> None:
        paths = [u.toLocalFile() for u in event.mimeData().urls() if u.isLocalFile()]
        if paths:
            self.open_paths(paths)

    def open_paths(self, paths) -> bool:
        """Open an audio file, an XAS file, or one of each. A single file
        of the kind the track on view is missing completes that track."""
        try:
            pair = pairing.resolve(paths, document.read_descriptor)
        except pairing.PairingError as exc:
            self.statusBar().showMessage(str(exc), 15000)
            return False
        if len(list(paths)) == 1:
            if pair.audio is not None and pair.xas is None and self.pair.xas is not None \
                    and self.pair.audio is None:
                pair = pairing.Pair(pair.audio, self.pair.xas)
            elif pair.xas is not None and pair.audio is None and self.pair.audio is not None \
                    and self.pair.xas is None:
                pair = pairing.Pair(self.pair.audio, pair.xas)
        self.start_load(pair)
        return True

    def reload(self) -> None:
        if self.pair.xas is not None or self.pair.audio is not None:
            self.start_load(pairing.Pair(self.pair.audio, self.pair.xas, self.pair.note),
                            keep_view=True)

    def start_load(self, pair: pairing.Pair, keep_view: bool = False) -> None:
        self.generation += 1
        self.pair = pair
        self.engine.close()
        self.engine.load(None, 0)
        if self.watcher is not None:
            self.watcher.stop()
            self.watcher = None
        self._position = 0.0 if not keep_view else self._position
        self._selection = None
        self._keep_view = keep_view
        self.doc = document.Document(note=pair.note, audio_pending=pair.audio is not None,
                                     spectrogram_pending=pair.audio is not None)
        self.metre = musicaltime.Metre(None)
        if not keep_view:
            self.state.ticked = []
        self.side.clear()
        self.setWindowTitle(f"{(pair.audio or pair.xas).stem} – Sonosthesia Audio Viewer"
                            if (pair.audio or pair.xas) else "Sonosthesia Audio Viewer")
        self.transport.set_audio_state("")
        if pair.xas is None:
            self._document_changed(reset_range=False)
        self.statusBar().showMessage("Loading…")
        self._run(Loader(self.generation, pair))

    def _run(self, loader: Loader) -> None:
        loader.xasLoaded.connect(self._xas_loaded)
        loader.audioLoaded.connect(self._audio_loaded)
        loader.spectrogramReady.connect(self._spectrogram_ready)
        loader.checksumsDone.connect(self._checksums_done)
        loader.finished.connect(lambda loader=loader: self._loader_finished(loader))
        self._loaders.append(loader)
        loader.start()

    def _loader_finished(self, loader: Loader) -> None:
        if loader in self._loaders:
            self._loaders.remove(loader)
        if loader.generation == self.generation:
            self.statusBar().clearMessage()

    def wait_for_load(self, timeout_ms: int = 120000) -> None:
        """Block until the load in hand is done, handling its results
        (tests and scripts)."""
        deadline = time.monotonic() + timeout_ms / 1000.0
        app = QtWidgets.QApplication.instance()
        while self._loaders and time.monotonic() < deadline:
            app.processEvents(QtCore.QEventLoop.ProcessEventsFlag.AllEvents, 50)
        app.processEvents()

    # ------------------------------------------------- results of a load
    def _xas_loaded(self, generation: int, xas, error: str) -> None:
        if generation != self.generation:
            return
        self.doc.xas = xas
        self.doc.xas_error = "" if xas is not None else f"{self.pair.xas.name}: {error}"
        self.metre = musicaltime.Metre(xas)
        self._document_changed(reset_range=not self._keep_view)
        if xas is not None and self.watch:
            self.watcher = watcher.make_watcher(xas.path, self)
            self.watcher.reloaded.connect(self._file_rewritten)
            self.watcher.failed.connect(
                lambda message: self.statusBar().showMessage(
                    f"The file changed and could not be read again: {message}", 20000))

    def _audio_loaded(self, generation: int, audio, levels, error: str) -> None:
        if generation != self.generation:
            return
        doc = self.doc
        doc.audio, doc.pyramid = audio, levels
        doc.audio_pending = False
        doc.audio_error = error
        doc.spectrogram_pending = audio is not None
        doc.refresh_checks()
        if audio is not None:
            self.engine.load(audio.samples, audio.sample_rate)
            self.engine.set_gain(self.transport.volume.value() / 100.0)
            if self.audio_output:
                self.engine.open(self.device, float(self._setting("audio/latency", DEFAULT_LATENCY)))
                self.transport.set_audio_state(self.engine.error or self.engine.note)
            self.engine.seek(self._position * self.engine.sample_rate)
        if doc.xas is None:
            self._document_changed(reset_range=not self._keep_view)
        else:
            self.navigator.set_document(doc)
            self._refresh_audio_views()

    def _spectrogram_ready(self, generation: int, spectrogram, error: str) -> None:
        if generation != self.generation:
            return
        self.doc.spectrogram = spectrogram
        self.doc.spectrogram_pending = False
        if error:
            self.statusBar().showMessage(f"No spectrogram: {error}", 15000)
        self._refresh_audio_views()

    def _checksums_done(self, generation: int, error) -> None:
        if generation != self.generation or self.doc.xas is None:
            return
        self.doc.set_checksums(error)
        self._refresh_summary()

    def _refresh_audio_views(self) -> None:
        if self.page_view is not None:
            self.page_view.refresh_audio()
        self._refresh_summary()

    def _refresh_summary(self) -> None:
        self.banner.set_problems(self.doc.problems())
        if self.summary_view is not None:
            self.summary_view.set_document(self.doc)

    def _document_changed(self, reset_range: bool) -> None:
        """The XAS side is new: lay the pages out again."""
        self.time_range.set_duration(self.doc.duration or 1.0, reset=reset_range)
        self.navigator.set_document(self.doc)
        self._rebuild_pages()
        self._refresh_summary()

    # -------------------------------------------------------------- reload
    def _file_rewritten(self, xas: document.XasData) -> None:
        """`bake` rewrote the file. With the same audio only the XAS side
        is replaced: the audio, the spectrogram, the range, the playhead,
        the page and the choices made on it stay, and playback goes on."""
        if watcher.what_to_reload(self.doc.xas, xas) == watcher.EVERYTHING:
            self.start_load(pairing.Pair(self.pair.audio, self.pair.xas, self.pair.note),
                            keep_view=True)
        else:
            self.doc.xas = xas
            self.doc.xas_error = ""
            self.doc.checks = []
            self.doc.refresh_checks()
            self.metre = musicaltime.Metre(xas)
            self._selection = None
            self._document_changed(reset_range=False)
            self._run(Loader(self.generation, self.pair, xas=xas, audio=False))
        self.reload_label.setText(f"reloaded at {time.strftime('%H:%M:%S')}")

    # --------------------------------------------------------------- pages
    def _rebuild_pages(self) -> None:
        self.pages = layout.build_pages(self.doc.xas, self.state)
        names = [page.name for page in self.pages]
        if self.state.page not in names:
            self.state.page = names[0]
        self.page_list.blockSignals(True)
        self.page_list.clear()
        self.page_list.addItems(names)
        self.page_list.setCurrentRow(names.index(self.state.page))
        self.page_list.blockSignals(False)
        self._show_page()

    def _page_chosen(self, name: str) -> None:
        if name and name != self.state.page:
            self.state.page = name
            self._show_page()

    def current_page(self) -> layout.Page:
        return next(page for page in self.pages if page.name == self.state.page)

    def show_page(self, name: str) -> None:
        row = [page.name for page in self.pages].index(name)
        self.page_list.setCurrentRow(row)

    def _make_page_view(self, page: layout.Page) -> PageView:
        view = PageView(page, self.doc, self.state, self.time_range, self.metre)
        view.seekRequested.connect(self.seek)
        view.scrubbed.connect(self._scrub)
        view.scrubEnded.connect(self._scrub_ended)
        view.cursorMoved.connect(self._cursor_moved)
        view.picked.connect(self._picked)
        view.rebuildRequested.connect(self._rebuild_current, QtCore.Qt.ConnectionType.QueuedConnection)
        view.set_playhead(self.position())
        return view

    def _show_page(self) -> None:
        """Build the page on view. Nothing is built for the others."""
        page = self.current_page()
        old_view, old_widget = self.page_view, self.page_widget
        view = self._make_page_view(page)
        if page.tree and self.stream_tree is not None and self._shown == (page.name, id(self.doc.xas)):
            # the "All" page with a tick changed: keep the tree as it is
            old = self.page_widget.replaceWidget(1, view)
            if old is not None:
                old.setParent(None)
                old.deleteLater()
            if old_view is not None:
                old_view.detach()
            self.page_view = view
            return
        self.summary_view = self.stream_tree = None
        if page.summary:
            widget = QtWidgets.QSplitter(QtCore.Qt.Orientation.Vertical)
            self.summary_view = SummaryView()
            self.summary_view.set_document(self.doc)
            widget.addWidget(view)
            widget.addWidget(self.summary_view)
            widget.setStretchFactor(0, 1)
            widget.setSizes([640, 200])
        elif page.tree:
            widget = QtWidgets.QSplitter(QtCore.Qt.Orientation.Horizontal)
            self.stream_tree = StreamTree()
            self.stream_tree.set_document(self.doc.xas, self.state.ticked)
            self.stream_tree.tickedChanged.connect(self._ticks_changed)
            widget.addWidget(self.stream_tree)
            widget.addWidget(view)
            widget.setStretchFactor(1, 1)
            widget.setSizes([300, 900])
        else:
            widget = view
        self.page_box.addWidget(widget, 1)
        if old_view is not None:
            old_view.detach()
        if old_widget is not None:
            self.page_box.removeWidget(old_widget)
            old_widget.setParent(None)
            old_widget.deleteLater()
        self.page_view, self.page_widget = view, widget
        self._shown = (page.name, id(self.doc.xas))
        self.side.set_cursor(None, [])

    def _rebuild_current(self) -> None:
        """A choice on the page (stem, height, spectrogram) changed it."""
        self.pages = layout.build_pages(self.doc.xas, self.state)
        self._shown = None
        self._show_page()

    def _ticks_changed(self, names: list) -> None:
        self.state.ticked = list(names)
        self.pages = layout.build_pages(self.doc.xas, self.state)
        self._show_page()

    def _set_normalised(self, on: bool) -> None:
        self.state.normalised = bool(on)
        self._rebuild_current()

    def _set_grid(self, on: bool) -> None:
        self.state.grid = bool(on)
        self._rebuild_current()

    def _set_follow(self, mode: str) -> None:
        self.follow = mode if mode in FOLLOW_MODES else "off"

    def _next_follow(self) -> None:
        i = (FOLLOW_MODES.index(self.follow) + 1) % len(FOLLOW_MODES)
        self.transport.follow.setCurrentText(FOLLOW_MODES[i])

    # ------------------------------------------------------------ playback
    def position(self) -> float:
        """The playhead, in seconds."""
        if self.engine.has_audio:
            return self.engine.position() / self.engine.sample_rate
        return self._position

    def seek(self, t: float) -> None:
        t = min(max(float(t), 0.0), self.doc.duration)
        self._position = t
        if self.engine.has_audio:
            self.engine.seek(t * self.engine.sample_rate)
        self._tick()

    def _scrub(self, t: float) -> None:
        t = min(max(float(t), 0.0), self.doc.duration)
        self._scrubbing = True
        self._position = t
        if self.engine.has_audio:
            self.engine.scrub(t * self.engine.sample_rate)
        self._tick()

    def _scrub_ended(self) -> None:
        self._scrubbing = False

    def toggle_play(self) -> None:
        self.engine.toggle()

    def stop(self) -> None:
        self.engine.stop()
        self._position = 0.0
        self._tick()

    def step_record(self, direction: int) -> None:
        if self.page_view is None:
            return
        t = self.page_view.neighbour(self.position(), direction)
        if t is None:
            t = self.position() + 5.0 * direction
        self.seek(t)

    def zoom_all(self) -> None:
        self.time_range.set(0.0, self.doc.duration or 1.0)

    def zoom(self, factor: float) -> None:
        """Zoom around the playhead when it is on view, else the middle."""
        r = self.time_range
        t = self.position()
        centre = t if r.t0 <= t <= r.t1 else 0.5 * (r.t0 + r.t1)
        left = (centre - r.t0) * factor
        r.set(centre - left, centre - left + r.width * factor)

    def _tick(self) -> None:
        t = self.position()
        playing = self.engine.playing
        if playing != self._was_playing:
            self._was_playing = playing
            self.transport.set_playing(playing)
        if self.page_view is not None:
            self.page_view.set_playhead(t)
        self.navigator.set_playhead(t)
        if playing and not self._scrubbing and self.follow != "off":
            r = self.time_range
            if self.follow == "page" and not r.t0 <= t < r.t1:
                r.set(t, t + r.width)
            elif self.follow == "centred":
                r.set(t - 0.5 * r.width, t + 0.5 * r.width)
        now = time.monotonic()
        if now - self._readout_at >= READOUT_MS / 1000.0 or not playing:
            self._readout_at = now
            self.transport.set_position(musicaltime.clock_text(t), self.metre.text(t),
                                        self.metre.tempo(t))

    def _refresh_now(self) -> None:
        if self.doc.xas is None:
            return
        self.side.set_now(musicaltime.now(self.doc.xas, self.position()))
        if self.engine.status:
            self.transport.set_audio_state(f"audio: {self.engine.status}")
            self.engine.status = ""

    # ------------------------------------------------------- side panel
    def _cursor_moved(self, t: float) -> None:
        self._cursor_time = t
        if self.page_view is not None:
            self.side.set_cursor(t, self.page_view.values_at(t))

    def _picked(self, name: str, index) -> None:
        self._selection = (name, index)
        if self.doc.xas is not None:
            self.side.set_selection(record_rows(self.doc.xas, name, index))

    # --------------------------------------------------------------- audio
    def _fill_devices(self) -> None:
        self.device_menu.clear()
        try:
            import sounddevice as sd
            devices = sd.query_devices()
            apis = sd.query_hostapis()
        except Exception as exc:
            self.device_menu.addAction(f"no audio output: {exc}").setEnabled(False)
            return
        default = self.device_menu.addAction("System default")
        default.setCheckable(True)
        default.setChecked(self.device is None)
        default.triggered.connect(lambda: self.set_device(None))
        for index, info in enumerate(devices):
            if info["max_output_channels"] < 2:
                continue
            name = f"{info['name']}  ({apis[info['hostapi']]['name']})"
            act = self.device_menu.addAction(name)
            act.setCheckable(True)
            act.setChecked(self.device == name or self.device == index)
            act.triggered.connect(lambda _, index=index: self.set_device(index))

    def set_device(self, device) -> None:
        self.device = device
        if self.settings is not None and device is None:
            self.settings.remove("audio/device")
        audio = self.doc.audio
        if audio is None or not self.audio_output:
            return
        at, playing = self.position(), self.engine.playing
        self.engine.load(audio.samples, audio.sample_rate)
        self.engine.set_gain(self.transport.volume.value() / 100.0)
        self.engine.open(device, float(self._setting("audio/latency", DEFAULT_LATENCY)))
        self.transport.set_audio_state(self.engine.error or self.engine.note)
        self.engine.seek(at * self.engine.sample_rate)
        if playing:
            self.engine.play()

    def _ask_offset(self) -> None:
        value, ok = QtWidgets.QInputDialog.getDouble(
            self, "Latency offset",
            "Milliseconds by which the sound comes later than the device reports.\n"
            "Raise it when the playhead runs ahead of what you hear (Bluetooth).",
            self.engine.offset_ms, -500.0, 2000.0, 0)
        if ok:
            self.engine.set_offset(value)

    def _show_help(self) -> None:
        QtWidgets.QMessageBox.information(self, "Keys and mouse", HELP)


HELP = f"""Sonosthesia Audio Viewer {__version__}

Wheel: zoom around the pointer
Drag in a lane: pan
Click in the ruler or the navigator: seek
Drag the playhead: scrub
Click in a lane: show the record or the stream in the Selection panel
Drag the frame of the navigator, or its edges: move or zoom the view

Space: play or pause
Home: back to the start
Left, Right: previous and next record of the lane under the pointer
(bar lines when the lane has none)
N: raw or normalised values
B: bar and beat lines
F: next follow mode
Ctrl+0: the whole track    Ctrl+= and Ctrl+-: zoom
F5: load the files again"""
