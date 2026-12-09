"""The page on view: a ruler and a stack of lanes on one time axis."""
from __future__ import annotations

from typing import Optional

import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore, QtWidgets

from .. import layout
from ..document import Document
from ..musicaltime import Metre
from . import items, theme
from .lanes import CAPTION_HEIGHT, LaneView

RULER_HEIGHT = 46
PICK_PIXELS = 6.0


class TimeRange(QtCore.QObject):
    """The range on view. It belongs to the window, so it stays when the
    page changes."""
    changed = QtCore.Signal(float, float)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.duration = 1.0
        self.t0, self.t1 = 0.0, 1.0

    def set_duration(self, duration: float, reset: bool = True) -> None:
        self.duration = max(float(duration), 1e-3)
        if reset:
            self.t0, self.t1 = -1.0, -1.0
            self.set(0.0, self.duration)
        else:
            self.set(self.t0, self.t1)

    def set(self, t0: float, t1: float) -> None:
        pad = 0.02 * self.duration
        width = min(max(t1 - t0, 0.01), self.duration + 2 * pad)
        t0 = min(max(t0, -pad), self.duration + pad - width)
        t1 = t0 + width
        if abs(t0 - self.t0) > 1e-9 or abs(t1 - self.t1) > 1e-9:
            self.t0, self.t1 = t0, t1
            self.changed.emit(t0, t1)

    @property
    def width(self) -> float:
        return self.t1 - self.t0


def playhead_line(movable: bool = True) -> pg.InfiniteLine:
    line = pg.InfiniteLine(pos=0.0, angle=90, movable=movable,
                           pen=pg.mkPen(theme.INK, width=1),
                           hoverPen=pg.mkPen(theme.WARNING, width=2))
    line.setZValue(1000)
    return line


class PageView(QtWidgets.QWidget):
    seekRequested = QtCore.Signal(float)        # a click in the ruler
    scrubbed = QtCore.Signal(float)             # a step of a drag of the playhead
    scrubEnded = QtCore.Signal()
    cursorMoved = QtCore.Signal(float)          # the time under the mouse
    picked = QtCore.Signal(str, object)         # signal name, record index or None
    rebuildRequested = QtCore.Signal()          # a choice of the header changed the page

    def __init__(self, page: layout.Page, doc: Document, state: layout.ViewState,
                 time_range: TimeRange, metre: Metre, parent=None):
        super().__init__(parent)
        self.page, self.doc, self.state = page, doc, state
        self.time_range, self.metre = time_range, metre
        self.lanes: list = []
        self.lines: list = []
        self.hovered: Optional[LaneView] = None
        self._applying = False
        self._playhead = 0.0

        box = QtWidgets.QVBoxLayout(self)
        box.setContentsMargins(0, 0, 0, 0)
        box.setSpacing(0)
        header = self._header()
        if header is not None:
            box.addWidget(header)
        self._build_ruler()
        self._build_lanes()

        self.scroll = QtWidgets.QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setFrameShape(QtWidgets.QFrame.Shape.NoFrame)
        self.scroll.setVerticalScrollBarPolicy(QtCore.Qt.ScrollBarPolicy.ScrollBarAlwaysOn)
        self.scroll.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.scroll.setWidget(self.glw)
        bar = self.style().pixelMetric(QtWidgets.QStyle.PixelMetric.PM_ScrollBarExtent)
        ruler_row = QtWidgets.QHBoxLayout()
        ruler_row.setContentsMargins(0, 0, bar, 0)       # as wide as the lanes beside their scroll bar
        ruler_row.addWidget(self.ruler)
        box.addLayout(ruler_row)
        box.addWidget(self.scroll, 1)

        time_range.changed.connect(self._apply_range)
        self._apply_range(time_range.t0, time_range.t1)

    # -------------------------------------------------------------- header
    def _header(self) -> Optional[QtWidgets.QWidget]:
        page, state = self.page, self.state
        choices = [lane for lane in page.lanes if lane.options.get("choice")]
        if not (page.stems or choices or page.notes):
            return None
        bar = QtWidgets.QWidget()
        row = QtWidgets.QHBoxLayout(bar)
        row.setContentsMargins(8, 4, 8, 4)
        if page.stems:
            row.addWidget(QtWidgets.QLabel("Stem"))
            self.stem_box = QtWidgets.QComboBox()
            self.stem_box.addItems(page.stems)
            self.stem_box.setCurrentText(page.stem)
            self.stem_box.currentTextChanged.connect(self._choose_stem)
            row.addWidget(self.stem_box)
        for lane in choices:
            signal = self.doc.xas.get(lane.signals[0]) if lane.signals else None
            if signal is None:
                continue
            row.addSpacing(12)
            row.addWidget(QtWidgets.QLabel("Height"))
            box = QtWidgets.QComboBox()
            box.addItem("automatic", "")
            for name in signal.track.attributes:
                box.addItem(name, name)
            box.addItem("none", "none")
            current = state.heights.get(lane.key, "")
            box.setCurrentIndex(max(0, box.findData(current)))
            box.currentIndexChanged.connect(
                lambda _, box=box, key=lane.key: self._choose_height(key, box.currentData()))
            row.addWidget(box)
        if page.notes:
            row.addSpacing(12)
            tick = QtWidgets.QCheckBox("Spectrogram under the notes")
            tick.setChecked(state.notes_over_spectrogram)
            tick.toggled.connect(self._toggle_spectrogram)
            row.addWidget(tick)
        row.addStretch(1)
        return bar

    def _choose_stem(self, stem: str) -> None:
        self.state.stems[self.page.name] = stem
        self.rebuildRequested.emit()

    def _choose_height(self, key: str, attribute: str) -> None:
        if attribute:
            self.state.heights[key] = attribute
        else:
            self.state.heights.pop(key, None)
        self.rebuildRequested.emit()

    def _toggle_spectrogram(self, on: bool) -> None:
        self.state.notes_over_spectrogram = on
        self.rebuildRequested.emit()

    # --------------------------------------------------------------- ruler
    def _build_ruler(self) -> None:
        self.ruler = pg.GraphicsLayoutWidget()
        self.ruler.setFixedHeight(RULER_HEIGHT)
        self.ruler.ci.setContentsMargins(0, 0, 0, 0)
        left = pg.AxisItem("left")
        left.setWidth(theme.AXIS_WIDTH)
        left.setStyle(showValues=False, tickLength=0)
        left.setPen(theme.SURFACE)
        top = items.TimeAxis("top")
        top.setStyle(tickFont=theme.small_font(), tickLength=-4)
        top.setPen(theme.AXIS)
        top.setTextPen(theme.INK_SECONDARY)
        plot = pg.PlotItem(axisItems={"left": left, "top": top})
        plot.hideAxis("bottom")
        plot.showAxis("top")
        plot.setMenuEnabled(False)
        plot.hideButtons()
        self.ruler_box = plot.vb
        self.ruler_box.setMouseEnabled(x=True, y=False)
        self.ruler_box.setDefaultPadding(0.0)
        self.ruler_box.setYRange(0.0, 1.0, padding=0.0)
        duration = max(self.doc.duration, 1e-3)
        self.ruler_box.setLimits(xMin=-0.02 * duration, xMax=1.02 * duration, minXRange=0.01,
                                 maxXRange=1.04 * duration)
        if self.metre.available:
            numbers = np.array([self.metre.bar_number(i) for i in range(len(self.metre.bar_times))])
            plot.addItem(items.BarNumbersItem(self.metre.bar_times, numbers, duration))
        self.ruler_line = playhead_line()
        self._connect_line(self.ruler_line)
        plot.addItem(self.ruler_line)
        self.ruler.addItem(plot)
        self.ruler_box.sigXRangeChanged.connect(self._range_from_view)
        self.ruler.scene().sigMouseClicked.connect(self._ruler_clicked)

    def _ruler_clicked(self, event) -> None:
        if event.button() != QtCore.Qt.MouseButton.LeftButton:
            return
        if self.ruler_box.sceneBoundingRect().contains(event.scenePos()):
            self.seekRequested.emit(float(self.ruler_box.mapSceneToView(event.scenePos()).x()))

    # --------------------------------------------------------------- lanes
    def _build_lanes(self) -> None:
        self.glw = pg.GraphicsLayoutWidget()
        self.glw.setBackground(theme.PLANE)
        self.glw.ci.setContentsMargins(0, 0, 0, 0)
        self.glw.ci.layout.setSpacing(2)
        total = 0
        grid = self.state.grid and self.metre.available
        for row, lane in enumerate(self.page.lanes):
            view = LaneView(lane, self.doc, self.state)
            self.glw.addItem(view.plot, row=row, col=0)
            view.vb.setBackgroundColor(theme.SURFACE)
            height = lane.height + CAPTION_HEIGHT
            self.glw.ci.layout.setRowMinimumHeight(row, height)
            self.glw.ci.layout.setRowPreferredHeight(row, height)
            self.glw.ci.layout.setRowStretchFactor(row, height)
            total += height + 2
            if self.lanes:
                view.plot.setXLink(self.lanes[0].plot)
            if grid:
                view.plot.addItem(items.GridItem(self.metre.bar_times, self.metre.beat_times,
                                                 max(self.doc.duration, 1e-3)))
            line = playhead_line()
            self._connect_line(line)
            view.plot.addItem(line)
            self.lines.append(line)
            self.lanes.append(view)
        self.glw.setMinimumHeight(max(total, 40))
        if self.lanes:
            self.lanes[0].vb.sigXRangeChanged.connect(self._range_from_view)
            self.lanes[0].vb.sigResized.connect(self._update_images)
        scene = self.glw.scene()
        scene.sigMouseClicked.connect(self._lane_clicked)
        self._mouse = pg.SignalProxy(scene.sigMouseMoved, rateLimit=30, slot=self._mouse_moved)

    def _connect_line(self, line) -> None:
        line.sigDragged.connect(lambda l: self.scrubbed.emit(float(l.value())))
        line.sigPositionChangeFinished.connect(lambda l: self.scrubEnded.emit())

    def _lane_at(self, scene_pos) -> Optional[LaneView]:
        for view in self.lanes:
            if view.vb.sceneBoundingRect().contains(scene_pos):
                return view
        return None

    def _mouse_moved(self, args) -> None:
        pos = args[0]
        view = self._lane_at(pos)
        self.hovered = view
        if view is not None:
            self.cursorMoved.emit(float(view.vb.mapSceneToView(pos).x()))

    def _lane_clicked(self, event) -> None:
        if event.button() != QtCore.Qt.MouseButton.LeftButton:
            return
        view = self._lane_at(event.scenePos())
        if view is None:
            return
        point = view.vb.mapSceneToView(event.scenePos())
        pixel = view.vb.viewPixelSize()[0]
        found = view.pick(float(point.x()), float(point.y()), PICK_PIXELS * pixel)
        if found is not None:
            self.picked.emit(found[0], found[1])

    # --------------------------------------------------------------- range
    def _range_from_view(self, box, span) -> None:
        if not self._applying:
            self.time_range.set(float(span[0]), float(span[1]))

    def _apply_range(self, t0: float, t1: float) -> None:
        self._applying = True
        try:
            self.ruler_box.setXRange(t0, t1, padding=0.0)
            if self.lanes:
                self.lanes[0].vb.setXRange(t0, t1, padding=0.0)
        finally:
            self._applying = False
        self._update_images()

    def _update_images(self, *_) -> None:
        for view in self.lanes:
            view.update_view()

    # ------------------------------------------------------------ playhead
    def set_playhead(self, t: float) -> None:
        if t == self._playhead:
            return
        self._playhead = t
        for line in self.lines:
            line.setValue(t)
        self.ruler_line.setValue(t)

    def refresh_audio(self) -> None:
        for view in self.lanes:
            view.refresh_audio()

    # ------------------------------------------------------------- queries
    def values_at(self, t: float) -> list:
        rows = []
        for view in self.lanes:
            rows += view.values_at(t)
        return rows

    def neighbour(self, t: float, direction: int) -> Optional[float]:
        """The record before or after a time in the lane under the pointer,
        or the bar line when that lane has no records."""
        times = self.hovered.record_times() if self.hovered is not None else np.zeros(0)
        if len(times) == 0:
            times = self.metre.bar_times
        if len(times) == 0:
            return None
        eps = 1e-4
        if direction > 0:
            i = int(np.searchsorted(times, t + eps, side="right"))
            return float(times[i]) if i < len(times) else None
        i = int(np.searchsorted(times, t - eps, side="left")) - 1
        return float(times[i]) if i >= 0 else None

    def detach(self) -> None:
        """Stop listening before the page is thrown away."""
        try:
            self.time_range.changed.disconnect(self._apply_range)
        except (RuntimeError, TypeError):
            pass
