"""The navigator: the whole track at all times, with the range on view."""
from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore

from ..document import Document
from . import items, theme
from .pageview import TimeRange, playhead_line

STRIP = (1.12, 1.78)        # where the sections are drawn, above the waveform


class Navigator(pg.PlotWidget):
    seekRequested = QtCore.Signal(float)

    def __init__(self, time_range: TimeRange, parent=None):
        left = pg.AxisItem("left")
        left.setWidth(theme.AXIS_WIDTH)
        left.setStyle(showValues=False, tickLength=0)
        left.setPen(theme.SURFACE)
        super().__init__(parent, axisItems={"left": left})
        self.time_range = time_range
        self.setFixedHeight(76)
        self.setMenuEnabled(False)
        self.hideButtons()
        self.hideAxis("bottom")
        self.box = self.getPlotItem().vb
        self.box.setMouseEnabled(x=False, y=False)
        self.box.setDefaultPadding(0.0)
        self._content = []
        self._applying = False
        self.region = pg.LinearRegionItem(
            values=(0.0, 1.0), movable=True, swapMode="sort",
            brush=pg.mkBrush(theme.color(theme.INK, 0.10)),
            hoverBrush=pg.mkBrush(theme.color(theme.INK, 0.16)),
            pen=pg.mkPen(theme.INK_SECONDARY, width=1))
        self.region.setZValue(50)
        self.addItem(self.region)
        self.line = playhead_line(movable=False)
        self.addItem(self.line)
        self.region.sigRegionChanged.connect(self._region_moved)
        time_range.changed.connect(self._apply_range)
        self.scene().sigMouseClicked.connect(self._clicked)
        self.set_document(Document())

    def set_document(self, doc: Document) -> None:
        for item in self._content:
            self.removeItem(item)
        self._content = []
        duration = max(doc.duration, 1e-3)
        pad = 0.02 * duration
        self.box.setRange(xRange=(-pad, duration + pad), yRange=(-1.0, STRIP[1] + 0.06), padding=0.0)
        self.region.setBounds((-pad, duration + pad))
        if doc.pyramid is not None:
            wave = items.WaveformItem(duration)
            wave.set_pyramid(doc.pyramid)
            self._add(wave)
        elif doc.xas is not None and doc.xas.get("mix.loudness") is not None:
            # no audio: the loudness of the file stands in for the envelope
            signal = doc.xas.get("mix.loudness")
            lo, hi = signal.range
            level = np.clip((np.nan_to_num(signal.values) - lo) / max(hi - lo, 1e-12), 0.0, 1.0)
            brush = pg.mkBrush(theme.color(theme.SERIES[0], 0.6))
            for sign in (1.0, -1.0):
                self._add(pg.PlotDataItem(signal.times, sign * level, pen=None, fillLevel=0.0,
                                          fillBrush=brush, autoDownsample=True,
                                          downsampleMethod="peak", skipFiniteCheck=True))
        sections = doc.xas.get("structure.sections") if doc.xas is not None else None
        if sections is not None and len(sections.track):
            track = sections.track
            labels = sections.entry.get("labels") or []
            row = items.SegmentRow(
                STRIP[0], STRIP[1], track.start, track.end,
                [theme.series(int(i), 0.62) for i in track.label],
                [labels[int(i)] if int(i) < len(labels) else "" for i in track.label])
            self._add(items.SegmentsItem([row], 0.0, duration, STRIP[1] - STRIP[0], STRIP[0]))
        self._apply_range(self.time_range.t0, self.time_range.t1)

    def _add(self, item) -> None:
        self.addItem(item)
        self._content.append(item)

    def _region_moved(self) -> None:
        if not self._applying:
            a, z = self.region.getRegion()
            self.time_range.set(float(a), float(z))

    def _apply_range(self, t0: float, t1: float) -> None:
        self._applying = True
        try:
            self.region.setRegion((t0, t1))
        finally:
            self._applying = False

    def _clicked(self, event) -> None:
        if event.button() == QtCore.Qt.MouseButton.LeftButton \
                and self.box.sceneBoundingRect().contains(event.scenePos()):
            self.seekRequested.emit(float(self.box.mapSceneToView(event.scenePos()).x()))

    def set_playhead(self, t: float) -> None:
        self.line.setValue(t)
