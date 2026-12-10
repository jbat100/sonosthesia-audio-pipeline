"""Graphics items of the lanes.

Each item draws only what is on view (and, when the playhead moves, only
the strip that was uncovered), so the cost of a repaint does not grow with
the length of the track.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore, QtGui, QtWidgets

from . import theme

EXTENDED = QtWidgets.QGraphicsItem.GraphicsItemFlag.ItemUsesExtendedStyleOption
# Paths are kept as pixels between changes of the view, so that the strip the
# playhead uncovers on each frame is copied and not drawn again. Measured on a
# page of eight lanes of curves: 33 ms a frame without, a few with.
CACHED = QtWidgets.QGraphicsItem.CacheMode.DeviceCoordinateCache
MIP_COARSEST = 2048


# ------------------------------------------------------------------ images

class Mip:
    """An image [rows, columns] or [rows, columns, 3] whose column `c` is
    centred on `start + c * period`, with copies of half the columns for
    zoomed-out views."""

    def __init__(self, image: np.ndarray, start: float, period: float, keep: str = "max"):
        self.start, self.period = float(start), float(period)
        self.levels, self.steps = [np.ascontiguousarray(image)], [1]
        while self.levels[-1].shape[1] // 2 >= MIP_COARSEST:
            prev = self.levels[-1]
            even = prev[:, :prev.shape[1] // 2 * 2]
            half = np.maximum(even[:, 0::2], even[:, 1::2]) if keep == "max" else even[:, 0::2]
            self.levels.append(np.ascontiguousarray(half))
            self.steps.append(self.steps[-1] * 2)

    def view(self, t0: float, t1: float, pixels: int):
        columns = self.levels[0].shape[1]
        first = max(0, int(np.floor((t0 - self.start) / self.period)))
        last = min(columns, int(np.ceil((t1 - self.start) / self.period)) + 1)
        if last <= first:
            return None, 0.0, self.period
        level = 0
        while (level + 1 < len(self.levels)
               and (last - first) / self.steps[level] > 2 * max(1, pixels)):
            level += 1
        step = self.steps[level]
        a, z = first // step, -(-last // step)
        return (self.levels[level][:, a:z], self.start + (a * step - 0.5) * self.period,
                step * self.period)


class ViewImage(pg.ImageItem):
    """An image that holds only the part of its source near the view. The
    source answers `view(t0, t1, pixels)` (a `Mip`, or the spectrogram)."""

    def __init__(self, y0: float, height: float, lut: Optional[np.ndarray] = None):
        super().__init__(axisOrder="row-major")
        self._y0, self._h = float(y0), float(height)
        self.lut = lut
        self.source = None
        self._have = None
        self.setZValue(-10)

    def set_source(self, source) -> None:
        self.source = source
        self._have = None
        if source is None:
            self.clear()

    def set_extent(self, y0: float, height: float) -> None:
        self._y0, self._h = float(y0), float(height)
        self._have = None

    def update_view(self, t0: float, t1: float, pixels: int) -> None:
        if self.source is None or t1 <= t0:
            return
        width = t1 - t0
        if self._have is not None:
            a, z, w = self._have
            if a <= t0 and z >= t1 and abs(width - w) <= 0.01 * w:
                return
        a, z = t0 - 0.5 * width, t1 + 0.5 * width
        image, start, column = self.source.view(a, z, 2 * max(1, pixels))
        if image is None or image.shape[1] == 0:
            self.clear()
            self._have = (a, z, width)
            return
        if self.lut is not None and image.ndim == 2:
            self.setImage(image, autoLevels=False, levels=(0, 255), lut=self.lut)
        else:
            self.setImage(image, autoLevels=False)
        self.setRect(QtCore.QRectF(start, self._y0, image.shape[1] * column, self._h))
        self._have = (a, z, width)


# ---------------------------------------------------------------- segments

@dataclass
class SegmentRow:
    y0: float
    y1: float
    starts: np.ndarray
    ends: np.ndarray
    colors: list                            # a QColor per segment
    labels: Optional[list] = None           # a text per segment
    elide: bool = False                     # cut the text to the segment in place of hiding it
    indices: Optional[np.ndarray] = None    # of the records in their track
    signal: str = ""                        # the stream the records belong to


class SegmentsItem(pg.GraphicsObject):
    """Rows of rectangles with labels: bands, text and gates."""

    def __init__(self, rows: list, t0: float, t1: float, height: float, y0: float = 0.0):
        super().__init__()
        self.rows = rows
        self._rect = QtCore.QRectF(t0, y0, max(t1 - t0, 1e-6), height)
        self.setFlag(EXTENDED)
        self._font = theme.small_font()
        self._metrics = QtGui.QFontMetricsF(self._font)
        self._widths = {}
        self._ink = theme.color(theme.INK)

    def boundingRect(self):
        return self._rect

    def _width(self, text: str) -> float:
        width = self._widths.get(text)
        if width is None:
            width = self._widths[text] = self._metrics.horizontalAdvance(text)
        return width

    def paint(self, p, option, widget=None):
        tr = p.worldTransform()
        sx, dx, sy, dy = tr.m11(), tr.m31(), tr.m22(), tr.m32()
        if sx <= 0:
            return
        exposed = option.exposedRect
        ta, tb = exposed.left(), exposed.right()
        box = self.getViewBox()
        # a label stays on view while its segment is: it starts at the left edge at the earliest
        edge = sx * box.viewRange()[0][0] + dx if box is not None else -1e9
        p.save()
        p.resetTransform()
        p.setFont(self._font)
        p.setPen(QtCore.Qt.PenStyle.NoPen)
        ascent = self._metrics.ascent()
        for row in self.rows:
            if len(row.starts) == 0:
                continue
            top, bottom = sorted((sy * row.y1 + dy, sy * row.y0 + dy))
            top, bottom = top + 2.0, bottom - 2.0
            i0 = int(np.searchsorted(row.ends, ta, side="right"))
            i1 = int(np.searchsorted(row.starts, tb, side="left"))
            labelled = row.labels is not None and bottom - top >= ascent
            for i in range(i0, i1):
                x0 = sx * float(row.starts[i]) + dx
                x1 = sx * float(row.ends[i]) + dx
                width = x1 - x0
                # a gap of the surface between neighbours, where there is room for one
                rect = QtCore.QRectF(x0 + 0.5, top, max(width - 1.0, 1.0), bottom - top)
                p.fillRect(rect, row.colors[i])
                if not labelled:
                    continue
                at = max(x0, edge)
                width = x1 - at
                text = row.labels[i]
                if not text or width < 12.0:
                    continue
                if self._width(text) > width - 6.0:
                    if not row.elide:
                        continue
                    text = self._metrics.elidedText(text, QtCore.Qt.TextElideMode.ElideRight,
                                                    width - 6.0)
                p.setPen(self._ink)
                p.drawText(QtCore.QPointF(at + 3.0, (top + bottom + ascent) / 2.0 - 1.0), text)
                p.setPen(QtCore.Qt.PenStyle.NoPen)
        p.restore()

    def record_at(self, t: float, y: float):
        """(row, index in the row) of the segment under a point, or None."""
        for row in self.rows:
            if not row.y0 <= y <= row.y1 or len(row.starts) == 0:
                continue
            i = int(np.searchsorted(row.starts, t, side="right")) - 1
            if i >= 0 and t <= row.ends[i]:
                return row, i
        return None


# ------------------------------------------------------------------- notes

class NotesItem(pg.GraphicsObject):
    """A rectangle per note at its pitch, more opaque with its velocity."""

    def __init__(self, starts, ends, pitches, strengths, base: QtGui.QColor):
        super().__init__()
        self.starts = np.asarray(starts, dtype=np.float64)
        self.ends = np.asarray(ends, dtype=np.float64)
        self.pitches = np.asarray(pitches, dtype=np.float64)
        self.longest = float((self.ends - self.starts).max()) if len(self.starts) else 0.0
        level = np.clip(np.rint(np.asarray(strengths, dtype=np.float64) * 3), 0, 3).astype(int)
        self.level = level
        self.shades = []
        for alpha in (0.4, 0.6, 0.8, 1.0):
            c = QtGui.QColor(base)
            c.setAlphaF(alpha)
            self.shades.append(c)
        self.setFlag(EXTENDED)
        if len(self.starts):
            self._rect = QtCore.QRectF(float(self.starts.min()), float(self.pitches.min()) - 0.5,
                                       float(self.ends.max() - self.starts.min()) or 1e-6,
                                       float(self.pitches.max() - self.pitches.min()) + 1.0)
        else:
            self._rect = QtCore.QRectF()

    def boundingRect(self):
        return self._rect

    def paint(self, p, option, widget=None):
        if not len(self.starts):
            return
        exposed = option.exposedRect
        i0 = int(np.searchsorted(self.starts, exposed.left() - self.longest, side="left"))
        i1 = int(np.searchsorted(self.starts, exposed.right(), side="right"))
        for i in range(i0, i1):
            p.fillRect(QtCore.QRectF(self.starts[i], self.pitches[i] - 0.42,
                                     self.ends[i] - self.starts[i], 0.84),
                       self.shades[self.level[i]])

    def record_at(self, t: float, y: float) -> Optional[int]:
        hit = np.nonzero((self.starts <= t) & (self.ends >= t) & (np.abs(self.pitches - y) <= 0.5))[0]
        return int(hit[0]) if len(hit) else None


# ---------------------------------------------------------------- waveform

class WaveformItem(pg.GraphicsObject):
    """The lowest and highest sample per pixel, from the levels of the
    pyramid."""

    def __init__(self, duration: float):
        super().__init__()
        self.pyramid = None
        self._rect = QtCore.QRectF(0.0, -1.0, max(duration, 1e-6), 2.0)
        self._path = None
        self._have = None
        self._brush = QtGui.QBrush(theme.color(theme.SERIES[0], 0.9))
        self.setCacheMode(CACHED)

    def set_pyramid(self, pyramid) -> None:
        self.pyramid = pyramid
        self._path = self._have = None
        if pyramid is not None:
            self._rect = QtCore.QRectF(0.0, -1.0, max(pyramid.samples / pyramid.sample_rate, 1e-6), 2.0)
            self.prepareGeometryChange()
        self.update()

    def boundingRect(self):
        return self._rect

    def _ensure(self) -> None:
        box = self.getViewBox()
        if box is None or self.pyramid is None:
            return
        (t0, t1), pixels = box.viewRange()[0], max(1, int(box.width()))
        width = t1 - t0
        if width <= 0:
            return
        if self._have is not None:
            a, z, w = self._have
            if a <= t0 and z >= t1 and abs(width - w) <= 0.01 * w:
                return
        a, z = t0 - 0.5 * width, t1 + 0.5 * width
        rate = self.pyramid.sample_rate
        times, low, high = self.pyramid.query(a * rate, z * rate, 2 * pixels)
        self._have = (a, z, width)
        if len(times) == 0:
            self._path = None
            return
        x = np.concatenate([times, times[::-1]])
        y = np.concatenate([high, low[::-1]]).astype(np.float64)
        path = pg.arrayToQPath(x, y, connect="all")
        path.closeSubpath()
        self._path = path

    def paint(self, p, option, widget=None):
        self._ensure()
        if self._path is not None:
            p.setPen(QtCore.Qt.PenStyle.NoPen)
            p.fillPath(self._path, self._brush)


# ------------------------------------------------------------------- stems

def stems_item(times, bases, tops, durations, pen) -> pg.PlotCurveItem:
    """A vertical stem per event, from its base to its top, with a flag of
    the length of the event where it has one. One path for the lot."""
    times = np.asarray(times, dtype=np.float64)
    n = len(times)
    x = np.repeat(times, 2)
    y = np.empty(2 * n, dtype=np.float64)
    y[0::2], y[1::2] = bases, tops
    if durations is not None and n and np.any(np.asarray(durations) > 0):
        flag_x = np.empty(2 * n, dtype=np.float64)
        flag_x[0::2], flag_x[1::2] = times, times + np.asarray(durations, dtype=np.float64)
        x = np.concatenate([x, flag_x])
        y = np.concatenate([y, np.repeat(np.asarray(tops, dtype=np.float64), 2)])
    item = pg.PlotCurveItem(x=x, y=y, connect="pairs", pen=pen, skipFiniteCheck=True)
    item.setCacheMode(CACHED)
    return item


# -------------------------------------------------------------------- grid

class GridItem(pg.GraphicsObject):
    """Bar lines, and beat lines where they are far enough apart."""

    def __init__(self, bars: np.ndarray, beats: np.ndarray, duration: float):
        super().__init__()
        self.bars, self.beats = bars, beats
        self._rect = QtCore.QRectF(0.0, -1e6, max(duration, 1e-6), 2e6)
        self.setFlag(EXTENDED)
        self.setZValue(40)
        self._bar_pen = QtGui.QPen(theme.color(theme.INK, 0.28), 1)
        self._beat_pen = QtGui.QPen(theme.color(theme.INK, 0.12), 1)

    def boundingRect(self):
        return self._rect

    def paint(self, p, option, widget=None):
        tr = p.worldTransform()
        sx, dx, sy, dy = tr.m11(), tr.m31(), tr.m22(), tr.m32()
        box = self.getViewBox()
        if sx <= 0 or box is None:
            return
        exposed = option.exposedRect
        low, high = box.viewRange()[1]
        top, bottom = sorted((sy * low + dy, sy * high + dy))
        height = bottom - top
        p.save()
        p.resetTransform()
        for times, pen, least in ((self.beats, self._beat_pen, 9.0), (self.bars, self._bar_pen, 4.0)):
            if len(times) < 2:
                continue
            i0 = int(np.searchsorted(times, exposed.left(), side="left"))
            i1 = int(np.searchsorted(times, exposed.right(), side="right"))
            if i1 <= i0:
                continue
            spacing = sx * float(np.median(np.diff(times[max(0, i0 - 1):i1 + 1]))) \
                if i1 - i0 >= 1 and len(times) > 1 else least
            if spacing < least:
                continue
            p.setPen(pen)
            p.drawLines([QtCore.QLineF(sx * float(t) + dx, top, sx * float(t) + dx, top + height)
                         for t in times[i0:i1]])
        p.restore()


class BarNumbersItem(pg.GraphicsObject):
    """Bar numbers of the ruler: as many as fit, in steps of 1, 2, 4, 8…"""

    def __init__(self, times: np.ndarray, numbers: np.ndarray, duration: float):
        super().__init__()
        self.times, self.numbers = times, numbers
        self._rect = QtCore.QRectF(0.0, 0.0, max(duration, 1e-6), 1.0)
        self._font = theme.small_font()
        self._pen = QtGui.QPen(theme.color(theme.INK_SECONDARY))
        self._tick = QtGui.QPen(theme.color(theme.AXIS))

    def boundingRect(self):
        return self._rect

    def paint(self, p, option, widget=None):
        tr = p.worldTransform()
        sx, dx, sy, dy = tr.m11(), tr.m31(), tr.m22(), tr.m32()
        box = self.getViewBox()
        if sx <= 0 or box is None or len(self.times) == 0:
            return
        t0, t1 = box.viewRange()[0]
        i0 = int(np.searchsorted(self.times, t0, side="left"))
        i1 = int(np.searchsorted(self.times, t1, side="right"))
        if i1 <= i0:
            return
        spacing = sx * (t1 - t0) / max(1, i1 - i0)
        step = 1
        while spacing * step < 38.0:
            step *= 2
        y_top, y_bottom = sorted((sy * 1.0 + dy, sy * 0.0 + dy))
        p.save()
        p.resetTransform()
        p.setFont(self._font)
        for i in range(i0, i1):
            number = int(self.numbers[i])
            x = sx * float(self.times[i]) + dx
            major = number % step == (1 % step)
            p.setPen(self._tick)
            p.drawLine(QtCore.QLineF(x, y_bottom - (7.0 if major else 3.0), x, y_bottom))
            if major:
                p.setPen(self._pen)
                p.drawText(QtCore.QPointF(x + 3.0, y_bottom - 4.0), str(number))
        p.restore()


class TimeAxis(pg.AxisItem):
    """Seconds as minutes and seconds."""

    def tickStrings(self, values, scale, spacing):
        out = []
        for v in values:
            sign = "-" if v < 0 else ""
            v = abs(v)
            minutes = int(v // 60)
            seconds = v - 60 * minutes
            if spacing >= 1:
                out.append(f"{sign}{minutes}:{int(round(seconds)):02d}")
            elif spacing >= 0.1:
                out.append(f"{sign}{minutes}:{seconds:04.1f}")
            else:
                out.append(f"{sign}{minutes}:{seconds:06.3f}")
        return out


def corner_text(parent, html: str) -> QtWidgets.QGraphicsTextItem:
    """Text fixed to the top left corner of a view box, whatever its range."""
    item = QtWidgets.QGraphicsTextItem(parent)
    item.setFont(theme.small_font())
    item.setDefaultTextColor(theme.color(theme.INK_SECONDARY))
    item.setHtml(html)
    item.setPos(2.0, -2.0)
    item.setZValue(100)
    item.setAcceptedMouseButtons(QtCore.Qt.MouseButton.NoButton)
    item.setAcceptHoverEvents(False)
    return item
