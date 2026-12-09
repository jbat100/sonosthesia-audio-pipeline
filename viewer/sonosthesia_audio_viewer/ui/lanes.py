"""A lane: one plot on the shared time axis, drawing the layers of a
`layout.Lane`.

The vertical axis depends on what the lane holds:

- `rows`: bands, text, gates and markers, a row each from the top. A curve
  in such a lane is drawn through its `range` over the full height.
- `value`: curves on one axis, in their unit or normalised.
- `pitch`: MIDI pitch, shared by the spectrogram, the piano roll, pitch
  curves and curves in Hz.
- `heat`: one row per value of a vector component.
- `wave`: the waveform.
"""
from __future__ import annotations

from html import escape
from typing import Optional

import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore, QtGui

from .. import layout
from ..document import CONTINUOUS, POINT, SEGMENT, Document, Signal
from ..spectrogram import NOTE_NAMES, hz_to_midi, midi_to_hz
from . import items, theme

DEFAULT_PITCH_RANGE = (23.5, 131.5)
MAX_FLAGS = 6000            # events beyond this are drawn without their length
CAPTION_HEIGHT = 17         # of the line above each lane that names what it draws


def short(name: str, limit: int = 15) -> str:
    return name if len(name) <= limit else name[:limit - 1] + "…"


def tail(name: str) -> str:
    """`structure.sections` -> `sections`."""
    return name.split(".", 1)[1] if "." in name else name


def run_lengths(values: np.ndarray):
    """Indices at which a series changes value, with index 0."""
    if len(values) == 0:
        return np.zeros(0, dtype=np.int64)
    return np.concatenate([[0], np.flatnonzero(values[1:] != values[:-1]) + 1])


class LaneView:
    def __init__(self, lane: layout.Lane, doc: Document, state: layout.ViewState):
        self.lane = lane
        self.doc = doc
        self.xas = doc.xas
        self.state = state
        self.duration = max(doc.duration, 1e-3)
        self.axis = pg.AxisItem("left")
        self.axis.setWidth(theme.AXIS_WIDTH)
        self.axis.setStyle(tickFont=theme.small_font(), tickLength=-4, tickTextOffset=4)
        self.axis.setPen(theme.AXIS)
        self.axis.setTextPen(theme.INK_SECONDARY)
        self.plot = pg.PlotItem(axisItems={"left": self.axis})
        self.plot.hideAxis("bottom")
        self.plot.setMenuEnabled(False)
        self.plot.hideButtons()
        self.plot.setContentsMargins(0, 0, 0, 0)
        self.vb = self.plot.vb
        self.vb.setMouseEnabled(x=True, y=False)
        self.vb.setDefaultPadding(0.0)
        self.vb.disableAutoRange()
        self.vb.setLimits(xMin=-0.02 * self.duration, xMax=1.02 * self.duration,
                          minXRange=0.01, maxXRange=1.04 * self.duration)
        self.images = []            # ViewImage items to keep in step with the view
        self.waveforms = []
        self.spectrograms = []      # ViewImage items waiting for the spectrogram
        self.pickers = []           # (t, y, tolerance) -> (signal name, record index) or None
        self.event_times = []
        self.legend = []            # (name, QColor or None)
        self.placeholder = None
        self.kind = self._kind()
        self.y_range = (0.0, 1.0)
        getattr(self, f"_build_{self.kind}")()
        self.vb.setYRange(*self.y_range, padding=0.0)
        self._caption()

    # ------------------------------------------------------------- helpers
    def _kind(self) -> str:
        renderers = [layer.renderer for layer in self.lane.layers]
        if (layout.SPECTROGRAM in renderers or layout.PIANOROLL in renderers
                or any(layer.options.get("on_pitch") for layer in self.lane.layers)):
            return "pitch"
        if any(r in layout.ROW_RENDERERS for r in renderers):
            return "rows"
        if layout.HEATMAP in renderers:
            return "heat"
        if renderers and all(r == layout.WAVEFORM for r in renderers):
            return "wave"
        return "value"

    def _signal(self, layer) -> Optional[Signal]:
        return self.xas.get(layer.signal) if self.xas is not None and layer.signal else None

    def _pen(self, index: int, layer) -> QtGui.QPen:
        if layer.options.get("dim"):
            return pg.mkPen(theme.color(theme.INK_SECONDARY, 0.6), width=1)
        if layer.options.get("strong"):
            return pg.mkPen(theme.series(0), width=2)
        return pg.mkPen(theme.series(index), width=1)

    def _add_curve(self, x, y, pen, finite=True, fill=None, level=0.0):
        options = dict(pen=pen, connect="all" if finite else "finite", skipFiniteCheck=finite,
                       autoDownsample=True, downsampleMethod="peak", clipToView=True,
                       antialias=False)
        if fill is not None:
            options.update(fillLevel=level, fillBrush=fill)
        item = pg.PlotDataItem(np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64),
                               **options)
        item.curve.setCacheMode(items.CACHED)
        self.plot.addItem(item)
        return item

    def _normalise(self, signal: Signal, values) -> np.ndarray:
        lo, hi = signal.range
        return np.clip((np.asarray(values, dtype=np.float64) - lo) / max(hi - lo, 1e-12), 0.0, 1.0)

    def _strip(self, image: np.ndarray, signal: Signal, y0: float, height: float, lut=None):
        mip = items.Mip(image, signal.track.start, signal.track.period, keep="stride")
        item = items.ViewImage(y0, height, lut)
        item.set_source(mip)
        self.plot.addItem(item)
        self.images.append(item)

    # ------------------------------------------------- continuous layers
    def _draw_value(self, index: int, layer, signal: Signal, low: float, high: float,
                    fitted: bool) -> None:
        """Draw a continuous signal between `low` and `high` of the lane.
        `fitted` maps it through its range (or its own natural span) onto
        that extent; otherwise the values are used as they are."""
        times = signal.times
        values = np.nan_to_num(signal.values.astype(np.float64))
        pen = self._pen(index, layer)
        color = pen.color()
        span = high - low
        renderer = layer.renderer

        def place(v, unit_low, unit_high):
            if not fitted:
                return v
            return low + span * np.clip((v - unit_low) / max(unit_high - unit_low, 1e-12), 0, 1)

        lo, hi = signal.range
        if renderer == layout.POSITION:
            phase = values - np.floor(values)
            wraps = np.flatnonzero(np.diff(phase) < -0.5) + 1
            x = np.insert(times, wraps, np.nan)
            y = np.insert(low + span * phase if fitted else phase, wraps, np.nan)
            self._add_curve(x, y, pen, finite=False)
        elif renderer == layout.WRAP:
            period = float(signal.entry.get("period") or 1.0)
            wraps = np.flatnonzero(np.abs(np.diff(values)) > 0.5 * period) + 1
            y = place(values, 0.0, period)
            self._add_curve(np.insert(times, wraps, np.nan), np.insert(y, wraps, np.nan), pen,
                            finite=False)
            if not fitted or self.kind == "value":
                hue = np.rint(values / period * 255.0).astype(np.uint8)[None, :]
                self._strip(hue, signal, low - 0.16 * span, 0.12 * span, theme.hue_lut())
        elif renderer == layout.TRAJECTORY:
            for d in range(values.shape[1]):
                self._add_curve(times, place(values[:, d], lo, hi), pg.mkPen(theme.series(d), width=1))
            if values.shape[1] == 3 and (not fitted or self.kind == "value"):
                rgb = np.rint(self._normalise(signal, values) * 255.0).astype(np.uint8)[None, :, :]
                self._strip(rgb, signal, low - 0.16 * span, 0.12 * span)
            color = None
        elif renderer == layout.STEP:
            starts = run_lengths(values)
            if len(starts):
                edges = np.append(times[starts], times[-1] + signal.track.period)
                x = np.repeat(edges, 2)[1:-1]
                y = np.repeat(place(values[starts], lo, hi), 2)
                gate = lo == 0.0 and hi == 1.0
                fill = pg.mkBrush(theme.color(color.name(), 0.25)) if gate else None
                self._add_curve(x, y, pen, fill=fill, level=low if fitted else 0.0)
        else:
            self._add_curve(times, place(values, lo, hi), pen)
        self.legend.append((signal.name, color, signal.unit))

    def _value_extent(self, layers) -> tuple:
        """The axis of a value lane: the ranges of what it draws."""
        low, high = [], []
        for layer in layers:
            signal = self._signal(layer)
            if signal is None or signal.kind != CONTINUOUS:
                continue
            if layer.renderer == layout.POSITION:
                lo, hi = 0.0, 1.0
            elif layer.renderer == layout.WRAP:
                lo, hi = 0.0, float(signal.entry.get("period") or 1.0)
            else:
                lo, hi = signal.range
            low.append(lo)
            high.append(hi)
        if not low:
            return 0.0, 1.0
        lo, hi = min(low), max(high)
        return (lo, hi) if hi > lo else (lo, lo + 1.0)

    def _reference_line(self, value: float) -> None:
        self.plot.addItem(pg.InfiniteLine(
            pos=value, angle=0, movable=False,
            pen=pg.mkPen(theme.AXIS, width=1, style=QtCore.Qt.PenStyle.DashLine)))

    # ------------------------------------------------------------- kinds
    def _build_value(self) -> None:
        layers = [l for l in self.lane.layers if self._signal(l) is not None]
        fit_all = self.state.normalised or all(l.options.get("fit") for l in layers)
        low, high = (0.0, 1.0) if fit_all else self._value_extent(
            [l for l in layers if not l.options.get("fit")])
        span = high - low
        strip = any(l.renderer == layout.WRAP or
                    (l.renderer == layout.TRAJECTORY and self._signal(l).dimension == 3)
                    for l in layers)
        for i, layer in enumerate(layers):
            signal = self._signal(layer)
            fitted = fit_all or bool(layer.options.get("fit"))
            self._draw_value(i, layer, signal, low, high, fitted)
            if "line" in layer.options:
                at = float(layer.options["line"])
                if fitted:
                    lo, hi = signal.range
                    at = low + span * min(max((at - lo) / max(hi - lo, 1e-12), 0.0), 1.0)
                self._reference_line(at)
        spans = self.lane.options.get("spans")
        if spans and self.xas is not None:
            entry = self.xas.metadata.get(spans[0]) or {}
            for pair in entry.get(spans[1]) or []:
                try:
                    region = pg.LinearRegionItem((float(pair[0]), float(pair[1])), movable=False,
                                                 brush=pg.mkBrush(theme.color(theme.WARNING, 0.18)),
                                                 pen=pg.mkPen(None))
                    self.plot.addItem(region)
                except (TypeError, ValueError, IndexError):
                    continue
        pad = 0.06 * span
        self.y_range = (low - (0.2 * span if strip else pad), high + pad)

    def _build_rows(self) -> None:
        layers = [l for l in self.lane.layers if self._signal(l) is not None]
        plans, total = [], 0
        for layer in layers:
            signal = self._signal(layer)
            if layer.renderer == layout.MARKERS:
                rows = layout.marker_rows(signal, layer.options)
            elif layer.renderer in (layout.BANDS, layout.TEXT):
                channels = signal.entry.get("channels") or []
                rows = [(c, "channel", i) for i, c in enumerate(channels)] if len(channels) > 1 \
                    else [(tail(signal.name), "all", 0)]
            elif layer.renderer == layout.GATES:
                rows = [(signal.name.rsplit(".", 1)[0], "all", 0)]
            else:
                rows = []
            plans.append((layer, signal, rows, total))
            total += len(rows)
        total = max(total, 1)
        ticks, segment_rows = [], []
        gate = 0
        for index, (layer, signal, rows, first) in enumerate(plans):
            def y_of(r):
                return float(total - (first + r) - 1)
            for r, (name, _, _) in enumerate(rows):
                ticks.append((y_of(r) + 0.5, short(name)))
            if layer.renderer in (layout.BANDS, layout.TEXT):
                segment_rows += self._segment_rows(index, layer, signal, rows, y_of)
            elif layer.renderer == layout.GATES:
                segment_rows.append(self._gate_row(gate, signal, y_of(0)))
                gate += 1
            elif layer.renderer == layout.MARKERS:
                self._markers(index, layer, signal, rows, y_of)
            elif signal.kind == CONTINUOUS:
                self._draw_value(index, layer, signal, 0.0, float(total), True)
        if segment_rows:
            item = items.SegmentsItem(segment_rows, 0.0, self.duration, float(total))
            item.setZValue(-5)
            self.plot.addItem(item)
            self.pickers.append(lambda t, y, tol, item=item: self._pick_segment(item, t, y))
        self.axis.setTicks([ticks])
        self.y_range = (0.0, float(total))

    def _segment_rows(self, index, layer, signal, rows, y_of) -> list:
        track = signal.track
        labels = signal.entry.get("labels") or []
        text_mode = layer.renderer == layout.TEXT
        alpha = 0.22 if layer.options.get("dim") else 0.62
        pattern = layer.options.get("label")
        out = []
        for r, (_, kind, value) in enumerate(rows):
            picked = np.arange(len(track)) if kind == "all" else np.flatnonzero(track.channel == value)
            colors, texts = [], []
            for n, i in enumerate(picked):
                label = labels[int(track.label[i])] if int(track.label[i]) < len(labels) else ""
                if text_mode:
                    colors.append(theme.color("#2c2c2c" if n % 2 else "#383838"))
                elif labels:
                    colors.append(theme.series(int(track.label[i]), alpha))
                else:
                    colors.append(theme.series(index, alpha if n % 2 else 0.7 * alpha))
                if pattern:
                    try:
                        label = pattern.format(label=label, **{k: float(v[i])
                                                               for k, v in track.attributes.items()})
                    except (KeyError, ValueError, IndexError):
                        pass
                texts.append(label)
            out.append(items.SegmentRow(y_of(r), y_of(r) + 1.0, track.start[picked],
                                        track.end[picked], colors,
                                        texts if any(texts) else None, text_mode, picked,
                                        signal.name))
            self.event_times.append(track.start[picked])
        self.legend.append((signal.name, None, ""))
        return out

    def _gate_row(self, index: int, signal: Signal, y: float) -> items.SegmentRow:
        on = np.nan_to_num(signal.values) >= 0.5
        edges = np.diff(np.concatenate([[0], on.astype(np.int8), [0]]))
        times = np.append(signal.times, signal.times[-1] + signal.track.period if len(on) else 0.0)
        starts, ends = times[np.flatnonzero(edges == 1)], times[np.flatnonzero(edges == -1)]
        self.legend.append((signal.name, None, ""))
        return items.SegmentRow(y, y + 1.0, starts, ends,
                                [theme.series(index, 0.62)] * len(starts))

    def _markers(self, index, layer, signal, rows, y_of) -> None:
        track = signal.track
        keep = np.ones(len(track), dtype=bool)
        wanted = layer.options.get("filter")
        if wanted and wanted[0] in track.attributes:
            keep &= track.attributes[wanted[0]] >= wanted[1]
        chosen = layer.options.get("height")
        if chosen == "none":
            attribute = None
        elif chosen in track.attributes:
            attribute = chosen
        else:
            attribute = next((a for a in layout.HEIGHT_ATTRIBUTES if a in track.attributes), None)
        height = np.ones(len(track))
        if attribute is not None and keep.any():
            values = np.nan_to_num(track.attributes[attribute].astype(np.float64))
            low, high = float(values[keep].min()), float(values[keep].max())
            low = min(low, 0.0) if low >= 0.0 else low
            height = 0.15 + 0.85 * np.clip((values - low) / max(high - low, 1e-12), 0.0, 1.0)
        by = layer.options.get("rows")
        for r, (_, kind, value) in enumerate(rows):
            mask = keep.copy()
            if kind == "label":
                mask &= track.label == value
            elif kind == "channel":
                mask &= track.channel == value
            elif kind == "attribute":
                mask &= np.rint(track.attributes[by]) == value
            picked = np.flatnonzero(mask)
            color = theme.series(value if kind in ("label", "channel") else index)
            base = y_of(r) + 0.06
            tops = base + 0.88 * height[picked]
            durations = track.duration[picked] if len(picked) <= MAX_FLAGS else None
            self.plot.addItem(items.stems_item(track.start[picked], base, tops, durations,
                                               pg.mkPen(color, width=1)))
            self.event_times.append(track.start[picked])
            self.pickers.append(
                lambda t, y, tol, lo=y_of(r), picked=picked, signal=signal:
                self._pick_point(signal, picked, lo, t, y, tol))
        self.legend.append((signal.name, None, f"height: {attribute}" if attribute else ""))

    def _build_pitch(self) -> None:
        notes_low, notes_high = None, None
        index = 0
        for layer in self.lane.layers:
            signal = self._signal(layer)
            if layer.renderer == layout.SPECTROGRAM:
                if layer.options.get("toggle") and not self.state.notes_over_spectrogram:
                    continue
                item = items.ViewImage(0.0, 1.0, theme.heat_lut())
                self.plot.addItem(item)
                self.images.append(item)
                self.spectrograms.append(item)
            elif signal is None:
                continue
            elif layer.renderer == layout.PIANOROLL:
                track = signal.track
                pitch = track.attributes.get("pitch")
                if pitch is None or len(track) == 0:
                    self.legend.append((signal.name, None, ""))
                    continue
                strength = track.attributes.get("velocity", np.ones(len(track)))
                item = items.NotesItem(track.start, track.end, np.rint(pitch), strength,
                                       theme.series(2))
                self.plot.addItem(item)
                notes_low, notes_high = float(pitch.min()), float(pitch.max())
                self.event_times.append(track.start)
                self.pickers.append(lambda t, y, tol, item=item, signal=signal:
                                    self._pick_note(signal, item, t, y))
                self.legend.append((signal.name, theme.series(2), ""))
            elif signal.kind == CONTINUOUS:
                values = np.nan_to_num(signal.values.astype(np.float64))
                y = hz_to_midi(values) if signal.unit == "Hz" else values.copy()
                y[values <= 0.0] = np.nan
                voiced = self.xas.get(layer.options.get("voiced") or "")
                if voiced is not None and len(voiced.values) == len(y):
                    y[voiced.values < 0.5] = np.nan
                pen = pg.mkPen(theme.color(theme.INK, 0.9) if "voiced" in layer.options
                               else theme.series(index + 1), width=1)
                self._add_curve(signal.times, y, pen, finite=False)
                self.legend.append((signal.name, pen.color(), signal.unit))
                index += 1
        wanted = self.lane.options.get("pitch_range")
        if wanted:
            self.y_range = tuple(wanted)
        elif notes_low is not None:
            self.y_range = (max(notes_low - 6.0, DEFAULT_PITCH_RANGE[0]),
                            min(notes_high + 6.0, DEFAULT_PITCH_RANGE[1]))
        else:
            self.y_range = DEFAULT_PITCH_RANGE
        self._auto_pitch = not wanted and notes_low is None
        ticks = [(float(m), f"{NOTE_NAMES[0]}{m // 12 - 1}  {float(midi_to_hz(m)):.0f}")
                 for m in range(12, 140, 12)]
        self.axis.setTicks([ticks])
        self.refresh_audio()

    def _build_heat(self) -> None:
        for layer in self.lane.layers:
            signal = self._signal(layer)
            if signal is None or layer.renderer != layout.HEATMAP:
                continue
            image = np.rint(self._normalise(signal, np.nan_to_num(signal.values)) * 255.0)
            image = np.ascontiguousarray(image.astype(np.uint8).T)
            item = items.ViewImage(0.0, float(signal.dimension), theme.heat_lut())
            item.set_source(items.Mip(image, signal.track.start, signal.track.period))
            self.plot.addItem(item)
            self.images.append(item)
            self.y_range = (0.0, float(signal.dimension))
            if signal.dimension == 12:
                self.axis.setTicks([[(i + 0.5, NOTE_NAMES[i]) for i in range(12)]])
            else:
                step = max(1, signal.dimension // 6)
                self.axis.setTicks([[(i + 0.5, str(i + 1)) for i in range(0, signal.dimension, step)]])
            self.legend.append((signal.name, None, signal.unit))

    def _build_wave(self) -> None:
        item = items.WaveformItem(self.duration)
        self.plot.addItem(item)
        self.waveforms.append(item)
        self.y_range = (-1.0, 1.0)
        self.axis.setTicks([[(-1.0, "-1"), (0.0, "0"), (1.0, "1")]])
        self.refresh_audio()

    # --------------------------------------------------------------- audio
    def refresh_audio(self) -> None:
        """Take the waveform levels and the spectrogram when they arrive."""
        doc = self.doc
        waiting = ""
        for item in self.waveforms:
            item.set_pyramid(doc.pyramid)
            if doc.pyramid is None:
                waiting = "decoding the audio…" if doc.audio_pending else (
                    doc.audio_error or "no audio")
        for item in self.spectrograms:
            spectrogram = doc.spectrogram
            if spectrogram is None:
                item.set_source(None)
                waiting = "computing the spectrogram…" if doc.spectrogram_pending else (
                    "decoding the audio…" if doc.audio_pending else doc.audio_error or "no audio")
                continue
            low, high = spectrogram.midi_range
            item.set_extent(low, high - low)
            item.set_source(spectrogram)
            if getattr(self, "_auto_pitch", False):
                self.y_range = (low, high)
                self.vb.setYRange(low, high, padding=0.0)
        if self.placeholder is not None:
            self.placeholder.scene() and self.placeholder.scene().removeItem(self.placeholder)
            self.placeholder = None
        if waiting:
            self.placeholder = items.corner_text(self.vb, f"<i>{escape(waiting)}</i>")
            self.placeholder.setPos(4.0, 2.0)
        self.update_view()

    def update_view(self) -> None:
        (t0, t1), pixels = self.vb.viewRange()[0], max(1, int(self.vb.width()))
        for item in self.images:
            item.update_view(t0, t1, pixels)

    # ------------------------------------------------------------- caption
    def _caption(self) -> None:
        """The name of what the lane draws, and the source of its streams."""
        parts = [f'<span style="color:{theme.INK}">{escape(self.lane.title)}</span>']
        named = [entry for entry in self.legend if entry[1] is not None]
        if len(named) > 1 or (named and named[0][0] != self.lane.title):
            for name, color, unit in named:
                unit = f" ({escape(unit)})" if unit else ""
                parts.append(f'<span style="color:{color.name()}">■</span> {escape(name)}{unit}')
        elif named and named[0][2]:
            parts.append(escape(named[0][2]))
        extras = []
        for _, color, extra in self.legend:
            if color is None and extra and extra not in extras:
                extras.append(extra)
        parts += [escape(extra) for extra in extras]
        badges = []
        for name in self.lane.signals:
            signal = self.xas.get(name) if self.xas is not None else None
            if signal is not None and signal.badge and signal.badge not in badges:
                badges.append(signal.badge)
        if badges:
            parts.append(f'<span style="color:{theme.INK_SECONDARY}">[{escape(", ".join(badges))}]</span>')
        # in the title row of the plot, above the data, so that it covers nothing
        self.plot.setTitle(" &nbsp; ".join(parts), justify="left", size="8pt",
                           color=theme.INK_SECONDARY)
        self.plot.titleLabel.setMaximumHeight(CAPTION_HEIGHT)
        self.plot.layout.setRowFixedHeight(0, CAPTION_HEIGHT)

    # ------------------------------------------------------------- queries
    def _pick_segment(self, item, t, y):
        hit = item.record_at(t, y)
        if hit is None or hit[0].indices is None:
            return None
        row, i = hit
        return (row.signal, int(row.indices[i])) if row.signal else None

    def _pick_point(self, signal, picked, low, t, y, tolerance):
        if not low <= y <= low + 1.0 or len(picked) == 0:
            return None
        starts = signal.track.start[picked]
        i = int(np.clip(np.searchsorted(starts, t), 1, len(starts) - 1)) if len(starts) > 1 else 0
        if len(starts) > 1 and abs(starts[i - 1] - t) <= abs(starts[i] - t):
            i -= 1
        if abs(starts[i] - t) > tolerance:
            return None
        return signal.name, int(picked[i])

    def _pick_note(self, signal, item, t, y):
        i = item.record_at(t, y)
        return None if i is None else (signal.name, i)

    def pick(self, t: float, y: float, tolerance: float):
        """What a click selects: (signal name, record index), or (signal
        name, None) for the lane itself."""
        for picker in self.pickers:
            found = picker(t, y, tolerance)
            if found is not None:
                return found
        names = self.lane.signals
        return (names[-1] if self.lane.key.startswith(layout.BAKED) else names[0], None) \
            if names else None

    def record_times(self) -> np.ndarray:
        if not self.event_times:
            return np.zeros(0)
        return np.unique(np.concatenate(self.event_times))

    def values_at(self, t: float) -> list:
        """(name, raw, normalised) of each stream of the lane at a time,
        as the reference reader answers."""
        out = []
        if self.xas is None:
            return out
        reader = self.xas.reader
        for name in self.lane.signals:
            signal = self.xas.get(name)
            if signal.kind == CONTINUOUS:
                raw = np.atleast_1d(reader.sample(name, t))
                norm = np.atleast_1d(reader.normalised(name, t))
                unit = f" {signal.unit}" if signal.unit else ""
                if raw.size == 1:
                    out.append((name, f"{float(raw[0]):.4g}{unit}", f"{float(norm[0]):.2f}"))
                else:
                    shown = ", ".join(f"{float(v):.2f}" for v in raw[:3])
                    out.append((name, f"{shown}{'…' if raw.size > 3 else ''}{unit}", ""))
            elif signal.kind == SEGMENT and len(signal.track):
                channels = signal.entry.get("channels") or [None]
                for channel in channels if len(channels) > 1 else [None]:
                    record = reader.segment_at(name, t, channel)
                    label = "" if record is None else (
                        record["label"] if isinstance(record["label"], str) else f"#{record['index'] + 1}")
                    progress = "" if record is None else f"{record['progress']:.0%}"
                    out.append((name if channel is None else f"{name} {channel}", label, progress))
        return out
