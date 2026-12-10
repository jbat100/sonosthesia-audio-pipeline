"""The side panel, the file summary, the banner and the tree of streams."""
from __future__ import annotations

import json
import time

from PySide6 import QtCore, QtGui, QtWidgets

from .. import layout, summary
from ..document import CONTINUOUS, Document, XasData
from ..musicaltime import clock_text
from . import theme


def _table(columns: list) -> QtWidgets.QTreeWidget:
    tree = QtWidgets.QTreeWidget()
    tree.setColumnCount(len(columns))
    tree.setHeaderLabels(columns)
    tree.setRootIsDecorated(False)
    tree.setAlternatingRowColors(True)
    tree.setUniformRowHeights(True)
    tree.setFocusPolicy(QtCore.Qt.FocusPolicy.ClickFocus)
    tree.setSelectionMode(QtWidgets.QAbstractItemView.SelectionMode.NoSelection)
    return tree


def _fill(tree: QtWidgets.QTreeWidget, rows: list) -> None:
    """Replace the rows, reusing the items so a refresh does not flicker."""
    while tree.topLevelItemCount() > len(rows):
        tree.takeTopLevelItem(tree.topLevelItemCount() - 1)
    for i, row in enumerate(rows):
        item = tree.topLevelItem(i)
        if item is None:
            item = QtWidgets.QTreeWidgetItem(tree)
        for column, text in enumerate(row):
            if item.text(column) != text:
                item.setText(column, text)
                item.setToolTip(column, text)


def record_rows(xas: XasData, name: str, index) -> list:
    """What the Selection panel shows: a record with its channel, label
    and every attribute, or the descriptor entry of a stream, with its
    recipe when it is baked."""
    signal = xas.get(name)
    if signal is None:
        return []
    entry = signal.entry
    if index is None or signal.kind == CONTINUOUS:
        rows = [("stream", signal.stream), ("signal", name), ("kind", signal.kind),
                ("source", signal.badge), ("analyser", signal.stream_entry.get("analyser", ""))]
        if signal.kind == CONTINUOUS:
            period = signal.track.period
            rows += [("frames", f"{signal.count}, one every {period * 1000:.2f} ms")]
            for key in ("unit", "range", "codec", "interpolation", "period", "dimension",
                        "monotonic", "window", "alignment", "live"):
                if key in entry:
                    rows.append((key, str(entry[key])))
            if entry.get("recipe"):
                for line in json.dumps(entry["recipe"], indent=1, ensure_ascii=False).split("\n")[1:-1]:
                    rows.append(("recipe", line.strip().rstrip(",")))
        else:
            rows += [("records", str(signal.count))]
            for key in ("channels", "labels", "attributes", "live"):
                value = entry.get(key)
                if value:
                    text = ", ".join(map(str, value)) if isinstance(value, list) else str(value)
                    rows.append((key, text if len(text) < 200 else text[:197] + "…"))
        return rows
    track = signal.track
    i = int(index)
    channels, labels = entry.get("channels") or [], entry.get("labels") or []
    rows = [("stream", name), ("record", f"{i + 1} of {len(track)}"),
            ("start", f"{track.start[i]:.4f} s  ({clock_text(track.start[i])})"),
            ("tick", str(int(round(track.start[i] * xas.sample_rate))))]
    if track.duration[i] > 0:
        rows.append(("duration", f"{track.duration[i]:.4f} s"))
    if channels:
        rows.append(("channel", channels[int(track.channel[i])]))
    if labels and int(track.label[i]) < len(labels):
        rows.append(("label", labels[int(track.label[i])]))
    for key, values in track.attributes.items():
        rows.append((key, f"{float(values[i]):.5g}"))
    rows.append(("source", signal.badge))
    return rows


class SidePanel(QtWidgets.QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        box = QtWidgets.QVBoxLayout(self)
        box.setContentsMargins(4, 4, 4, 4)
        self.now = _table(["Now", ""])
        self.cursor_title = QtWidgets.QLabel("Cursor")
        self.cursor = _table(["Cursor", "Value", "0–1"])
        self.selection = _table(["Selection", ""])
        split = QtWidgets.QSplitter(QtCore.Qt.Orientation.Vertical)
        for tree in (self.now, self.cursor, self.selection):
            tree.header().setStretchLastSection(True)
            split.addWidget(tree)
        split.setSizes([220, 320, 260])
        box.addWidget(split)
        self.setMinimumWidth(240)

    def set_now(self, rows: list) -> None:
        _fill(self.now, [(a, b) for a, b in rows])

    def set_cursor(self, t, rows: list) -> None:
        head = [("time", "" if t is None else f"{t:.3f} s", "")]
        _fill(self.cursor, head + [tuple(r) for r in rows])

    def set_selection(self, rows: list) -> None:
        _fill(self.selection, [(a, b) for a, b in rows])

    def clear(self) -> None:
        for tree in (self.now, self.cursor, self.selection):
            tree.clear()


class Banner(QtWidgets.QLabel):
    """What is wrong with the pair on view. Hidden when nothing is."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWordWrap(True)
        self.setTextFormat(QtCore.Qt.TextFormat.RichText)
        self.setStyleSheet(f"background: #2a2416; color: {theme.INK}; padding: 6px 10px;"
                           f"border-left: 3px solid {theme.WARNING};")
        self.hide()

    def set_problems(self, problems: list) -> None:
        if not problems:
            self.hide()
            return
        from html import escape
        self.setText("<br>".join(f"⚠&nbsp; {escape(p)}" for p in problems))
        self.show()


class SummaryView(QtWidgets.QTabWidget):
    """The file summary of the overview page."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.file = _table(["", ""])
        self.file.setHeaderHidden(True)
        self.analysers = _table(["Capability", "Analyser", "Version", "Licence", "Model"])
        self.streams = _table(["Stream", "Kind", "Content", "Size", "Source"])
        self.checks = _table(["Check", "Result"])
        self.addTab(self.file, "File")
        self.addTab(self.analysers, "Analysers")
        self.addTab(self.streams, "Streams")
        self.addTab(self.checks, "Checks")
        self.setDocumentMode(True)

    def set_document(self, doc: Document) -> None:
        xas = doc.xas
        if xas is None:
            rows = [("XAS file", doc.xas_error or "none")]
            if doc.audio is not None:
                rows += [("Audio", doc.audio.path.name),
                         ("Duration", f"{doc.audio.duration:.2f} s"),
                         ("Sample rate", f"{doc.audio.sample_rate} Hz")]
            _fill(self.file, rows)
            _fill(self.analysers, [])
            _fill(self.streams, [])
        else:
            rows = list(summary.header(xas))
            for key, text in summary.metadata(xas):
                lines = text.split("\n")
                rows.append((key, lines[0]))
                rows += [("", line) for line in lines[1:]]
            rows.append(("Read", time.strftime("%H:%M:%S", time.localtime(xas.loaded_at))))
            _fill(self.file, rows)
            _fill(self.analysers, summary.analysers(xas))
            _fill(self.streams, summary.streams(xas))
            for tree in (self.file, self.analysers, self.streams):
                for column in range(tree.columnCount() - 1):
                    tree.resizeColumnToContents(column)
        checks = [(c.key, ("ok: " if c.ok else "FAILED: ") + c.message) for c in doc.checks]
        if doc.audio is None and xas is not None:
            checks.insert(0, ("audio", doc.audio_error or (
                "being decoded" if doc.audio_pending else "not loaded")))
        _fill(self.checks, checks)
        self.checks.resizeColumnToContents(0)
        failed = sum(1 for c in doc.checks if not c.ok)
        self.setTabText(3, f"Checks ({failed} failed)" if failed else "Checks")


class StreamTree(QtWidgets.QTreeWidget):
    """Every stream and component of the file, with a tick box each."""
    tickedChanged = QtCore.Signal(list)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setHeaderLabels(["Stream", "Drawn as"])
        self.setFocusPolicy(QtCore.Qt.FocusPolicy.ClickFocus)
        self.setMinimumWidth(240)
        self._filling = False
        self.itemChanged.connect(self._changed)

    def set_document(self, xas: XasData, ticked: list) -> None:
        self._filling = True
        self.clear()
        unchecked, checked = QtCore.Qt.CheckState.Unchecked, QtCore.Qt.CheckState.Checked
        user = QtCore.Qt.ItemDataRole.UserRole
        for stream, names in layout.tree(xas):
            if names == [stream]:
                parent = self
            else:
                parent = QtWidgets.QTreeWidgetItem(self, [stream, f"{len(names)} components"])
                parent.setFlags(parent.flags() | QtCore.Qt.ItemFlag.ItemIsAutoTristate
                                | QtCore.Qt.ItemFlag.ItemIsUserCheckable)
            for name in names:
                signal = xas.get(name)
                item = QtWidgets.QTreeWidgetItem(parent, [name, layout.renderer_for(signal)])
                item.setFlags(item.flags() | QtCore.Qt.ItemFlag.ItemIsUserCheckable)
                item.setCheckState(0, checked if name in ticked else unchecked)
                item.setData(0, user, name)
        self.resizeColumnToContents(0)
        self._filling = False

    def ticked(self) -> list:
        user = QtCore.Qt.ItemDataRole.UserRole
        out = []
        iterator = QtWidgets.QTreeWidgetItemIterator(self)
        while iterator.value():
            item = iterator.value()
            name = item.data(0, user)
            if name and item.checkState(0) == QtCore.Qt.CheckState.Checked:
                out.append(name)
            iterator += 1
        return out

    def _changed(self, item, column) -> None:
        if not self._filling:
            self.tickedChanged.emit(self.ticked())
