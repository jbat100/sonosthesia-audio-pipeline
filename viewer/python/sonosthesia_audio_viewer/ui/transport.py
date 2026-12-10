"""The transport: play, position, tempo, volume and the view switches."""
from __future__ import annotations

from PySide6 import QtCore, QtGui, QtWidgets

from . import theme

FOLLOW_MODES = ("off", "page", "centred")
NO_FOCUS = QtCore.Qt.FocusPolicy.NoFocus      # keys belong to the window, not to a button


def _icon(shape: str) -> QtGui.QIcon:
    """The transport marks, drawn in the ink of the theme (the icons of
    the style are dark on a dark window)."""
    size = 40
    pixmap = QtGui.QPixmap(size, size)
    pixmap.fill(QtCore.Qt.GlobalColor.transparent)
    p = QtGui.QPainter(pixmap)
    p.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing)
    p.setPen(QtCore.Qt.PenStyle.NoPen)
    p.setBrush(theme.color(theme.INK))
    point = QtCore.QPointF
    if shape == "play":
        p.drawPolygon(QtGui.QPolygonF([point(10, 6), point(34, 20), point(10, 34)]))
    elif shape == "pause":
        p.drawRect(QtCore.QRectF(9, 7, 8, 26))
        p.drawRect(QtCore.QRectF(23, 7, 8, 26))
    elif shape == "stop":
        p.drawRect(QtCore.QRectF(8, 8, 24, 24))
    else:
        p.drawRect(QtCore.QRectF(7, 7, 5, 26))
        p.drawPolygon(QtGui.QPolygonF([point(33, 6), point(13, 20), point(33, 34)]))
    p.end()
    return QtGui.QIcon(pixmap)


class Transport(QtWidgets.QWidget):
    playToggled = QtCore.Signal()
    stopClicked = QtCore.Signal()
    startClicked = QtCore.Signal()
    volumeChanged = QtCore.Signal(float)
    followChanged = QtCore.Signal(str)
    normalisedToggled = QtCore.Signal(bool)
    gridToggled = QtCore.Signal(bool)

    def __init__(self, parent=None):
        super().__init__(parent)
        row = QtWidgets.QHBoxLayout(self)
        row.setContentsMargins(8, 4, 8, 4)
        self._play_icon = _icon("play")
        self._pause_icon = _icon("pause")

        def button(icon, tip, signal):
            b = QtWidgets.QToolButton()
            b.setIcon(icon)
            b.setToolTip(tip)
            b.setFocusPolicy(NO_FOCUS)
            b.setAutoRaise(True)
            b.clicked.connect(lambda: signal.emit())
            row.addWidget(b)
            return b

        button(_icon("start"), "Back to the start (Home)", self.startClicked)
        self.play_button = button(self._play_icon, "Play or pause (Space)", self.playToggled)
        button(_icon("stop"), "Stop", self.stopClicked)

        mono = QtGui.QFontDatabase.systemFont(QtGui.QFontDatabase.SystemFont.FixedFont)
        mono.setPointSizeF(mono.pointSizeF() + 3)
        self.time = QtWidgets.QLabel("00:00.000")
        self.time.setFont(mono)
        self.time.setMinimumWidth(130)
        self.bar = QtWidgets.QLabel("")
        self.bar.setMinimumWidth(110)
        self.bar.setToolTip("Bar, beat and pulse")
        self.tempo = QtWidgets.QLabel("")
        self.tempo.setMinimumWidth(90)
        self.tempo.setToolTip("Pulses per minute")
        row.addSpacing(10)
        row.addWidget(self.time)
        row.addWidget(self.bar)
        row.addWidget(self.tempo)
        row.addStretch(1)

        self.normalised = QtWidgets.QCheckBox("Normalised")
        self.normalised.setToolTip("Draw continuous lanes through their range, 0 to 1, "
                                   "in place of their unit (N)")
        self.normalised.setFocusPolicy(NO_FOCUS)
        self.normalised.toggled.connect(self.normalisedToggled)
        self.grid = QtWidgets.QCheckBox("Bar lines")
        self.grid.setToolTip("Bar and beat lines over every lane (B)")
        self.grid.setFocusPolicy(NO_FOCUS)
        self.grid.toggled.connect(self.gridToggled)
        row.addWidget(self.normalised)
        row.addWidget(self.grid)
        row.addSpacing(10)
        row.addWidget(QtWidgets.QLabel("Follow"))
        self.follow = QtWidgets.QComboBox()
        self.follow.addItems(FOLLOW_MODES)
        self.follow.setFocusPolicy(NO_FOCUS)
        self.follow.setToolTip("off; page: the view jumps on when the playhead leaves it; "
                               "centred: the playhead stays in the middle")
        self.follow.currentTextChanged.connect(self.followChanged)
        row.addWidget(self.follow)
        row.addSpacing(10)
        row.addWidget(QtWidgets.QLabel("Volume"))
        self.volume = QtWidgets.QSlider(QtCore.Qt.Orientation.Horizontal)
        self.volume.setRange(0, 100)
        self.volume.setValue(100)
        self.volume.setFixedWidth(110)
        self.volume.setFocusPolicy(NO_FOCUS)
        self.volume.valueChanged.connect(lambda v: self.volumeChanged.emit(v / 100.0))
        row.addWidget(self.volume)
        self.audio_state = QtWidgets.QLabel("")
        self.audio_state.setStyleSheet(f"color: {theme.INK_SECONDARY}")
        row.addWidget(self.audio_state)

    def set_playing(self, playing: bool) -> None:
        self.play_button.setIcon(self._pause_icon if playing else self._play_icon)

    def set_position(self, time_text: str, bar_text: str, tempo) -> None:
        self.time.setText(time_text)
        self.bar.setText(f"bar {bar_text}" if bar_text else "")
        self.tempo.setText("" if tempo is None else f"{tempo:.1f} /min")

    def set_audio_state(self, text: str) -> None:
        self.audio_state.setText(text)
