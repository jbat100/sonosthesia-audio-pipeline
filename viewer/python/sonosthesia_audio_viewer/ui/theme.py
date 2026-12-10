"""Colours and fonts of the window.

One dark surface. Labels and channels take their colour from one fixed
categorical list by their index, so section `B` or the `kick` row has the
same colour on every page; past the eighth the list starts again, and the
name drawn beside the mark tells them apart. Heat maps and the
spectrogram share one sequential map, a single hue from the surface up.
"""
from __future__ import annotations

import colorsys

import numpy as np
from PySide6 import QtGui, QtWidgets

SURFACE = "#191919"
PLANE = "#0b0b0b"
INK = "#efefef"
INK_SECONDARY = "#9c9c9c"
GRID = "#303030"
AXIS = "#474747"
WARNING = "#fbb315"

# categorical hues, stepped for the dark surface, in fixed order
SERIES = ("#338ced", "#e76624", "#00a888", "#d28e05", "#e24d8b", "#0aac23", "#9887ef", "#eb6263")
# sequential: one hue, from the surface to its lightest step
SEQUENTIAL = ("#191919", "#0e3d7e", "#1b64be", "#338ced", "#84b9f3", "#cce3fd")

AXIS_WIDTH = 104        # of the left axis of every lane, so the time axes line up


def color(hex_code: str, alpha: float = 1.0) -> QtGui.QColor:
    c = QtGui.QColor(hex_code)
    c.setAlphaF(alpha)
    return c


def series(index: int, alpha: float = 1.0) -> QtGui.QColor:
    return color(SERIES[int(index) % len(SERIES)], alpha)


def _ramp(stops) -> np.ndarray:
    rgb = np.array([[int(s[i:i + 2], 16) for i in (1, 3, 5)] for s in stops], dtype=np.float64)
    at = np.linspace(0, len(stops) - 1, 256)
    lo = np.floor(at).astype(int)
    hi = np.minimum(lo + 1, len(stops) - 1)
    f = (at - lo)[:, None]
    out = np.empty((256, 4), dtype=np.uint8)
    out[:, :3] = np.rint(rgb[lo] * (1 - f) + rgb[hi] * f)
    out[:, 3] = 255
    return out


def heat_lut() -> np.ndarray:
    return _ramp(SEQUENTIAL)


def hue_lut() -> np.ndarray:
    """A cyclic map for a value that wraps: the ends are the same colour."""
    out = np.empty((256, 4), dtype=np.uint8)
    for i in range(256):
        r, g, b = colorsys.hls_to_rgb(i / 256.0, 0.55, 0.7)
        out[i] = (int(r * 255), int(g * 255), int(b * 255), 255)
    return out


def small_font() -> QtGui.QFont:
    font = QtWidgets.QApplication.font()
    font.setPointSizeF(max(7.0, font.pointSizeF() - 1.0))
    return font


def apply(app: QtWidgets.QApplication) -> None:
    """Dark palette for the widgets, and the defaults of pyqtgraph."""
    import pyqtgraph as pg

    app.setStyle("Fusion")
    palette = QtGui.QPalette()
    roles = QtGui.QPalette.ColorRole
    for role, value in ((roles.Window, SURFACE), (roles.Base, PLANE), (roles.AlternateBase, SURFACE),
                        (roles.Button, "#262626"), (roles.ToolTipBase, "#262626"),
                        (roles.WindowText, INK), (roles.Text, INK), (roles.ButtonText, INK),
                        (roles.ToolTipText, INK), (roles.PlaceholderText, INK_SECONDARY),
                        (roles.Highlight, "#1b64be"), (roles.HighlightedText, "#ffffff"),
                        (roles.Mid, AXIS), (roles.Dark, PLANE), (roles.Light, AXIS)):
        palette.setColor(role, QtGui.QColor(value))
    disabled = QtGui.QPalette.ColorGroup.Disabled
    for role in (roles.WindowText, roles.Text, roles.ButtonText):
        palette.setColor(disabled, role, QtGui.QColor("#6a6a6a"))
    app.setPalette(palette)
    # the tick boxes of the style are dark on dark when empty
    app.setStyleSheet(
        "QCheckBox::indicator, QTreeView::indicator {"
        f" width: 11px; height: 11px; border: 1px solid #7a7a7a; background: {PLANE}; }}"
        "QCheckBox::indicator:checked, QTreeView::indicator:checked {"
        f" background: {SERIES[0]}; border-color: {SERIES[0]}; }}"
        "QTreeView::indicator:indeterminate {"
        " background: #1b64be; border-color: #1b64be; }")
    pg.setConfigOptions(background=SURFACE, foreground=INK_SECONDARY, antialias=False,
                        imageAxisOrder="row-major")
