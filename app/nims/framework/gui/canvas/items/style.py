"""Shared look: port radius, state colours, fonts, value formatting."""
from __future__ import annotations

from PySide6.QtGui import QColor, QFont

from nims.framework.graph import model as M


PORT_R = 6.0
STATE_COLOR = {
    M.IDLE: QColor("#90a4ae"), M.RUNNING: QColor("#1e88e5"), M.DONE: QColor("#43a047"),
    M.STALE: QColor("#f9a825"), M.ERROR: QColor("#e53935"), M.MISSING: QColor("#e53935"),
}
STATE_TEXT = {M.IDLE: "", M.RUNNING: "running…", M.DONE: "", M.STALE: "out of date",
              M.ERROR: "error", M.MISSING: "file missing"}
TEXT = QColor("#263238")
SUBTEXT = QColor("#607d8b")


def _font(size=9.0, bold=False, italic=False) -> QFont:
    f = QFont()
    f.setPointSizeF(size)
    f.setBold(bold)
    f.setItalic(italic)
    return f


def _fmt(v) -> str:
    if isinstance(v, float):
        return f"{v:g}"
    if isinstance(v, bool):
        return "on" if v else "off"
    return str(v)
