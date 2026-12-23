"""Ribbon-style toolbar: buttons grouped into captioned sections."""
from __future__ import annotations

from PySide6.QtCore import QSize, Qt
from PySide6.QtGui import QAction
from PySide6.QtWidgets import QFrame, QHBoxLayout, QLabel, QMenu, QToolButton, QVBoxLayout, QWidget

ICON = QSize(28, 28)


class ToolSection(QWidget):
    """A row of tool buttons with a caption underneath."""

    def __init__(self, title: str, parent=None):
        super().__init__(parent)
        v = QVBoxLayout(self)
        v.setContentsMargins(4, 2, 4, 1)
        v.setSpacing(0)
        self.row = QHBoxLayout()
        self.row.setSpacing(0)
        v.addLayout(self.row)
        cap = QLabel(title)
        cap.setAlignment(Qt.AlignCenter)
        cap.setStyleSheet("color:#78909c; font-size:8pt; border-top:1px solid #e0e4e8; padding-top:1px;")
        v.addWidget(cap)

    def _button(self) -> QToolButton:
        b = QToolButton(self)
        b.setAutoRaise(True)
        b.setIconSize(ICON)
        b.setToolButtonStyle(Qt.ToolButtonTextUnderIcon)
        b.setMinimumWidth(46)
        self.row.addWidget(b)
        return b

    def add(self, action: QAction, menu: QMenu | None = None, instant: bool = False) -> QToolButton:
        """Button for an action. With `menu`: split button (or a pure drop-down when `instant`)."""
        b = self._button()
        b.setDefaultAction(action)
        if menu is not None:
            b.setMenu(menu)
            b.setPopupMode(QToolButton.InstantPopup if instant else QToolButton.MenuButtonPopup)
        b.setMinimumWidth(max(46, b.sizeHint().width()))  # never elide the caption
        return b


def vline() -> QFrame:
    f = QFrame()
    f.setFrameShape(QFrame.VLine)
    f.setStyleSheet("color:#d5dade;")
    return f
