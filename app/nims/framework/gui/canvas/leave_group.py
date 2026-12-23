"""The "Leave group" button in the top-left corner of the canvas, shown while the inside of a group is open.

It belongs to the screen, not to the canvas: moving and zooming do not carry it away.
"""
from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QPushButton

MARGIN = 12
NAME_WIDTH = 260    # a longer group name is shortened (px)


class LeaveGroupButton(QPushButton):
    def __init__(self, view):
        super().__init__(view)
        self.view = view
        self.setCursor(Qt.PointingHandCursor)
        self.setFocusPolicy(Qt.NoFocus)     # the canvas keeps the keyboard (Delete, Ctrl+Z, ...)
        self.setStyleSheet("QPushButton { background:#1e88e5; color:white; border:none; border-radius:8px; "
                           "padding:10px 18px; font-size:12pt; font-weight:bold; }"
                           "QPushButton:hover { background:#1565c0; } QPushButton:pressed { background:#0d47a1; }")
        self.hide()

    def show_for(self, group: str | None, outside: str = ""):
        """Inside `group`, which lies in `outside`; None: not inside a group."""
        if group is None:
            self.hide()
            return
        self.ensurePolished()
        name = self.fontMetrics().elidedText(group, Qt.ElideRight, NAME_WIDTH).replace("&", "&&")
        self.setText(f"←  Leave group:  {name}")
        self.setToolTip(f"Go back to {outside}  (Alt+Up)")
        self.adjustSize()
        self.place()
        self.show()

    def place(self):
        """Top-left corner of the canvas."""
        corner = self.view.viewport().geometry().topLeft()
        self.move(corner.x() + MARGIN, corner.y() + MARGIN)
        self.raise_()

    def wheelEvent(self, e):
        self.view.wheelEvent(e)
