"""Data block item: blue header with the file name, brief summary below."""
from __future__ import annotations

import os

from PySide6.QtCore import QRectF, Qt
from PySide6.QtGui import QColor, QFontMetricsF, QPainterPath

from nims.graph import model as M

from .style import SUBTEXT, _font
from .node_base import NodeItem, _detail_lines, _summary_lines


class DataItem(NodeItem):
    """Raw file block: header with the file name, brief summary below."""

    W = 210
    HEADER = 24

    def _mode_lines(self):
        mode = self.view_mode
        if mode == "min":
            return []
        return _detail_lines(self.node) if mode == "max" else _summary_lines(self.node.summary())

    def layout(self):
        self._lines = lines = self._mode_lines()
        fm = QFontMetricsF(_font(8.5))
        if self.view_mode == "min":
            h = float(self.HEADER)
        else:
            h = self.HEADER + 8 + max(1, len(lines)) * fm.height() + 8
        self.body = QRectF(0, 0, self.W, h)
        self.extra = QRectF()
        super().layout()

    def draw_body(self, p):
        b = self.body
        p.setPen(self.outline_pen())
        p.setBrush(QColor("#f5faff"))
        p.drawRoundedRect(b, 6, 6)
        head = QPainterPath()
        head.setFillRule(Qt.WindingFill)  # the two sub-paths overlap; fill their union
        head.addRoundedRect(QRectF(b.left(), b.top(), b.width(), self.HEADER), 6, 6)
        head.addRect(QRectF(b.left(), b.top() + self.HEADER - 6, b.width(), 6))
        p.fillPath(head, QColor("#1e88e5"))
        p.setPen(QColor("white"))
        p.setFont(_font(9, bold=True))
        fm = QFontMetricsF(p.font())
        p.drawText(QRectF(b.left() + 8, b.top(), b.width() - 16, self.HEADER), Qt.AlignVCenter | Qt.AlignLeft,
                   fm.elidedText(self.node.title, Qt.ElideMiddle, b.width() - 16))
        if self.view_mode == "min":
            return
        lines = self._lines
        body = QRectF(b.left() + 10, b.top() + self.HEADER + 6, b.width() - 20, b.height())
        if lines:
            self.draw_lines(p, body, lines)
        else:
            p.setFont(_font(8.5, italic=True))
            p.setPen(SUBTEXT)
            p.drawText(body, Qt.AlignLeft | Qt.AlignTop, "on disk — right-click → Load / Read metadata" if
                       self.node.state != M.MISSING else os.path.basename(self.node.path))
