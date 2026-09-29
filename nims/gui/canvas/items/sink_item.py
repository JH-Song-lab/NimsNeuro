"""Result block item: RAM (green) or Save (orange) with summary."""
from __future__ import annotations

import os

from PySide6.QtCore import QRectF, Qt
from PySide6.QtGui import QColor, QFontMetricsF

from nims.graph import model as M

from .style import SUBTEXT, _font
from .node_base import NodeItem, _detail_lines, _summary_lines


class SinkItem(NodeItem):
    """RAM (keep in memory) or Save (write to file) block."""

    W = 190
    HEADER = 22

    def _mode_lines(self):
        mode = self.view_mode
        if mode == "min":
            return []
        lines = _detail_lines(self.node) if mode == "max" else _summary_lines(self.node.summary())
        if self.node.mode == M.SinkNode.SAVE and mode != "max":
            lines = [("file", os.path.basename(self.node.path) or "(not set)")] + lines
        return lines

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
        is_save = self.node.mode == M.SinkNode.SAVE
        color = QColor("#fb8c00") if is_save else QColor("#43a047")
        p.setPen(self.outline_pen())
        p.setBrush(QColor("#fffaf2") if is_save else QColor("#f4fbf4"))
        p.drawRoundedRect(b, 4, 4)
        head = QRectF(b.left(), b.top(), b.width(), self.HEADER)
        p.fillRect(head.adjusted(1, 1, -1, 0), color)
        p.setPen(QColor("white"))
        p.setFont(_font(9, bold=True))
        if is_save:
            label = f"SAVE   {self.node.title}"
        else:
            label = "RAM" + (f"   {self.node.title}" if self.node.title != "RAM" else "")
        fm = QFontMetricsF(p.font())
        p.drawText(head.adjusted(8, 0, -8, 0), Qt.AlignVCenter | Qt.AlignLeft,
                   fm.elidedText(label, Qt.ElideMiddle, head.width() - 16))
        if self.view_mode == "min":
            return
        rect = QRectF(b.left() + 10, b.top() + self.HEADER + 6, b.width() - 20, b.height())
        lines = self._lines
        if lines:
            self.draw_lines(p, rect, lines)
        else:
            p.setFont(_font(8.5, italic=True))
            p.setPen(SUBTEXT)
            p.drawText(rect, Qt.AlignLeft | Qt.AlignTop, "empty — run to fill")
