"""Data block item: blue header with the file name, brief summary below."""
from __future__ import annotations

import os

from PySide6.QtCore import QRectF, Qt
from PySide6.QtGui import QColor, QFontMetricsF, QPainterPath

from nims.framework.graph import model as M

from .style import SUBTEXT, _font
from .node_base import TextNodeItem, _detail_lines, _summary_lines


class DataItem(TextNodeItem):
    """Raw file block: header with the file name, brief summary below. A file with several outputs (e.g. one
    per sampling rate) has their names next to its ports."""

    W = 210
    HEADER = 24
    _label_w = 0.0   # room at the right for the port names (several outputs)

    def layout(self):
        names = list(self.node.outputs()) if len(self.node.outputs()) > 1 else []
        fm = QFontMetricsF(_font(7))
        self._label_w = max((fm.horizontalAdvance(n) for n in names), default=-14.0) + 14
        self.W = DataItem.W + self._label_w   # wider, so the summary lines keep clear of the names
        super().layout()

    def _mode_lines(self):
        mode = self.view_mode
        if mode == "min":
            return []
        return _detail_lines(self.node) if mode == "max" else _summary_lines(self.node.summary())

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
        body = QRectF(b.left() + 10, b.top() + self.HEADER + 6, b.width() - 20 - self._label_w, b.height())
        if lines:
            self.draw_lines(p, body, lines)
        else:
            p.setFont(_font(8.5, italic=True))
            p.setPen(SUBTEXT)
            p.drawText(body, Qt.AlignLeft | Qt.AlignTop, "on disk — right-click → Load / Read metadata" if
                       self.node.state != M.MISSING else os.path.basename(self.node.path))
        self._draw_port_names(p)   # on top of the summary lines

    def _draw_port_names(self, p):
        if len(self.out_ports) < 2:
            return
        p.setFont(_font(7))
        fm = QFontMetricsF(p.font())
        for name, port in self.out_ports.items():
            w = fm.horizontalAdvance(name) + 6
            r = QRectF(port.pos().x() - 8 - w, port.pos().y() - 7, w, 14)
            p.setPen(Qt.NoPen)
            p.setBrush(QColor(255, 255, 255, 230))
            p.drawRoundedRect(r, 3, 3)
            p.setPen(SUBTEXT)
            p.drawText(r, Qt.AlignCenter, name)
