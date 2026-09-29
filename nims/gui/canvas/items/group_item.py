"""Group block item (subsystem) and its In/Out port items."""
from __future__ import annotations

from PySide6.QtCore import QRectF, Qt
from PySide6.QtGui import QColor, QFontMetricsF, QPen

from .style import SUBTEXT, TEXT, _font
from .node_base import NodeItem


class GroupItem(NodeItem):
    """Subsystem block. Double-click to open it."""

    W = 200
    HEADER = 22

    def layout(self):
        n = max(len(self.node.inputs()), len(self.node.outputs()), 1)
        fm = QFontMetricsF(_font(8.5))
        steps = self.node.summary().get("steps", "")
        text_h = fm.boundingRect(QRectF(0, 0, self.W - 60, 1000), Qt.TextWordWrap, steps).height()
        if self.view_mode == "min":
            h = self.HEADER + 18.0 * n + 4
        else:
            h = max(self.HEADER + 16 + text_h, self.HEADER + 24.0 * n + 8)
        self.body = QRectF(0, 0, self.W, h)
        self.extra = QRectF()
        self._place_ports_vertical(self.in_ports, 0, self.HEADER, h)
        self._place_ports_vertical(self.out_ports, self.W, self.HEADER, h)

    def draw_body(self, p):
        b = self.body
        p.setPen(self.outline_pen())
        p.setBrush(QColor("#fafafa"))
        p.drawRoundedRect(b, 6, 6)
        p.setPen(QPen(QColor("#b0bec5"), 1))
        p.drawRoundedRect(b.adjusted(4, 4, -4, -4), 4, 4)
        p.setFont(_font(9, bold=True))
        p.setPen(TEXT)
        p.drawText(QRectF(b.left() + 10, b.top() + 4, b.width() - 20, self.HEADER - 4),
                   Qt.AlignVCenter | Qt.AlignHCenter, "▣ " + self.node.title)
        p.setFont(_font(7.5))
        p.setPen(SUBTEXT)
        for name, port in self.in_ports.items():
            p.drawText(QRectF(10, port.pos().y() - 7, 40, 14), Qt.AlignLeft | Qt.AlignVCenter, name)
        for name, port in self.out_ports.items():
            p.drawText(QRectF(b.width() - 50, port.pos().y() - 7, 40, 14), Qt.AlignRight | Qt.AlignVCenter, name)
        if self.view_mode == "min":
            return
        p.setFont(_font(8.5))
        p.setPen(TEXT)
        p.drawText(QRectF(b.left() + 30, b.top() + self.HEADER + 4, b.width() - 60, b.height() - self.HEADER - 8),
                   Qt.TextWordWrap | Qt.AlignCenter, self.node.summary().get("steps", ""))


class GroupPortItem(NodeItem):
    """In/Out port block inside a group (like Simulink In1/Out1)."""

    HAS_VIEW_CONTROLS = False

    def layout(self):
        fm = QFontMetricsF(_font(9, bold=True))
        w = max(56.0, fm.horizontalAdvance(self.node.name) + 28)
        self.body = QRectF(0, 0, w, 30)
        self.extra = QRectF()
        super().layout()

    def draw_body(self, p):
        p.setPen(self.outline_pen())
        p.setBrush(QColor("#eceff1"))
        p.drawRoundedRect(self.body, 15, 15)
        p.setFont(_font(9, bold=True))
        p.setPen(TEXT)
        p.drawText(self.body, Qt.AlignCenter, self.node.name)
