"""Blocks that belong to a For-each frame: "Current file" (its source) and "Loop output" (a table leaving it)."""
from __future__ import annotations

import os

from PySide6.QtCore import QRectF, Qt
from PySide6.QtGui import QColor, QFontMetricsF, QPainterPath
from PySide6.QtWidgets import QGraphicsItem

from .data_item import DataItem
from .node_base import NodeItem
from .style import SUBTEXT, TEXT, _font

TEAL = QColor("#00897b")


class CurrentFileItem(DataItem):
    """Like a data block, in the frame's colour; shows the preview file while editing."""

    def draw_body(self, p):
        b = self.body
        p.setPen(self.outline_pen())
        p.setBrush(QColor("#f0faf9"))
        p.drawRoundedRect(b, 6, 6)
        head = QPainterPath()
        head.setFillRule(Qt.WindingFill)
        head.addRoundedRect(QRectF(b.left(), b.top(), b.width(), self.HEADER), 6, 6)
        head.addRect(QRectF(b.left(), b.top() + self.HEADER - 6, b.width(), 6))
        p.fillPath(head, TEAL)
        p.setPen(QColor("white"))
        p.setFont(_font(9, bold=True))
        p.drawText(QRectF(b.left() + 8, b.top(), b.width() - 16, self.HEADER), Qt.AlignVCenter | Qt.AlignLeft,
                   "⟳ " + self.node.title)
        if self.view_mode == "min":
            return
        body = QRectF(b.left() + 10, b.top() + self.HEADER + 6, b.width() - 20, b.height())
        if self._lines:
            self.draw_lines(p, body, self._lines)
        else:
            p.setFont(_font(8.5, italic=True))
            p.setPen(SUBTEXT)
            p.drawText(body, Qt.AlignLeft | Qt.AlignTop, "each file of the frame")

    def tooltip_text(self) -> str:
        base = super().tooltip_text()
        path = self.node.path
        tip = ("Current file: each file of the For-each frame in turn.\n"
               f"While editing it is the preview file{': ' + os.path.basename(path) if path else ''}.")
        return f"{base}\n\n{tip}" if base else tip


class LoopOutputItem(NodeItem):
    """Pill-shaped port block: the table connected here leaves the frame through the port `name`."""

    HAS_VIEW_CONTROLS = False

    def layout(self):
        fm = QFontMetricsF(_font(9, bold=True))
        w = max(84.0, fm.horizontalAdvance("⇥ " + self.node.name) + 30)
        self.body = QRectF(0, 0, w, 30)
        self.extra = QRectF()
        super().layout()

    def draw_body(self, p):
        p.setPen(self.outline_pen())
        p.setBrush(QColor("#e0f2f1"))
        p.drawRoundedRect(self.body, 15, 15)
        p.setFont(_font(9, bold=True))
        p.setPen(TEXT)
        p.drawText(self.body, Qt.AlignCenter, "⇥ " + self.node.name)

    def itemChange(self, change, value):
        out = super().itemChange(change, value)
        if change == QGraphicsItem.ItemPositionHasChanged and self.scene() is not None:
            frame = self.node.graph.parent if self.node.graph is not None else None
            item = self.scene().node_items.get(frame.id) if frame is not None else None
            if item is not None and hasattr(item, "place_ports"):
                item.place_ports()  # the frame's port follows this block's row
        return out

    def tooltip_text(self) -> str:
        base = super().tooltip_text()
        tip = (f"Loop output '{self.node.name}': the tables of every file are stacked into one (with a 'file' "
               "column) and leave the frame through its port of the same name. Only tables can leave a loop.")
        return f"{base}\n\n{tip}" if base else tip
