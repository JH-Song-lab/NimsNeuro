"""Port item: input circle / output arrowhead on a block."""
from __future__ import annotations

from typing import TYPE_CHECKING

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QPainter, QPen, QPolygonF
from PySide6.QtWidgets import QGraphicsItem

from .style import PORT_R

if TYPE_CHECKING:
    from .link import LinkItem
    from .node_base import NodeItem


class PortItem(QGraphicsItem):
    def __init__(self, node_item: "NodeItem", name: str, is_output: bool):
        super().__init__(node_item)
        self.node_item = node_item
        self.name = name
        self.is_output = is_output
        self.links: list[LinkItem] = []
        self._hover = False
        self.setAcceptHoverEvents(True)
        self.setCursor(Qt.CrossCursor)
        self.setZValue(2)

    @property
    def dtype(self):
        ports = self.node_item.node.outputs() if self.is_output else self.node_item.node.inputs()
        return ports.get(self.name)

    def boundingRect(self):
        r = PORT_R + 3
        return QRectF(-r, -r, 2 * r, 2 * r)

    def paint(self, p: QPainter, *_):
        p.setRenderHint(QPainter.Antialiasing)
        r = PORT_R + (2 if self._hover else 0)
        connected = bool(self.links)
        p.setPen(QPen(QColor("#455a64"), 1.5))
        p.setBrush(QColor("#455a64") if connected else QColor("white"))
        if self.is_output:  # outputs are small arrow heads, inputs are circles
            p.drawPolygon(QPolygonF([QPointF(-r * 0.7, -r), QPointF(r, 0), QPointF(-r * 0.7, r)]))
        else:
            p.drawEllipse(QPointF(0, 0), r * 0.85, r * 0.85)

    def hoverEnterEvent(self, e):
        self._hover = True
        t = self.dtype
        self.setToolTip(f"{'output' if self.is_output else 'input'} '{self.name}': {t.__name__ if t else '?'}")
        self.update()

    def hoverLeaveEvent(self, e):
        self._hover = False
        self.update()

    def scene_center(self) -> QPointF:
        return self.scenePos()
