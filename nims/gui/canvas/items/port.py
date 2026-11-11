"""Port item: input circle / output arrowhead on a block, in the colour of its data type (type_colors.py):
filled when connected, an outline when free. An output shows the type it actually produced once the block has
run (e.g. a Python block's "any data"); a connected input shows the type that flows into it."""
from __future__ import annotations

from typing import TYPE_CHECKING

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QPainter, QPen, QPolygonF
from PySide6.QtWidgets import QGraphicsItem

from .style import PORT_R
from .type_colors import type_color, type_name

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

    def flow_type(self):
        """The type that flows here: an output's actual type once computed (when it fits the declared one),
        a connected input's source type, else the declared type."""
        declared = self.dtype
        if self.is_output:
            actual = (getattr(self.node_item.node, "out_types", None) or {}).get(self.name)
            if actual is not None and (declared is None or issubclass(actual, declared)):
                return actual
            return declared
        if self.links:
            return self.links[0].src.flow_type()
        return declared

    def boundingRect(self):
        r = PORT_R + 3
        return QRectF(-r, -r, 2 * r, 2 * r)

    def paint(self, p: QPainter, *_):
        p.setRenderHint(QPainter.Antialiasing)
        r = PORT_R + (2 if self._hover else 0)
        connected = bool(self.links)
        color = type_color(self.flow_type())
        p.setPen(QPen(color.darker(115), 1.6))
        p.setBrush(color if connected else QColor("white"))
        if self.is_output:  # outputs are small arrow heads, inputs are circles
            p.drawPolygon(QPolygonF([QPointF(-r * 0.7, -r), QPointF(r, 0), QPointF(-r * 0.7, r)]))
        else:
            p.drawEllipse(QPointF(0, 0), r * 0.85, r * 0.85)

    def hoverEnterEvent(self, e):
        self._hover = True
        t, declared = self.flow_type(), self.dtype
        text = f"{'output' if self.is_output else 'input'} '{self.name}': {type_name(t)}"
        if declared is not None and t is not declared:
            text += f" (accepts {type_name(declared)})" if not self.is_output else f" (declared: {type_name(declared)})"
        self.setToolTip(text)
        self.update()

    def hoverLeaveEvent(self, e):
        self._hover = False
        self.update()

    def scene_center(self) -> QPointF:
        return self.scenePos()
