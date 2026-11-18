"""Link items: the arrow between two ports, and the temporary one while dragging.

A link is drawn in the colour of the data type that flows through it (its source port's type; type_colors.py);
a selected link gets a light blue halo. Hovering shows the type; a double click opens a small note with the
type, where it comes from and goes to, and what that type is (link_info.py).
"""
from __future__ import annotations

from PySide6.QtCore import QPointF, Qt
from PySide6.QtGui import QColor, QPainter, QPainterPath, QPainterPathStroker, QPen, QPolygonF
from PySide6.QtWidgets import QGraphicsItem, QGraphicsPathItem

from nims.framework.graph import model as M

from .style import PORT_R
from .port import PortItem
from .type_colors import type_color, type_name

HALO = QColor(30, 136, 229, 90)


def _link_path(p1: QPointF, p2: QPointF) -> QPainterPath:
    dx = max(40.0, abs(p2.x() - p1.x()) * 0.5)
    path = QPainterPath(p1)
    path.cubicTo(QPointF(p1.x() + dx, p1.y()), QPointF(p2.x() - dx, p2.y()), p2)
    return path


class LinkItem(QGraphicsPathItem):
    def __init__(self, link: M.Link, src: PortItem, dst: PortItem):
        super().__init__()
        self.link = link
        self.src, self.dst = src, dst
        src.links.append(self)
        dst.links.append(self)
        self.setFlag(QGraphicsItem.ItemIsSelectable)
        self.setAcceptHoverEvents(True)
        self.setZValue(-1)
        self.update_path()

    def flow_type(self):
        return self.src.flow_type()

    def update_path(self):
        self.prepareGeometryChange()
        self.setPath(_link_path(self.src.scene_center(), self.dst.scene_center() - QPointF(PORT_R, 0)))

    def detach(self):
        for port in (self.src, self.dst):
            if self in port.links:
                port.links.remove(self)
                port.update()

    def shape(self):
        s = QPainterPathStroker()
        s.setWidth(10)
        return s.createStroke(self.path())

    def boundingRect(self):
        return super().boundingRect().adjusted(-10, -10, 10, 10)

    def paint(self, p: QPainter, *_):
        p.setRenderHint(QPainter.Antialiasing)
        color = type_color(self.flow_type())
        p.setBrush(Qt.NoBrush)
        if self.isSelected():
            p.setPen(QPen(HALO, 7.0, Qt.SolidLine, Qt.RoundCap))
            p.drawPath(self.path())
        p.setPen(QPen(color, 2.6 if self.isSelected() else 2.0))
        p.drawPath(self.path())
        end = self.path().pointAtPercent(1.0)
        p.setBrush(color)
        p.setPen(Qt.NoPen)
        p.drawPolygon(QPolygonF([end, end + QPointF(-9, -5), end + QPointF(-9, 5)]))


    def hoverEnterEvent(self, e):
        self.setToolTip(f"{type_name(self.flow_type())} — double-click for details")
        super().hoverEnterEvent(e)

    def mouseDoubleClickEvent(self, e):
        from .link_info import show_link_info
        show_link_info(self, e.screenPos())
        e.accept()


class DragLinkItem(QGraphicsPathItem):
    """Temporary link that follows the mouse while connecting."""

    def __init__(self, port: PortItem):
        super().__init__()
        self.port = port
        pen = QPen(type_color(port.flow_type()), 2.0, Qt.DashLine)
        self.setPen(pen)
        self.setZValue(5)

    def update_to(self, pos: QPointF):
        a = self.port.scene_center()
        self.setPath(_link_path(a, pos) if self.port.is_output else _link_path(pos, a))
