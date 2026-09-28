"""Link items: the arrow between two ports, and the temporary one while dragging."""
from __future__ import annotations

from PySide6.QtCore import QPointF, Qt
from PySide6.QtGui import QColor, QPainter, QPainterPath, QPainterPathStroker, QPen, QPolygonF
from PySide6.QtWidgets import QGraphicsItem, QGraphicsPathItem

from nims.graph import model as M

from .style import PORT_R
from .port import PortItem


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
        self.setZValue(-1)
        self.update_path()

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
        color = QColor("#1e88e5") if self.isSelected() else QColor("#546e7a")
        p.setPen(QPen(color, 2.4 if self.isSelected() else 1.8))
        p.setBrush(Qt.NoBrush)
        p.drawPath(self.path())
        end = self.path().pointAtPercent(1.0)
        p.setBrush(color)
        p.setPen(Qt.NoPen)
        p.drawPolygon(QPolygonF([end, end + QPointF(-9, -5), end + QPointF(-9, 5)]))


class DragLinkItem(QGraphicsPathItem):
    """Temporary link that follows the mouse while connecting."""

    def __init__(self, port: PortItem):
        super().__init__()
        self.port = port
        pen = QPen(QColor("#1e88e5"), 1.8, Qt.DashLine)
        self.setPen(pen)
        self.setZValue(5)

    def update_to(self, pos: QPointF):
        a = self.port.scene_center()
        self.setPath(_link_path(a, pos) if self.port.is_output else _link_path(pos, a))
