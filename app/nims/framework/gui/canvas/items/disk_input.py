"""The `|▶` mark next to an input port of a block that goes over its input more than once (large recordings):
click it to read that input from a copy on disk (ProcessorNode.disk_inputs, nims/framework/graph/nodes/
processor_node.py). Grey: off, blue: on. Only on the signal inputs of "two_pass" / "reduce" blocks."""
from __future__ import annotations

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QPen
from PySide6.QtWidgets import QGraphicsItem

from .style import PORT_R, _font

OFF, ON = QColor("#b0bec5"), QColor("#1e88e5")
W, H = 15.0, 11.0

TIP_OFF = ("Disk input: off. Click to copy this input to disk once (the project's cache folder) and let the block "
           "read the copy on each of its passes, instead of computing the blocks before it again every time. "
           "Uses disk space as large as the input; the copy is written again when the input changes.")
TIP_ON = ("Disk input: on — this input is read from a copy on disk (written when the block runs, kept while the input "
          "stays the same, deleted when the app closes). Click to turn it off.")


class DiskInputToggle(QGraphicsItem):
    def __init__(self, node_item, port: str):
        super().__init__(node_item)
        self.node_item, self.port = node_item, port
        self.setAcceptHoverEvents(True)
        self.setCursor(Qt.PointingHandCursor)
        self.setZValue(3)

    @property
    def on(self) -> bool:
        return self.port in self.node_item.node.disk_inputs

    def boundingRect(self):
        return QRectF(-W, -H / 2, W, H)

    def paint(self, p, *_):
        c = ON if self.on else OFF
        p.setPen(QPen(c, 1.6))
        r = self.boundingRect().adjusted(2, 2, -2, -2)
        p.drawLine(QPointF(r.left(), r.top()), QPointF(r.left(), r.bottom()))
        p.setBrush(c if self.on else QColor("white"))
        x0 = r.left() + 3
        p.drawPolygon([QPointF(x0, r.top()), QPointF(r.right(), r.center().y()), QPointF(x0, r.bottom())])

    def hoverEnterEvent(self, e):
        self.setToolTip(TIP_ON if self.on else TIP_OFF)
        super().hoverEnterEvent(e)

    def mousePressEvent(self, e):
        if e.button() == Qt.LeftButton:
            self.node_item.node.set_disk_input(self.port, not self.on)
            self.setToolTip(TIP_ON if self.on else TIP_OFF)
            self.update()
            e.accept()
            return
        super().mousePressEvent(e)


def place_toggles(node_item):
    """Create / move / remove the marks of a processor item's input ports (after its ports are placed)."""
    node = node_item.node
    ports = set(node.disk_input_ports()) if hasattr(node, "disk_input_ports") else set()
    marks = getattr(node_item, "_disk_marks", None)
    if marks is None:
        marks = node_item._disk_marks = {}
    for port in list(marks):
        if port not in ports or port not in node_item.in_ports:
            item = marks.pop(port)
            if item.scene() is not None:
                item.scene().removeItem(item)
            else:
                item.setParentItem(None)
    for port in ports:
        p = node_item.in_ports.get(port)
        if p is None:
            continue
        mark = marks.get(port)
        if mark is None:
            mark = marks[port] = DiskInputToggle(node_item, port)
        mark.setPos(p.pos().x() - PORT_R - 2, p.pos().y() - H)   # just left of the port, above its link
        mark.update()
