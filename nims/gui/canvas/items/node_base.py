"""Base block item: layout, ports, state outline, key/value lines, move/double-click."""
from __future__ import annotations

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QFontMetricsF, QPainter, QPen, QPolygonF
from PySide6.QtWidgets import QGraphicsItem

from nims.graph import model as M

from .style import PORT_R, STATE_COLOR, STATE_TEXT, SUBTEXT, TEXT, _fmt, _font
from .port import PortItem


class NodeItem(QGraphicsItem):
    """Base block item. Subclasses implement `layout()` (size + port positions) and `draw_body()`."""

    def __init__(self, node: M.Node):
        super().__init__()
        self.node = node
        self.in_ports: dict[str, PortItem] = {}
        self.out_ports: dict[str, PortItem] = {}
        self.body = QRectF(0, 0, 120, 60)
        self.extra = QRectF()  # area below the body (captions)
        self.setFlags(QGraphicsItem.ItemIsMovable | QGraphicsItem.ItemIsSelectable |
                      QGraphicsItem.ItemSendsGeometryChanges)
        self.setAcceptHoverEvents(True)
        self.setPos(QPointF(*node.pos))
        self.refresh()

    # ports ----------------------------------------------------------------
    def _sync_ports(self):
        for store, names, is_out in ((self.in_ports, self.node.inputs(), False),
                                     (self.out_ports, self.node.outputs(), True)):
            for name in list(store):
                if name not in names:
                    port = store.pop(name)
                    if self.scene():
                        self.scene().removeItem(port)
            for name in names:
                if name not in store:
                    store[name] = PortItem(self, name, is_out)

    def port(self, name: str, output: bool) -> PortItem | None:
        return (self.out_ports if output else self.in_ports).get(name)

    def _place_ports_vertical(self, ports: dict, x: float, top: float, bottom: float):
        n = len(ports)
        for i, port in enumerate(ports.values()):
            port.setPos(x, top + (bottom - top) * (i + 1) / (n + 1))

    # refresh ----------------------------------------------------------------
    def refresh(self):
        self.prepareGeometryChange()
        self._sync_ports()
        self.layout()
        self.setToolTip(self.tooltip_text())
        self.update()
        self.update_links()

    def tooltip_text(self) -> str:
        """Error first, then the warnings of the last run."""
        parts = []
        if self.node.error:
            parts.append(self.node.error)
        warnings = list(getattr(self.node, "warnings", []) or [])
        if warnings:
            parts.append("Warnings:\n" + "\n".join(f"⚠ {w}" for w in warnings))
        return "\n\n".join(parts)

    def update_links(self):
        for port in list(self.in_ports.values()) + list(self.out_ports.values()):
            for link in port.links:
                link.update_path()

    def layout(self):
        self._place_ports_vertical(self.in_ports, 0, 0, self.body.height())
        self._place_ports_vertical(self.out_ports, self.body.width(), 0, self.body.height())

    def boundingRect(self):
        r = self.body.united(self.extra) if not self.extra.isNull() else QRectF(self.body)
        return r.adjusted(-PORT_R - 4, -18, PORT_R + 24, 4)

    # painting -------------------------------------------------------------
    def state_color(self) -> QColor:
        return STATE_COLOR.get(self.node.state, STATE_COLOR[M.IDLE])

    def outline_pen(self) -> QPen:
        c = QColor("#1e88e5") if self.isSelected() else self.state_color()
        pen = QPen(c, 2.6 if self.isSelected() or self.node.state != M.IDLE else 1.6)
        if self.node.state == M.MISSING:
            pen.setStyle(Qt.DashLine)
        return pen

    def paint(self, p: QPainter, *_):
        p.setRenderHint(QPainter.Antialiasing)
        self.draw_body(p)
        badge = STATE_TEXT.get(self.node.state, "")
        if badge:
            p.setFont(_font(7.5, italic=True))
            p.setPen(self.state_color())
            p.drawText(QRectF(self.body.left(), self.body.top() - 16, self.body.width() + 40, 14),
                       Qt.AlignLeft | Qt.AlignVCenter, badge)
        if getattr(self.node, "warnings", None):
            self.draw_warning_badge(p)

    def warning_badge_rect(self) -> QRectF:
        return QRectF(self.body.right() - 9, self.body.top() - 15, 18, 16)

    def draw_warning_badge(self, p: QPainter):
        """Amber triangle with '!' (+ count) at the top-right corner; details in the tooltip."""
        r = self.warning_badge_rect()
        p.setPen(QPen(QColor("#e65100"), 1.2))
        p.setBrush(QColor("#ffca28"))
        p.drawPolygon(QPolygonF([QPointF(r.center().x(), r.top()), r.bottomRight(), r.bottomLeft()]))
        p.setPen(QColor("#3e2723"))
        p.setFont(_font(7.5, bold=True))
        p.drawText(r.adjusted(0, 4, 0, 0), Qt.AlignCenter, "!")
        n = len(self.node.warnings)
        if n > 1:
            p.setPen(QColor("#e65100"))
            p.drawText(QRectF(r.right() + 1, r.top(), 20, r.height()), Qt.AlignLeft | Qt.AlignVCenter, str(n))

    def hoverEnterEvent(self, e):
        self.setToolTip(self.tooltip_text())  # warnings may have changed since the last refresh
        super().hoverEnterEvent(e)

    def draw_body(self, p: QPainter):
        p.setPen(self.outline_pen())
        p.setBrush(QColor("white"))
        p.drawRoundedRect(self.body, 6, 6)

    def draw_lines(self, p: QPainter, rect: QRectF, lines: list[tuple[str, str]], size=8.5):
        """Draw key: value lines inside rect."""
        p.setFont(_font(size))
        fm = QFontMetricsF(p.font())
        y = rect.top()
        h = fm.height()
        kw = max((fm.horizontalAdvance(k) for k, _ in lines), default=0) + 8
        for k, v in lines:
            p.setPen(SUBTEXT)
            p.drawText(QRectF(rect.left(), y, kw, h), Qt.AlignLeft | Qt.AlignVCenter, k)
            p.setPen(TEXT)
            p.drawText(QRectF(rect.left() + kw, y, rect.width() - kw, h), Qt.AlignLeft | Qt.AlignVCenter,
                       fm.elidedText(v, Qt.ElideRight, rect.width() - kw))
            y += h

    # interaction ------------------------------------------------------------
    def itemChange(self, change, value):
        if change == QGraphicsItem.ItemPositionHasChanged:
            self.node.pos = (self.pos().x(), self.pos().y())
            self.update_links()
        elif change == QGraphicsItem.ItemSelectedHasChanged:
            self.update()
        return super().itemChange(change, value)

    def mouseDoubleClickEvent(self, e):
        if self.scene():
            self.scene().nodeDoubleClicked.emit(self.node)
        e.accept()


def _summary_lines(summary: dict, skip=()) -> list[tuple[str, str]]:
    return [(str(k), _fmt(v)) for k, v in summary.items() if k not in skip]
