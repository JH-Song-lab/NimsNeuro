"""Processor block item: Simulink-style triangle with name and main parameters below."""
from __future__ import annotations

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QFontMetricsF, QPainterPath, QPolygonF

from nims.graph import model as M

from .style import SUBTEXT, TEXT, _font
from .node_base import NodeItem, _summary_lines


class ProcessorItem(NodeItem):
    """Simulink-style triangle (single output) or arrow block (several outputs)."""

    MAX_PARAM_LINES = 3

    def layout(self):
        n_in, n_out = max(1, len(self.node.inputs())), max(1, len(self.node.outputs()))
        h = max(64.0, 28.0 * max(n_in, n_out) + 16)
        w = 78.0 if n_out == 1 else 96.0
        self.body = QRectF(0, 0, w, h)
        lines = self._param_lines()
        fm = QFontMetricsF(_font(8))
        title_h = QFontMetricsF(_font(9, bold=True)).height()
        width = max(w, *(fm.horizontalAdvance(f"{k}: {v}") for k, v in lines), 60) if lines else max(w, 60)
        self.extra = QRectF((w - width) / 2 - 10, h + 4, width + 20, title_h + fm.height() * len(lines) + 10)
        self._place_ports_vertical(self.in_ports, 0, 0, h)
        if len(self.out_ports) == 1:
            next(iter(self.out_ports.values())).setPos(w, h / 2)
        else:
            self._place_ports_vertical(self.out_ports, w, 0, h)

    def _param_lines(self):
        s = self.node.summary()
        lines = _summary_lines(s)[: self.MAX_PARAM_LINES]
        if len(s) > self.MAX_PARAM_LINES:
            lines.append(("…", ""))
        return lines

    def shape_path(self) -> QPainterPath:
        b = self.body
        path = QPainterPath()
        if len(self.out_ports) <= 1:
            path.addPolygon(QPolygonF([b.topLeft(), QPointF(b.right(), b.center().y()), b.bottomLeft()]))
        else:
            tip = b.right() - 16
            path.addPolygon(QPolygonF([b.topLeft(), QPointF(tip, b.top()), QPointF(b.right(), b.center().y()),
                                       QPointF(tip, b.bottom()), b.bottomLeft()]))
        path.closeSubpath()
        return path

    def draw_body(self, p):
        p.setPen(self.outline_pen())
        p.setBrush(QColor("#fff8e1") if self.node.state != M.ERROR else QColor("#ffebee"))
        p.drawPath(self.shape_path())
        # port labels when there is more than one port on a side
        p.setFont(_font(7))
        p.setPen(SUBTEXT)
        if len(self.in_ports) > 1:
            for name, port in self.in_ports.items():
                p.drawText(QRectF(6, port.pos().y() - 7, 40, 14), Qt.AlignLeft | Qt.AlignVCenter, name)
        if len(self.out_ports) > 1:
            for name, port in self.out_ports.items():
                p.drawText(QRectF(port.pos().x() - 50, port.pos().y() - 7, 40, 14),
                           Qt.AlignRight | Qt.AlignVCenter, name)
        # caption: title + main parameters (like Simulink shows the gain value)
        e = self.extra
        p.setFont(_font(9, bold=True))
        p.setPen(TEXT)
        th = QFontMetricsF(p.font()).height() + 3
        p.drawText(QRectF(e.left(), e.top(), e.width(), th), Qt.AlignHCenter | Qt.AlignTop, self.node.title)
        p.setFont(_font(8))
        p.setPen(SUBTEXT)
        fh = QFontMetricsF(p.font()).height()
        for i, (k, v) in enumerate(self._param_lines()):
            text = f"{k}: {v}" if v else k
            p.drawText(QRectF(e.left(), e.top() + th + i * fh, e.width(), fh), Qt.AlignHCenter | Qt.AlignVCenter,
                       text)

    def shape(self):
        path = self.shape_path()
        path.addRect(self.extra)
        return path
