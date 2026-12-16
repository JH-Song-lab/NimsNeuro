"""View block item: a small monitor (screen + stand) whose screen shows what the view shows (view_icons.py:
traces, spectrum, table, …). Only display-only view blocks look like this; computing blocks — with a window
or not — are drawn as processors. Double-click opens the view's live window."""
from __future__ import annotations

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QPainterPath, QPolygonF

from .processor_item import ProcessorItem
from .view_icons import draw_screen

FRAME = QColor("#37474f")
SCREEN = QColor("#1c313a")
STAND_H = 10.0


class ViewerItem(ProcessorItem):
    def body_size(self, n_in: int, n_out: int) -> tuple[float, float]:
        return 104.0, max(62.0, self.PORT_STEP * max(n_in, n_out) + 12)

    def caption_top(self) -> float:
        return self.body.bottom() + STAND_H + 4

    def shape_path(self) -> QPainterPath:
        path = QPainterPath()
        path.addRoundedRect(self.body, 7, 7)
        b = self.body
        path.addRect(QRectF(b.center().x() - 16, b.bottom(), 32, STAND_H))
        return path

    def draw_body(self, p):
        b = self.body
        # stand
        p.setPen(Qt.NoPen)
        p.setBrush(FRAME)
        cx = b.center().x()
        p.drawPolygon(QPolygonF([QPointF(cx - 8, b.bottom()), QPointF(cx + 8, b.bottom()),
                                 QPointF(cx + 14, b.bottom() + STAND_H), QPointF(cx - 14, b.bottom() + STAND_H)]))
        # frame + screen
        p.setPen(self.outline_pen())
        p.setBrush(FRAME if self.node.state != "error" else QColor("#b71c1c"))
        p.drawRoundedRect(b, 7, 7)
        screen = b.adjusted(7, 7, -7, -9)
        p.setPen(Qt.NoPen)
        p.setBrush(SCREEN)
        p.drawRoundedRect(screen, 3, 3)
        # what the view shows
        spec = self.node.spec
        draw_screen(p, screen, getattr(spec, "icon", "") if spec is not None else "")
        self.draw_port_labels(p, QColor("#b0bec5"))
        self.draw_caption(p)
