"""Base block item: layout, ports, state outline, key/value lines, move/double-click.

Every block has two small buttons at its top-right corner: minimise (title only) and expand
(everything: all parameters / full details). Clicking the active one returns to normal.
The choice is stored on the node (node.view_mode) and saved with the workspace.
"""
from __future__ import annotations

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QFontMetricsF, QPainter, QPen, QPolygonF
from PySide6.QtWidgets import QGraphicsItem

from nims.framework.graph import model as M

from .style import PORT_R, STATE_COLOR, STATE_TEXT, SUBTEXT, TEXT, _fmt, _font
from .port import PortItem


class NodeItem(QGraphicsItem):
    """Base block item. Subclasses implement `layout()` (size + port positions) and `draw_body()`."""

    HAS_VIEW_CONTROLS = True
    BTN = 13.0  # size of the minimise / expand buttons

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
        """Memo first, then the error, then the warnings of the last run."""
        parts = []
        memo = getattr(self.node, "memo", "")
        if memo:
            parts.append(f"Memo:\n{memo}")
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
        return r.adjusted(-PORT_R - 4, -18, PORT_R + 24, 14)   # 14 below: room for the progress bar and its %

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
        if self.node.state == M.RUNNING and getattr(self.node, "run_progress", None) is not None:
            self.draw_progress_bar(p, self.node.run_progress)
        if badge:
            p.setFont(_font(7.5, italic=True))
            p.setPen(self.state_color())
            p.drawText(QRectF(self.body.left(), self.body.top() - 16, self.body.width() + 40, 14),
                       Qt.AlignLeft | Qt.AlignVCenter, badge)
        if getattr(self.node, "warnings", None):
            self.draw_warning_badge(p)
        if getattr(self.node, "memo", ""):
            self.draw_memo_badge(p)
        self.draw_view_controls(p)

    def draw_progress_bar(self, p: QPainter, frac: float):
        """Thin bar just below the block and its settings, with the percentage at its end: how far its run is
        (the block reports it with progress())."""
        under = self.body.united(self.extra) if not self.extra.isNull() else self.body
        r = QRectF(under.left(), under.bottom() + 5, max(10.0, under.width() - 30), 4)
        p.setPen(Qt.NoPen)
        p.setBrush(QColor("#cfd8dc"))
        p.drawRoundedRect(r, 2, 2)
        p.setBrush(self.state_color())
        p.drawRoundedRect(QRectF(r.left(), r.top(), r.width() * max(0.0, min(1.0, frac)), r.height()), 2, 2)
        p.setFont(_font(7.5))
        p.setPen(self.state_color())
        p.drawText(QRectF(r.right() + 2, r.center().y() - 6, 28, 12), Qt.AlignRight | Qt.AlignVCenter,
                   f"{round(frac * 100)}%")

    def memo_badge_rect(self) -> QRectF:
        return QRectF(self.body.left() - 6, self.body.top() - 6, 12, 12)

    def draw_memo_badge(self, p: QPainter):
        """Small sticky-note square at the top-left corner; the memo text is in the tooltip."""
        r = self.memo_badge_rect()
        p.setPen(QPen(QColor("#f9a825"), 1))
        p.setBrush(QColor("#fff59d"))
        p.drawRect(r)
        p.setPen(QPen(QColor("#8d6e63"), 1))
        for k in (3.5, 6, 8.5):
            p.drawLine(QPointF(r.left() + 2.5, r.top() + k), QPointF(r.right() - 2.5, r.top() + k))

    def warning_badge_rect(self) -> QRectF:
        shift = 2 * self.BTN + 10 if self.HAS_VIEW_CONTROLS else 0
        return QRectF(self.body.right() - 9 - shift, self.body.top() - 15, 18, 16)

    # minimise / expand ----------------------------------------------------------
    @property
    def view_mode(self) -> str:
        return getattr(self.node, "view_mode", "normal")

    def control_rects(self) -> dict[str, QRectF]:
        if not self.HAS_VIEW_CONTROLS:
            return {}
        s, top, right = self.BTN, self.body.top() - self.BTN - 3, self.body.right()
        return {"max": QRectF(right - s, top, s, s), "min": QRectF(right - 2 * s - 3, top, s, s)}

    def set_view_mode(self, mode: str):
        self.node.view_mode = mode
        self.refresh()
        sc = self.scene()
        if sc is not None and hasattr(sc, "moved"):
            sc.moved.emit()  # marks the workspace as modified

    def toggle_view(self, which: str):
        self.set_view_mode("normal" if self.view_mode == which else which)

    def draw_view_controls(self, p: QPainter):
        for which, r in self.control_rects().items():
            active = self.view_mode == which
            p.setPen(QPen(QColor("#1e88e5") if active else QColor("#b0bec5"), 1))
            p.setBrush(QColor("#1e88e5") if active else QColor(255, 255, 255, 220))
            p.drawRoundedRect(r, 2.5, 2.5)
            p.setPen(QPen(QColor("white") if active else QColor("#546e7a"), 1.4))
            p.setBrush(Qt.NoBrush)
            if which == "min":
                p.drawLine(QPointF(r.left() + 3.5, r.bottom() - 4), QPointF(r.right() - 3.5, r.bottom() - 4))
            else:
                p.drawRect(r.adjusted(3.5, 3.5, -3.5, -3.5))

    def mousePressEvent(self, e):
        if e.button() == Qt.LeftButton:
            for which, r in self.control_rects().items():
                if r.adjusted(-2, -2, 2, 2).contains(e.pos()):
                    self.toggle_view(which)
                    e.accept()
                    return
        super().mousePressEvent(e)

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

    def hoverMoveEvent(self, e):
        for which, r in self.control_rects().items():
            if r.contains(e.pos()):
                self.setToolTip({"min": "Minimise (title only)", "max": "Expand (show everything)"}[which]
                                + ("  — click again for normal size" if self.view_mode == which else ""))
                break
        else:
            self.setToolTip(self.tooltip_text())
        super().hoverMoveEvent(e)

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
        if change == QGraphicsItem.ItemPositionChange:
            snap = getattr(self.scene(), "snap", None)
            if snap is not None:
                value = snap.adjust(self, value)   # grid snap while dragged with the mouse
        elif change == QGraphicsItem.ItemPositionHasChanged:
            self.node.pos = (self.pos().x(), self.pos().y())
            self.update_links()
        elif change == QGraphicsItem.ItemSelectedHasChanged:
            self.update()
        return super().itemChange(change, value)

    def mouseDoubleClickEvent(self, e):
        if self.scene():
            self.scene().nodeDoubleClicked.emit(self.node)
        e.accept()


class TextNodeItem(NodeItem):
    """A block drawn as a header (subclass HEADER, W) above the key/value lines of its `_mode_lines()`
    (Data and RAM / Save blocks)."""

    def layout(self):
        self._lines = lines = self._mode_lines()
        fm = QFontMetricsF(_font(8.5))
        if self.view_mode == "min":
            h = float(self.HEADER)
        else:
            h = self.HEADER + 8 + max(1, len(lines)) * fm.height() + 8
        self.body = QRectF(0, 0, self.W, h)
        self.extra = QRectF()
        super().layout()


def _summary_lines(summary: dict, skip=()) -> list[tuple[str, str]]:
    return [(str(k), _fmt(v)) for k, v in summary.items() if k not in skip]


def _detail_lines(node, max_len: int = 48) -> list[tuple[str, str]]:
    """Summary plus the short fields of details() (for the expanded view)."""
    lines = _summary_lines(node.summary())
    seen = {k for k, _ in lines}
    try:
        details = node.details()
    except Exception:
        details = {}
    for k, v in details.items():
        if k in seen or k in ("header", "history", "detection", "clustering", "metrics"):
            continue
        if isinstance(v, (list, tuple)):
            text = ", ".join(map(str, v))
        elif isinstance(v, dict):
            continue
        else:
            text = _fmt(v)
        lines.append((str(k), text if len(text) <= max_len else text[: max_len - 1] + "…"))
    return lines
