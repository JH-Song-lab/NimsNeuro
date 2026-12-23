"""For-each frame item: a resizable C-shaped frame (Scratch-like) around ordinary blocks.

    ┌ ⟳ For each file ─ [D:/rec/*.rhs ▾] 40 files  preview [rec01 ▾]  cores [6]  [▶ Run] ┐
    │  Current file → Frequency filter → Measure → Loop output ─────────────────────▶ table
    │                     └→ Save {name}_filt.nwb                                     ▶ status
    └ 12/40 done ████████░░░░░░  1 failed ─────────────────────────────────────── ◢ ┘

The blocks inside are NOT child items: they are normal block items of the scene whose nodes live
in the frame's inner graph (see GraphScene). Moving the frame moves them along; dropping a block
inside / outside the frame moves it into / out of the frame (decided by the scene on release).
Only the C-shaped border (header, left bar, footer and the right edge with the output ports) is
part of the item's shape, so clicks and rubber-band selection inside the frame reach the canvas.
Drag the corner at the bottom right to resize.
"""
from __future__ import annotations

import math

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QFontMetricsF, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import QGraphicsItem, QGraphicsProxyWidget, QLabel

from nims.framework.graph import model as M
from nims.framework.graph.nodes.foreach_node import STATUS_PORT

from .foreach_header import FrameHeader
from .node_base import NodeItem
from .style import PORT_R, _font

FRAME = QColor("#00897b")
FRAME_DARK = QColor("#00695c")
INTERIOR = QColor(0, 137, 123, 18)
GRIP = 16.0


class FrameHeaderProxy(QGraphicsProxyWidget):
    def __init__(self, header: FrameHeader, parent_item):
        super().__init__(parent_item)
        self.setWidget(header)
        self.setZValue(3)
        self.setFlag(QGraphicsProxyWidget.ItemIsFocusable, True)

    @property
    def panel(self) -> FrameHeader:
        return self.widget()

    def mousePressEvent(self, e):
        """A click on the header's text or empty space selects the frame (Delete, Copy, … then act on it); its
        buttons and boxes work as usual."""
        child = self.widget().childAt(e.pos().toPoint())
        frame = self.parentItem()
        if e.button() == Qt.LeftButton and (child is None or isinstance(child, QLabel)) and frame is not None:
            if not e.modifiers() & (Qt.ControlModifier | Qt.ShiftModifier) and self.scene() is not None:
                self.scene().clearSelection()
            frame.setSelected(True)
        super().mousePressEvent(e)


class ForEachItem(NodeItem):
    HAS_VIEW_CONTROLS = False
    HEADER = 36.0
    LEFT = 16.0
    FOOTER = 26.0
    RIGHT = 10.0

    def __init__(self, node: M.ForEachNode):
        self._header: FrameHeaderProxy | None = None
        self._resizing: QPointF | None = None
        self._size0 = None
        self._moving_members = True
        super().__init__(node)
        self.setZValue(-3)  # under links (-1), notes (-2) and blocks
        header = FrameHeader(node, on_action=self._action, can_edit=self._can_edit, is_busy=self._is_busy)
        self._header = FrameHeaderProxy(header, self)
        self.refresh()

    # helpers ------------------------------------------------------------------------------
    def _can_edit(self) -> bool:
        return not getattr(self.scene(), "busy", False)

    def _is_busy(self) -> bool:
        return bool(getattr(self.scene(), "busy", False))

    def _action(self, name: str):
        sc = self.scene()
        if sc is not None and hasattr(sc, "frameAction"):
            sc.frameAction.emit(self.node, name)

    @property
    def header(self) -> FrameHeader | None:
        return self._header.panel if self._header is not None else None

    def min_width(self) -> float:
        return M.ForEachNode.MIN_SIZE[0]

    def frame_rect(self) -> QRectF:
        """The frame's rectangle in scene coordinates (membership test)."""
        return self.mapRectToScene(self.body)

    def member_items(self) -> list:
        sc = self.scene()
        if sc is None:
            return []
        items = [sc.node_items.get(i) for i in self.node.inner.nodes]
        items += [sc.note_items.get(i) for i in self.node.inner.notes]
        return [i for i in items if i is not None]

    # layout -------------------------------------------------------------------------------
    def layout(self):
        w, h = self.node.size
        self.body = QRectF(0, 0, w, h)  # always the block's size: the header adapts to it, not the other way
        self.extra = QRectF()
        if self._header is not None:
            panel = self._header.panel
            panel.sync()
            hint = panel.fit_width(w - self.LEFT - 12)
            self._header.resize(min(hint.width(), w - self.LEFT - 12), hint.height())
            self._header.setPos(self.LEFT - 8, max(2.0, (self.HEADER - hint.height()) / 2))
        self.place_ports()

    def place_ports(self):
        """Each table port level with its Loop output block (Scratch-like: the result leaves the C on its
        row); the status port at the bottom."""
        w, h = self.body.width(), self.body.height()
        top, bottom = self.HEADER + 12, h - self.FOOTER - 14
        by_name = {o.name: o for o in self.node.output_nodes()}
        for name, port in self.out_ports.items():
            if name == STATUS_PORT:
                y = bottom
            elif name in by_name:
                y = by_name[name].pos[1] - self.node.pos[1] + 15
                y = min(max(y, top), bottom - 22)
            else:
                y = top
            port.setPos(w, y)
        self.update_links()

    def boundingRect(self):
        return self.body.adjusted(-6, -18, PORT_R + 6, 4)

    def shape(self):
        b = self.body
        path = QPainterPath()
        path.setFillRule(Qt.WindingFill)
        path.addRect(QRectF(b.left(), b.top(), b.width(), self.HEADER))
        path.addRect(QRectF(b.left(), b.top(), self.LEFT, b.height()))
        path.addRect(QRectF(b.left(), b.bottom() - self.FOOTER, b.width(), self.FOOTER))
        path.addRect(QRectF(b.right() - self.RIGHT, b.top(), self.RIGHT, b.height()))
        return path

    def grip_rect(self) -> QRectF:
        b = self.body
        return QRectF(b.right() - GRIP - 2, b.bottom() - GRIP - 2, GRIP, GRIP)

    # painting ----------------------------------------------------------------------------
    def c_path(self) -> QPainterPath:
        b = self.body
        r = 8.0
        path = QPainterPath()
        path.setFillRule(Qt.WindingFill)
        path.addRoundedRect(QRectF(b.left(), b.top(), b.width(), self.HEADER), r, r)
        path.addRect(QRectF(b.left(), b.top() + r, self.LEFT, b.height() - 2 * r))
        path.addRoundedRect(QRectF(b.left(), b.bottom() - self.FOOTER, b.width(), self.FOOTER), r, r)
        return path.simplified()

    def draw_body(self, p: QPainter):
        b = self.body
        p.setPen(Qt.NoPen)
        p.setBrush(INTERIOR)
        p.drawRect(b.adjusted(self.LEFT, self.HEADER, -2, -self.FOOTER))
        path = self.c_path()
        p.setBrush(FRAME if self.node.state != M.ERROR else QColor("#c62828"))
        p.setPen(self.outline_pen() if (self.isSelected() or self.node.state not in (M.IDLE,)) else
                 QPen(FRAME_DARK, 1.2))
        p.drawPath(path)
        # open right side: dashed line where the outputs leave
        pen = QPen(FRAME, 1.4, Qt.DashLine)
        p.setPen(pen)
        p.drawLine(QPointF(b.right() - 1, b.top() + self.HEADER), QPointF(b.right() - 1, b.bottom() - self.FOOTER))
        self.draw_port_labels(p)
        self.draw_footer(p)

    def draw_port_labels(self, p: QPainter):
        p.setFont(_font(7.5, bold=True))
        p.setPen(FRAME_DARK)
        for name, port in self.out_ports.items():
            p.drawText(QRectF(port.pos().x() - 90, port.pos().y() - 16, 84, 12), Qt.AlignRight | Qt.AlignVCenter,
                       name)

    def draw_footer(self, p: QPainter):
        b = self.body
        f = QRectF(b.left() + self.LEFT, b.bottom() - self.FOOTER, b.width() - self.LEFT - GRIP - 8, self.FOOTER)
        node = self.node
        done, total = node.progress
        counts = node.status_counts()
        if total == 0 and node.file_status:
            total = len(node.file_status)
            done = counts["done"] + counts["error"]
        p.setFont(_font(8, bold=True))
        p.setPen(QColor("white"))
        fm = QFontMetricsF(p.font())
        if total:
            text = f"{done}/{total} done"
        else:
            n = len(node.listed_files()) if not node.running else 0
            text = f"not run yet · {n} file{'s' if n != 1 else ''}" if n else "no files yet"
        tw = fm.horizontalAdvance(text) + 10
        p.drawText(QRectF(f.left(), f.top(), tw, f.height()), Qt.AlignLeft | Qt.AlignVCenter, text)
        bar = QRectF(f.left() + tw, f.center().y() - 5, min(220.0, max(60.0, f.width() * 0.35)), 10)
        if total:
            p.setPen(Qt.NoPen)
            p.setBrush(QColor(255, 255, 255, 90))
            p.drawRoundedRect(bar, 3, 3)
            frac = done / total if total else 0
            ok_w = bar.width() * (counts["done"] / total)
            err_w = bar.width() * (counts["error"] / total)
            p.setBrush(QColor("#b9f6ca"))
            p.drawRoundedRect(QRectF(bar.left(), bar.top(), ok_w, bar.height()), 3, 3)
            if err_w:
                p.setBrush(QColor("#ff8a80"))
                p.drawRect(QRectF(bar.left() + ok_w, bar.top(), err_w, bar.height()))
            extra = []
            if counts["error"]:
                extra.append(f"{counts['error']} failed")
            if counts.get("cancelled"):
                extra.append(f"{counts['cancelled']} cancelled")
            secs = [s.get("seconds") for s in node.file_status if s.get("status") == "done"
                    and isinstance(s.get("seconds"), (int, float)) and not math.isnan(s.get("seconds"))]
            if secs:
                extra.append(f"{sum(secs) / len(secs):.1f} s/file")
            if not node.running and frac >= 1 and node.state == M.STALE:
                extra.append("out of date")
            p.setPen(QColor("white"))
            p.setFont(_font(7.5))
            p.drawText(QRectF(bar.right() + 8, f.top(), f.right() - bar.right() - 8, f.height()),
                       Qt.AlignLeft | Qt.AlignVCenter, "  ".join(extra))
        g = self.grip_rect()
        p.setPen(QPen(QColor(255, 255, 255, 200), 1.4))
        for k in (4, 8, 12):
            p.drawLine(QPointF(g.right() - k, g.bottom() - 1), QPointF(g.right() - 1, g.bottom() - k))

    def tooltip_text(self) -> str:
        base = super().tooltip_text()
        tip = ("For each file: the blocks inside run once per file (in parallel).\n"
               "Drop blocks inside the frame to add them; drag them out to remove them.\n"
               "Tables connected to a Loop output leave the frame stacked (with a 'file' column).")
        return f"{base}\n\n{tip}" if base else tip

    # interaction ------------------------------------------------------------------------------
    def hoverMoveEvent(self, e):
        self.setCursor(Qt.SizeFDiagCursor if self.grip_rect().contains(e.pos()) else Qt.ArrowCursor)
        super().hoverMoveEvent(e)

    def hoverLeaveEvent(self, e):
        self.unsetCursor()
        super().hoverLeaveEvent(e)

    def mousePressEvent(self, e):
        if e.button() == Qt.LeftButton and self.grip_rect().contains(e.pos()) and self._can_edit():
            self._resizing = e.scenePos()
            self._size0 = tuple(self.node.size)
            e.accept()
            return
        super().mousePressEvent(e)

    def mouseMoveEvent(self, e):
        if self._resizing is not None:
            d = e.scenePos() - self._resizing
            self.prepareGeometryChange()
            self.node.size = (max(self.min_width(), self._size0[0] + d.x()),
                              max(M.ForEachNode.MIN_SIZE[1], self._size0[1] + d.y()))
            self.layout()
            self.update()
            e.accept()
            return
        super().mouseMoveEvent(e)

    def mouseReleaseEvent(self, e):
        if self._resizing is not None:
            self._resizing = None
            new = tuple(round(v) for v in self.node.size)
            self.node.size = self._size0  # let the graph see the change (one undo step)
            self.node.set_size(*new)
            self.refresh()
            sc = self.scene()
            if sc is not None and hasattr(sc, "moved"):
                sc.moved.emit()  # membership follows the new rectangle
            e.accept()
            return
        super().mouseReleaseEvent(e)

    def mouseDoubleClickEvent(self, e):
        super().mouseDoubleClickEvent(e)

    def itemChange(self, change, value):
        if change == QGraphicsItem.ItemPositionHasChanged and self.scene() is not None and self._moving_members:
            old = QPointF(*self.node.pos)
            d = self.pos() - old
            if d.x() or d.y():
                for item in self.member_items():
                    if not item.isSelected():
                        item.moveBy(d.x(), d.y())
        return super().itemChange(change, value)

    def set_pos_only(self, x: float, y: float):
        """Move the frame without moving the blocks inside (used when it grows to fit them)."""
        self._moving_members = False
        try:
            self.setPos(x, y)
        finally:
            self._moving_members = True

    def fit_members(self, margin: float = 16.0) -> bool:
        """Grow the frame so every block inside it is fully inside. Returns True if it changed."""
        items = [i for i in self.member_items() if hasattr(i, "node")]
        if not items:
            return False
        u = QRectF()
        for i in items:
            u = u.united(i.mapRectToScene(i.body.united(i.extra) if not i.extra.isNull() else i.body))
        fr = self.frame_rect()
        left = min(fr.left(), u.left() - self.LEFT - margin)
        top = min(fr.top(), u.top() - self.HEADER - margin)
        right = max(fr.right(), u.right() + self.RIGHT + margin)
        bottom = max(fr.bottom(), u.bottom() + self.FOOTER + margin)
        if (left, top, right, bottom) == (fr.left(), fr.top(), fr.right(), fr.bottom()):
            return False
        if (left, top) != (fr.left(), fr.top()):
            self.set_pos_only(left, top)
        self.node.set_size(right - left, bottom - top)
        self.refresh()
        return True
