"""Sticky note on the canvas: plain multi-line text, a few colours, movable and resizable.

Double-click to edit the text (click elsewhere or press Esc to finish). Drag the bottom-right corner
to resize. Notes have no ports and are not part of the pipeline.
"""
from __future__ import annotations

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QPainter, QPen, QPolygonF, QTextCursor
from PySide6.QtWidgets import QGraphicsItem, QGraphicsTextItem

from nims.graph import model as M

from .style import TEXT, _font

NOTE_FILL = {"yellow": "#fff59d", "blue": "#bbdefb", "green": "#c8e6c9", "pink": "#f8bbd0", "grey": "#eceff1"}
NOTE_EDGE = {"yellow": "#f9a825", "blue": "#64b5f6", "green": "#81c784", "pink": "#f06292", "grey": "#b0bec5"}
PAD = 8.0
GRIP = 14.0
MIN_W, MIN_H = 80.0, 44.0
PLACEHOLDER = "Double-click to write a note"


class NoteText(QGraphicsTextItem):
    """Text of a note; editable only while editing (otherwise clicks go to the note itself)."""

    def __init__(self, note_item: "NoteItem"):
        super().__init__(note_item)
        self.note_item = note_item
        self.setDefaultTextColor(TEXT)
        self.setFont(_font(9))
        self.setAcceptedMouseButtons(Qt.NoButton)

    @property
    def editing(self) -> bool:
        return bool(self.textInteractionFlags() & Qt.TextEditorInteraction)

    def focusOutEvent(self, e):
        super().focusOutEvent(e)
        if e.reason() != Qt.PopupFocusReason:  # the right-click menu of the editor keeps editing
            self.note_item.finish_edit()

    def keyPressEvent(self, e):
        if e.key() == Qt.Key_Escape:
            self.note_item.finish_edit()
            e.accept()
            return
        super().keyPressEvent(e)


class NoteItem(QGraphicsItem):
    def __init__(self, note: M.Note):
        super().__init__()
        self.note = note
        self.setFlags(QGraphicsItem.ItemIsMovable | QGraphicsItem.ItemIsSelectable |
                      QGraphicsItem.ItemSendsGeometryChanges | QGraphicsItem.ItemClipsChildrenToShape)
        self.setAcceptHoverEvents(True)
        self.setZValue(-2)  # under blocks and links
        self.text = NoteText(self)
        self.text.setPos(PAD, PAD)
        self._resizing: QPointF | None = None
        self._size0 = None
        self.setPos(QPointF(*note.pos))
        self.refresh()

    # model -> item --------------------------------------------------------------------
    @property
    def size(self) -> tuple[float, float]:
        w, h = self.note.size
        return max(MIN_W, float(w)), max(MIN_H, float(h))

    def refresh(self):
        self.prepareGeometryChange()
        w, _ = self.size
        self.text.setTextWidth(w - 2 * PAD)
        if not self.text.editing:
            self._show_text()
        if (self.pos().x(), self.pos().y()) != tuple(self.note.pos):
            self.setPos(QPointF(*self.note.pos))
        self.update()

    def _show_text(self):
        if self.note.text:
            self.text.setDefaultTextColor(TEXT)
            self.text.setPlainText(self.note.text)
        else:
            self.text.setDefaultTextColor(QColor("#90a4ae"))
            self.text.setPlainText(PLACEHOLDER)

    def _graph(self):
        sc = self.scene()
        return getattr(sc, "graph", None)

    # geometry / painting ----------------------------------------------------------------
    def rect(self) -> QRectF:
        w, h = self.size
        return QRectF(0, 0, w, h)

    def boundingRect(self):
        return self.rect().adjusted(-2, -2, 4, 4)

    def grip_rect(self) -> QRectF:
        r = self.rect()
        return QRectF(r.right() - GRIP, r.bottom() - GRIP, GRIP, GRIP)

    def paint(self, p: QPainter, *_):
        p.setRenderHint(QPainter.Antialiasing)
        r = self.rect()
        color = self.note.color if self.note.color in NOTE_FILL else "yellow"
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(0, 0, 0, 30))
        p.drawRoundedRect(r.translated(2, 2), 4, 4)  # shadow
        edge = QColor("#1e88e5") if self.isSelected() else QColor(NOTE_EDGE[color])
        p.setPen(QPen(edge, 2.2 if self.isSelected() else 1.0))
        p.setBrush(QColor(NOTE_FILL[color]))
        p.drawRoundedRect(r, 4, 4)
        g = self.grip_rect()
        p.setPen(QPen(QColor(NOTE_EDGE[color]).darker(130), 1.2))
        for k in (4, 8, 12):
            p.drawLine(QPointF(g.right() - k, g.bottom() - 2), QPointF(g.right() - 2, g.bottom() - k))
        if self.text.editing:
            p.setPen(QPen(QColor("#1e88e5"), 1, Qt.DashLine))
            p.setBrush(Qt.NoBrush)
            p.drawRect(r.adjusted(PAD - 3, PAD - 3, -PAD + 3, -PAD + 3))

    # editing ------------------------------------------------------------------------------
    def start_edit(self):
        t = self.text
        if t.editing:
            return
        t.setDefaultTextColor(TEXT)
        t.setPlainText(self.note.text)
        t.setTextInteractionFlags(Qt.TextEditorInteraction)
        t.setAcceptedMouseButtons(Qt.LeftButton | Qt.RightButton)
        t.setFocus(Qt.MouseFocusReason)
        cursor = t.textCursor()
        cursor.movePosition(QTextCursor.End)
        t.setTextCursor(cursor)
        self.update()

    def finish_edit(self):
        t = self.text
        if not t.editing:
            return
        text = t.toPlainText()
        t.setTextInteractionFlags(Qt.NoTextInteraction)
        t.setAcceptedMouseButtons(Qt.NoButton)
        cursor = t.textCursor()
        cursor.clearSelection()
        t.setTextCursor(cursor)
        t.clearFocus()
        g = self._graph()
        if g is not None and self.note.id in g.notes:
            g.update_note(self.note, text=text)
        else:
            self.note.text = text
        self._show_text()
        self.update()

    def mouseDoubleClickEvent(self, e):
        self.start_edit()
        e.accept()

    # resizing ---------------------------------------------------------------------------
    def hoverMoveEvent(self, e):
        self.setCursor(Qt.SizeFDiagCursor if self.grip_rect().contains(e.pos()) else Qt.ArrowCursor)
        super().hoverMoveEvent(e)

    def hoverLeaveEvent(self, e):
        self.unsetCursor()
        super().hoverLeaveEvent(e)

    def mousePressEvent(self, e):
        if e.button() == Qt.LeftButton and self.grip_rect().contains(e.pos()):
            self._resizing = e.scenePos()
            self._size0 = self.size
            e.accept()
            return
        super().mousePressEvent(e)

    def mouseMoveEvent(self, e):
        if self._resizing is not None:
            d = e.scenePos() - self._resizing
            self.prepareGeometryChange()
            self.note.size = (max(MIN_W, self._size0[0] + d.x()), max(MIN_H, self._size0[1] + d.y()))
            self.text.setTextWidth(self.size[0] - 2 * PAD)
            self.update()
            e.accept()
            return
        super().mouseMoveEvent(e)

    def mouseReleaseEvent(self, e):
        if self._resizing is not None:
            self._resizing = None
            new = tuple(round(v) for v in self.note.size)
            self.note.size = self._size0  # let the graph see the change (one undo step)
            self.resize_to(*new)
            e.accept()
            return
        super().mouseReleaseEvent(e)

    def resize_to(self, w: float, h: float):
        size = (max(MIN_W, float(w)), max(MIN_H, float(h)))
        g = self._graph()
        if g is not None and self.note.id in g.notes:
            g.update_note(self.note, size=size)
        else:
            self.note.size = size
        self.refresh()

    def set_color(self, color: str):
        g = self._graph()
        if g is not None and self.note.id in g.notes:
            g.update_note(self.note, color=color)
        else:
            self.note.color = color
        self.update()

    def itemChange(self, change, value):
        if change == QGraphicsItem.ItemPositionHasChanged:
            self.note.pos = (self.pos().x(), self.pos().y())
        elif change == QGraphicsItem.ItemSelectedHasChanged:
            self.update()
        return super().itemChange(change, value)
