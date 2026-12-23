"""List with a drag handle on each row: drag rows (or a multi-selection) to change their order.

    lst = ReorderList(["", "#", "Channel", "Name"], editable_column=3)
    lst.set_rows([["1", "2 (CA1a)", "Ref"], ...], select=[0])   # column 0 is the handle "≡"
    lst.reordered.connect(lambda order: ...)    # order[i] = previous row index now at position i;
                                                # lst.moved = previous indices of the dragged rows
    lst.edited.connect(lambda row, text: ...)   # the editable column was changed
    lst.selected_rows() / lst.select_rows(rows)

Only reorders, never nests (rows cannot be dropped *onto* another row). Double-click (or F2) on the
editable column edits it. Alt+↑ / Alt+↓ emit `moveRequested(-1 / +1)` so the owner can move the
selection with the keyboard too.
"""
from __future__ import annotations

from PySide6.QtCore import QItemSelectionModel, Qt, QTimer, Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import QAbstractItemView, QHeaderView, QTreeWidget, QTreeWidgetItem

HANDLE = "≡"
HANDLE_COLOR = QColor("#90a4ae")


class ReorderList(QTreeWidget):
    reordered = Signal(list)       # new order as a list of previous row indices
    edited = Signal(int, str)      # row, new text of the editable column
    moveRequested = Signal(int)    # Alt+Up (-1) / Alt+Down (+1)

    def __init__(self, headers: list[str], editable_column: int | None = None, parent=None):
        super().__init__(parent)
        self.editable_column = editable_column
        self._filling = False
        self.moved: list[int] = []
        self.setColumnCount(len(headers))
        self.setHeaderLabels(headers)
        self.setRootIsDecorated(False)
        self.setUniformRowHeights(True)
        self.setAlternatingRowColors(True)
        self.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.setEditTriggers(QAbstractItemView.NoEditTriggers)  # only the editable column, see below
        self.setDragEnabled(True)
        self.viewport().setAcceptDrops(True)
        self.setDropIndicatorShown(True)
        self.setDragDropMode(QAbstractItemView.InternalMove)
        self.setDefaultDropAction(Qt.MoveAction)
        self.setMouseTracking(True)
        self.setStyleSheet("QTreeWidget::item { padding: 4px 2px; }")  # taller rows: easier to grab
        h = self.header()
        h.setStretchLastSection(True)
        h.setSectionResizeMode(0, QHeaderView.Fixed)
        self.setColumnWidth(0, 26)
        self.itemDoubleClicked.connect(self._double_clicked)
        self.itemChanged.connect(self._item_changed)

    # content ----------------------------------------------------------------------------
    def set_rows(self, rows: list[list[str]], select: list[int] | None = None, tooltips=None, colors=None):
        """Replace the rows (texts for the columns after the handle) and select some of them."""
        self._filling = True
        try:
            scroll = self.verticalScrollBar().value()
            self.clear()
            for i, texts in enumerate(rows):
                item = QTreeWidgetItem([HANDLE] + [str(t) for t in texts])
                item.setData(0, Qt.UserRole, i)
                item.setForeground(0, HANDLE_COLOR)
                item.setTextAlignment(0, Qt.AlignCenter)
                item.setToolTip(0, "Drag to change the order")
                flags = Qt.ItemIsEnabled | Qt.ItemIsSelectable | Qt.ItemIsDragEnabled
                if self.editable_column is not None:
                    flags |= Qt.ItemIsEditable
                item.setFlags(flags)  # no ItemIsDropEnabled: rows cannot be dropped onto rows
                if tooltips is not None:
                    for c, tip in tooltips(i).items():
                        item.setToolTip(c, tip)
                if colors is not None:
                    for c, color in colors(i).items():
                        item.setForeground(c, color)
                self.addTopLevelItem(item)
            self.select_rows(select or [])
            self.verticalScrollBar().setValue(scroll)
        finally:
            self._filling = False

    def row_count(self) -> int:
        return self.topLevelItemCount()

    def text(self, row: int, column: int) -> str:
        item = self.topLevelItem(row)
        return item.text(column) if item is not None else ""

    def selected_rows(self) -> list[int]:
        return sorted(self.indexOfTopLevelItem(i) for i in self.selectedItems())

    def select_rows(self, rows):
        self.clearSelection()
        sm = self.selectionModel()
        first = True
        for r in rows:
            item = self.topLevelItem(r)
            if item is None:
                continue
            index = self.indexFromItem(item)
            if first:  # current item = where the keyboard continues
                sm.setCurrentIndex(index, QItemSelectionModel.NoUpdate)
                self.scrollToItem(item)
                first = False
            sm.select(index, QItemSelectionModel.Select | QItemSelectionModel.Rows)

    # drag and drop ------------------------------------------------------------------------
    def dropEvent(self, e):
        """Rows are not moved by Qt: the new order is computed here from the drop position and
        reported through `reordered` (the owner stores it and rebuilds the rows)."""
        rows = self.selected_rows()
        if not rows:
            e.ignore()
            return
        pos = e.position().toPoint()
        item = self.itemAt(pos)
        if item is None:
            to = self.row_count() if pos.y() > 0 else 0
        else:
            r = self.indexOfTopLevelItem(item)
            to = r if pos.y() < self.visualItemRect(item).center().y() else r + 1
        e.setDropAction(Qt.CopyAction)  # stops Qt from deleting the dragged rows afterwards
        e.accept()
        self.move_rows(rows, to - sum(1 for r in rows if r < to))

    def move_rows(self, rows: list[int], to: int):
        """Move these rows so the first lands at position `to` among the other rows (same as a drag)."""
        n = self.row_count()
        moving = [r for r in sorted(rows) if 0 <= r < n]
        rest = [r for r in range(n) if r not in moving]
        to = min(max(to, 0), len(rest))
        order = rest[:to] + moving + rest[to:]
        self.moved = moving  # previous indices of the moved rows (owner: keep them selected)
        if order != list(range(n)):
            # after Qt has finished the drag (the owner rebuilds the rows)
            QTimer.singleShot(0, lambda: self.reordered.emit(order))

    def mouseMoveEvent(self, e):
        if not e.buttons():
            on_handle = self.columnAt(int(e.position().x())) == 0 and self.itemAt(e.position().toPoint())
            self.viewport().setCursor(Qt.OpenHandCursor if on_handle else Qt.ArrowCursor)
        super().mouseMoveEvent(e)

    # editing ----------------------------------------------------------------------------
    def _double_clicked(self, item, column):
        if self.editable_column is not None and column == self.editable_column:
            self.editItem(item, column)

    def _item_changed(self, item, column):
        if not self._filling and column == self.editable_column:
            row, text = self.indexOfTopLevelItem(item), item.text(column)
            QTimer.singleShot(0, lambda: self.edited.emit(row, text))  # the owner may rebuild the rows

    def keyPressEvent(self, e):
        if e.modifiers() & Qt.AltModifier and e.key() in (Qt.Key_Up, Qt.Key_Down):
            self.moveRequested.emit(-1 if e.key() == Qt.Key_Up else 1)
            return
        if e.key() == Qt.Key_F2 and self.editable_column is not None and self.currentItem() is not None:
            self.editItem(self.currentItem(), self.editable_column)
            return
        super().keyPressEvent(e)
