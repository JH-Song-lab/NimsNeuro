"""Tick list of channels (or any items: title=) for views that show several at once (overlay, grid, mean).

    lst = ChannelChecklist()                 # changed() fires when a tick changes
    lst.set_channels(ids, labels)            # keeps the ticks of channels that are still there; new ones ticked
    lst.checked() -> [channel ids]           All / None buttons; the list collapses to one line ("8 of 32")
"""
from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (QHBoxLayout, QLabel, QListWidget, QListWidgetItem, QPushButton, QToolButton, QVBoxLayout,
                               QWidget)


class ChannelChecklist(QWidget):
    changed = Signal()

    def __init__(self, parent=None, height: int = 120, title: str = "Channels"):
        super().__init__(parent)
        self.list = QListWidget()
        self.list.setMaximumHeight(height)
        self.list.itemChanged.connect(lambda _: self._changed())
        self.toggle = QToolButton()
        self.toggle.setCheckable(True)
        self.toggle.setChecked(False)
        self.toggle.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
        self.toggle.setArrowType(Qt.RightArrow)
        self.toggle.toggled.connect(self._fold)
        self.count = QLabel("")
        self.count.setStyleSheet("color:#607d8b;")
        all_b, none_b = QPushButton("All"), QPushButton("None")
        for b in (all_b, none_b):
            b.setMaximumWidth(48)
        all_b.clicked.connect(lambda: self.set_all(True))
        none_b.clicked.connect(lambda: self.set_all(False))
        head = QHBoxLayout()
        head.setContentsMargins(0, 0, 0, 0)
        head.addWidget(self.toggle)
        head.addWidget(QLabel(title))
        head.addWidget(self.count, 1)
        head.addWidget(all_b)
        head.addWidget(none_b)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(2)
        lay.addLayout(head)
        lay.addWidget(self.list)
        self._fold(False)

    def _fold(self, open_: bool):
        self.toggle.setArrowType(Qt.DownArrow if open_ else Qt.RightArrow)
        self.list.setVisible(open_)

    def set_channels(self, ids: list, labels: list[str] | None = None):
        keep = {self.list.item(i).data(Qt.UserRole): self.list.item(i).checkState() == Qt.Checked
                for i in range(self.list.count())}
        self.list.blockSignals(True)
        self.list.clear()
        for i, c in enumerate(ids):
            it = QListWidgetItem(labels[i] if labels and i < len(labels) else str(c))
            it.setData(Qt.UserRole, c)
            it.setFlags(it.flags() | Qt.ItemIsUserCheckable)
            it.setCheckState(Qt.Checked if keep.get(c, True) else Qt.Unchecked)
            self.list.addItem(it)
        self.list.blockSignals(False)
        self._update_count()

    def checked(self) -> list:
        return [self.list.item(i).data(Qt.UserRole) for i in range(self.list.count())
                if self.list.item(i).checkState() == Qt.Checked]

    def set_checked(self, ids):
        ids = set(ids)
        self.list.blockSignals(True)
        for i in range(self.list.count()):
            it = self.list.item(i)
            it.setCheckState(Qt.Checked if it.data(Qt.UserRole) in ids else Qt.Unchecked)
        self.list.blockSignals(False)
        self._changed()

    def set_all(self, on: bool):
        self.set_checked([self.list.item(i).data(Qt.UserRole) for i in range(self.list.count())] if on else [])

    def _update_count(self):
        self.count.setText(f"{len(self.checked())} of {self.list.count()}")

    def _changed(self):
        self._update_count()
        self.changed.emit()
