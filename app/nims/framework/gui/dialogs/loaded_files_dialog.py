"""For-each frame: choose its recordings among the files already loaded on the canvas (its data blocks).

    [✓] rec01.rhs      D:/rec/day1/rec01.rhs
    [✓] rec02.rhs      D:/rec/day1/rec02.rhs
    [ ] baseline.edf   E:/other/baseline.edf
    [Tick all] [Untick all]                         3 loaded files, 2 ticked

Every file is ticked at first (or, when the frame already lists some of them, those). `paths()` gives the ticked
files in the list's order.
"""
from __future__ import annotations

import os

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QDialog, QDialogButtonBox, QHBoxLayout, QLabel, QListWidget, QListWidgetItem,
                               QPushButton, QVBoxLayout)


def _key(p: str) -> str:
    return os.path.normcase(os.path.normpath(p))


class LoadedFilesDialog(QDialog):
    def __init__(self, files: list[tuple[str, str]], current: list[str] | None = None, parent=None):
        """files: [(block title, path)] of the loaded data blocks; current: the frame's files now."""
        super().__init__(parent)
        self.setWindowTitle("For each file — loaded files")
        self.setMinimumWidth(560)
        chosen = {_key(p) for p in current or []} & {_key(p) for _, p in files}
        lay = QVBoxLayout(self)
        lay.addWidget(QLabel("Run the frame on these files (the data blocks on the canvas):"))
        self.list = QListWidget()
        for title, path in files:
            item = QListWidgetItem(f"{title}    {path}" if title != os.path.basename(path) else path)
            item.setData(Qt.UserRole, path)
            item.setFlags(item.flags() | Qt.ItemIsUserCheckable)
            item.setCheckState(Qt.Checked if not chosen or _key(path) in chosen else Qt.Unchecked)
            item.setToolTip(path)
            self.list.addItem(item)
        self.list.itemChanged.connect(lambda *_: self._update())
        lay.addWidget(self.list, 1)
        row = QHBoxLayout()
        for text, state in (("Tick all", Qt.Checked), ("Untick all", Qt.Unchecked)):
            b = QPushButton(text)
            b.clicked.connect(lambda _=False, s=state: self._set_all(s))
            row.addWidget(b)
        row.addStretch(1)
        self.count = QLabel()
        row.addWidget(self.count)
        lay.addLayout(row)
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        self.ok = buttons.button(QDialogButtonBox.Ok)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        lay.addWidget(buttons)
        self._update()

    def _set_all(self, state):
        self.list.blockSignals(True)
        for i in range(self.list.count()):
            self.list.item(i).setCheckState(state)
        self.list.blockSignals(False)
        self._update()

    def _update(self):
        n = len(self.paths())
        self.count.setText(f"{self.list.count()} loaded file(s), {n} ticked")
        self.ok.setEnabled(n > 0)

    def paths(self) -> list[str]:
        return [self.list.item(i).data(Qt.UserRole) for i in range(self.list.count())
                if self.list.item(i).checkState() == Qt.Checked]
