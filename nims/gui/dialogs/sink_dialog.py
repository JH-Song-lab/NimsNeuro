"""Result block settings: RAM or Save (+ file path)."""
from __future__ import annotations

import os

from PySide6.QtWidgets import (QDialog, QDialogButtonBox, QFileDialog, QFormLayout, QHBoxLayout, QLineEdit,
                               QPushButton, QRadioButton, QVBoxLayout)

from nims.graph import model as M


class SinkDialog(QDialog):
    """RAM / Save settings of a sink block."""

    def __init__(self, node: M.SinkNode, base_dir: str, parent=None):
        super().__init__(parent)
        self.node = node
        self.base_dir = base_dir
        self.setWindowTitle(f"{node.title} — output block")
        self.setMinimumWidth(460)
        lay = QVBoxLayout(self)
        form = QFormLayout()
        self.title_edit = QLineEdit(node.title)
        form.addRow("Block name", self.title_edit)
        self.rb_ram = QRadioButton("RAM — keep in memory only")
        self.rb_save = QRadioButton("Save — also write to a file (.npz)")
        (self.rb_save if node.mode == M.SinkNode.SAVE else self.rb_ram).setChecked(True)
        form.addRow("Mode", self.rb_ram)
        form.addRow("", self.rb_save)
        row = QHBoxLayout()
        self.path_edit = QLineEdit(node.path)
        browse = QPushButton("Browse…")
        browse.clicked.connect(self._browse)
        row.addWidget(self.path_edit)
        row.addWidget(browse)
        form.addRow("File", row)
        lay.addLayout(form)
        self.rb_ram.toggled.connect(self._update)
        self._update()
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self._accept)
        buttons.rejected.connect(self.reject)
        lay.addWidget(buttons)

    def _update(self):
        self.path_edit.setEnabled(self.rb_save.isChecked())

    def _browse(self):
        start = self.path_edit.text() or os.path.join(self.base_dir, f"{self.title_edit.text() or 'result'}.npz")
        path, _ = QFileDialog.getSaveFileName(self, "Save result as", start, "NIMS data (*.npz)")
        if path:
            self.path_edit.setText(path)
            if self.title_edit.text() in ("", "Save", "RAM"):
                self.title_edit.setText(os.path.splitext(os.path.basename(path))[0])

    def _accept(self):
        if self.rb_save.isChecked() and not self.path_edit.text().strip():
            self._browse()
            if not self.path_edit.text().strip():
                return
        self.accept()

    def values(self) -> tuple[str, str, str]:
        mode = M.SinkNode.SAVE if self.rb_save.isChecked() else M.SinkNode.RAM
        return mode, self.path_edit.text().strip(), self.title_edit.text().strip()
