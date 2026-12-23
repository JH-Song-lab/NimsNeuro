"""A newer version is on GitHub: what changed, and Update now / Later."""
from __future__ import annotations

from PySide6.QtWidgets import QDialog, QDialogButtonBox, QLabel, QListWidget, QVBoxLayout


class UpdateDialog(QDialog):
    """exec() is true when the user chose Update now."""

    def __init__(self, changes: list[str], parent=None):
        super().__init__(parent)
        self.setWindowTitle("Update NIMS Neuro")
        self.resize(620, 420)
        lay = QVBoxLayout(self)
        n = len(changes)
        lay.addWidget(QLabel(f"<b>A newer version of NIMS Neuro is available</b> ({n} change{'s' if n != 1 else ''}, "
                             "newest first):"))
        self.list = QListWidget()
        self.list.setWordWrap(True)
        self.list.setSelectionMode(QListWidget.NoSelection)
        self.list.addItems(changes)
        lay.addWidget(self.list)
        note = QLabel("Update now closes NIMS Neuro (it asks about unsaved changes first) and opens the update window. "
                      "It can take a few minutes; start NIMS Neuro again when it says Done. If other NIMS Neuro "
                      "windows are open, close them first. Your projects are not touched.")
        note.setWordWrap(True)
        lay.addWidget(note)
        buttons = QDialogButtonBox()
        buttons.addButton("Update now", QDialogButtonBox.AcceptRole)
        buttons.addButton("Later", QDialogButtonBox.RejectRole)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        lay.addWidget(buttons)
