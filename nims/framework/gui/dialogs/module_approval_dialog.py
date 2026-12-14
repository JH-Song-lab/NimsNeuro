"""Asked when a project is opened whose modules folder holds code not approved on this PC
(framework/core/user_modules.py): the files and their code, read-only, and the choice to approve and load them or
to open the project without them."""
from __future__ import annotations

import os

from PySide6.QtGui import QFontDatabase
from PySide6.QtWidgets import (QDialog, QDialogButtonBox, QLabel, QListWidget, QPlainTextEdit, QPushButton,
                               QSplitter, QVBoxLayout)

from nims.framework.core import user_modules


class ModuleApprovalDialog(QDialog):
    """exec() is true when the user approves the files."""

    def __init__(self, folder: str, files: list[str], parent=None):
        super().__init__(parent)
        self.setWindowTitle("Project modules not approved")
        self.resize(900, 620)
        self.files = files
        self.texts: dict[str, str] = {}   # what is shown is what gets approved
        for path in files:
            try:
                self.texts[path] = user_modules.read_text(path)
            except (OSError, SyntaxError, UnicodeDecodeError):
                pass
        note = QLabel(
            f"<b>This project has {len(files)} module file(s) not approved on this PC.</b><br>"
            "They may come from someone else and would run with full access to your files as soon as they are "
            "loaded. Read the code, then approve it to load these modules (the project's own blocks need them), "
            f"or open the project without them.<br><span style='color:#78909c'>{folder}</span>")
        note.setWordWrap(True)
        self.list = QListWidget()
        self.list.addItems([os.path.relpath(p, folder) for p in files])
        self.code = QPlainTextEdit()
        self.code.setReadOnly(True)
        self.code.setLineWrapMode(QPlainTextEdit.NoWrap)
        self.code.setFont(QFontDatabase.systemFont(QFontDatabase.FixedFont))
        self.list.currentRowChanged.connect(self._show)
        split = QSplitter()
        split.addWidget(self.list)
        split.addWidget(self.code)
        split.setSizes([250, 650])
        buttons = QDialogButtonBox()
        self.approve_btn = QPushButton("Approve and load")
        without = QPushButton("Open without them")
        buttons.addButton(self.approve_btn, QDialogButtonBox.AcceptRole)
        buttons.addButton(without, QDialogButtonBox.RejectRole)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        without.setDefault(True)
        lay = QVBoxLayout(self)
        lay.addWidget(note)
        lay.addWidget(split, 1)
        lay.addWidget(buttons)
        self.list.setCurrentRow(0)

    def _show(self, row: int):
        if 0 <= row < len(self.files):
            text = self.texts.get(self.files[row])
            self.code.setPlainText(text if text is not None else "(could not read the file)")

    def approve(self):
        """Approve the code shown (a file changed since stays unapproved)."""
        user_modules.approve_texts(self.texts)
