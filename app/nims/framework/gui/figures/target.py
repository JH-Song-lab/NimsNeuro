"""Name / category / location of a figure file, shared by the quick export dialog and the Pro editor.

The file goes to <project>/figures/<category>/<name>.<ext>. A taken name is not asked about: the name
field turns red and the note says the number the file will get ("name (2).png"). "Other location…"
picks any folder instead. While the workspace is unsaved, resolve() saves it as a project first.
"""
from __future__ import annotations

import os

from PySide6.QtCore import Signal
from PySide6.QtWidgets import QComboBox, QFileDialog, QFormLayout, QHBoxLayout, QLabel, QLineEdit, QPushButton, QWidget

from nims.framework.graph.project import free_file_path, name_error

from ..dialogs.project_dialog import ERROR_STYLE
from . import locate

NO_CATEGORY = "(no category)"


class FigureTarget(QWidget):
    changed = Signal()

    def __init__(self, name: str, parent=None, form: QFormLayout | None = None):
        """With `form`, the rows go into that form (aligned with its other rows); else into this widget."""
        super().__init__(parent)
        self.ext = "png"
        self.custom_dir: str | None = None
        self.name = QLineEdit(name)
        self.other = QPushButton("Other location…")
        self.other.clicked.connect(self._browse)
        self.category = QComboBox()
        self.category.setEditable(True)
        self.category.addItem(NO_CATEGORY)
        self.category.addItems(locate.categories())
        self.category.setToolTip("Subfolder of the project's figures folder (type a new one to make it)")
        self.note = QLabel()
        self.note.setWordWrap(True)
        self.where = QLabel()
        self.where.setWordWrap(True)
        self.where.setStyleSheet("color:#607d8b;")
        row = QHBoxLayout()
        row.setContentsMargins(0, 0, 0, 0)
        row.addWidget(self.name, 1)
        row.addWidget(self.other)
        own = form is None
        form = form if form is not None else QFormLayout(self)
        if own:
            form.setContentsMargins(0, 0, 0, 0)
        else:
            self.hide()   # the rows live in the caller's form; this widget only holds them together
        form.addRow("Name", row)
        form.addRow("Category", self.category)
        form.addRow("", self.note)
        form.addRow("", self.where)
        self.name.textChanged.connect(self.update_view)
        self.category.currentTextChanged.connect(self.update_view)
        self.update_view()

    # path -----------------------------------------------------------------------------
    def category_name(self) -> str:
        t = self.category.currentText().strip()
        return "" if t in ("", NO_CATEGORY) else t

    def folder(self, make: bool = False) -> str | None:
        if self.custom_dir:
            return self.custom_dir
        return locate.figures_dir(self.category_name(), make=make)

    def problem(self) -> str:
        err = name_error(self.name.text().strip())
        if not err and self.category_name() and not self.custom_dir:
            err = name_error(self.category_name())
            err = f"Category: {err}" if err else ""
        return err

    def typed_path(self) -> str:
        d = self.folder()
        return os.path.join(d, f"{self.name.text().strip()}.{self.ext}") if d and not self.problem() else ""

    def final_path(self) -> str:
        p = self.typed_path()
        return free_file_path(p) if p else ""

    def set_ext(self, ext: str):
        self.ext = ext
        self.update_view()

    def update_view(self):
        err = self.problem()
        typed, final = self.typed_path(), self.final_path()
        msg = err or (f"“{os.path.basename(typed)}” already exists — it will be saved as “{os.path.basename(final)}”."
                      if typed and final != typed else "")
        self.note.setText(f"<span style='color:#c62828'>{msg}</span>" if msg else "")
        self.note.setVisible(bool(msg))
        self.name.setStyleSheet(ERROR_STYLE if msg else "")
        if err:
            where = ""
        elif final:
            where = f"Saves to {self._short(final)}"
        else:
            where = "The workspace is not saved yet: saving first creates its project folder (figures go there)."
        self.where.setText(where)
        self.where.setVisible(bool(where))
        self.changed.emit()

    @staticmethod
    def _short(path: str) -> str:
        """A path inside the project shown from the project folder (figures/Fig1/a.png)."""
        root = locate.figures_dir(make=False)
        if root:
            base = os.path.dirname(root)
            try:
                rel = os.path.relpath(path, base)
            except ValueError:
                return path
            if not rel.startswith(".."):
                return rel
        return path

    def resolve(self) -> str | None:
        """The file to write (numbered if taken), creating the folder (and the project) when needed."""
        if self.problem():
            return None
        if not self.custom_dir and locate.ensure_figures_dir(self.category_name()) is None:
            return None
        self.update_view()
        return self.final_path() or None

    def _browse(self):
        start = self.folder() or os.path.expanduser("~")
        d = QFileDialog.getExistingDirectory(self, "Save figures in", start)
        if d:
            self.custom_dir = os.path.normpath(d)
            self.category.setEnabled(False)
            self.update_view()
