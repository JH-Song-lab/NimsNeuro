"""Save a workspace as a new project folder; open a project folder or a .nimsws.

    ProjectSaveDialog(parent, name)   location + project name; shows the folder that will be made.
                                      A taken name is not asked about: the field turns red and says the
                                      project will be numbered ("name (2)").
    open_workspace_dialog(parent)     file dialog that accepts a project folder (select it, press Open)
                                      as well as a .nimsws file; double-clicking a folder still enters it.
The last location is remembered (QSettings), so the next project goes next to the previous one.
"""
from __future__ import annotations

import os

from PySide6.QtCore import QSettings
from PySide6.QtWidgets import (QDialog, QDialogButtonBox, QFileDialog, QFormLayout, QHBoxLayout, QLabel, QLineEdit,
                               QPushButton, QVBoxLayout)

from nims.graph.project import find_workspace, free_folder_name, name_error
from nims.graph.serialize import WS_EXT

ERROR_STYLE = "QLineEdit { border: 1px solid #c62828; }"
_KEY = "project/last_parent"


def _settings() -> QSettings:
    return QSettings("NIMS Neuro", "NIMS Neuro")


def last_parent() -> str:
    d = _settings().value(_KEY, "", type=str)
    if d and os.path.isdir(d):
        return d
    docs = os.path.join(os.path.expanduser("~"), "Documents")
    return docs if os.path.isdir(docs) else os.path.expanduser("~")


def remember_parent(folder: str):
    _settings().setValue(_KEY, folder)


class ProjectSaveDialog(QDialog):
    """values() -> (parent folder, project name as it will be created)."""

    def __init__(self, parent=None, name: str = "", location: str | None = None):
        super().__init__(parent)
        self.setWindowTitle("Save workspace as a project")
        self.setMinimumWidth(560)
        self.location = QLineEdit(location or last_parent())
        browse = QPushButton("Browse…")
        browse.clicked.connect(self._browse)
        loc_row = QHBoxLayout()
        loc_row.addWidget(self.location, 1)
        loc_row.addWidget(browse)
        self.name = QLineEdit(name or "workspace")
        self.name.selectAll()
        self.note = QLabel()
        self.note.setWordWrap(True)
        self.creates = QLabel()
        self.creates.setWordWrap(True)
        self.creates.setStyleSheet("color:#607d8b;")
        form = QFormLayout()
        form.addRow("Location", loc_row)
        form.addRow("Project name", self.name)
        form.addRow("", self.note)
        form.addRow("", self.creates)
        self.buttons = QDialogButtonBox(QDialogButtonBox.Save | QDialogButtonBox.Cancel)
        self.buttons.accepted.connect(self._accept)
        self.buttons.rejected.connect(self.reject)
        lay = QVBoxLayout(self)
        lay.addLayout(form)
        lay.addWidget(self.buttons)
        self.name.textChanged.connect(self._update)
        self.location.textChanged.connect(self._update)
        self._update()

    def _browse(self):
        d = QFileDialog.getExistingDirectory(self, "Where to create the project folder", self.location.text())
        if d:
            self.location.setText(os.path.normpath(d))

    def final_name(self) -> str:
        name = self.name.text().strip()
        parent = self.location.text().strip()
        return free_folder_name(parent, name) if name and os.path.isdir(parent) else name

    def _update(self):
        name, parent = self.name.text().strip(), self.location.text().strip()
        err = name_error(name)
        if not err and not os.path.isdir(parent):
            err = "This location does not exist."
        final = self.final_name() if not err else name
        if err:
            msg = err
        elif final != name:
            msg = f"A folder named “{name}” already exists here — the project will be saved as “{final}”."
        else:
            msg = ""
        self.note.setText(f"<span style='color:#c62828'>{msg}</span>" if msg else "")
        self.note.setVisible(bool(msg))
        self.name.setStyleSheet(ERROR_STYLE if msg else "")
        folder = os.path.join(parent, final)
        self.creates.setText("" if err else
                             f"Creates {folder}{os.sep}\n  {final}{WS_EXT}   results{os.sep}   figures{os.sep}   probes{os.sep}")
        self.buttons.button(QDialogButtonBox.Save).setEnabled(not err)

    def _accept(self):
        self._update()
        if self.buttons.button(QDialogButtonBox.Save).isEnabled():
            remember_parent(self.location.text().strip())
            self.accept()

    def values(self) -> tuple[str, str]:
        return self.location.text().strip(), self.name.text().strip()


class WorkspaceOpenDialog(QFileDialog):
    """Open a .nimsws, or a project folder: select the folder and press Open (double-click enters it)."""

    def __init__(self, parent=None, start: str = ""):
        super().__init__(parent, "Open workspace — a project folder or a .nimsws file", start or last_parent(),
                         f"NIMS workspace (*{WS_EXT})")
        self.setOption(QFileDialog.DontUseNativeDialog, True)   # the native one cannot accept folders
        self.setFileMode(QFileDialog.ExistingFile)
        self.setAcceptMode(QFileDialog.AcceptOpen)
        self.workspace: str | None = None

    def accept(self):
        files = [os.path.normpath(f) for f in self.selectedFiles()]
        if files and os.path.isdir(files[0]):
            ws = find_workspace(files[0])
            if ws is not None:          # a project folder: open its workspace
                self.workspace = ws
                QDialog.accept(self)
                return
        super().accept()                # a file, or a plain folder: enter it
        if self.result() == QDialog.Accepted and files:
            self.workspace = find_workspace(os.path.normpath(self.selectedFiles()[0]))


def open_workspace_dialog(parent=None) -> str | None:
    dlg = WorkspaceOpenDialog(parent)
    if not dlg.exec() or not dlg.workspace:
        return None
    remember_parent(os.path.dirname(os.path.dirname(dlg.workspace)))
    return dlg.workspace
