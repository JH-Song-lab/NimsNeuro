"""Per-recording file name of a Save block inside a For-each frame, as choices (part of the Save dialog,
nims/framework/gui/dialogs/sink_dialog.py; the names themselves: nims/framework/graph/per_file_names.py):

    Each file     [recording name] [_filtered        ]
    Saved in      [Project results folder ▾] [Choose…]
                  [ ] A folder for each recording
                  rec01 → D:/proj/results/rec01_filtered.nwb   (and 39 more)

Nothing is typed but the ending. `changed` fires on every edit.
"""
from __future__ import annotations

import os

from PySide6.QtCore import Signal
from PySide6.QtWidgets import (QCheckBox, QComboBox, QFileDialog, QFormLayout, QHBoxLayout, QLabel, QLineEdit,
                               QPushButton, QWidget)

from nims.framework.graph import per_file_names as P
from nims.framework.graph.nodes.foreach_node import display_names, file_value
from nims.framework.graph.project import name_error

WHERE = [(P.RESULTS, "Project results folder"), (P.NEXT_TO, "Next to each recording"),
         (P.FOLDER, "Another folder")]
SHOWN_EXAMPLES = 2


class PerFileNameBox(QWidget):
    changed = Signal()

    def __init__(self, results_dir: str | None, files: list[str], value: P.PerFileName | None = None, parent=None,
                 sweep_values: list | None = None):
        super().__init__(parent)
        self.results_dir = results_dir
        self.files = list(files)
        self.sweep_values = list(sweep_values or [])   # the frame's parameter sweep: one file per value too
        value = value or P.PerFileName()
        self.folder = value.folder
        form = QFormLayout(self)
        form.setContentsMargins(0, 0, 0, 0)
        name_row = QHBoxLayout()
        self.first = QLabel(self._first_name())
        self.first.setStyleSheet("color:#00695c; font-weight:bold;")
        self.first.setToolTip("Each recording's own name (without its extension)")
        self.ending = QLineEdit(value.ending)
        self.ending.setPlaceholderText("_filtered")
        self.ending.setToolTip("Added after the recording's name (with a folder per recording: the file's name)")
        name_row.addWidget(self.first)
        name_row.addWidget(self.ending, 1)
        self.name_label = QLabel("Each file")
        form.addRow(self.name_label, name_row)
        where_row = QHBoxLayout()
        self.where = QComboBox()
        for key, text in WHERE:
            self.where.addItem(text, key)
        self.where.setCurrentIndex(max(0, self.where.findData(value.where)))
        self.choose = QPushButton("Choose…")
        self.choose.clicked.connect(self._choose)
        self.folder_label = QLabel()
        self.folder_label.setStyleSheet("color:#607d8b;")
        where_row.addWidget(self.where)
        where_row.addWidget(self.choose)
        where_row.addWidget(self.folder_label, 1)
        form.addRow("Saved in", where_row)
        self.own_folder = QCheckBox("A folder for each recording")
        self.own_folder.setToolTip("…/rec01/filtered.nwb instead of …/rec01_filtered.nwb (several results of one "
                                   "recording stay together)")
        self.own_folder.setChecked(value.own_folder)
        form.addRow("", self.own_folder)
        self.ending.textChanged.connect(self._changed)
        self.where.currentIndexChanged.connect(self._changed)
        self.own_folder.toggled.connect(self._changed)
        self._changed()

    def _first_name(self) -> str:
        return display_names(self.files[:1])[0] if self.files else "recording"

    # value ---------------------------------------------------------------------------------------
    def value(self) -> P.PerFileName:
        return P.PerFileName(where=self.where.currentData(), folder=self.folder, ending=self.ending.text(),
                             own_folder=self.own_folder.isChecked())

    def template(self) -> str:
        """The path template ("" while the folder is not known: no results folder yet, or none chosen)."""
        return P.build(self.value(), self.results_dir)

    def needs_project(self) -> bool:
        return self.where.currentData() == P.RESULTS and not self.results_dir

    def problem(self) -> str:
        v = self.value()
        if v.where == P.FOLDER and not self.folder:
            return "Choose the folder."
        part = P.file_part(v.ending) if v.own_folder else self._first_name().replace("/", "_") + v.ending.strip()
        err = name_error(part)
        if err:
            return err
        if v.where == P.NEXT_TO and not v.own_folder and not v.ending.strip():
            return "Add an ending, so a saved file is never named exactly like its recording."
        return ""

    def examples(self, extension: str) -> str:
        """Where the first files go, as text."""
        if not self.files:
            return "One file per recording (the frame has no files yet)."
        v = self.value()
        lines = []
        for name, path in zip(display_names(self.files[:SHOWN_EXAMPLES]), self.files[:SHOWN_EXAMPLES]):
            ex = P.example(v, path, self.results_dir, extension)
            if ex and self.sweep_values:   # "_{value}" is added before the extension: one file per value
                root, ext = os.path.splitext(ex)
                ex = f"{root}_{file_value(self.sweep_values[0])}{ext}"
            if ex:
                lines.append(f"{name} → {ex}")
        if not lines:
            return ""
        more = len(self.files) - SHOWN_EXAMPLES
        text = "\n".join(lines) + (f"\n… and {more} more" if more > 0 else "")
        if self.sweep_values:
            shown = ", ".join("_" + file_value(x) for x in self.sweep_values[:4])
            text += f"\n(parameter sweep: one file per value — {shown}{' …' if len(self.sweep_values) > 4 else ''})"
        return text

    # widgets ----------------------------------------------------------------------------------------
    def _choose(self):
        start = self.folder or self.results_dir or (os.path.dirname(self.files[0]) if self.files else "")
        folder = QFileDialog.getExistingDirectory(self, "Save each recording's file in", start)
        if folder:
            self.folder = os.path.normpath(folder)
            self.where.setCurrentIndex(self.where.findData(P.FOLDER))
            self._changed()

    def _changed(self, *_):
        folder = self.where.currentData() == P.FOLDER
        self.choose.setVisible(folder)
        self.folder_label.setVisible(folder)
        self.folder_label.setText(self.folder or "(not chosen)")
        self.name_label.setText("File name" if self.own_folder.isChecked() else "Each file")
        self.first.setVisible(not self.own_folder.isChecked())
        self.changed.emit()
