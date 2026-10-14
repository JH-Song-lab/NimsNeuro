"""Result block settings: RAM or Save (+ file format and file name).

Save asks only for a file name: the file goes to the project's results folder (nims/graph/project.py).
"Other location…" still picks any path. A name that is already taken (a file there, or another Save
block's file) is not asked about: the field turns red and says the number the file will get ("name (2)").
While the workspace is not saved yet, pressing OK first creates the project folder (Save as).

The format list comes from the writer registry (nims/io/writers). The data type is only known
after a run, so every format is offered; the Save block reports a clear error at write time when
the format cannot hold the data (a hint is shown here when the upstream type is already known).
Inside a For-each frame the name is a template ({name}_filt → one file per recording).
"""
from __future__ import annotations

import os

from PySide6.QtWidgets import (QComboBox, QDialog, QDialogButtonBox, QFileDialog, QFormLayout, QHBoxLayout,
                               QLabel, QLineEdit, QPushButton, QRadioButton, QVBoxLayout)

from nims.graph import model as M
from nims.graph.nodes.foreach_node import has_placeholder
from nims.graph.project import free_file_path, name_error
from nims.io.writers import WRITERS, find_writer, load_writers

from .project_dialog import ERROR_STYLE

DEFAULT_FORMAT = "NIMS .npz"
FIRST = [DEFAULT_FORMAT, "NWB"]  # listed first: native lossless, then the standard exchange format


def _same(a: str, b: str) -> bool:
    return bool(a and b) and os.path.normcase(os.path.normpath(a)) == os.path.normcase(os.path.normpath(b))


class SinkDialog(QDialog):
    """RAM / Save settings of a sink block. values() -> (mode, path, title); format() -> writer name.

    results_dir      the project's results folder (None while the workspace is unsaved)
    ensure_project   called on OK while results_dir is None: saves the workspace, returns the results
                     folder (None = cancelled)
    taken            files of the other Save blocks (numbered like existing files)

    Accepting the dialog also stores the chosen format on the node (callers that only read
    values() still get it).
    """

    def __init__(self, node: M.SinkNode, results_dir: str | None, parent=None, ensure_project=None, taken=()):
        super().__init__(parent)
        load_writers()
        self.node = node
        self.results_dir = results_dir
        self.ensure_project = ensure_project
        self.taken = [p for p in taken if p and not _same(p, node.path)]
        self.custom_dir: str | None = None     # "Other location…" (None = results folder)
        self.setWindowTitle(f"{node.title} — output block")
        self.setMinimumWidth(540)
        lay = QVBoxLayout(self)
        form = QFormLayout()
        self.title_edit = QLineEdit(node.title)
        form.addRow("Block name", self.title_edit)
        self.rb_ram = QRadioButton("RAM — keep in memory only")
        self.rb_save = QRadioButton("Save — also write to a file (any format below; also converts files)")
        (self.rb_save if node.mode == M.SinkNode.SAVE else self.rb_ram).setChecked(True)
        form.addRow("Mode", self.rb_ram)
        form.addRow("", self.rb_save)
        self.format_combo = QComboBox()
        for name in sorted(WRITERS, key=lambda k: (FIRST.index(k) if k in FIRST else len(FIRST), k)):
            note = "  [recommended for sharing]" if name == "NWB" else ""
            self.format_combo.addItem(f"{name} — {WRITERS[name].description}{note}", name)
        current = getattr(node, "format", DEFAULT_FORMAT) or DEFAULT_FORMAT
        idx = self.format_combo.findData(current)
        self.format_combo.setCurrentIndex(max(0, idx))
        form.addRow("Format", self.format_combo)
        row = QHBoxLayout()
        self.name_edit = QLineEdit(self._initial_name(node))
        self.name_edit.setPlaceholderText("file name (no extension needed)")
        self.other = QPushButton("Other location…")
        self.other.clicked.connect(self._browse)
        row.addWidget(self.name_edit, 1)
        row.addWidget(self.other)
        form.addRow("File name", row)
        self.note = QLabel()
        self.note.setWordWrap(True)
        form.addRow("", self.note)
        self.where = QLabel()
        self.where.setWordWrap(True)
        self.where.setStyleSheet("color:#607d8b;")
        form.addRow("", self.where)
        self.hint = QLabel()
        self.hint.setWordWrap(True)
        form.addRow("", self.hint)
        lay.addLayout(form)
        self.rb_ram.toggled.connect(self._update)
        self.name_edit.textChanged.connect(self._update)
        self.format_combo.currentIndexChanged.connect(self._update)
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        self.ok = buttons.button(QDialogButtonBox.Ok)
        buttons.accepted.connect(self._accept)
        buttons.rejected.connect(self.reject)
        lay.addWidget(buttons)
        self._update()

    # name <-> path ---------------------------------------------------------------
    def _initial_name(self, node: M.SinkNode) -> str:
        path = node.path
        if not path:
            return node.title if node.title not in ("", "Save", "RAM") else "result"
        if has_placeholder(path) and "{folder}" in path:
            return path                       # a For-each template next to the recordings: keep as typed
        folder, base = os.path.split(path)
        if folder and not (self.results_dir and _same(folder, self.results_dir)):
            self.custom_dir = folder
        return os.path.splitext(base)[0]

    def _spec(self):
        return find_writer(self.format())

    def _template(self) -> bool:
        return has_placeholder(self.name_edit.text())

    def typed_path(self) -> str:
        """The path the typed name stands for, before numbering ("" when it is not known yet)."""
        text = self.name_edit.text().strip()
        if not text:
            return ""
        if os.path.isabs(text) or text.startswith("{folder}"):
            path = text
        else:
            folder = self.custom_dir or self.results_dir
            if folder is None:
                return ""
            path = os.path.join(folder, text)
        spec = self._spec()
        return spec.with_extension(path) if spec else path

    def final_path(self) -> str:
        """typed_path() numbered when a file (or another Save block) already has that name."""
        path = self.typed_path()
        if not path or self._template() or _same(path, self.node.path):
            return path
        return free_file_path(path, self.taken)

    def _name_problem(self) -> str:
        text = self.name_edit.text().strip()
        if self._template() or os.path.isabs(text):
            return "" if text else "Enter a file name."
        return name_error(text)

    # display ---------------------------------------------------------------------
    def _upstream_type(self):
        g = getattr(self.node, "graph", None)
        try:
            return g.upstream_type(self.node, "in") if g is not None else None
        except Exception:  # the hint is optional
            return None

    def _update(self):
        save = self.rb_save.isChecked()
        for w in (self.name_edit, self.format_combo, self.other):
            w.setEnabled(save)
        err = self._name_problem() if save else ""
        msg, where = err, ""
        if save and not err:
            typed, final = self.typed_path(), self.final_path()
            if typed and final != typed:
                msg = (f"“{os.path.basename(typed)}” already exists here — it will be saved as "
                       f"“{os.path.basename(final)}”.")
            if final:
                where = f"Saves to {final}"
            elif self.results_dir is None:
                where = ("The workspace is not saved yet: OK first saves it as a project folder; "
                         "the file then goes to its results folder.")
        self.note.setText(f"<span style='color:#c62828'>{msg}</span>" if msg else "")
        self.note.setVisible(bool(msg))
        self.name_edit.setStyleSheet(ERROR_STYLE if msg else "")
        self.where.setText(where)
        self.where.setVisible(bool(where))
        self.ok.setEnabled(not err)
        spec = self._spec()
        text = f"Accepts: {spec.type_labels()}." if spec else ""
        t = self._upstream_type()
        if spec and t is not None and spec.accepts(t) is False and t.__name__ != "DataObject":
            text += f"  The connected input gives {getattr(t, 'label', t.__name__)} data, which this format cannot hold."
        if self._template():  # a Save block inside a For-each frame: one file per recording
            text += ("\nOne file per recording: {name} = file name without extension, {folder} = its folder, "
                     "{index} = 1, 2, 3 …, {file}, {ext}.")
        self.hint.setText(text if save else "")

    def _browse(self):
        spec = self._spec()
        ext = spec.extension if spec else "npz"
        start = self.final_path() or os.path.join(self.results_dir or os.getcwd(),
                                                  f"{self.name_edit.text().strip() or 'result'}.{ext}")
        filters = [spec.file_filter()] if spec else []
        path, _ = QFileDialog.getSaveFileName(self, "Save result as", start, ";;".join(filters + ["All files (*.*)"]),
                                              options=QFileDialog.DontConfirmOverwrite)
        if not path:
            return
        folder, base = os.path.split(path)
        self.custom_dir = None if self.results_dir and _same(folder, self.results_dir) else folder
        self.name_edit.setText(os.path.splitext(base)[0])
        if self.title_edit.text() in ("", "Save", "RAM"):
            self.title_edit.setText(os.path.splitext(base)[0])

    def _accept(self):
        if self.rb_save.isChecked():
            if self._name_problem():
                return
            if not self.typed_path() and self.ensure_project is not None:
                results = self.ensure_project()      # unsaved workspace: create the project first
                if not results:
                    return
                self.results_dir = results
                self._update()
            if not self.typed_path():
                return
        self._path = self.final_path() if self.rb_save.isChecked() else self.node.path
        if self.format() != getattr(self.node, "format", DEFAULT_FORMAT) and self.node.state == M.DONE:
            self.node.set_state(M.STALE)  # the file must be rewritten in the new format
        self.node.format = self.format()
        self.accept()

    # results -----------------------------------------------------------------------
    def values(self) -> tuple[str, str, str]:
        mode = M.SinkNode.SAVE if self.rb_save.isChecked() else M.SinkNode.RAM
        path = getattr(self, "_path", None)
        if path is None:
            path = self.final_path() if mode == M.SinkNode.SAVE else self.node.path
        title = self.title_edit.text().strip()
        if mode == M.SinkNode.SAVE and title in ("", "Save", "RAM") and path:
            title = os.path.splitext(os.path.basename(path))[0]   # name the block after its file
        return mode, path, title

    def format(self) -> str:
        return self.format_combo.currentData() or DEFAULT_FORMAT
