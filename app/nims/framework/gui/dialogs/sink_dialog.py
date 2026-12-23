"""Result block settings: RAM or Save (+ file format and file name).

Save asks only for a file name: the file goes to the project's results folder (nims/framework/graph/project.py).
"Other location…" still picks any path. A name that is already taken (a file there, or another Save
block's file) is not asked about: the field turns red and says the number the file will get ("name (2)").
While the workspace is not saved yet, pressing OK first creates the project folder (Save as).

The format list comes from the writer registry (nims/framework/io/writer_registry). The data type is only known
after a run, so every format is offered; the Save block reports a clear error at write time when
the format cannot hold the data (a hint is shown here when the upstream type is already known).
Inside a For-each frame (`loop_files` given) the Save block writes one file per recording: instead of a file name
the dialog asks for the ending after each recording's name and where the files go (the project's results folder,
next to each recording, another folder; optionally a folder per recording) and shows where the first files will be
written (nims/framework/gui/dialogs/per_file_name.py). A template written some other way (e.g. with {index}) stays editable as
text.
"""
from __future__ import annotations

import os

from PySide6.QtWidgets import (QCheckBox, QComboBox, QDialog, QDialogButtonBox, QFileDialog, QFormLayout, QHBoxLayout,
                               QLabel, QLineEdit, QMessageBox, QPushButton, QRadioButton, QVBoxLayout, QWidget)

from nims.framework.graph import model as M
from nims.framework.graph import per_file_names as P
from nims.framework.graph.nodes.foreach_node import has_placeholder
from nims.framework.graph.project import free_file_path, name_error
from nims.framework.io.writer_registry import WRITERS, find_writer, load_writers

from .per_file_name import PerFileNameBox
from .project_dialog import ERROR_STYLE

DEFAULT_FORMAT = "NIMS .npz"
FIRST = [DEFAULT_FORMAT, "NWB"]  # listed first: native lossless, then the standard exchange format


def _same(a: str, b: str) -> bool:
    return bool(a and b) and os.path.normcase(os.path.normpath(a)) == os.path.normcase(os.path.normpath(b))


def disk_mode_notice(parent) -> None:
    """When Keep on disk is turned on: the first time a word on where the files go; whenever the cache folder is on
    a network drive or in a synced folder, a warning naming it."""
    from nims.framework.graph import disk_cache
    from nims.framework.gui.settings import app_settings
    where = disk_cache.root()
    problem = disk_cache.location_warning(where)
    first = not app_settings().value("cache/disk_notice_seen", False, type=bool)
    if not (first or problem):
        return
    text = (f"Results kept on disk are written to:\n{where}\n\n"
            "Use a local disk (SSD or hard disk), not a network drive (NAS) or a synced folder (OneDrive, Dropbox, "
            "Google Drive): writing gigabytes there is slow and fills the sync.\n\n"
            "The result is written again whenever a setting above this block changes, which wears an SSD when done "
            "very often. The files are deleted when the app closes; keep results with a Save block.")
    if problem:
        text = f"⚠ {problem}\n\n" + text
    QMessageBox.warning(parent, "Keep on disk", text) if problem else QMessageBox.information(parent, "Keep on disk",
                                                                                              text)
    app_settings().setValue("cache/disk_notice_seen", True)


class SinkDialog(QDialog):
    """RAM / Save settings of a sink block. values() -> (mode, path, title); format() -> writer name.

    results_dir      the project's results folder (None while the workspace is unsaved)
    ensure_project   called on OK while results_dir is None: saves the workspace, returns the results
                     folder (None = cancelled)
    taken            files of the other Save blocks (numbered like existing files)
    loop_files       the For-each frame's recordings when the block is inside one (None: it is not)
    sweep_values     the frame's parameter sweep values (each gets its own file: "_{value}" is added)

    Accepting the dialog also stores the chosen format on the node (callers that only read
    values() still get it).
    """

    def __init__(self, node: M.SinkNode, results_dir: str | None, parent=None, ensure_project=None, taken=(),
                 loop_files: list[str] | None = None, sweep_values: list | None = None):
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
        self.rb_ram = QRadioButton("RAM — keep the result while the app runs (no file)")
        self.rb_save = QRadioButton("Save — also write to a file (any format below; also converts files)")
        (self.rb_save if node.mode == M.SinkNode.SAVE else self.rb_ram).setChecked(True)
        form.addRow("Mode", self.rb_ram)
        self.disk_box = QCheckBox("Keep on disk — for results too large for memory")
        self.disk_box.setChecked(bool(getattr(node, "disk", False)))
        self.disk_box.setToolTip("The result is written to the project's cache folder and read from there, so it "
                                 "takes almost no memory. It is written again whenever something above it "
                                 "changes, and deleted when the app closes (keep results with Save).")
        self.disk_box.toggled.connect(self._disk_toggled)
        form.addRow("", self.disk_box)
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
        self.name_row = QWidget()
        self.name_row.setLayout(row)
        row.setContentsMargins(0, 0, 0, 0)
        form.addRow("File name", self.name_row)
        # inside a For-each frame: one file per recording, from choices (a template of another form stays text)
        self.per_file = None
        if loop_files is not None:
            chosen = P.parse(node.path, results_dir) if node.path else P.PerFileName()
            if chosen is not None:
                self.per_file = PerFileNameBox(results_dir, loop_files, chosen, sweep_values=sweep_values)
                self.per_file.changed.connect(self._update)
                form.addRow(self.per_file)
                self.name_row.setVisible(False)
                form.labelForField(self.name_row).setVisible(False)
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
        return self.per_file is not None or has_placeholder(self.name_edit.text())

    def typed_path(self) -> str:
        """The path the typed name stands for, before numbering ("" when it is not known yet)."""
        if self.per_file is not None:
            t = self.per_file.template()
            spec = self._spec()
            return spec.with_extension(t) if t and spec else t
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
        if self.per_file is not None:
            err = self.per_file.problem()
            t = self.typed_path()
            if not err and t and any(_same(t, other) for other in self.taken):
                err = "Another Save block already writes these files — choose another ending."
            return err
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

    def _disk_toggled(self, on: bool):
        if on:
            disk_mode_notice(self)

    def disk(self) -> bool:
        """Keep on disk (RAM mode only)."""
        return self.rb_ram.isChecked() and self.disk_box.isChecked()

    def _update(self):
        save = self.rb_save.isChecked()
        self.disk_box.setEnabled(not save)
        for w in (self.name_edit, self.format_combo, self.other) + ((self.per_file,) if self.per_file else ()):
            w.setEnabled(save)
        err = self._name_problem() if save else ""
        msg, where = err, ""
        if save and not err:
            typed, final = self.typed_path(), self.final_path()
            if typed and final != typed:
                msg = (f"“{os.path.basename(typed)}” already exists here — it will be saved as "
                       f"“{os.path.basename(final)}”.")
            if self.per_file is not None:
                spec = self._spec()
                where = self.per_file.examples(spec.extension if spec else "")
                if self.per_file.needs_project():
                    where = ("The workspace is not saved yet: OK first saves it as a project folder; the files "
                             "then go to its results folder.")
            elif final:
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
        if self._template() and self.per_file is None:  # a template typed as text: one file per recording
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
                if self.per_file is not None:
                    self.per_file.results_dir = results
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
        if self.per_file is not None and mode == M.SinkNode.SAVE and title in ("", "Save", "RAM"):
            return mode, path, P.file_part(self.per_file.value().ending)
        if mode == M.SinkNode.SAVE and title in ("", "Save", "RAM") and path:
            title = os.path.splitext(os.path.basename(path))[0]   # name the block after its file
        return mode, path, title

    def format(self) -> str:
        return self.format_combo.currentData() or DEFAULT_FORMAT
