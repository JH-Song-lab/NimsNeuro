"""Result block settings: RAM or Save (+ file format and path).

The format list comes from the writer registry (nims/io/writers). The data type is only known
after a run, so every format is offered; the Save block reports a clear error at write time when
the format cannot hold the data (a hint is shown here when the upstream type is already known).
"""
from __future__ import annotations

import os

from PySide6.QtWidgets import (QComboBox, QDialog, QDialogButtonBox, QFileDialog, QFormLayout, QHBoxLayout,
                               QLabel, QLineEdit, QPushButton, QRadioButton, QVBoxLayout)

from nims.graph import model as M
from nims.io.writers import WRITERS, find_writer, load_writers

DEFAULT_FORMAT = "NIMS .npz"
FIRST = [DEFAULT_FORMAT, "NWB"]  # listed first: native lossless, then the standard exchange format


class SinkDialog(QDialog):
    """RAM / Save settings of a sink block. values() -> (mode, path, title); format() -> writer name.

    Accepting the dialog also stores the chosen format on the node (callers that only read
    values() still get it).
    """

    def __init__(self, node: M.SinkNode, base_dir: str, parent=None):
        super().__init__(parent)
        load_writers()
        self.node = node
        self.base_dir = base_dir
        self.setWindowTitle(f"{node.title} — output block")
        self.setMinimumWidth(500)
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
        self.path_edit = QLineEdit(node.path)
        browse = QPushButton("Browse…")
        browse.clicked.connect(self._browse)
        row.addWidget(self.path_edit)
        row.addWidget(browse)
        form.addRow("File", row)
        self.hint = QLabel()
        self.hint.setWordWrap(True)
        form.addRow("", self.hint)
        lay.addLayout(form)
        self.rb_ram.toggled.connect(self._update)
        self.path_edit.textChanged.connect(self._update)
        self.format_combo.currentIndexChanged.connect(self._format_changed)
        self._update()
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self._accept)
        buttons.rejected.connect(self.reject)
        lay.addWidget(buttons)

    # helpers -------------------------------------------------------------------
    def _spec(self):
        return find_writer(self.format())

    def _upstream_type(self):
        g = getattr(self.node, "graph", None)
        try:
            return g.upstream_type(self.node, "in") if g is not None else None
        except Exception:  # the hint is optional
            return None

    def _update(self):
        save = self.rb_save.isChecked()
        self.path_edit.setEnabled(save)
        self.format_combo.setEnabled(save)
        spec = self._spec()
        text = f"Accepts: {spec.type_labels()}." if spec else ""
        t = self._upstream_type()
        if spec and t is not None and spec.accepts(t) is False and t.__name__ != "DataObject":
            text += f"  The connected input gives {getattr(t, 'label', t.__name__)} data, which this format cannot hold."
        if "{" in self.path_edit.text():  # a Save block inside a For-each frame: one file per recording
            text += ("\nOne file per recording: {name} = file name without extension, {folder} = its folder, "
                     "{index} = 1, 2, 3 …, {file}, {ext}. A relative name is written next to the recording.")
        self.hint.setText(text if save else "")

    def _format_changed(self):
        spec = self._spec()
        path = self.path_edit.text().strip()
        if spec and path:
            self.path_edit.setText(spec.with_extension(path))
        self._update()

    def _browse(self):
        spec = self._spec()
        ext = spec.extension if spec else "npz"
        start = self.path_edit.text() or os.path.join(self.base_dir, f"{self.title_edit.text() or 'result'}.{ext}")
        filters = [spec.file_filter()] if spec else []
        path, _ = QFileDialog.getSaveFileName(self, "Save result as", start, ";;".join(filters + ["All files (*.*)"]))
        if path:
            self.path_edit.setText(spec.with_extension(path) if spec else path)
            if self.title_edit.text() in ("", "Save", "RAM"):
                self.title_edit.setText(os.path.splitext(os.path.basename(path))[0])

    def _accept(self):
        if self.rb_save.isChecked() and not self.path_edit.text().strip():
            self._browse()
            if not self.path_edit.text().strip():
                return
        spec = self._spec()
        if self.rb_save.isChecked() and spec:
            self.path_edit.setText(spec.with_extension(self.path_edit.text().strip()))
        if self.format() != getattr(self.node, "format", DEFAULT_FORMAT) and self.node.state == M.DONE:
            self.node.set_state(M.STALE)  # the file must be rewritten in the new format
        self.node.format = self.format()
        self.accept()

    # results -----------------------------------------------------------------------
    def values(self) -> tuple[str, str, str]:
        mode = M.SinkNode.SAVE if self.rb_save.isChecked() else M.SinkNode.RAM
        return mode, self.path_edit.text().strip(), self.title_edit.text().strip()

    def format(self) -> str:
        return self.format_combo.currentData() or DEFAULT_FORMAT
