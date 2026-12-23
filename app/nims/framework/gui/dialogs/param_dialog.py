"""Parameter dialog generated from a processor's Params dataclass.

Rows of conditional parameters (param(show=...)) appear / disappear while the dialog is being edited.
Picked parameters (param(pick=...)) that need the data (channels, labels) are shown read-only: they are
chosen in the block's editor window; file paths get a Browse… button.
"""
from __future__ import annotations

import dataclasses

from PySide6.QtWidgets import QDialog, QDialogButtonBox, QFormLayout, QLabel, QLineEdit, QVBoxLayout, QWidget

from nims.framework.core import block_defaults
from nims.framework.core import params as P
from nims.framework.graph import model as M

from ..widgets.default_button import DefaultButton
from ..widgets.param_editors import make_editor, on_editor_change, read_editor, set_editor


class ParamDialog(QDialog):
    """Form generated from a processor's Params dataclass."""

    def __init__(self, node: M.ProcessorNode, parent=None):
        super().__init__(parent)
        self.node = node
        self.params = node.params     # with the hidden settings of a loaded default
        spec = node.spec
        self.setWindowTitle(f"{node.title} — parameters")
        self.setMinimumWidth(360)
        lay = QVBoxLayout(self)

        self.title_edit = QLineEdit(node.title)
        head = QFormLayout()
        head.addRow("Block name", self.title_edit)
        lay.addLayout(head)
        if spec and spec.doc:
            doc = QLabel(spec.doc)
            doc.setWordWrap(True)
            doc.setStyleSheet("color: #607d8b;")
            lay.addWidget(doc)
        if spec:
            ports = QLabel(f"in: {', '.join(f'{k} ({v.__name__})' for k, v in spec.inputs.items()) or '-'}   →   "
                           f"out: {', '.join(f'{k} ({v.__name__})' for k, v in node.outputs().items()) or '-'}")
            ports.setStyleSheet("color: #90a4ae; font-size: 8pt;")
            lay.addWidget(ports)

        form = QFormLayout()
        self.form = form
        self.ports = P.connected_ports(node)
        self.fields = [f for f in P.describe(type(node.params)) if not f.hidden] if node.params is not None else []
        self.editors: dict[str, QWidget] = {}
        for f in self.fields:
            w = self._editor(f, getattr(node.params, f.name))
            self.editors[f.name] = w
            label = QLabel(f.label)
            if f.help:
                label.setToolTip(f.help)
            form.addRow(label, w)
            on_editor_change(w, self._update_rows, self._update_rows)
        if any(f.pick is not None and f.pick.kind in ("one", "many", "times") for f in self.fields):
            hint = QLabel("Values marked ▾ are chosen from the data in the block's editor window "
                          "(double-click the block).")
            hint.setWordWrap(True)
            hint.setStyleSheet("color: #90a4ae; font-size: 8pt;")
            form.addRow(hint)
        if not self.fields:
            form.addRow(QLabel("This block is edited in its editor window (double-click the block)."
                               if spec and spec.window else "This block has no parameters."))
        lay.addLayout(form)

        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        self.default_button = None
        self.message = QLabel()
        self.message.setWordWrap(True)
        self.message.setVisible(False)
        lay.addWidget(self.message)
        if block_defaults.has_settings(node.params):
            self.default_button = DefaultButton(node.processor, self.result_params, self._load, self._say)
            buttons.addButton(self.default_button, QDialogButtonBox.ResetRole)
        lay.addWidget(buttons)
        self._update_rows()

    def _tentative(self):
        """The params as currently typed (fields that do not parse keep their value)."""
        values = {}
        for f in self.fields:
            try:
                values[f.name] = self._read(f)
            except (TypeError, ValueError):
                pass
        return dataclasses.replace(self.params, **values) if self.params is not None else None

    def _update_rows(self):
        """Show only the rows that apply to the values being edited."""
        params = self._tentative()
        for f in self.fields:
            self.form.setRowVisible(self.editors[f.name], f.shown(params, self.ports))

    def row_visible(self, name: str) -> bool:
        return self.editors[name].isVisibleTo(self)

    def _editor(self, f: P.ParamField, value):
        return make_editor(f, value)

    def _read(self, f: P.ParamField):
        return read_editor(f, self.editors[f.name])

    def _load(self, params):
        """Show a default (the block gets it with OK)."""
        self.params = params
        for f in self.fields:
            set_editor(self.editors[f.name], getattr(params, f.name))
        self._update_rows()

    def _say(self, text: str, error: bool):
        self.message.setText(text)
        self.message.setStyleSheet(f"color: {'#e53935' if error else '#607d8b'};")
        self.message.setVisible(True)

    def result_params(self):
        """New params instance (raises ValueError on invalid input)."""
        values = {f.name: self._read(f) for f in self.fields}
        return dataclasses.replace(self.params, **values) if self.params is not None else None
