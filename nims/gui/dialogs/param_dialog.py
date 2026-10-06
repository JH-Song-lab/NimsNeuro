"""Parameter dialog generated from a processor's Params dataclass."""
from __future__ import annotations

import dataclasses

from PySide6.QtWidgets import QDialog, QDialogButtonBox, QFormLayout, QLabel, QLineEdit, QVBoxLayout, QWidget

from nims.core import params as P
from nims.graph import model as M

from ..widgets.param_editors import make_editor, read_editor, set_editor


class ParamDialog(QDialog):
    """Form generated from a processor's Params dataclass."""

    def __init__(self, node: M.ProcessorNode, parent=None):
        super().__init__(parent)
        self.node = node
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
        self.fields = [f for f in P.describe(type(node.params)) if not f.hidden] if node.params is not None else []
        self.editors: dict[str, QWidget] = {}
        for f in self.fields:
            w = self._editor(f, getattr(node.params, f.name))
            self.editors[f.name] = w
            label = QLabel(f.label)
            if f.help:
                label.setToolTip(f.help)
            form.addRow(label, w)
        if not self.fields:
            form.addRow(QLabel("This block is edited in its editor window (double-click the block)."
                               if spec and spec.window else "This block has no parameters."))
        lay.addLayout(form)

        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel | QDialogButtonBox.RestoreDefaults)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        buttons.button(QDialogButtonBox.RestoreDefaults).clicked.connect(self._defaults)
        lay.addWidget(buttons)

    def _editor(self, f: P.ParamField, value):
        return make_editor(f, value)

    def _read(self, f: P.ParamField):
        return read_editor(f, self.editors[f.name])

    def _defaults(self):
        for f in self.fields:
            set_editor(self.editors[f.name], f.default)

    def result_params(self):
        """New params instance (raises ValueError on invalid input)."""
        values = {f.name: self._read(f) for f in self.fields}
        return dataclasses.replace(self.node.params, **values) if self.node.params is not None else None
