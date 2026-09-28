"""Parameter dialog generated from a processor's Params dataclass."""
from __future__ import annotations

import dataclasses

from PySide6.QtWidgets import (QCheckBox, QComboBox, QDialog, QDialogButtonBox, QDoubleSpinBox, QFormLayout,
                               QLabel, QLineEdit, QSpinBox, QVBoxLayout, QWidget)

from nims.core import params as P
from nims.graph import model as M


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
                           f"out: {', '.join(f'{k} ({v.__name__})' for k, v in spec.outputs.items()) or '-'}")
            ports.setStyleSheet("color: #90a4ae; font-size: 8pt;")
            lay.addWidget(ports)

        form = QFormLayout()
        self.fields = P.describe(type(node.params)) if node.params is not None else []
        self.editors: dict[str, QWidget] = {}
        for f in self.fields:
            w = self._editor(f, getattr(node.params, f.name))
            if f.help:
                w.setToolTip(f.help)
            self.editors[f.name] = w
            label = QLabel(f.label)
            if f.help:
                label.setToolTip(f.help)
            form.addRow(label, w)
        if not self.fields:
            form.addRow(QLabel("This block has no parameters."))
        lay.addLayout(form)

        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel | QDialogButtonBox.RestoreDefaults)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        buttons.button(QDialogButtonBox.RestoreDefaults).clicked.connect(self._defaults)
        lay.addWidget(buttons)

    def _editor(self, f: P.ParamField, value):
        if f.choices:
            w = QComboBox()
            w.addItems([str(c) for c in f.choices])
            if f.type is not str:
                w.setEditable(True)
            w.setCurrentText(str(value))
            return w
        if f.type is bool:
            w = QCheckBox()
            w.setChecked(bool(value))
            return w
        if f.type is int:
            w = QSpinBox()
            w.setRange(int(f.min if f.min is not None else -10**9), int(f.max if f.max is not None else 10**9))
            if f.step:
                w.setSingleStep(int(f.step))
            w.setValue(int(value))
            return w
        if f.type is float:
            w = QDoubleSpinBox()
            w.setDecimals(f.decimals if f.decimals is not None else 3)
            w.setRange(float(f.min if f.min is not None else -1e12), float(f.max if f.max is not None else 1e12))
            if f.step:
                w.setSingleStep(float(f.step))
            w.setValue(float(value))
            return w
        w = QLineEdit(str(value))
        return w

    def _read(self, f: P.ParamField):
        w = self.editors[f.name]
        if isinstance(w, QComboBox):
            t = w.currentText()
            return f.type(t) if f.type in (int, float) else t
        if isinstance(w, QCheckBox):
            return w.isChecked()
        if isinstance(w, (QSpinBox, QDoubleSpinBox)):
            return w.value()
        return w.text()

    def _defaults(self):
        for f in self.fields:
            w = self.editors[f.name]
            v = f.default
            if isinstance(w, QComboBox):
                w.setCurrentText(str(v))
            elif isinstance(w, QCheckBox):
                w.setChecked(bool(v))
            elif isinstance(w, (QSpinBox, QDoubleSpinBox)):
                w.setValue(v)
            else:
                w.setText(str(v))

    def result_params(self):
        """New params instance (raises ValueError on invalid input)."""
        values = {f.name: self._read(f) for f in self.fields}
        return dataclasses.replace(self.node.params, **values) if self.node.params is not None else None
