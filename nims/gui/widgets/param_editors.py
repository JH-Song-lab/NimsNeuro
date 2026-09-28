"""Editors for one parameter field (shared by the parameter dialog and the inline block editors).

    w = make_editor(field, value, compact=True)   # spin box / check box / combo / line edit
    read_editor(field, w)  -> value               # raises ValueError on invalid input
    set_editor(w, value)                          # without emitting change signals
    on_editor_change(w, callback, commit)         # callback while typing, commit when finished
"""
from __future__ import annotations

import math

from PySide6.QtCore import QLocale
from PySide6.QtWidgets import QAbstractSpinBox, QCheckBox, QComboBox, QDoubleSpinBox, QLineEdit, QSpinBox, QWidget

from nims.core import params as P

_C = QLocale.c()
_C.setNumberOptions(QLocale.RejectGroupSeparator | QLocale.OmitGroupSeparator)


class FloatSpin(QDoubleSpinBox):
    """Float editor that shows values compactly (300, 0.5, 1e-05) instead of fixed decimals."""

    _fixed: int | None = None  # class default: Qt may call textFromValue() during __init__

    def __init__(self, decimals: int | None = None, parent=None):
        self._fixed = decimals
        super().__init__(parent)
        self.setLocale(_C)
        self.setDecimals(decimals if decimals is not None else 9)

    def textFromValue(self, v: float) -> str:
        if self._fixed is not None:
            return f"{v:.{self._fixed}f}"
        return f"{v:.6g}"

    def valueFromText(self, text: str) -> float:
        try:
            return float(text.strip().replace(",", "."))
        except ValueError:
            return self.value()

    def validate(self, text, pos):
        from PySide6.QtGui import QValidator
        t = text.strip().replace(",", ".")
        if t in ("", "-", "+", ".", "-.", "+.") or t.lower().endswith(("e", "e-", "e+")):
            return QValidator.Intermediate, text, pos
        try:
            v = float(t)
        except ValueError:
            return QValidator.Invalid, text, pos
        if not math.isfinite(v):
            return QValidator.Invalid, text, pos
        if self.minimum() <= v <= self.maximum():
            return QValidator.Acceptable, text, pos
        return QValidator.Intermediate, text, pos

    def stepBy(self, steps: int):
        if self.singleStep() <= 0:
            return
        super().stepBy(steps)


def _float_step(f: P.ParamField, value) -> float:
    if f.step:
        return float(f.step)
    v = abs(float(value or 0.0)) or abs(float(f.default or 0.0))
    if v == 0:
        return 0.1
    return 10 ** math.floor(math.log10(v))  # 300 → 100, 0.5 → 0.1


def make_editor(f: P.ParamField, value, compact: bool = False) -> QWidget:
    if f.choices:
        w = QComboBox()
        w.addItems([str(c) for c in f.choices])
        if f.type is not str:
            w.setEditable(True)
        w.setCurrentText(str(value))
    elif f.type is bool:
        w = QCheckBox()
        w.setChecked(bool(value))
    elif f.type is int:
        w = QSpinBox()
        w.setLocale(_C)
        w.setRange(int(f.min if f.min is not None else -10**9), int(f.max if f.max is not None else 10**9))
        if f.step:
            w.setSingleStep(int(f.step))
        w.setValue(int(value))
    elif f.type is float:
        w = FloatSpin(f.decimals)
        w.setRange(float(f.min if f.min is not None else -1e12), float(f.max if f.max is not None else 1e12))
        w.setSingleStep(_float_step(f, value))
        w.setValue(float(value))
    else:
        w = QLineEdit("" if value is None else str(value))
    if isinstance(w, QAbstractSpinBox):
        w.setKeyboardTracking(True)
        w.setAccelerated(True)
        if compact:
            w.setButtonSymbols(QAbstractSpinBox.NoButtons)
    if f.help:
        w.setToolTip(f.help)
    return w


def read_editor(f: P.ParamField, w: QWidget):
    if isinstance(w, QComboBox):
        t = w.currentText()
        if f.type is int:
            return int(float(t))
        if f.type is float:
            return float(t)
        return t
    if isinstance(w, QCheckBox):
        return w.isChecked()
    if isinstance(w, QSpinBox):
        return int(w.value())
    if isinstance(w, QDoubleSpinBox):
        return float(w.value())
    return w.text()


def set_editor(w: QWidget, value):
    """Show `value` without emitting change signals (no feedback into the model)."""
    w.blockSignals(True)
    try:
        if isinstance(w, QComboBox):
            w.setCurrentText(str(value))
        elif isinstance(w, QCheckBox):
            w.setChecked(bool(value))
        elif isinstance(w, QSpinBox):
            w.setValue(int(value))
        elif isinstance(w, QDoubleSpinBox):
            w.setValue(float(value))
        elif isinstance(w, QLineEdit):
            w.setText("" if value is None else str(value))
    finally:
        w.blockSignals(False)


def editor_value_equals(f: P.ParamField, w: QWidget, value) -> bool:
    try:
        cur = read_editor(f, w)
    except (TypeError, ValueError):
        return False
    if f.type is float and isinstance(value, (int, float)):
        return math.isclose(float(cur), float(value), rel_tol=1e-9, abs_tol=1e-12)
    return cur == value


def on_editor_change(w: QWidget, typing, finished):
    """typing(): the value is being edited (debounce); finished(): commit now."""
    if isinstance(w, QComboBox):
        w.currentIndexChanged.connect(lambda *_: finished())
        if w.isEditable():
            w.lineEdit().editingFinished.connect(finished)
    elif isinstance(w, QCheckBox):
        w.toggled.connect(lambda *_: finished())
    elif isinstance(w, QAbstractSpinBox):
        w.valueChanged.connect(lambda *_: typing())
        w.editingFinished.connect(finished)
    elif isinstance(w, QLineEdit):
        w.textEdited.connect(lambda *_: typing())
        w.editingFinished.connect(finished)
