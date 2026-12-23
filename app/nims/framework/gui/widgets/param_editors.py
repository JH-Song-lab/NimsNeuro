"""Editors for one parameter field (shared by the parameter dialog and the inline block editors).

    w = make_editor(field, value, compact=True)   # spin box / check box / combo / line edit
    read_editor(field, w)  -> value               # raises ValueError on invalid input
    set_editor(w, value)                          # without emitting change signals
    on_editor_change(w, callback, commit)         # callback while typing, commit when finished

Picked parameters (field.pick, see nims.framework.core.params.Pick) get a PickButton that shows the current
choice ("all", "stim, tone", "events.csv"): "file" opens a file dialog, the other kinds call
`on_pick()` (the block's editor window, where the lists are filled from the data).
"auto_number" gets an editable drop-down with "auto" (or a typed number).
"""
from __future__ import annotations

import math

from PySide6.QtCore import QEvent, QLocale, Qt, Signal
from PySide6.QtWidgets import (QAbstractSpinBox, QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog, QLineEdit,
                               QPushButton, QSpinBox, QWidget)

from nims.framework.core import params as P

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


class PickButton(QPushButton):
    """Shows a picked parameter's value; a click chooses it (file dialog, or the block's editor window)."""

    valueChanged = Signal()

    def __init__(self, pick: P.Pick, value, on_pick=None, parent=None):
        super().__init__(parent)
        self.setObjectName("Pick")
        self.pick = pick
        self.on_pick = on_pick
        self._value = ""
        self.setCursor(Qt.PointingHandCursor)
        self.clicked.connect(self._clicked)
        if pick.kind != "file" and on_pick is None:
            self.setEnabled(False)
        self.setValue(value)

    def value(self) -> str:
        return self._value

    def setValue(self, value):
        self._value = "" if value is None else str(value)
        self._show()

    def _show(self):
        full = self.pick.text(self._value)
        suffix = " …" if self.pick.kind == "file" else " ▾"
        room = self.width() - 12 if self.width() > 30 else 10 ** 4
        self.setText(self.fontMetrics().elidedText(full, Qt.ElideRight, max(20, room - 14)) + suffix)
        how = ("Click to choose the file" if self.pick.kind == "file" else
               "Click to choose from the input (opens the editor window)" if self.on_pick else
               "Choose it in the block's editor window (double-click the block)")
        self.setToolTip((self._value or self.pick.empty or "–") + "\n" + how)

    def full_text(self) -> str:
        """The choice as shown, before shortening to the button width."""
        return self.pick.text(self._value)

    def resizeEvent(self, e):
        super().resizeEvent(e)
        self._show()

    def changeEvent(self, e):
        super().changeEvent(e)
        if e.type() in (QEvent.FontChange, QEvent.StyleChange):  # the style sheet's font: shorten again
            self._show()

    def _clicked(self):
        if self.pick.kind == "file":
            path, _ = QFileDialog.getOpenFileName(self, "Choose a file", self._value, self.pick.filter)
            if path and path != self._value:
                self.setValue(path)
                self.valueChanged.emit()
        elif self.on_pick is not None:
            self.on_pick()


def auto_number_text(text: str) -> str:
    """ "auto" or a number as text (raises ValueError otherwise)."""
    t = str(text or "").strip().replace(",", ".")
    if t.lower() in ("", "auto"):
        return "auto"
    v = float(t)
    if not math.isfinite(v):
        raise ValueError(text)
    return t


def _float_step(f: P.ParamField, value) -> float:
    if f.step:
        return float(f.step)
    v = abs(float(value or 0.0)) or abs(float(f.default or 0.0))
    if v == 0:
        return 0.1
    return 10 ** math.floor(math.log10(v))  # 300 → 100, 0.5 → 0.1


def make_editor(f: P.ParamField, value, compact: bool = False, on_pick=None) -> QWidget:
    if f.pick is not None and f.pick.kind == "auto_number":
        w = QComboBox()
        w.setEditable(True)
        w.addItem("auto")
        w.setCurrentText(str(value))
        w.setToolTip(f.help or "auto, or type a number")
        return w
    if f.pick is not None:
        w = PickButton(f.pick, value, on_pick)
        return w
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
        # typed digits are applied on Enter / leaving the field (not "-5" on the way to "-50"); arrows and the
        # wheel still apply at once
        w.setKeyboardTracking(False)
        w.setAccelerated(True)
        if compact:  # hide the arrows: NoButtons under a style sheet leaves no room for the number (Qt 6.12)
            w.setStyleSheet("QAbstractSpinBox::up-button, QAbstractSpinBox::down-button { width: 0px; border: none; }")
    if f.help:
        w.setToolTip(f.help)
    return w


def read_editor(f: P.ParamField, w: QWidget):
    if isinstance(w, PickButton):
        return w.value()
    if isinstance(w, QComboBox) and f.pick is not None and f.pick.kind == "auto_number":
        return auto_number_text(w.currentText())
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
        if isinstance(w, PickButton):
            w.setValue(value)
        elif isinstance(w, QComboBox):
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
    if isinstance(w, PickButton):
        w.valueChanged.connect(finished)
    elif isinstance(w, QComboBox):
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
