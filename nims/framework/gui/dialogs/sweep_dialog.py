"""Parameter sweep of a For-each frame: which block, which parameter, which values (no typing of lists).

    Block       [Frequency filter ▾]        the processor blocks inside the frame that have a sweepable parameter
    Parameter   [Low cut (Hz) ▾]            numbers, check boxes, lists of choices
    Values      numbers: a list built with  Add one value [100 ] [Add]
                                            Add a range   from [100] to [400] step [100] [Add]
                                            (Remove / Clear below the list); kept sorted, each once
                choices / check boxes: tick the ones to run
    → 4 values: 100, 200, 300, 400  ·  3 files × 4 values = 12 runs

    [Remove sweep]                      [Cancel] [OK]

result_value(): ("set", block id, parameter name, values) / ("remove",) / None (cancelled).
"""
from __future__ import annotations

import math

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QComboBox, QDialog, QDialogButtonBox, QDoubleSpinBox, QFormLayout, QHBoxLayout,
                               QLabel, QListWidget, QListWidgetItem, QPushButton, QSpinBox, QStackedWidget,
                               QVBoxLayout, QWidget)

from nims.framework.graph import model as M
from nims.framework.graph.nodes.foreach_node import coerce_value, format_value, sweep_fields

MAX_VALUES = 1000


def sweepable_blocks(frame: M.ForEachNode) -> list:
    return [n for n in frame.inner.iter_all()
            if isinstance(n, M.ProcessorNode) and not n.is_view and sweep_fields(n)]


def _number_box(field, value):
    lo = field.min if field.min is not None else -1e9
    hi = field.max if field.max is not None else 1e9
    if field.type is int:
        box = QSpinBox()
        box.setRange(int(max(lo, -2 ** 31)), int(min(hi, 2 ** 31 - 1)))
    else:
        box = QDoubleSpinBox()
        box.setDecimals(field.decimals if field.decimals is not None else 4)
        box.setRange(float(lo), float(hi))
    if field.step:
        box.setSingleStep(field.step)
    box.setValue(value)
    box.setKeyboardTracking(False)
    return box


def range_values(start: float, stop: float, step: float, as_int: bool = False) -> list:
    """start, start + step, … up to stop (included when it lands on it); counts down when stop < start."""
    if step <= 0:
        return [start]
    sign = 1 if stop >= start else -1
    n = int(math.floor(abs(stop - start) / step + 1e-9)) + 1
    vals = [start + sign * k * step for k in range(min(n, MAX_VALUES))]
    return [int(round(v)) for v in vals] if as_int else [round(v, 10) for v in vals]


class SweepDialog(QDialog):
    def __init__(self, frame: M.ForEachNode, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Parameter sweep")
        self.frame = frame
        self._result = None
        self.blocks = sweepable_blocks(frame)
        self.values: list = []

        self.block = QComboBox()
        for n in self.blocks:
            self.block.addItem(n.title, n.id)
        self.param = QComboBox()
        self.kind = QStackedWidget()
        self.summary = QLabel()
        self.summary.setWordWrap(True)
        self.summary.setStyleSheet("color:#00695c;")

        form = QFormLayout()
        form.addRow("Block", self.block)
        form.addRow("Parameter", self.param)
        lay = QVBoxLayout(self)
        intro = QLabel("The blocks in the frame run again for each value of this parameter. The result tables get "
                       "a column with the value. While you edit, the block keeps its own value.")
        intro.setWordWrap(True)
        lay.addWidget(intro)
        if not self.blocks:
            lay.addWidget(QLabel("<b>No block inside the frame has a parameter that can be swept</b> "
                                 "(numbers, check boxes, lists of choices)."))
        lay.addLayout(form)
        lay.addWidget(self.kind, 1)
        lay.addWidget(self.summary)
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        self.ok = buttons.button(QDialogButtonBox.Ok)
        remove = buttons.addButton("Remove sweep", QDialogButtonBox.DestructiveRole)
        remove.setEnabled(frame.sweep is not None)
        remove.clicked.connect(self._remove)
        buttons.accepted.connect(self._accept)
        buttons.rejected.connect(self.reject)
        lay.addWidget(buttons)

        self.block.currentIndexChanged.connect(self._block_changed)
        self.param.currentIndexChanged.connect(self._param_changed)
        sw = frame.sweep or {}
        i = next((k for k, n in enumerate(self.blocks) if n.id == sw.get("node")), 0)
        self._start = dict(sw)
        self.block.setCurrentIndex(i)
        self._block_changed(i)
        self.resize(440, 460)

    # choosing ---------------------------------------------------------------------------------------
    def node(self):
        i = self.block.currentIndex()
        return self.blocks[i] if 0 <= i < len(self.blocks) else None

    def field(self):
        node, i = self.node(), self.param.currentIndex()
        fields = sweep_fields(node) if node is not None else []
        return fields[i] if 0 <= i < len(fields) else None

    def _block_changed(self, _i):
        node = self.node()
        self.param.blockSignals(True)
        self.param.clear()
        fields = sweep_fields(node) if node is not None else []
        for f in fields:
            self.param.addItem(f.label, f.name)
        want = self._start.get("param") if node is not None and node.id == self._start.get("node") else None
        self.param.setCurrentIndex(next((k for k, f in enumerate(fields) if f.name == want), 0))
        self.param.blockSignals(False)
        self._param_changed(self.param.currentIndex())

    def _param_changed(self, _i):
        node, field = self.node(), self.field()
        while self.kind.count():
            w = self.kind.widget(0)
            self.kind.removeWidget(w)
            w.deleteLater()
        if field is None:
            self._update()
            return
        same = node.id == self._start.get("node") and field.name == self._start.get("param")
        start = [coerce_value(field, v) for v in self._start.get("values", [])] if same else []
        current = getattr(node.params, field.name)
        if field.type in (int, float):
            self.values = sorted(set(start))
            self.kind.addWidget(self._numbers_page(field, current))
        else:
            options = [True, False] if field.type is bool else list(field.choices)
            self.values = start or [current]
            self.kind.addWidget(self._checks_page(options))
        self._update()

    # number values -----------------------------------------------------------------------------------
    def _numbers_page(self, field, current) -> QWidget:
        page = QWidget()
        lay = QVBoxLayout(page)
        lay.setContentsMargins(0, 0, 0, 0)
        one = QHBoxLayout()
        one.addWidget(QLabel("Add one value"))
        self.one_box = _number_box(field, current)
        one.addWidget(self.one_box, 1)
        add_one = QPushButton("Add")
        add_one.clicked.connect(lambda: self._add([self.one_box.value()]))
        one.addWidget(add_one)
        lay.addLayout(one)
        rng = QHBoxLayout()
        rng.addWidget(QLabel("Add a range from"))
        self.from_box = _number_box(field, current)
        self.to_box = _number_box(field, current)
        self.step_box = _number_box(field, field.step or (1 if field.type is int else max(abs(current) / 10, 0.1)))
        self.step_box.setMinimum(1 if field.type is int else 10 ** -(self.step_box.decimals()))
        for label, box in (("", self.from_box), ("to", self.to_box), ("step", self.step_box)):
            if label:
                rng.addWidget(QLabel(label))
            rng.addWidget(box, 1)
        add_range = QPushButton("Add")
        add_range.clicked.connect(lambda: self._add(range_values(self.from_box.value(), self.to_box.value(),
                                                                 self.step_box.value(), field.type is int)))
        rng.addWidget(add_range)
        lay.addLayout(rng)
        self.list = QListWidget()
        self.list.setSelectionMode(QListWidget.ExtendedSelection)
        lay.addWidget(self.list, 1)
        edit = QHBoxLayout()
        rm = QPushButton("Remove selected")
        rm.clicked.connect(self._remove_selected)
        clear = QPushButton("Clear")
        clear.clicked.connect(lambda: self._set_values([]))
        edit.addWidget(rm)
        edit.addWidget(clear)
        edit.addStretch(1)
        lay.addLayout(edit)
        self._fill_list()
        return page

    def _add(self, vals):
        field = self.field()
        self._set_values(sorted(set(self.values) | {coerce_value(field, v) for v in vals}))

    def _remove_selected(self):
        gone = {self.list.row(it) for it in self.list.selectedItems()}
        self._set_values([v for k, v in enumerate(self.values) if k not in gone])

    def _set_values(self, vals):
        self.values = list(vals)[:MAX_VALUES]
        self._fill_list()
        self._update()

    def _fill_list(self):
        self.list.clear()
        for v in self.values:
            self.list.addItem(format_value(v))

    # choices / check boxes -------------------------------------------------------------------------------
    def _checks_page(self, options) -> QWidget:
        page = QWidget()
        lay = QVBoxLayout(page)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(QLabel("Run with:"))
        self.checks = QListWidget()
        for o in options:
            it = QListWidgetItem(format_value(o))
            it.setData(Qt.UserRole, o)
            it.setFlags(it.flags() | Qt.ItemIsUserCheckable)
            it.setCheckState(Qt.Checked if o in self.values else Qt.Unchecked)
            self.checks.addItem(it)
        self.checks.itemChanged.connect(self._checks_changed)
        lay.addWidget(self.checks, 1)
        return page

    def _checks_changed(self, _item=None):
        self.values = [self.checks.item(k).data(Qt.UserRole) for k in range(self.checks.count())
                       if self.checks.item(k).checkState() == Qt.Checked]
        self._update()

    # result --------------------------------------------------------------------------------------------
    def _update(self):
        k = len(self.values)
        if self.field() is None:
            self.summary.setText("")
        elif not k:
            self.summary.setText("No values yet.")
        else:
            shown = ", ".join(format_value(v) for v in self.values[:12]) + (" …" if k > 12 else "")
            n = len(self.frame.listed_files())
            self.summary.setText(f"→ {k} value{'s' if k != 1 else ''}: {shown}<br>"
                                 f"{n} file{'s' if n != 1 else ''} × {k} = {n * k} runs")
        self.ok.setEnabled(self.field() is not None and k > 0)

    def _accept(self):
        self._result = ("set", self.node().id, self.field().name, list(self.values))
        self.accept()

    def _remove(self):
        self._result = ("remove",)
        self.accept()

    def result_value(self):
        return self._result


__all__ = ["SweepDialog", "range_values", "sweepable_blocks"]
