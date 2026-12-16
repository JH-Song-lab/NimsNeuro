"""Parameter sweep of a For-each frame: which parameters of which blocks, which values (no typing of lists).
Several parameters make a grid: the blocks run for every combination of their values.

    Parameters  ┌ Frequency filter: Low cut (Hz) = 1, 5, 10      ┐   [+ Add parameter]
                └ Spike Detection: Low (σ) = −4, −5, −6           ┘   [Remove parameter]
    the chosen parameter:
    Block       [Frequency filter ▾]        the processor blocks inside the frame that have a sweepable parameter
    Parameter   [Low cut (Hz) ▾]            numbers, check boxes, lists of choices (each parameter once)
    Values      numbers: a list built with  Add one value [100 ] [Add]
                                            Add a range   from [100] to [400] step [100] [Add]
                                            (Remove / Clear below the list); kept sorted, each once
                choices / check boxes: tick the ones to run
    → 3 files × 3 × 3 = 27 runs          (more than LARGE_RUNS: asked again before it is set)

    [Remove sweep]                      [Cancel] [OK]

result_value(): ("set", [{"node", "param", "values"}, …]) / ("remove",) / None (cancelled).
"""
from __future__ import annotations

import math

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QComboBox, QDialog, QDialogButtonBox, QDoubleSpinBox, QFormLayout, QHBoxLayout,
                               QLabel, QListWidget, QListWidgetItem, QMessageBox, QPushButton, QSpinBox,
                               QStackedWidget, QVBoxLayout, QWidget)

from nims.framework.graph import model as M
from nims.framework.graph.nodes.foreach_node import MAX_AXES, coerce_value, format_value, sweep_fields

MAX_VALUES = 1000
LARGE_RUNS = 200      # more runs than this: confirmed before the sweep is set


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
        self.axes: list[dict] = [dict(a, values=list(a["values"])) for a in (frame.sweep or [])]
        self.cur = 0
        self._loading = False

        self.axis_list = QListWidget()
        self.axis_list.setMaximumHeight(110)
        self.axis_list.currentRowChanged.connect(self._axis_chosen)
        add_axis = QPushButton("+ Add parameter")
        add_axis.setToolTip("Sweep one more parameter: the blocks run for every combination of the values (a grid)")
        add_axis.clicked.connect(self.add_axis)
        self.remove_axis_button = QPushButton("Remove parameter")
        self.remove_axis_button.clicked.connect(lambda: self.remove_axis(self.cur))
        side = QVBoxLayout()
        side.addWidget(add_axis)
        side.addWidget(self.remove_axis_button)
        side.addStretch(1)
        top = QHBoxLayout()
        top.addWidget(self.axis_list, 1)
        top.addLayout(side)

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
        intro = QLabel("The blocks in the frame run again for each value of a parameter; with several parameters, for "
                       "every combination of their values. The result tables get a column for each. While you edit, "
                       "the blocks keep their own values.")
        intro.setWordWrap(True)
        lay.addWidget(intro)
        if not self.blocks:
            lay.addWidget(QLabel("<b>No block inside the frame has a parameter that can be swept</b> "
                                 "(numbers, check boxes, lists of choices)."))
        lay.addWidget(QLabel("Parameters"))
        lay.addLayout(top)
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
        if not self.axes and self.blocks:
            self.axes.append(self._new_axis())
        self._fill_axes()
        self._axis_chosen(0)
        self.resize(480, 560)

    # the parameters (axes of the grid) ----------------------------------------------------------------------
    def _new_axis(self) -> dict:
        """The next parameter not swept yet (first block first)."""
        used = {(a["node"], a["param"]) for a in self.axes}
        for n in self.blocks:
            for f in sweep_fields(n):
                if (n.id, f.name) not in used:
                    return {"node": n.id, "param": f.name, "values": []}
        n = self.blocks[0]
        return {"node": n.id, "param": sweep_fields(n)[0].name, "values": []}

    def _axis_text(self, axis: dict) -> str:
        node = next((n for n in self.blocks if n.id == axis["node"]), None)
        field = next((f for f in sweep_fields(node) if f.name == axis["param"]), None) if node else None
        name = f"{node.title}: {field.label}" if field else "(its block is gone)"
        vals = axis["values"]
        shown = ", ".join(format_value(v) for v in vals[:8]) + (" …" if len(vals) > 8 else "")
        return f"{name} = {shown}" if vals else f"{name} (no values yet)"

    def _fill_axes(self):
        self.axis_list.blockSignals(True)
        self.axis_list.clear()
        for a in self.axes:
            self.axis_list.addItem(self._axis_text(a))
        self.axis_list.setCurrentRow(min(self.cur, max(0, len(self.axes) - 1)))
        self.axis_list.blockSignals(False)
        self.remove_axis_button.setEnabled(len(self.axes) > 1)

    def add_axis(self):
        if len(self.axes) >= MAX_AXES or not self.blocks:
            return
        self.axes.append(self._new_axis())
        self.cur = len(self.axes) - 1
        self._fill_axes()
        self._axis_chosen(self.cur)

    def remove_axis(self, k: int):
        if len(self.axes) <= 1 or not 0 <= k < len(self.axes):
            return
        del self.axes[k]
        self.cur = min(k, len(self.axes) - 1)
        self._fill_axes()
        self._axis_chosen(self.cur)

    def _axis_chosen(self, k: int):
        if not self.axes or not 0 <= k < len(self.axes):
            self._update()
            return
        self.cur = k
        axis = self.axes[k]
        self._loading = True
        try:
            i = next((j for j, n in enumerate(self.blocks) if n.id == axis["node"]), 0)
            self.block.blockSignals(True)
            self.block.setCurrentIndex(i)
            self.block.blockSignals(False)
            self._block_changed(i)
        finally:
            self._loading = False
        self._store()

    def _store(self):
        """The edited parameter back into its axis."""
        node, field = self.node(), self.field()
        if node is None or field is None or not self.axes:
            return
        self.axes[self.cur] = {"node": node.id, "param": field.name, "values": list(self.values)}
        item = self.axis_list.item(self.cur)
        if item is not None:
            item.setText(self._axis_text(self.axes[self.cur]))
        self._update()

    # choosing ---------------------------------------------------------------------------------------
    def node(self):
        i = self.block.currentIndex()
        return self.blocks[i] if 0 <= i < len(self.blocks) else None

    def field(self):
        node, i = self.node(), self.param.currentIndex()
        fields = sweep_fields(node) if node is not None else []
        return fields[i] if 0 <= i < len(fields) else None

    def _start(self) -> dict:
        return self.axes[self.cur] if self.axes else {}

    def _block_changed(self, _i):
        node = self.node()
        self.param.blockSignals(True)
        self.param.clear()
        fields = sweep_fields(node) if node is not None else []
        for f in fields:
            self.param.addItem(f.label, f.name)
        start = self._start()
        want = start.get("param") if node is not None and node.id == start.get("node") else None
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
        start = self._start()
        same = node.id == start.get("node") and field.name == start.get("param")
        values = [coerce_value(field, v) for v in start.get("values", [])] if same else []
        current = getattr(node.params, field.name)
        if field.type in (int, float):
            self.values = sorted(set(values))
            self.kind.addWidget(self._numbers_page(field, current))
        else:
            options = [True, False] if field.type is bool else list(field.choices)
            self.values = values or [current]
            self.kind.addWidget(self._checks_page(options))
        if not self._loading:
            self._store()
        else:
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
        self._store()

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
        self._store()

    # result --------------------------------------------------------------------------------------------
    def runs(self) -> int:
        n = 1 if self.frame.mode == M.ForEachNode.NONE else len(self.frame.listed_files())
        return n * math.prod(len(a["values"]) for a in self.axes) if self.axes else 0

    def problem(self) -> str:
        """Why the sweep cannot be set yet ("" when it can)."""
        if not self.axes or self.field() is None:
            return "Choose a parameter."
        keys = [(a["node"], a["param"]) for a in self.axes]
        if len(set(keys)) != len(keys):
            return "A parameter is chosen twice: choose another one, or remove it."
        if any(not a["values"] for a in self.axes):
            return "No values yet" + (" for every parameter." if len(self.axes) > 1 else ".")
        return ""

    def _update(self):
        problem = self.problem()
        if problem:
            self.summary.setText(problem)
        else:
            sizes = [len(a["values"]) for a in self.axes]
            files = self.frame.mode != M.ForEachNode.NONE
            n = len(self.frame.listed_files())
            head = f"{n} file{'s' if n != 1 else ''} × " if files else ""
            shown = ", ".join(format_value(v) for v in self.axes[self.cur]["values"][:12]) \
                + (" …" if len(self.axes[self.cur]["values"]) > 12 else "")
            many = self.runs() > LARGE_RUNS
            self.summary.setText(f"→ {sizes[self.cur]} value{'s' if sizes[self.cur] != 1 else ''}: {shown}<br>"
                                 + ("<b>" if many else "") + f"{head}{' × '.join(map(str, sizes))} = "
                                 f"{self.runs()} runs" + (" — many runs: check this is meant</b>" if many else ""))
        self.ok.setEnabled(not problem)

    def _accept(self):
        if self.problem():
            return
        if self.runs() > LARGE_RUNS and self.isVisible():
            ask = QMessageBox.question(self, "Parameter sweep", f"This sweep makes {self.runs()} runs. Set it?")
            if ask != QMessageBox.Yes:
                return
        self._result = ("set", [dict(a, values=list(a["values"])) for a in self.axes])
        self.accept()

    def _remove(self):
        self._result = ("remove",)
        self.accept()

    def result_value(self):
        return self._result


__all__ = ["SweepDialog", "LARGE_RUNS", "range_values", "sweepable_blocks"]
