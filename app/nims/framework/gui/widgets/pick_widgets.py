"""Controls of picked parameters in editor windows (see nims.framework.core.params.Pick), filled from the data.

Every control has the same small interface:

    ctl.set_state(value, options, has_data)   # show `value` with options [(value, text)] — no signals;
                                              # lists are rebuilt only when the options change, so the
                                              # user's current row / scroll position is kept
    ctl.value() -> str                        # the text stored in the parameter (same format as before)
    ctl.changed                               # Signal: the user changed the value

    make_pick_control(pick) -> control
"""
from __future__ import annotations

import math

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (QAbstractItemView, QCheckBox, QComboBox, QFileDialog, QHBoxLayout, QHeaderView,
                               QLabel, QLineEdit, QListWidget, QListWidgetItem, QPushButton, QSizePolicy,
                               QStyledItemDelegate, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget)

from nims.framework.core.params import Pick

from .param_editors import FloatSpin, auto_number_text

MISSING = "  (not in the input)"
NO_DATA = "(connect the input to choose)"
RED = Qt.red


def _hint(text: str = "") -> QLabel:
    lab = QLabel(text)
    lab.setWordWrap(False)  # short texts; word wrap made the form reserve extra height
    lab.setStyleSheet("color:#78909c; font-size:8pt;")
    return lab


class PickControl(QWidget):
    changed = Signal()

    def __init__(self, pick: Pick, parent=None):
        super().__init__(parent)
        self.pick = pick
        self.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Maximum)  # no stretched gaps in the form

    def set_state(self, value, options: list[tuple[str, str]], has_data: bool):
        raise NotImplementedError

    def value(self) -> str:
        raise NotImplementedError


class OneChoice(PickControl):
    """Drop-down of the options ("" = pick.empty, e.g. "(none)")."""

    def __init__(self, pick: Pick, parent=None):
        super().__init__(pick, parent)
        self.combo = QComboBox()
        self.combo.setMinimumWidth(180)
        self.combo.currentIndexChanged.connect(lambda *_: self.changed.emit())
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(self.combo, 1)

    def set_state(self, value, options, has_data):
        value = str(value or "")
        known = [v for v, _ in options]
        empty = self.pick.empty or "(none)"
        if not has_data and not options and not value:
            empty = NO_DATA
        items = [("", empty)] + list(options)
        if value and value not in known:
            items.append((value, value + (MISSING if has_data else "")))
        self.combo.blockSignals(True)
        try:
            if [self.combo.itemData(i) for i in range(self.combo.count())] != [d for d, _ in items] or \
                    [self.combo.itemText(i) for i in range(self.combo.count())] != [t for _, t in items]:
                self.combo.clear()
                for d, t in items:
                    self.combo.addItem(t, d)
                if value and value not in known and has_data:
                    self.combo.setItemData(self.combo.count() - 1, RED, Qt.ForegroundRole)
            self.combo.setCurrentIndex(max(0, self.combo.findData(value)))
        finally:
            self.combo.blockSignals(False)

    def value(self) -> str:
        d = self.combo.currentData()
        return "" if d is None else str(d)

    def choose(self, value: str):
        """Select `value` as if picked by the user (tests / scripts)."""
        i = self.combo.findData(str(value))
        if i < 0:
            raise ValueError(f"{value!r} is not offered")
        self.combo.setCurrentIndex(i)


class ManyChoice(PickControl):
    """Check list of the options. With pick.all_toggle a "Use all" box stands for the empty value."""

    def __init__(self, pick: Pick, parent=None):
        super().__init__(pick, parent)
        self.all_box = QCheckBox(f"Use {pick.empty or 'all'}") if pick.all_toggle else None
        self.list = QListWidget()
        self.list.itemChanged.connect(lambda *_: self._ticked())
        self.hint = _hint()
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(2)
        if self.all_box is not None:
            self.all_box.toggled.connect(self._all_toggled)
            lay.addWidget(self.all_box)
        lay.addWidget(self.list)
        buttons = QHBoxLayout()
        self.tick_all = QPushButton("Tick all")
        self.tick_none = QPushButton("Untick all")
        for b, on in ((self.tick_all, True), (self.tick_none, False)):
            b.setAutoDefault(False)
            b.clicked.connect(lambda *_, on=on: self.set_all(on))
            buttons.addWidget(b)
        buttons.addStretch()
        lay.addLayout(buttons)
        lay.addWidget(self.hint)
        self._options: list[tuple[str, str]] = []

    # display ---------------------------------------------------------------------
    def set_state(self, value, options, has_data):
        chosen = self.pick.split(value)
        known = [v for v, _ in options]
        rows = list(options) + [(c, c + (MISSING if has_data else "")) for c in chosen if c not in known]
        self._options = rows
        use_all = self.all_box is not None and not chosen
        self.list.blockSignals(True)
        try:
            if [(self.list.item(i).data(Qt.UserRole), self.list.item(i).text()) for i in range(self.list.count())] \
                    != rows:
                self.list.clear()
                for v, t in rows:
                    item = QListWidgetItem(t)
                    item.setData(Qt.UserRole, v)
                    item.setFlags(Qt.ItemIsEnabled | Qt.ItemIsUserCheckable | Qt.ItemIsSelectable)
                    if v not in known and has_data:
                        item.setForeground(RED)
                        item.setToolTip("not in the input")
                    self.list.addItem(item)
            for i in range(self.list.count()):
                item = self.list.item(i)
                on = use_all or item.data(Qt.UserRole) in chosen
                item.setCheckState(Qt.Checked if on else Qt.Unchecked)
        finally:
            self.list.blockSignals(False)
        self.list.setFixedHeight(max(46, min(170, 20 * len(rows) + 8)))
        if self.all_box is not None:
            self.all_box.blockSignals(True)
            self.all_box.setChecked(use_all)
            self.all_box.blockSignals(False)
        self.list.setEnabled(not use_all)
        self.tick_all.setEnabled(not use_all and bool(rows))
        self.tick_none.setEnabled(not use_all and bool(rows))
        if not rows:
            self.hint.setText(NO_DATA if not has_data else "The input has none.")
        elif use_all:
            self.hint.setText(f"Every one is used. Untick “Use {self.pick.empty or 'all'}” to choose.")
        elif self.all_box is not None:
            self.hint.setText(f"Nothing ticked = {self.pick.empty or 'all'}.")
        else:
            self.hint.setText("" if chosen else f"Nothing ticked = {self.pick.empty or 'none'}.")

    def value(self) -> str:
        if self.all_box is not None and self.all_box.isChecked():
            return ""
        return Pick.join(self.checked())

    def checked(self) -> list[str]:
        return [self.list.item(i).data(Qt.UserRole) for i in range(self.list.count())
                if self.list.item(i).checkState() == Qt.Checked]

    # user actions ----------------------------------------------------------------
    def _ticked(self):
        self.changed.emit()

    def _all_toggled(self, on: bool):
        if not on:  # start from every option ticked: untick what is not wanted
            self.list.setEnabled(True)
            self.set_all(True, emit=False)
        self.changed.emit()

    def set_all(self, on: bool, emit: bool = True):
        self.list.blockSignals(True)
        for i in range(self.list.count()):
            self.list.item(i).setCheckState(Qt.Checked if on else Qt.Unchecked)
        self.list.blockSignals(False)
        if emit:
            self.changed.emit()

    def tick(self, values, only: bool = True):
        """Tick `values` (and untick the others when `only`) as the user would (tests / scripts)."""
        values = {str(v) for v in values}
        if self.all_box is not None and self.all_box.isChecked():
            self.all_box.setChecked(False)
        self.list.blockSignals(True)
        for i in range(self.list.count()):
            item = self.list.item(i)
            if item.data(Qt.UserRole) in values:
                item.setCheckState(Qt.Checked)
            elif only:
                item.setCheckState(Qt.Unchecked)
        self.list.blockSignals(False)
        self.changed.emit()


class FileChoice(PickControl):
    """Path box + Browse… button."""

    def __init__(self, pick: Pick, parent=None):
        super().__init__(pick, parent)
        self.edit = QLineEdit()
        self.edit.setPlaceholderText("no file chosen")
        self.edit.editingFinished.connect(self.changed.emit)
        self.browse = QPushButton("Browse…")
        self.browse.setAutoDefault(False)
        self.browse.clicked.connect(self._browse)
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(self.edit, 1)
        lay.addWidget(self.browse)

    def set_state(self, value, options, has_data):
        value = str(value or "")
        if self.edit.text() != value:
            self.edit.blockSignals(True)
            self.edit.setText(value)
            self.edit.blockSignals(False)

    def value(self) -> str:
        return self.edit.text().strip()

    def _browse(self):
        path, _ = QFileDialog.getOpenFileName(self, "Choose a file", self.value(), self.pick.filter)
        if path:
            self.edit.setText(path)
            self.changed.emit()


class AutoNumber(PickControl):
    """ "Automatic" check box + number box; stored as "auto" or the number as text."""

    def __init__(self, pick: Pick, parent=None):
        super().__init__(pick, parent)
        self.auto = QCheckBox("Automatic")
        self.spin = FloatSpin()
        self.spin.setRange(-1e12, 1e12)
        self.spin.setSingleStep(0.1)
        self.spin.setKeyboardTracking(False)
        self.spin.setMinimumWidth(110)
        self.auto.toggled.connect(self._toggled)
        self.spin.valueChanged.connect(lambda *_: self.changed.emit())
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(self.auto)
        lay.addWidget(self.spin, 1)

    def set_state(self, value, options, has_data):
        try:
            text = auto_number_text(value)
        except ValueError:
            text = "auto"
        self.auto.blockSignals(True)
        self.spin.blockSignals(True)
        try:
            self.auto.setChecked(text == "auto")
            if text != "auto":
                self.spin.setValue(float(text))
            self.spin.setEnabled(text != "auto")
        finally:
            self.auto.blockSignals(False)
            self.spin.blockSignals(False)

    def _toggled(self, on: bool):
        self.spin.setEnabled(not on)
        self.changed.emit()

    def value(self) -> str:
        if self.auto.isChecked():
            return "auto"
        return f"{self.spin.value():.10g}"


class _TimeDelegate(QStyledItemDelegate):
    """Number box for the Time column."""

    def createEditor(self, parent, option, index):
        if index.column() != 0:
            return super().createEditor(parent, option, index)
        w = FloatSpin(parent=parent)
        w.setRange(-1e9, 1e9)
        w.setSingleStep(0.1)
        w.setSuffix(" s")
        return w

    def setEditorData(self, editor, index):
        if isinstance(editor, FloatSpin):
            try:
                editor.setValue(float(str(index.data() or "0").rstrip("s")))
            except ValueError:
                editor.setValue(0.0)
        else:
            super().setEditorData(editor, index)

    def setModelData(self, editor, model, index):
        if isinstance(editor, FloatSpin):
            editor.interpretText()
            model.setData(index, f"{editor.value():.10g}")
        else:
            super().setModelData(editor, model, index)


def _clean_label(text: str) -> str:
    """Labels cannot hold the separators of the stored text (",", ";", ":", new lines)."""
    for ch in ",;:\n\r":
        text = text.replace(ch, " ")
    return " ".join(text.split())


def split_times(text: str) -> list[tuple[str, str]]:
    """ "1.5, 10:stim" -> [("1.5", ""), ("10", "stim")] (pieces kept as typed)."""
    import re
    out = []
    for piece in re.split(r"[,;\n]+", str(text or "")):
        piece = piece.strip()
        if piece:
            t, _, lab = piece.partition(":")
            out.append((t.strip(), lab.strip()))
    return out


def join_times(rows: list[tuple[str, str]]) -> str:
    out = []
    for t, lab in rows:
        t, lab = str(t).strip(), _clean_label(str(lab))
        if t:
            out.append(f"{t}:{lab}" if lab else t)
    return ", ".join(out)


def _is_number(t: str) -> bool:
    try:
        return math.isfinite(float(str(t).strip().rstrip("s")))
    except ValueError:
        return False


class TimesTable(PickControl):
    """Table of event times (s) with an optional label each; + Add / Remove."""

    def __init__(self, pick: Pick, parent=None):
        super().__init__(pick, parent)
        self.table = QTableWidget(0, 2)
        self.table.setHorizontalHeaderLabels(["Time (s)", "Label (optional)"])
        self.table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeToContents)
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.verticalHeader().setDefaultSectionSize(22)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setItemDelegate(_TimeDelegate(self.table))
        self.table.setMinimumHeight(140)
        self.table.itemChanged.connect(lambda *_: self._edited())
        self.add_button = QPushButton("+ Add")
        self.remove_button = QPushButton("Remove")
        self.sort_button = QPushButton("Sort by time")
        for b, fn in ((self.add_button, self.add_row), (self.remove_button, self.remove_rows),
                      (self.sort_button, self.sort_rows)):
            b.setAutoDefault(False)
            b.clicked.connect(lambda *_, fn=fn: fn())
        buttons = QHBoxLayout()
        buttons.addWidget(self.add_button)
        buttons.addWidget(self.remove_button)
        buttons.addWidget(self.sort_button)
        buttons.addStretch()
        self.hint = _hint("Times in seconds. Events without a label get the Label setting below.")
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(2)
        lay.addWidget(self.table)
        lay.addLayout(buttons)
        lay.addWidget(self.hint)

    def rows(self) -> list[tuple[str, str]]:
        out = []
        for r in range(self.table.rowCount()):
            a, b = self.table.item(r, 0), self.table.item(r, 1)
            out.append((a.text() if a else "", b.text() if b else ""))
        return out

    def _set_rows(self, rows):
        self.table.blockSignals(True)
        try:
            self.table.setRowCount(len(rows))
            for r, (t, lab) in enumerate(rows):
                a = QTableWidgetItem(t)
                if not _is_number(t):
                    a.setForeground(RED)
                    a.setToolTip("not a number")
                self.table.setItem(r, 0, a)
                self.table.setItem(r, 1, QTableWidgetItem(lab))
        finally:
            self.table.blockSignals(False)

    def set_state(self, value, options, has_data):
        if join_times(self.rows()) == join_times(split_times(value)):
            return  # the table already shows it: keep the current cell / selection
        self._set_rows(split_times(value))

    def value(self) -> str:
        return join_times(self.rows())

    def _edited(self):
        for r in range(self.table.rowCount()):
            a = self.table.item(r, 0)
            if a is not None:
                bad = not _is_number(a.text())
                a.setForeground(RED if bad else self.table.palette().text().color())
        self.changed.emit()

    def add_row(self, t: float | None = None, label: str = ""):
        rows = [(a, b) for a, b in self.rows()]
        nums = [float(a) for a, _ in rows if _is_number(a)]
        if t is None:
            step = (nums[-1] - nums[-2]) if len(nums) >= 2 and nums[-1] > nums[-2] else 1.0
            t = (nums[-1] + step) if nums else 0.0
        rows.append((f"{t:.10g}", label))
        self._set_rows(rows)
        r = len(rows) - 1
        self.table.selectRow(r)
        self.table.setCurrentCell(r, 0)
        self.changed.emit()

    def remove_rows(self):
        sel = sorted({i.row() for i in self.table.selectedIndexes()})
        if not sel:
            return
        rows = [row for r, row in enumerate(self.rows()) if r not in sel]
        self._set_rows(rows)
        if rows:
            self.table.selectRow(min(sel[0], len(rows) - 1))
        self.changed.emit()

    def sort_rows(self):
        rows = self.rows()
        rows.sort(key=lambda row: float(row[0]) if _is_number(row[0]) else math.inf)
        self._set_rows(rows)
        self.changed.emit()


CONTROLS = {"one": OneChoice, "many": ManyChoice, "file": FileChoice, "auto_number": AutoNumber,
            "times": TimesTable}


def make_pick_control(pick: Pick) -> PickControl:
    return CONTROLS[pick.kind](pick)
