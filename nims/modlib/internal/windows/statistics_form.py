"""Editor window of the Statistics blocks ("Statistics form"): a form built from the block's FORM list.

Every control is filled from the actual input table — column drop-downs, check lists of columns,
the values of a column — so nothing has to be typed. Each change is written to the block at once
(Live mode recomputes), and the result table(s) and the plain-language conclusion appear on the right.
Field kinds: see nims/modlib/internal/statistics/common.py.
"""
from __future__ import annotations

import html
import sys

import pandas as pd
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDoubleSpinBox, QFormLayout, QGroupBox, QHBoxLayout, QLabel,
                               QLineEdit, QListWidget, QListWidgetItem, QPushButton, QScrollArea, QSplitter, QTableWidget,
                               QTableWidgetItem, QTabWidget, QVBoxLayout, QWidget)

from nims.api import TableData
from nims.api.gui import ResultEditorWindow
from nims.modlib.internal.plots.table_widget import TableScope
from nims.modlib.internal.statistics.common import dump_list, levels, load_list, numeric_columns

NONE = "(none)"
AUTO = "(automatic)"
CHOOSE = "(choose…)"
MISSING = "  (not in the table)"


def form_of(spec) -> list:
    mod = sys.modules.get(getattr(spec.func, "__module__", ""), None)
    return list(getattr(mod, "FORM", []))


class RenameTable(QWidget):
    """Columns to keep (tick), their order (▲ / ▼) and new names (editable second column)."""

    def __init__(self, on_change, parent=None):
        super().__init__(parent)
        self.on_change = on_change
        self.table = QTableWidget(0, 2)
        self.table.setHorizontalHeaderLabels(["Column (tick to keep)", "New name (optional)"])
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.verticalHeader().setVisible(False)
        self.table.setSelectionBehavior(QTableWidget.SelectRows)
        self.table.setSelectionMode(QTableWidget.SingleSelection)
        self.table.itemChanged.connect(lambda *_: self.on_change())
        buttons = QHBoxLayout()
        for text, fn in (("▲", lambda: self.move(-1)), ("▼", lambda: self.move(1)),
                         ("All", lambda: self.tick_all(True)), ("None", lambda: self.tick_all(False))):
            b = QPushButton(text)
            b.clicked.connect(fn)
            buttons.addWidget(b)
        buttons.addStretch()
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(self.table)
        lay.addLayout(buttons)

    def set_rows(self, rows: list[tuple[str, str, bool]]):
        self.table.blockSignals(True)
        self.table.setRowCount(len(rows))
        for r, (col, name, on) in enumerate(rows):
            a = QTableWidgetItem(col)
            a.setFlags(Qt.ItemIsEnabled | Qt.ItemIsSelectable | Qt.ItemIsUserCheckable)
            a.setCheckState(Qt.Checked if on else Qt.Unchecked)
            self.table.setItem(r, 0, a)
            self.table.setItem(r, 1, QTableWidgetItem(name))
        self.table.blockSignals(False)

    def rows(self) -> list[tuple[str, str, bool]]:
        return [(self.table.item(r, 0).text(), self.table.item(r, 1).text().strip(),
                 self.table.item(r, 0).checkState() == Qt.Checked) for r in range(self.table.rowCount())]

    def value(self) -> str:
        return dump_list([[c, n] for c, n, on in self.rows() if on])

    def move(self, delta: int):
        r = self.table.currentRow()
        rows = self.rows()
        if not 0 <= r < len(rows) or not 0 <= r + delta < len(rows):
            return
        rows[r], rows[r + delta] = rows[r + delta], rows[r]
        self.set_rows(rows)
        self.table.selectRow(r + delta)
        self.on_change()

    def tick_all(self, on: bool):
        self.set_rows([(c, n, on) for c, n, _ in self.rows()])
        self.on_change()


class TableFormWindow(ResultEditorWindow):
    # UI -------------------------------------------------------------------------------
    def build(self, body: QWidget):
        self.form = form_of(self.node.spec)
        self.df: pd.DataFrame | None = None
        self.controls: dict[str, QWidget] = {}
        self.rows: dict[str, tuple[QLabel, QWidget]] = {}
        self.resize(1100, 640)

        settings = QGroupBox("Settings")
        self.form_layout = QFormLayout(settings)
        self.form_layout.setFieldGrowthPolicy(QFormLayout.ExpandingFieldsGrow)
        for f in self.form:
            w = self._make(f)
            label = QLabel(f.label)
            if f.help:
                label.setToolTip(f.help)
                w.setToolTip(f.help)
            self.form_layout.addRow(label, w)
            self.controls[f.name], self.rows[f.name] = w, (label, w)
        self.input_info = QLabel()
        self.input_info.setWordWrap(True)
        self.input_info.setStyleSheet("color:#607d8b;")
        doc = QLabel(" ".join((self.node.spec.doc or "").split()).split(". Open the block")[0])
        doc.setTextFormat(Qt.PlainText)
        doc.setWordWrap(True)
        left = QWidget()
        ll = QVBoxLayout(left)
        ll.setContentsMargins(6, 0, 6, 6)
        ll.addWidget(doc)
        ll.addWidget(settings)
        ll.addWidget(self.input_info)
        ll.addStretch()

        self.conclusion = QLabel()
        self.conclusion.setWordWrap(True)
        self.conclusion.setTextFormat(Qt.RichText)
        self.conclusion.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.conclusion.setStyleSheet("font-size:10.5pt; padding:6px; background:#f5f7f8; border-radius:4px;")
        self.tabs = QTabWidget()
        self.scopes: dict[str, TableScope] = {}
        right = QWidget()
        rl = QVBoxLayout(right)
        rl.setContentsMargins(6, 0, 6, 6)
        rl.addWidget(QLabel("<b>Result</b>"))
        rl.addWidget(self.conclusion)
        rl.addWidget(self.tabs, 1)

        split = QSplitter(Qt.Horizontal)
        scroll = QScrollArea()   # the settings column scrolls when it is taller than the window
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QScrollArea.NoFrame)
        scroll.setWidget(left)
        split.addWidget(scroll)
        split.addWidget(right)
        split.setStretchFactor(1, 1)
        split.setSizes([440, 720])
        lay = QVBoxLayout(body)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(split)
        self._sync_values()

    def _make(self, f) -> QWidget:
        if f.kind in ("column", "choice") or (f.kind == "level"):
            w = QComboBox()
            w.setEditable(f.kind == "level" and not f.optional)
            if f.kind == "choice":
                for c in f.choices or []:
                    w.addItem(str(c), str(c))
            if w.isEditable():
                w.currentTextChanged.connect(lambda *_, n=f.name: self._changed(n))
            else:
                w.currentIndexChanged.connect(lambda *_, n=f.name: self._changed(n))
            return w
        if f.kind in ("columns", "levels"):
            w = QListWidget()
            w.setMaximumHeight(130)
            w.itemChanged.connect(lambda *_, n=f.name: self._changed(n))
            return w
        if f.kind == "number":
            w = QDoubleSpinBox()
            w.setDecimals(f.decimals)
            w.setRange(f.min if f.min is not None else -1e12, f.max if f.max is not None else 1e12)
            w.setSingleStep(10 ** -min(f.decimals, 2))
            w.valueChanged.connect(lambda *_, n=f.name: self._changed(n))
            return w
        if f.kind == "check":
            w = QCheckBox()
            w.toggled.connect(lambda *_, n=f.name: self._changed(n))
            return w
        if f.kind == "pick_rename":
            return RenameTable(lambda n=f.name: self._changed(n))
        w = QLineEdit()
        w.editingFinished.connect(lambda n=f.name: self._changed(n))
        return w

    # options from the input table ---------------------------------------------------------
    def on_inputs(self, inputs: dict):
        t = inputs.get("in")
        df = t.df if isinstance(t, TableData) else None
        if df is None:
            self.input_info.setText("Connect a table to the input to choose its columns.")
        else:
            self.input_info.setText(f"Input table: {len(df)} rows × {len(df.columns)} columns.")
        self.df = df
        self._sync_values()

    def _columns(self, f) -> list[str]:
        if self.df is None:
            return []
        if getattr(f, "role", "") and getattr(self, "table", None) is not None:   # columns of one role of the table
            from nims.modlib.internal.statistics.groups import id_columns
            return list(self.table.value_columns) if f.role == "value" else id_columns(self.table)
        return numeric_columns(self.df) if f.numeric else [str(c) for c in self.df.columns]

    def _levels(self, f) -> list[str]:
        col = getattr(self.params, f.depends, "") if f.depends else ""
        if self.df is None or not col or col not in self.df.columns:
            return []
        return levels(self.df[col])

    def _sync_values(self):
        """Show the block's parameters with options from the current input (no change signals)."""
        for f in self.form:
            w = self.controls[f.name]
            value = getattr(self.params, f.name)
            w.blockSignals(True)
            try:
                self._set(f, w, value)
            finally:
                w.blockSignals(False)
            label, _ = self.rows[f.name]
            show = f.show_if is None or bool(f.show_if(self.params))
            label.setVisible(show)
            w.setVisible(show)

    def _set(self, f, w, value):
        if f.kind == "choice":
            w.setCurrentIndex(max(0, w.findData(str(value))))
        elif f.kind in ("column", "level"):
            options = self._columns(f) if f.kind == "column" else self._levels(f)
            if f.optional:
                first = [("", (getattr(f, "none_label", "") or NONE) if f.kind == "column" else AUTO)]
            else:
                first = [("", CHOOSE)] if f.kind == "column" and not value else []
            items = first + [(o, o) for o in options]
            if value and value not in options:
                items.append((value, value + (MISSING if self.df is not None and f.kind == "column" else "")))
            if [w.itemData(i) for i in range(w.count())] != [d for d, _ in items]:
                w.clear()
                for d, text in items:
                    w.addItem(text, d)
            if w.isEditable():
                if w.currentText() != str(value):
                    w.setEditText(str(value))
            else:
                w.setCurrentIndex(max(w.findData(value), 0))
        elif f.kind in ("columns", "levels"):
            options = self._columns(f) if f.kind == "columns" else self._levels(f)
            chosen = [str(v) for v in load_list(value)]
            names = options + [c for c in chosen if c not in options]
            if [w.item(i).text() for i in range(w.count())] != names:
                w.clear()
                for n in names:
                    item = QListWidgetItem(n)
                    item.setFlags(Qt.ItemIsEnabled | Qt.ItemIsUserCheckable)
                    if n not in options and self.df is not None:
                        item.setForeground(Qt.red)
                        item.setToolTip("not in the input table")
                    w.addItem(item)
            for i in range(w.count()):
                item = w.item(i)
                item.setCheckState(Qt.Checked if item.text() in chosen else Qt.Unchecked)
        elif f.kind == "number":
            w.setValue(float(value))
        elif f.kind == "check":
            w.setChecked(bool(value))
        elif f.kind == "pick_rename":
            if w.value() == (value or "") and w.table.rowCount() and self._rename_columns_known(w):
                return
            chosen = [(e[0], e[1] if len(e) > 1 else "") if isinstance(e, list) else (str(e), "")
                      for e in load_list(value)]
            names = {c for c, _ in chosen}
            rows = [(c, n, True) for c, n in chosen]
            rows += [(c, "", not chosen) for c in self._columns(f) if c not in names]
            w.set_rows(rows)
        elif w.text() != str(value):
            w.setText(str(value))

    def _rename_columns_known(self, w) -> bool:
        return self.df is None or {c for c, _, _ in w.rows()} >= {str(c) for c in self.df.columns}

    # writing --------------------------------------------------------------------------------
    def _value(self, f):
        w = self.controls[f.name]
        if f.kind == "choice" or (f.kind in ("column", "level") and not w.isEditable()):
            return w.currentData() if w.currentData() is not None else ""
        if f.kind == "level":
            text = w.currentText()
            return text[:-len(MISSING)] if text.endswith(MISSING) else text
        if f.kind in ("columns", "levels"):
            return dump_list([w.item(i).text() for i in range(w.count()) if w.item(i).checkState() == Qt.Checked])
        if f.kind == "number":
            return float(w.value())
        if f.kind == "check":
            return bool(w.isChecked())
        if f.kind == "pick_rename":
            return w.value()
        return w.text()

    def _changed(self, name: str):
        try:
            f = next(f for f in self.form if f.name == name)
            value = self._value(f)
        except (StopIteration, RuntimeError):  # window closing
            return
        if value != getattr(self.params, name):
            changes = {name: value}
            for g in self.form:  # values of the previous column no longer apply
                if g.depends == name and getattr(self.params, g.name):
                    changes[g.name] = ""
            self.set_params(**changes)
            self._sync_values()  # dependent lists (values of a column) and visibility

    def set_field(self, name: str, value):
        """Set one field as if chosen in the window (tests / scripts)."""
        if isinstance(value, (list, tuple)):
            value = dump_list(value)
        self.set_params(**{name: value})
        self._sync_values()

    # result ----------------------------------------------------------------------------------
    def on_outputs(self, outputs: dict):
        tables = {k: v for k, v in outputs.items() if isinstance(v, TableData)}
        for port, t in tables.items():
            if port in self.scopes:
                self.scopes[port].update_data(t)
            else:
                self.scopes[port] = TableScope(t)
                self.tabs.addTab(self.scopes[port], port if len(outputs) > 1 else "Result table")
        lines = []
        for port, t in tables.items():
            if "conclusion" not in t.df.columns:
                continue
            cols = list(t.df.columns)
            for _, row in t.df.head(12).iterrows():
                who = [str(row[c]) for c in cols[:cols.index("x")]] if "x" in cols else []  # correlation groups
                if "variable" in cols:   # what the row is about: the columns before it (e.g. band) and the variable
                    who += [str(row[c]) for c in cols[:cols.index("variable")] if c not in ("x", "y")]
                    who.append(str(row["variable"]))
                if port == "posthoc":
                    who.append(f"{row['group A']} vs {row['group B']}")
                head = f"<b>{html.escape(' · '.join(who))}:</b> " if who else ""
                lines.append(head + html.escape(str(row["conclusion"])))
        if not lines:
            n = sum(t.n_rows for t in tables.values())
            lines = [f"Output table: {n} rows. Open it with right-click → View ▸ Table view, or save it with a Save block "
                     f"(CSV / Excel)."]
        self.conclusion.setStyleSheet("font-size:10.5pt; padding:6px; background:#f5f7f8; border-radius:4px;")
        self.conclusion.setText("<br>".join(lines))

    def on_error(self, message: str):
        self.conclusion.setStyleSheet("font-size:10.5pt; padding:6px; background:#ffebee; color:#c62828; "
                                      "border-radius:4px;")
        self.conclusion.setText(html.escape(message))

    def conclusion_text(self) -> str:
        return self.conclusion.text()
