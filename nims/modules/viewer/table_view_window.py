"""Widget of the Table view block: a result table to read, search, filter and summarise.

Click a header to sort. Search finds text in any column. Filter keeps the rows where a column (picked from the
list) compares to a value (=, ≠, >, ≥, <, ≤, contains). Columns ▸ ticks which columns are shown. Summary adds,
under the table, n / mean / SD / min / max of every shown number column. Decimals sets how numbers are written
(sorting always uses the full number). Colour numbers shades each number column from its lowest (blue) to its
highest value (red). Copy puts the shown rows on the clipboard (tab-separated: paste into Excel).
Every choice is kept when the table updates (Live mode). Save the table itself with a Save block (CSV / Excel).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from PySide6.QtCore import Qt
from PySide6.QtGui import QBrush, QColor, QGuiApplication
from PySide6.QtWidgets import (QCheckBox, QComboBox, QHeaderView, QLabel, QLineEdit, QPushButton, QSplitter,
                               QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget)

from nims.framework.datatype import TableData
from nims.modules.viewer.table_view import BLOCK_NAME

from nims.framework.gui.views.registry import register_view
from nims.framework.gui.widgets.channel_checklist import ChannelChecklist
from nims.modlib.internal.plots.plot_helpers import controls_row

MAX_ROWS = 20000
OPS = ["=", "≠", ">", "≥", "<", "≤", "contains"]
NO_FILTER = "(no filter)"
AUTO_DEC = "Auto"


def filter_rows(df: pd.DataFrame, search: str, column: str, op: str, value: str) -> pd.DataFrame:
    """Rows containing `search` (any column, case-insensitive) and where `column` `op` `value`."""
    out = df
    if search.strip():
        text = search.strip().lower()
        hit = np.zeros(len(out), bool)
        for c in out.columns:
            hit |= out[c].astype(str).str.lower().str.contains(text, regex=False).to_numpy()
        out = out[hit]
    if column in out.columns and value.strip():
        col = out[column]
        if op == "contains":
            return out[col.astype(str).str.contains(value.strip(), case=False, regex=False).to_numpy()]
        num = pd.to_numeric(col, errors="coerce")
        try:
            v = float(value)
            left = num
        except ValueError:
            v, left = value.strip(), col.astype(str)
        mask = {"=": left == v, "≠": left != v, ">": left > v, "≥": left >= v, "<": left < v, "≤": left <= v}[op]
        out = out[np.asarray(mask, bool)]
    return out


def number_text(v: float, decimals: str) -> str:
    if decimals == AUTO_DEC:
        return f"{v:.6g}"
    return f"{v:.{int(decimals)}f}"


class _Cell(QTableWidgetItem):
    """Sorts by its number (Qt.UserRole) when it has one."""

    def __lt__(self, other):
        a, b = self.data(Qt.UserRole), other.data(Qt.UserRole)
        if isinstance(a, (int, float)) and isinstance(b, (int, float)):
            return a < b
        return self.text() < other.text()      # (super().__lt__ would call back into this)


class TableScope(QWidget):
    def __init__(self, data: TableData, parent=None):
        super().__init__(parent)
        self.data = data
        self.info = QLabel()
        self.info.setStyleSheet("color:#607d8b; padding:2px 4px;")
        self.table = QTableWidget()
        self.table.setSortingEnabled(True)
        self.table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Interactive)
        self.summary = QTableWidget()
        self.summary.setEditTriggers(QTableWidget.NoEditTriggers)
        self.summary.setMaximumHeight(170)
        self.summary.setVisible(False)
        self.search = QLineEdit()
        self.search.setPlaceholderText("Search all columns…")
        self.search.textChanged.connect(lambda _: self.redraw())
        self.f_col = QComboBox()
        self.f_op = QComboBox()
        self.f_op.addItems(OPS)
        self.f_value = QLineEdit()
        self.f_value.setPlaceholderText("value")
        self.f_value.setMaximumWidth(120)
        for w in (self.f_col, self.f_op):
            w.currentIndexChanged.connect(lambda _: self.redraw())
        self.f_value.textChanged.connect(lambda _: self.redraw())
        self.decimals = QComboBox()
        self.decimals.addItems([AUTO_DEC] + [str(k) for k in range(7)])
        self.decimals.currentIndexChanged.connect(lambda _: self.redraw())
        self.sum_box = QCheckBox("Summary")
        self.sum_box.toggled.connect(lambda on: (self.summary.setVisible(on), self.redraw()))
        self.colour = QCheckBox("Colour numbers")
        self.colour.toggled.connect(lambda _: self.redraw())
        copy = QPushButton("Copy")
        copy.setToolTip("Copy the shown rows (tab-separated) to paste into Excel")
        copy.clicked.connect(self.copy)
        self.columns = ChannelChecklist(title="Columns")
        self.columns.changed.connect(self.redraw)
        body = QSplitter(Qt.Vertical)
        body.addWidget(self.table)
        body.addWidget(self.summary)
        lay = QVBoxLayout(self)
        lay.addLayout(controls_row(self.search, "Filter", self.f_col, self.f_op, self.f_value, "Decimals",
                                   self.decimals, self.sum_box, self.colour, copy))
        lay.addWidget(self.columns)
        lay.addWidget(self.info)
        lay.addWidget(body, 1)
        self.update_data(data)

    def update_data(self, data: TableData):
        """New table: keep the search, the filter, the shown columns and the other choices."""
        self.data = data
        cols = [str(c) for c in data.df.columns]
        keep = self.f_col.currentText()
        self.f_col.blockSignals(True)
        self.f_col.clear()
        self.f_col.addItems([NO_FILTER] + cols)
        self.f_col.setCurrentIndex(max(self.f_col.findText(keep), 0))
        self.f_col.blockSignals(False)
        self.columns.blockSignals(True)
        self.columns.set_channels(cols)
        self.columns.blockSignals(False)
        self.redraw()

    def shown(self) -> pd.DataFrame:
        """The rows and columns shown (after search, filter and the column ticks)."""
        df = self.data.df.copy()
        df.columns = [str(c) for c in df.columns]
        col = self.f_col.currentText()
        df = filter_rows(df, self.search.text(), col if col != NO_FILTER else "", self.f_op.currentText(),
                         self.f_value.text())
        keep = [c for c in self.columns.checked() if c in df.columns]
        return df[keep]

    def redraw(self):
        df_all = self.data.df
        df = self.shown()
        part = df.head(MAX_ROWS)
        dec = self.decimals.currentText()
        self.table.setSortingEnabled(False)
        self.table.clear()
        self.table.setColumnCount(len(part.columns))
        self.table.setRowCount(len(part))
        self.table.setHorizontalHeaderLabels(list(part.columns))
        for c, col in enumerate(part.columns):
            values = part[col].to_numpy()
            numeric = pd.api.types.is_numeric_dtype(part[col]) and not pd.api.types.is_bool_dtype(part[col])
            finite = pd.to_numeric(part[col], errors="coerce").to_numpy(dtype=float) if numeric else None
            lo = float(np.nanmin(finite)) if numeric and np.isfinite(finite).any() else 0.0
            hi = float(np.nanmax(finite)) if numeric and np.isfinite(finite).any() else 1.0
            for r, v in enumerate(values):
                if isinstance(v, (int, float, np.integer, np.floating)) and not isinstance(v, (bool, np.bool_)):
                    fv = float(v)
                    item = _Cell("–" if not np.isfinite(fv) else
                                 (str(int(v)) if isinstance(v, (int, np.integer)) else number_text(fv, dec)))
                    item.setData(Qt.UserRole, fv if np.isfinite(fv) else float("inf"))
                    item.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
                    if self.colour.isChecked() and np.isfinite(fv) and hi > lo:
                        k = (fv - lo) / (hi - lo)
                        item.setBackground(QBrush(QColor.fromHsvF(0.66 * (1 - k), 0.35, 1.0)))
                else:
                    item = _Cell("" if v is None else str(v))
                self.table.setItem(r, c, item)
        self.table.setSortingEnabled(True)
        self.table.resizeColumnsToContents()
        if self.sum_box.isChecked():
            self._summary(df)
        more = f" (first {MAX_ROWS} shown)" if len(df) > MAX_ROWS else ""
        self.info.setText(f"{len(df)} of {len(df_all)} rows × {len(df.columns)} of {len(df_all.columns)} columns{more}"
                          f" — click a header to sort. Save it with a Save block (CSV / Excel).")

    def _summary(self, df: pd.DataFrame):
        num = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c]) and not pd.api.types.is_bool_dtype(df[c])]
        stats = ["n", "mean", "SD", "min", "max"]
        self.summary.clear()
        self.summary.setRowCount(len(stats))
        self.summary.setColumnCount(len(num))
        self.summary.setHorizontalHeaderLabels(num)
        self.summary.setVerticalHeaderLabels(stats)
        dec = self.decimals.currentText()
        for c, col in enumerate(num):
            x = pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=float)
            x = x[np.isfinite(x)]
            vals = [len(x), x.mean() if len(x) else np.nan, x.std(ddof=1) if len(x) > 1 else np.nan,
                    x.min() if len(x) else np.nan, x.max() if len(x) else np.nan]
            for r, v in enumerate(vals):
                text = str(v) if r == 0 else ("–" if not np.isfinite(v) else number_text(float(v), dec))
                item = QTableWidgetItem(text)
                item.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
                self.summary.setItem(r, c, item)
        self.summary.resizeColumnsToContents()

    def copy(self) -> str:
        """The shown rows as tab-separated text, also put on the clipboard."""
        text = self.shown().to_csv(sep="\t", index=False)
        QGuiApplication.clipboard().setText(text)
        return text


@register_view(BLOCK_NAME, order=10)
def open_table(data: TableData, title: str, parent):
    return TableScope(data, parent)
