"""Scope: result table (rows × columns), sortable by clicking a column header."""
from __future__ import annotations

import numpy as np
from PySide6.QtWidgets import QHeaderView, QLabel, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget

from nims.data import TableData

from .registry import register_scope

MAX_ROWS = 20000


class TableScope(QWidget):
    def __init__(self, data: TableData, parent=None):
        super().__init__(parent)
        self.info = QLabel()
        self.info.setStyleSheet("color:#607d8b; padding:2px 4px;")
        self.table = QTableWidget()
        self.table.setSortingEnabled(True)
        self.table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Interactive)
        lay = QVBoxLayout(self)
        lay.addWidget(self.info)
        lay.addWidget(self.table)
        self.update_data(data)

    def update_data(self, data: TableData):
        self.data = data
        df = data.df
        shown = df.head(MAX_ROWS)
        self.table.setSortingEnabled(False)
        self.table.clear()
        self.table.setColumnCount(len(df.columns))
        self.table.setRowCount(len(shown))
        self.table.setHorizontalHeaderLabels([str(c) for c in df.columns])
        for c, col in enumerate(df.columns):
            values = shown[col].to_numpy()
            for r, v in enumerate(values):
                item = QTableWidgetItem()
                if isinstance(v, (int, float, np.integer, np.floating)) and not isinstance(v, bool):
                    item.setData(0, float(v) if isinstance(v, (float, np.floating)) else int(v))
                else:
                    item.setText("" if v is None else str(v))
                self.table.setItem(r, c, item)
        self.table.setSortingEnabled(True)
        self.table.resizeColumnsToContents()
        more = f" (first {MAX_ROWS} shown)" if len(df) > MAX_ROWS else ""
        self.info.setText(f"{len(df)} rows × {len(df.columns)} columns{more} — click a header to sort. "
                          f"Save it with a Save block (CSV / Excel).")


@register_scope("Table", TableData, order=10)
def open_table(data: TableData, title: str, parent):
    return TableScope(data, parent)
