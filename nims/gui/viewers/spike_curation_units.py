"""Spike Curation part: every unit of every channel in one table, with the unit actions.

Columns: channel, unit, label (good / MUA / noise / unsorted), spikes, firing rate, ISI violations, SNR, peak to
peak, isolation distance, L-ratio, silhouette. Click a column to sort; pick several rows with Ctrl / Shift.
Values past the limits set in the block (default: ISI violations > 1 %, SNR < 3, isolation < 20,
L-ratio > 0.05) are red.
The table is refreshed in place: the picked units and the sort order stay.

Buttons (and keys): Good (G), MUA (U), Noise (N), Unsorted; Merge (M) the picked units of one channel;
Split a unit into n.
"""
from __future__ import annotations

import math

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QBrush, QColor
from PySide6.QtWidgets import (QAbstractItemView, QCheckBox, QComboBox, QHBoxLayout, QHeaderView, QLabel,
                               QPushButton, QSpinBox, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget)

COLUMNS = ["Ch", "Unit", "Label", "Spikes", "Rate (Hz)", "ISI viol (%)", "SNR", "P2P (µV)", "Isolation",
           "L-ratio", "Silhouette"]
GROUP_COLORS = {"good": QColor("#e8f5e9"), "mua": QColor("#fff8e1"), "noise": QColor("#eceff1")}
RED = QColor("#c62828")
FILTERS = ["All units", "unsorted", "good", "mua", "noise"]


DEFAULT_LIMITS = {"isi_viol": 1.0, "snr": 3.0, "iso": 20.0, "lratio": 0.05}


def _bad(key, v, limits: dict) -> bool:
    if v is None or (isinstance(v, float) and math.isnan(v)) or key not in limits:
        return False
    lim = limits[key]
    return v > lim if key in ("isi_viol", "lratio") else v < lim


def limits_text(limits: dict) -> str:
    return (f"Red: ISI violations > {limits['isi_viol']:g} %, SNR < {limits['snr']:g}, "
            f"isolation < {limits['iso']:g}, L-ratio > {limits['lratio']:g} (limits in the block settings)")


class _Num(QTableWidgetItem):
    """Sorts by number (empty / n/a last)."""

    def __lt__(self, other):
        a, b = self.data(Qt.UserRole + 1), other.data(Qt.UserRole + 1)
        a = math.inf if a is None else a
        b = math.inf if b is None else b
        return a < b


class UnitTable(QWidget):
    unitsSelected = Signal(list)          # [(channel, label)]
    labelRequested = Signal(str)          # "good" / "mua" / "noise" / "unsorted"
    mergeRequested = Signal()
    splitRequested = Signal(int)          # into n

    def __init__(self, parent=None):
        super().__init__(parent)
        self._keys: list = []
        self._updating = False
        self.table = QTableWidget(0, len(COLUMNS))
        self.table.setHorizontalHeaderLabels(COLUMNS)
        self.table.verticalHeader().setVisible(False)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        self.table.setSortingEnabled(True)
        self.table.itemSelectionChanged.connect(self._selection_changed)
        self.filter = QComboBox()
        self.filter.addItems(FILTERS)
        self.filter.currentIndexChanged.connect(lambda _: self._apply_filter())
        self.only_current = QCheckBox("Current channel only")
        self.only_current.toggled.connect(lambda _: self._apply_filter())
        self.current = None
        buttons = QHBoxLayout()
        for text, group, key in (("Good", "good", "G"), ("MUA", "mua", "U"), ("Noise", "noise", "N"),
                                 ("Unsorted", "unsorted", "")):
            b = QPushButton(f"{text} ({key})" if key else text)
            b.setToolTip(f"Label the picked units {text.lower()}")
            b.clicked.connect(lambda _=False, g=group: self.labelRequested.emit(g))
            buttons.addWidget(b)
        self.merge = QPushButton("Merge (M)")
        self.merge.setToolTip("Join the picked units of one channel into one unit")
        self.merge.clicked.connect(self.mergeRequested)
        self.split_n = QSpinBox()
        self.split_n.setRange(2, 6)
        self.split = QPushButton("Split into")
        self.split.setToolTip("Divide the picked unit into this many units (KMeans on its PCA)")
        self.split.clicked.connect(lambda: self.splitRequested.emit(int(self.split_n.value())))
        units_row = QHBoxLayout()
        units_row.addWidget(self.merge)
        units_row.addStretch()
        units_row.addWidget(self.split)
        units_row.addWidget(self.split_n)
        top = QHBoxLayout()
        top.addWidget(QLabel("Show"))
        top.addWidget(self.filter)
        top.addWidget(self.only_current)
        top.addStretch()
        self.limits = dict(DEFAULT_LIMITS)
        hint = QLabel(limits_text(self.limits))
        hint.setStyleSheet("color:#78909c;")
        hint.setWordWrap(True)
        self.hint = hint
        lay = QVBoxLayout(self)
        lay.setContentsMargins(2, 2, 2, 2)
        lay.addLayout(top)
        lay.addWidget(self.table, 1)
        lay.addWidget(hint)
        lay.addLayout(buttons)
        lay.addLayout(units_row)
        self._selection_changed()

    # rows ---------------------------------------------------------------------------------------------
    def update_units(self, metrics: list, names: dict, sil: dict | None = None, limits: dict | None = None):
        """metrics rows (curated output); names: {channel: text}; sil: {(channel, label): value} known so far;
        limits: {"isi_viol", "snr", "iso", "lratio"} for the red marks."""
        if limits is not None:
            self.limits = dict(limits)
            self.hint.setText(limits_text(self.limits))
        keep = set(self.selected())
        self._updating = True
        sort_col = self.table.horizontalHeader().sortIndicatorSection()
        sort_order = self.table.horizontalHeader().sortIndicatorOrder()
        self.table.setSortingEnabled(False)
        self.table.setRowCount(len(metrics))
        self._keys = []
        for r, m in enumerate(metrics):
            ch, k = m["channel"], int(m["label"])
            self._keys.append((ch, k))
            s = (sil or {}).get((ch, k), m.get("sil"))
            values = [(names.get(ch, str(ch)), ch if isinstance(ch, (int, float)) else None), (str(k), k),
                      (m.get("group", "unsorted"), None), (str(m.get("n", "")), m.get("n")),
                      self._num(m.get("rate_hz"), 2), self._num(m.get("isi_viol"), 2), self._num(m.get("snr"), 1),
                      self._num(m.get("p2p"), 1), self._num(m.get("iso"), 1), self._num(m.get("lratio"), 3),
                      self._num(s, 2)]
            keys = [None, None, None, None, "rate", "isi_viol", "snr", None, "iso", "lratio", None]
            bg = GROUP_COLORS.get(m.get("group"))
            for col, ((text, num), key) in enumerate(zip(values, keys)):
                item = _Num(text)
                item.setData(Qt.UserRole + 1, num)
                item.setData(Qt.UserRole, (ch, k))
                if col >= 3:
                    item.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
                if key and _bad(key, num, self.limits):
                    item.setForeground(QBrush(RED))
                if bg is not None:
                    item.setBackground(QBrush(bg))
                self.table.setItem(r, col, item)
        self.table.setSortingEnabled(True)
        self.table.sortItems(sort_col, sort_order)
        self._apply_filter()
        self._select(keep)
        self._updating = False

    @staticmethod
    def _num(v, decimals):
        if v is None or (isinstance(v, float) and math.isnan(v)):
            return "–", None
        return f"{v:.{decimals}f}", float(v)

    def _row_key(self, row):
        item = self.table.item(row, 0)
        return item.data(Qt.UserRole) if item is not None else None

    def _apply_filter(self):
        f = self.filter.currentText()
        for r in range(self.table.rowCount()):
            key = self._row_key(r)
            group = self.table.item(r, 2).text() if self.table.item(r, 2) else ""
            hide = (f != FILTERS[0] and group != f) or (self.only_current.isChecked() and key and key[0] != self.current)
            self.table.setRowHidden(r, bool(hide))

    def set_current_channel(self, ch):
        self.current = ch
        if self.only_current.isChecked():
            self._apply_filter()

    # selection ------------------------------------------------------------------------------------------
    def selected(self) -> list:
        rows = sorted({i.row() for i in self.table.selectedIndexes()})
        return [self._row_key(r) for r in rows if self._row_key(r) is not None]

    def _select(self, keys):
        self.table.blockSignals(True)
        self.table.clearSelection()
        mode = self.table.selectionMode()
        self.table.setSelectionMode(QAbstractItemView.MultiSelection)
        for r in range(self.table.rowCount()):
            if self._row_key(r) in keys:
                self.table.selectRow(r)
        self.table.setSelectionMode(mode)
        self.table.blockSignals(False)
        self._enable()

    def select_units(self, keys: list):
        self._select(set(keys))
        rows = [r for r in range(self.table.rowCount()) if self._row_key(r) in set(keys)]
        if rows:
            self.table.scrollToItem(self.table.item(rows[0], 0))

    def _enable(self):
        sel = self.selected()
        same_channel = len({k[0] for k in sel}) == 1
        self.merge.setEnabled(len(sel) >= 2 and same_channel)
        self.split.setEnabled(len(sel) == 1)

    def _selection_changed(self):
        self._enable()
        if not self._updating:
            self.unitsSelected.emit(self.selected())
