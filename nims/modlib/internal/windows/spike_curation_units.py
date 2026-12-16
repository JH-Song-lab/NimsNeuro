"""Spike Curation part: every unit of every channel in one table, with the unit actions.

Columns: channel, unit (with its colour), label (good / MUA / noise / unsorted), spikes, firing rate, ISI
violations, SNR, peak to peak, isolation distance, L-ratio, silhouette, presence ratio, amplitude cutoff, d′
(nims/modlib/internal/spike/unit_quality.py). Click a column to sort.
Values past the limits set in the block (default: ISI violations > 1 %, SNR < 3, isolation < 20,
L-ratio > 0.05) are red.
Picking units: the check box in front of each unit adds / removes it (units of one channel at a time: checking
one on another channel unchecks the others); a click elsewhere on a row picks only that unit. Picked rows are
bold. The table is refreshed in place: the picked units and the sort order stay.
Speed (hundreds of units): the table is rebuilt only when what it shows changed (another result, limits, colours,
names) — not when units are picked or the result is delivered again; ticking a unit changes only the rows whose tick
changed, silhouettes arriving later fill only their cells, and column widths are fitted once per rebuild (a
"fit to contents" header would measure every row again after each cell).

Buttons (and keys): Good (G), MUA (U), Noise (N), Unsorted; Merge (M) the picked units of one channel;
Split a unit into n; Colour ▾ of the picked units (the same unit number has that colour on every channel;
"Palette colour" goes back); Renumber a unit (a number already taken: the two units swap numbers).
"""
from __future__ import annotations

import math

from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtGui import QAction, QBrush, QColor, QIcon, QPixmap
from PySide6.QtWidgets import (QAbstractItemView, QCheckBox, QColorDialog, QComboBox, QHBoxLayout, QHeaderView,
                               QLabel, QMenu, QPushButton, QSpinBox, QTableWidget, QTableWidgetItem, QToolButton,
                               QVBoxLayout, QWidget)

from nims.modlib.internal.windows.spike_curation_views import unit_color

COLUMNS = ["Ch", "Unit", "Label", "Spikes", "Rate (Hz)", "ISI viol (%)", "SNR", "P2P (µV)", "Isolation",
           "L-ratio", "Silhouette", "Presence", "Amp. cutoff", "d′"]
TIPS = {"Presence": "Share of the recording (60 s bins) in which the unit fires: low = lost or drifted",
        "Amp. cutoff": "Estimated share of the unit's spikes missed below the detection threshold (0 … 0.5)",
        "d′": "Separation from the other spikes of the channel along the best direction (higher = better)"}
GROUP_COLORS = {"good": QColor("#e8f5e9"), "mua": QColor("#fff8e1"), "noise": QColor("#eceff1")}
RED = QColor("#c62828")
FILTERS = ["All units", "unsorted", "good", "mua", "noise"]
MAX_UNIT = 999


DEFAULT_LIMITS = {"isi_viol": 1.0, "snr": 3.0, "iso": 20.0, "lratio": 0.05}


def _bad(key, v, limits: dict) -> bool:
    if v is None or (isinstance(v, float) and math.isnan(v)) or key not in limits:
        return False
    lim = limits[key]
    return v > lim if key in ("isi_viol", "lratio") else v < lim


def limits_text(limits: dict) -> str:
    return (f"Red: ISI violations > {limits['isi_viol']:g} %, SNR < {limits['snr']:g}, "
            f"isolation < {limits['iso']:g}, L-ratio > {limits['lratio']:g} (limits in the block settings)")


def swatch(color: QColor, size: int = 12) -> QIcon:
    pm = QPixmap(size, size)
    pm.fill(color)
    return QIcon(pm)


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
    colorRequested = Signal(str)          # "#rrggbb" for the picked units, "" = the palette colour again
    renumberRequested = Signal(int)       # the picked unit's new number

    def __init__(self, parent=None):
        super().__init__(parent)
        self._keys: list = []
        self._updating = False
        self._toggled = False      # a check box was just clicked (its row click must not pick only that unit)
        self._colors: dict = {}    # (channel, label) -> QColor shown
        self._shown = None         # what the table was last built from (rebuilt only when this changes)
        self._ticked: set = set()  # units ticked now
        self.table = QTableWidget(0, len(COLUMNS))
        self.table.setHorizontalHeaderLabels(COLUMNS)
        for col, name in enumerate(COLUMNS):
            if name in TIPS:
                self.table.horizontalHeaderItem(col).setToolTip(TIPS[name])
        self.table.verticalHeader().setVisible(False)
        self.table.setSelectionMode(QAbstractItemView.NoSelection)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Interactive)   # fitted once per rebuild
        self.table.setSortingEnabled(True)
        self.table.itemChanged.connect(self._item_changed)
        self.table.cellClicked.connect(self._cell_clicked)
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
        self.color_button = QToolButton()
        self.color_button.setText("Colour")
        self.color_button.setToolTip("Colour of the picked units (a unit number has its colour on every channel)")
        self.color_button.setPopupMode(QToolButton.InstantPopup)
        menu = QMenu(self.color_button)
        choose, palette = QAction("Choose colour…", menu), QAction("Palette colour", menu)
        choose.triggered.connect(self.choose_color)
        palette.triggered.connect(lambda: self.colorRequested.emit(""))
        menu.addAction(choose)
        menu.addAction(palette)
        self.color_button.setMenu(menu)
        self.number = QSpinBox()
        self.number.setRange(0, MAX_UNIT)
        self.number.setToolTip("The picked unit's new number (taken by another unit: the two swap numbers)")
        self.renumber = QPushButton("Renumber")
        self.renumber.setToolTip("Give the picked unit the number on the left (a number already taken: the two "
                                 "units swap numbers)")
        self.renumber.clicked.connect(lambda: self.renumberRequested.emit(int(self.number.value())))
        units_row = QHBoxLayout()
        units_row.addWidget(self.merge)
        units_row.addWidget(self.split)
        units_row.addWidget(self.split_n)
        units_row.addStretch()
        units_row.addWidget(self.color_button)
        units_row.addWidget(self.renumber)
        units_row.addWidget(self.number)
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
        self._enable()

    # rows ---------------------------------------------------------------------------------------------
    def update_units(self, metrics: list, names: dict, sil: dict | None = None, limits: dict | None = None,
                     colors: dict | None = None):
        """metrics rows (curated output); names: {channel: text}; sil: {(channel, label): value} known so far;
        limits: {"isi_viol", "snr", "iso", "lratio"} for the red marks; colors: the user's unit colours."""
        if limits is not None:
            self.limits = dict(limits)
            self.hint.setText(limits_text(self.limits))
        shown = (id(metrics), len(metrics), tuple(sorted(self.limits.items())),
                 tuple(sorted((colors or {}).items())), tuple(sorted(names.items(), key=str)))
        if shown == self._shown:            # the same rows: only silhouettes may be new
            self.update_silhouettes(sil or {})
            return
        self._shown = shown
        keep = set(self.selected())
        self._updating = True
        sort_col = self.table.horizontalHeader().sortIndicatorSection()
        sort_order = self.table.horizontalHeader().sortIndicatorOrder()
        self.table.setSortingEnabled(False)
        self.table.setUpdatesEnabled(False)
        self.table.blockSignals(True)
        self._ticked = set()
        self.table.setRowCount(len(metrics))
        self._keys = []
        top: dict = {}
        for m in metrics:
            top[m["channel"]] = max(top.get(m["channel"], -1), int(m["label"]))
        self._colors = {}
        for r, m in enumerate(metrics):
            ch, k = m["channel"], int(m["label"])
            self._keys.append((ch, k))
            self._colors[(ch, k)] = unit_color(k, top[ch] + 1, colors=colors)
            s = (sil or {}).get((ch, k), m.get("sil"))
            values = [(names.get(ch, str(ch)), ch if isinstance(ch, (int, float)) else None), (str(k), k),
                      (m.get("group", "unsorted"), None), (str(m.get("n", "")), m.get("n")),
                      self._num(m.get("rate_hz"), 2), self._num(m.get("isi_viol"), 2), self._num(m.get("snr"), 1),
                      self._num(m.get("p2p"), 1), self._num(m.get("iso"), 1), self._num(m.get("lratio"), 3),
                      self._num(s, 2), self._num(m.get("presence"), 2), self._num(m.get("amp_cutoff"), 3),
                      self._num(m.get("d_prime"), 2)]
            keys = [None, None, None, None, "rate", "isi_viol", "snr", None, "iso", "lratio", None, None, None, None]
            bg = GROUP_COLORS.get(m.get("group"))
            for col, ((text, num), key) in enumerate(zip(values, keys)):
                item = _Num(text)
                item.setData(Qt.UserRole + 1, num)
                item.setData(Qt.UserRole, (ch, k))
                if col == 0:
                    item.setFlags(item.flags() | Qt.ItemIsUserCheckable)
                    item.setCheckState(Qt.Unchecked)
                    item.setToolTip("Tick to add this unit to the picked units (one channel at a time)")
                if col == 1:
                    item.setIcon(swatch(self._colors[(ch, k)]))
                if col >= 3:
                    item.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
                if key and _bad(key, num, self.limits):
                    item.setForeground(QBrush(RED))
                if bg is not None:
                    item.setBackground(QBrush(bg))
                self.table.setItem(r, col, item)
        self.table.blockSignals(False)
        self.table.setSortingEnabled(True)
        self.table.sortItems(sort_col, sort_order)
        self.table.resizeColumnsToContents()
        self.table.setUpdatesEnabled(True)
        self._apply_filter()
        self._select(keep)
        self._updating = False

    def update_silhouettes(self, sil: dict):
        """Fill the silhouette cells of the units in `sil` {(channel, label): value} (no rebuild)."""
        if not sil:
            return
        col = COLUMNS.index("Silhouette")
        was, self._updating = self._updating, True
        self.table.setSortingEnabled(False)
        for r in range(self.table.rowCount()):
            key = self._row_key(r)
            if key not in sil:
                continue
            item = self.table.item(r, col)
            text, num = self._num(sil[key], 2)
            if item is not None and item.text() != text:
                item.setText(text)
                item.setData(Qt.UserRole + 1, num)
        self.table.setSortingEnabled(True)
        self._updating = was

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

    def color_of(self, key) -> QColor | None:
        return self._colors.get(key)

    # picking (check boxes) ------------------------------------------------------------------------------
    def selected(self) -> list:
        """The picked (ticked) units [(channel, label)], in the table's order."""
        out = []
        for r in range(self.table.rowCount()):
            item = self.table.item(r, 0)
            if item is not None and item.checkState() == Qt.Checked:
                out.append(item.data(Qt.UserRole))
        return out

    def _select(self, keys):
        """Tick exactly these units (no signal); only the rows whose tick changes are touched."""
        keys = set(keys)
        was, self._updating = self._updating, True
        sorting = self.table.isSortingEnabled()
        self.table.setSortingEnabled(False)          # a changed cell would otherwise re-sort the table
        for r in range(self.table.rowCount()):
            key = self._row_key(r)
            on = key in keys
            first = self.table.item(r, 0)
            if first is None or (first.checkState() == Qt.Checked) == on and (key in self._ticked) == on:
                continue
            for col in range(self.table.columnCount()):
                item = self.table.item(r, col)
                if item is None:
                    continue
                if col == 0:
                    item.setCheckState(Qt.Checked if on else Qt.Unchecked)
                font = item.font()
                font.setBold(on)
                item.setFont(font)
        present = set(self._keys)
        self._ticked = {k for k in keys if k in present}
        self.table.setSortingEnabled(sorting)
        self._updating = was
        self._enable()

    def select_units(self, keys: list):
        self._select(set(keys))
        rows = [r for r in range(self.table.rowCount()) if self._row_key(r) in set(keys)]
        if rows:
            self.table.scrollToItem(self.table.item(rows[0], 0))

    def _item_changed(self, item):
        if self._updating or item.column() != 0:
            return
        self._toggled = True               # the row click that follows (mouse) must not pick only this unit
        QTimer.singleShot(0, lambda: setattr(self, "_toggled", False))   # (Space: no click follows)
        key = item.data(Qt.UserRole)
        keys = set(self.selected())
        if item.checkState() == Qt.Checked:
            keys = {k for k in keys if k[0] == key[0]} | {key}     # one channel at a time
        else:
            keys.discard(key)
        self._select(keys)
        self.unitsSelected.emit(self.selected())

    def _cell_clicked(self, row, col):
        if self._toggled:              # the click was on the check box: done
            self._toggled = False
            return
        key = self._row_key(row)
        if key is None:
            return
        if col == 0:                   # on the channel name: like the check box
            item = self.table.item(row, 0)
            item.setCheckState(Qt.Unchecked if item.checkState() == Qt.Checked else Qt.Checked)
            self._toggled = False
            return
        self._select({key})
        self.unitsSelected.emit(self.selected())

    def set_shapes(self, on: bool):
        """Whether the spikes have waveforms: Split (KMeans on the waveforms' PCA) needs them."""
        self._shapes = bool(on)
        self.split.setToolTip("Divide the picked unit into this many units (KMeans on its PCA)" if on else
                              "These spikes have no waveforms (spike times only): nothing to split them by")
        self._enable()

    def _enable(self):
        sel = self.selected()
        same_channel = len({k[0] for k in sel}) == 1
        self.merge.setEnabled(len(sel) >= 2 and same_channel)
        self.split.setEnabled(len(sel) == 1 and getattr(self, "_shapes", True))
        self.renumber.setEnabled(len(sel) == 1)
        self.number.setEnabled(len(sel) == 1)
        self.color_button.setEnabled(bool(sel))
        if len(sel) == 1:
            self.number.setValue(int(sel[0][1]))

    def choose_color(self):
        sel = self.selected()
        if not sel:
            return
        c = QColorDialog.getColor(self._colors.get(sel[0], QColor("#1e88e5")), self, "Unit colour")
        if c.isValid():
            self.colorRequested.emit(c.name())
