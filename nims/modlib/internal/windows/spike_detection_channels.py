"""Spike Detection part: "Channels" tab — every channel's threshold, noise and spikes at a glance.

Clicking a row shows that channel. Several rows can be selected (Ctrl / Shift + click) to give them
the shown channel's threshold at once, or to put them back on the threshold for all channels.
The table is updated in place, so the selection and scroll position stay while results come in.
"""
from __future__ import annotations

import math

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (QAbstractItemView, QHBoxLayout, QHeaderView, QLabel, QPushButton, QTableWidget,
                               QTableWidgetItem, QVBoxLayout, QWidget)

from nims.modlib.internal.spike.spike_settings import ALL, FROM_FILE, MAD, SAVED, channel_detection, editable

COLUMNS = ["Channel", "Threshold", "Setting", "Noise σ (µV)", "Spikes", "Rate (Hz)"]
SETTING_TEXT = {ALL: "all channels", "own": "own", FROM_FILE: "saved file"}


def _f(v, fmt="{:+.1f}") -> str:
    try:
        v = float(v)
    except (TypeError, ValueError):
        return "?"
    return fmt.format(v) if math.isfinite(v) else "?"


def threshold_text(d: dict, info: dict | None) -> str:
    """'Low −50.0 µV', 'Both −4.5σ / +4.5σ (−52.1 / +52.1 µV)', ... for one channel."""
    e = editable(d)
    mode = e["mode"]
    sides = [s for s, on in (("high", mode != "Low"), ("low", mode != "High")) if on]
    if d.get("method") == SAVED:
        vals = " / ".join(_f(d.get(s)) for s in sides)
        return f"{mode} {vals} µV"
    if e["method"] == MAD:
        ks = " / ".join(_f(e[f"{s}_sd"], "{:+.2f}") + "σ" for s in sides)
        uv = " / ".join(_f((info or {}).get(f"{s}_uv")) for s in sides)
        return f"{mode} {ks} ({uv} µV)"
    return f"{mode} " + " / ".join(_f(e[s]) for s in sides) + " µV"


class ChannelTable(QWidget):
    channelPicked = Signal(object)
    copyRequested = Signal(list)    # channel ids that get the shown channel's threshold
    resetRequested = Signal(list)   # channel ids put back on the threshold for all channels

    def __init__(self, parent=None):
        super().__init__(parent)
        self._ids: list = []
        self._updating = False
        self.table = QTableWidget(0, len(COLUMNS))
        self.table.setHorizontalHeaderLabels(COLUMNS)
        self.table.verticalHeader().setVisible(False)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        # widths fitted once per update: a fit-to-contents header measures every row again after each changed
        # cell (seconds per update with hundreds of channels)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Interactive)
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.currentCellChanged.connect(self._current_changed)
        self.table.itemSelectionChanged.connect(self._selection_changed)
        self.copy = QPushButton("Give selected the shown channel's threshold")
        self.copy.clicked.connect(lambda: self.copyRequested.emit(self.selected()))
        self.reset = QPushButton("Selected: use the threshold for all channels")
        self.reset.clicked.connect(lambda: self.resetRequested.emit(self.selected()))
        hint = QLabel("Ctrl / Shift + click selects several channels.")
        hint.setStyleSheet("color:#607d8b;")
        buttons = QHBoxLayout()
        buttons.addWidget(self.copy)
        buttons.addWidget(self.reset)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(2, 2, 2, 2)
        lay.addWidget(self.table, 1)
        lay.addWidget(hint)
        lay.addLayout(buttons)
        self._selection_changed()

    def selected(self) -> list:
        rows = sorted({i.row() for i in self.table.selectedIndexes()})
        return [self._ids[r] for r in rows if r < len(self._ids)]

    def update_table(self, ids: list, labels: list[str], p, spikes, current):
        """Fill / refresh the rows (in place when the channels did not change)."""
        self._updating = True
        self.table.setUpdatesEnabled(False)
        changed = False
        try:
            if list(ids) != self._ids:
                changed = True
                self._ids = list(ids)
                self.table.setRowCount(len(ids))
                for r, label in enumerate(labels):
                    for c in range(len(COLUMNS)):
                        item = QTableWidgetItem("")
                        if c >= 3:
                            item.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
                        self.table.setItem(r, c, item)
                    self.table.item(r, 0).setText(label)
            per = (getattr(spikes, "detection", None) or {}).get("per_channel") or {}
            counts = spikes.counts() if spikes is not None else {}
            bad = set(getattr(spikes, "bad_channels", []) or [])
            dur = (getattr(spikes, "detection", None) or {}).get("duration_s")
            for r, ch in enumerate(self._ids):
                d = channel_detection(p, ch)
                info = per.get(str(ch))
                sigma = (info or {}).get("sigma") if d.get("method") != SAVED else d.get("sigma")
                n = counts.get(ch, 0)
                texts = [None, threshold_text(d, info), SETTING_TEXT.get(d["source"], ""),
                         _f(sigma, "{:.2f}") if sigma is not None else "–",
                         "bad" if ch in bad else (str(n) if spikes is not None else "…"),
                         f"{n / dur:.2f}" if spikes is not None and dur and ch not in bad else "–"]
                for c, text in enumerate(texts):
                    if text is not None and self.table.item(r, c).text() != text:
                        self.table.item(r, c).setText(text)
                        changed = True
                bold = d["source"] != ALL
                font = self.table.item(r, 1).font()
                if font.bold() != bold:
                    font.setBold(bold)
                    changed = True
                    for c in (1, 2):
                        self.table.item(r, c).setFont(font)
            if changed:
                self.table.resizeColumnsToContents()
            self.show_channel(current)
        finally:
            self.table.setUpdatesEnabled(True)
            self._updating = False

    def show_channel(self, channel_id):
        """Make the shown channel current without dropping a multi-row selection."""
        if channel_id not in self._ids:
            return
        r = self._ids.index(channel_id)
        if self.table.currentRow() != r and len(self.selected()) <= 1:
            self._updating = True
            try:
                self.table.setCurrentCell(r, 0)
                self.table.scrollToItem(self.table.item(r, 0))
            finally:
                self._updating = False

    def _current_changed(self, row, _col, _prev_row, _prev_col):
        if not self._updating and 0 <= row < len(self._ids):
            self.channelPicked.emit(self._ids[row])

    def _selection_changed(self):
        n = len(self.selected())
        self.copy.setEnabled(n > 0)
        self.reset.setEnabled(n > 0)
