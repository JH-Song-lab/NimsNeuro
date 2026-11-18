"""Widget of the Electrode map (table) view block: one value per channel of a table coloured on the
probe layout (a "topomap").

For tables with a channel column: Measure (ERP peak / mean per channel), band powers, firing rates, spike
counts … Pick the channel column (found automatically) and the value column (numbers) from the lists.
When a channel has several rows (one per band, per epoch, per label …), every other column that changes
within a channel gets its own list: take one value of it (band = Alpha) or "All", and the remaining rows
of a channel are combined (average, median, sum, largest, smallest).
Display (layout, grid cells / positions / smooth map, colours, range, labels) is in
nims/framework/gui/widgets/electrode_map.py. Every choice is kept while the table updates.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from PySide6.QtWidgets import QComboBox, QHBoxLayout, QLabel, QVBoxLayout, QWidget

from nims.framework.datatype import TableData
from nims.modules.viewer.electrode_map_view import BLOCK_NAME

from nims.framework.gui.windows.channel_link import channel_bus
from nims.framework.gui.widgets.electrode_map import ElectrodeMapView
from nims.framework.gui.views.registry import register_view

ALL = "All"
COMBINE = {"Average": "mean", "Median": "median", "Sum": "sum", "Largest": "max", "Smallest": "min"}
CHANNEL_NAMES = ("channel", "channel_id", "channel id", "ch", "chan", "electrode", "contact", "site")
# names of number columns that describe a row rather than measure something
NOT_VALUE_HINTS = ("epoch", "trial", "onset", "bin", "start", "end", "index", "time", "latency", "cluster",
                   "unit", "component", "label")
MAX_FILTERS = 4             # lists for other key columns
MAX_KEY_VALUES = 60         # a numeric column with more distinct values is a measurement, not a key


def channel_id(v):
    """Channel ids as the rest of the app has them: whole numbers as int ("12", 12.0 → 12), others as text."""
    if isinstance(v, (bool, np.bool_)):
        return str(v)
    if isinstance(v, (int, np.integer)):
        return int(v)
    if isinstance(v, (float, np.floating)):
        return int(v) if np.isfinite(v) and float(v).is_integer() else str(v)
    s = str(v).strip()
    return int(s) if s.lstrip("-").isdigit() else s


def guess_channel_column(df: pd.DataFrame) -> str | None:
    cols = list(df.columns)
    low = {c.lower(): c for c in cols}
    for name in CHANNEL_NAMES:
        if name in low:
            return low[name]
    for c in cols:
        if "channel" in c.lower():
            return c
    for c in cols:
        if pd.api.types.is_integer_dtype(df[c]):
            return c
    return cols[0] if cols else None


def value_columns(df: pd.DataFrame, channel_col: str | None) -> list[str]:
    return [c for c in df.columns if c != channel_col and pd.api.types.is_numeric_dtype(df[c])
            and not pd.api.types.is_bool_dtype(df[c])]


def _is_number(s: pd.Series) -> bool:
    return pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s)


def same_on_every_channel(df: pd.DataFrame, channel_col: str | None, col: str) -> bool:
    """True when every channel has the same values of `col` (a band's edges f_lo / f_hi, an epoch number, a
    time bin): the column describes the rows, it does not measure the channels. False with one channel only
    (nothing to compare)."""
    if channel_col is None or channel_col not in df or col not in df:
        return False
    per = df.groupby(df[channel_col].map(channel_id), sort=False)[col]
    if per.ngroups < 2:
        return False
    sets = per.apply(lambda v: tuple(sorted(map(str, v))))
    return sets.nunique() == 1


def default_value_column(df: pd.DataFrame, channel_col: str | None) -> str | None:
    """The measurement to show first: a column of decimals that is not a time / index and that differs between
    channels (power, peak, rate_hz — not a band edge f_lo, the same on every channel)."""
    cols = value_columns(df, channel_col)
    measured = [c for c in cols if not same_on_every_channel(df, channel_col, c)]
    plain = [c for c in measured if not any(h in c.lower() for h in NOT_VALUE_HINTS)]
    floats = [c for c in plain if pd.api.types.is_float_dtype(df[c])]
    return (floats or plain or measured or cols or [None])[0]


def key_columns(df: pd.DataFrame, channel_col: str | None, value_col: str | None) -> list[str]:
    """Columns that tell apart the rows of one channel (band, epoch, label …), for the filter lists."""
    if channel_col is None or channel_col not in df or not df[channel_col].duplicated().any():
        return []
    out = []
    groups = df.groupby(df[channel_col].map(channel_id), sort=False)
    for c in df.columns:
        if c in (channel_col, value_col):
            continue
        s = df[c]
        if _is_number(s) and (s.nunique() > MAX_KEY_VALUES or not same_on_every_channel(df, channel_col, c)):
            continue                                         # a measurement (power, peak …), not a key
        if (groups[c].nunique(dropna=False) > 1).any():      # changes within a channel (not e.g. its name)
            out.append(c)
    # a number column that follows a text key (f_lo / f_hi follow band) would only repeat that list
    text = [c for c in out if not _is_number(df[c])]
    out = [c for c in out if not _is_number(df[c])
           or not any((df.groupby(t, sort=False)[c].nunique(dropna=False) <= 1).all() for t in text)]
    return out[:MAX_FILTERS]


def key_values(df: pd.DataFrame, col: str) -> list[str]:
    vals = list(dict.fromkeys(df[col].tolist()))
    try:
        vals = sorted(vals) if pd.api.types.is_numeric_dtype(df[col]) else vals
    except TypeError:
        pass
    return [str(v) for v in vals]


def channel_values(df: pd.DataFrame, channel_col: str, value_col: str, filters: dict | None = None,
                   combine: str = "mean") -> tuple[list, np.ndarray]:
    """(channel ids, one value each): rows kept by `filters` {column: shown value or ALL}, then combined."""
    if channel_col not in df or value_col not in df:
        return [], np.zeros(0)
    keep = np.ones(len(df), bool)
    for col, want in (filters or {}).items():
        if want != ALL and col in df:
            keep &= df[col].astype(str).to_numpy() == str(want)
    sub = df.loc[keep, [channel_col, value_col]].copy()
    sub["_ch"] = sub[channel_col].map(channel_id)
    sub["_v"] = pd.to_numeric(sub[value_col], errors="coerce")
    order = list(dict.fromkeys(df[channel_col].map(channel_id).tolist()))     # every channel of the table
    if all(isinstance(c, int) for c in order):
        order = sorted(order)
    got = sub.groupby("_ch", sort=False)["_v"].agg(combine) if len(sub) else pd.Series(dtype=float)
    return order, np.array([float(got.get(c, np.nan)) for c in order], dtype=float)


class TableElectrodeMap(QWidget):
    def __init__(self, data: TableData, parent=None):
        super().__init__(parent)
        self.data = data
        self.filters: dict[str, QComboBox] = {}
        self._choice: dict[str, str] = {}          # last filter choice per column (kept across updates)
        self.channel_col = QComboBox()
        self.channel_col.setToolTip("Column with the channel of each row (found automatically)")
        self.value_col = QComboBox()
        self.value_col.setToolTip("Column with the number to colour")
        self.combine = QComboBox()
        self.combine.addItems(list(COMBINE))
        self.combine.setToolTip("How the rows left for one channel become one value")
        self.combine_label = QLabel("Several rows per channel:")
        self.message = QLabel()
        self.message.setStyleSheet("color:#e53935; padding:2px 4px;")
        self.message.setVisible(False)
        self.view = ElectrodeMapView()
        self.view.channelClicked.connect(self._clicked)
        self.channel_col.currentIndexChanged.connect(self._columns_changed)
        self.value_col.currentIndexChanged.connect(self._columns_changed)
        self.combine.currentIndexChanged.connect(self.redraw)

        top = QHBoxLayout()
        top.setContentsMargins(4, 2, 4, 2)
        top.addWidget(QLabel("Channel column"))
        top.addWidget(self.channel_col)
        top.addWidget(QLabel("Value"))
        top.addWidget(self.value_col)
        self.filter_row = QHBoxLayout()
        self.filter_row.setContentsMargins(0, 0, 0, 0)
        top.addLayout(self.filter_row)
        top.addWidget(self.combine_label)
        top.addWidget(self.combine)
        top.addStretch()
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addLayout(top)
        lay.addWidget(self.message)
        lay.addWidget(self.view, 1)
        channel_bus.channelSelected.connect(self._from_bus)
        self.update_data(data)

    # data -------------------------------------------------------------------------------------------
    def update_data(self, data: TableData):
        """New table: keep the chosen columns / filters when the table still has them."""
        self.data = data
        df = data.df
        cols = list(df.columns)
        keep_ch = self.channel_col.currentText() if self.channel_col.count() else None
        ch = keep_ch if keep_ch in cols else guess_channel_column(df)
        self._fill(self.channel_col, cols, ch)
        self._columns_changed()

    def _fill(self, box: QComboBox, items: list[str], current: str | None):
        box.blockSignals(True)
        box.clear()
        box.addItems(items)
        if current in items:
            box.setCurrentText(current)
        box.blockSignals(False)

    def _columns_changed(self):
        df = self.data.df
        ch = self.channel_col.currentText() or None
        keep_v = self.value_col.currentText() if self.value_col.count() else None
        values = value_columns(df, ch)
        self._fill(self.value_col, values, keep_v if keep_v in values else default_value_column(df, ch))
        self._build_filters()
        self.redraw()

    def _build_filters(self):
        for box in self.filters.values():
            self._choice[box.objectName()] = box.currentText()
        while self.filter_row.count():
            w = self.filter_row.takeAt(0).widget()
            if w is not None:
                w.setParent(None)
                w.deleteLater()
        self.filters = {}
        df = self.data.df
        keys = key_columns(df, self.channel_col.currentText() or None, self.value_col.currentText() or None)
        for col in keys:
            box = QComboBox()
            box.setObjectName(col)
            items = key_values(df, col)
            box.addItems([ALL] + items)
            box.setToolTip(f"Rows with this {col} only; {ALL}: every {col}, combined")
            numeric = pd.api.types.is_numeric_dtype(df[col])
            last = self._choice.get(col)
            box.setCurrentText(last if last in [ALL] + items else (ALL if numeric or not items else items[0]))
            box.currentIndexChanged.connect(self.redraw)
            self.filter_row.addWidget(QLabel(col))
            self.filter_row.addWidget(box)
            self.filters[col] = box
        dup = bool(self.channel_col.currentText()) and bool(df[self.channel_col.currentText()].duplicated().any())
        self.combine_label.setVisible(dup)
        self.combine.setVisible(dup)

    def choices(self) -> dict:
        return {c: b.currentText() for c, b in self.filters.items()}

    def redraw(self):
        df = self.data.df
        ch, val = self.channel_col.currentText(), self.value_col.currentText()
        problem = ("The table is empty." if df.empty else
                   "The table has no column of numbers to show." if not val else "")
        self.message.setText(problem)
        self.message.setVisible(bool(problem))
        if problem:
            self.view.set_values([], [], "", "")
            return
        filters = self.choices()
        channels, values = channel_values(df, ch, val, filters, COMBINE[self.combine.currentText()])
        picked = [f"{c} = {v}" for c, v in filters.items() if v != ALL]
        title = val + (f"  ({', '.join(picked)})" if picked else "")
        self.view.set_values(channels, values, title, val)

    # channel link -----------------------------------------------------------------------------------
    def _clicked(self, channel):
        win = self.window()
        if hasattr(win, "select_channel"):
            win.select_channel(channel)
        else:
            channel_bus.channelSelected.emit(channel, self)

    def _from_bus(self, channel, sender):
        if sender is self or sender is self.window():
            return
        win = self.window()
        if hasattr(win, "link_box") and not win.link_box.isChecked():
            return
        self.view.select(channel_id(channel))


@register_view(BLOCK_NAME, order=40)
def open_table_electrode_map(data: TableData, title: str, parent):
    return TableElectrodeMap(data, parent)
