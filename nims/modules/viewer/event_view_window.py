"""Widget of the Event view block: when the events happen, how often, and how regularly.

Tabs
  Raster          one row per label, a tick per event (absolute time; events with a duration are bars)
  Rate over time  events per second in bins of a chosen width, one line per label
  Intervals       histogram of the intervals between consecutive events of each label (regular stimuli give
                  one sharp peak; jitter widens it)
Ticked labels only (the list keeps its ticks when the data update). Below: per label — count, first / last
time, mean ± SD and shortest interval, CV of the intervals, rate (events / s), mean duration and the channels
the label's events belong to ("common" for events of every channel).
Ctrl+wheel zooms time, wheel / ← → move through it in the raster (nims/modlib/internal/widgets/time_nav.py).
"""
from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QDoubleSpinBox, QHeaderView, QLabel, QListWidget, QListWidgetItem, QSplitter,
                               QTableWidget, QTableWidgetItem, QTabWidget, QVBoxLayout, QWidget)

from nims.api import EventData
from nims.api.gui import channel_color, link_time_axis, register_view
from nims.modlib.internal.plots.plot_helpers import controls_row
from nims.modlib.internal.widgets.time_nav import TimeNav
from nims.modules.viewer.event_view import BLOCK_NAME

COLUMNS = ["Label", "Count", "First (s)", "Last (s)", "Mean interval (s)", "SD (s)", "Shortest (s)", "CV",
           "Rate (/s)", "Mean duration (s)", "Channels"]


def interval_stats(t: np.ndarray) -> dict:
    """Count, first / last, mean / SD / shortest interval, CV and rate of event times t (s)."""
    t = np.sort(np.asarray(t, float))
    out = {"count": len(t), "first": t[0] if len(t) else np.nan, "last": t[-1] if len(t) else np.nan}
    iv = np.diff(t)
    out["mean"] = float(iv.mean()) if len(iv) else np.nan
    out["sd"] = float(iv.std(ddof=1)) if len(iv) > 1 else np.nan
    out["min"] = float(iv.min()) if len(iv) else np.nan
    out["cv"] = out["sd"] / out["mean"] if len(iv) > 1 and out["mean"] > 0 else np.nan
    span = (t[-1] - t[0]) if len(t) > 1 else np.nan
    out["rate"] = (len(t) - 1) / span if len(t) > 1 and span > 0 else np.nan
    return out


class _Cell(QTableWidgetItem):
    def __lt__(self, other):
        a, b = self.data(Qt.UserRole), other.data(Qt.UserRole)
        if isinstance(a, (int, float)) and isinstance(b, (int, float)):
            return a < b
        return self.text() < other.text()      # (super().__lt__ would call back into this)


class EventsScope(QWidget):
    def __init__(self, data: EventData, parent=None):
        super().__init__(parent)
        self.data = data
        self.plot = pg.PlotWidget()
        self.plot.setLabel("bottom", "Time", units="s")
        link_time_axis(self.plot)   # Link time (window header)
        self.plot.setMouseEnabled(x=True, y=False)
        self.nav = TimeNav(self.plot)
        self.nav.on_shift_wheel = lambda _n: None   # rows are fixed
        self.rate_plot = pg.PlotWidget()
        self.rate_plot.setLabel("bottom", "Time", units="s")
        link_time_axis(self.rate_plot)
        self.rate_plot.setLabel("left", "Events / s")
        self.rate_plot.addLegend(offset=(-10, 10))
        self.iv_plot = pg.PlotWidget()
        self.iv_plot.setLabel("bottom", "Interval", units="s")
        self.iv_plot.setLabel("left", "Count")
        self.iv_plot.addLegend(offset=(-10, 10))
        self.bin_s = self._spin(1.0, " s", "Bin width of the rate over time")
        self.iv_bins = self._spin(50, "", "Number of interval bins", decimals=0, lo=5, hi=1000)
        tabs = QTabWidget()
        for w, name, extra in ((self.plot, "Raster", None), (self.rate_plot, "Rate over time", ("Bin", self.bin_s)),
                               (self.iv_plot, "Intervals", ("Bins", self.iv_bins))):
            page = QWidget()
            col = QVBoxLayout(page)
            col.setContentsMargins(0, 0, 0, 0)
            if extra:
                col.addLayout(controls_row(*extra))
            col.addWidget(w)
            tabs.addTab(page, name)
        self.tabs = tabs
        self.label_list = QListWidget()
        self.label_list.setMaximumWidth(170)
        self.label_list.itemChanged.connect(lambda _: self.redraw())
        self.table = QTableWidget(0, len(COLUMNS))
        self.table.setHorizontalHeaderLabels(COLUMNS)
        self.table.verticalHeader().setVisible(False)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        self.table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.table.setSortingEnabled(True)
        self.info = QLabel()
        self.info.setStyleSheet("color:#607d8b; padding:2px 4px;")
        side = QWidget()
        sl = QVBoxLayout(side)
        sl.setContentsMargins(0, 0, 0, 0)
        sl.addWidget(QLabel("Labels"))
        sl.addWidget(self.label_list)
        top = QSplitter(Qt.Horizontal)
        top.addWidget(side)
        top.addWidget(tabs)
        top.setSizes([160, 840])
        body = QSplitter(Qt.Vertical)
        body.addWidget(top)
        body.addWidget(self.table)
        body.setSizes([520, 160])
        lay = QVBoxLayout(self)
        lay.addWidget(self.info)
        lay.addWidget(body, 1)
        self.update_data(data)

    def _spin(self, value, suffix, tip, decimals=2, lo=0.001, hi=1e6):
        w = QDoubleSpinBox()
        w.setRange(lo, hi)
        w.setDecimals(decimals)
        w.setSuffix(suffix)
        w.setValue(value)
        w.setToolTip(tip)
        w.setKeyboardTracking(False)
        w.valueChanged.connect(lambda _: self.redraw())
        return w

    def update_data(self, data: EventData):
        """New events: keep the label ticks, the bin widths and the tab."""
        self.data = data
        keep = {self.label_list.item(i).text(): self.label_list.item(i).checkState() == Qt.Checked
                for i in range(self.label_list.count())}
        self.label_list.blockSignals(True)
        self.label_list.clear()
        for lab in self.all_labels():
            it = QListWidgetItem(lab or "(no label)")
            it.setData(Qt.UserRole, lab)
            it.setFlags(it.flags() | Qt.ItemIsUserCheckable)
            it.setCheckState(Qt.Checked if keep.get(lab or "(no label)", True) else Qt.Unchecked)
            self.label_list.addItem(it)
        self.label_list.blockSignals(False)
        self.redraw()

    def all_labels(self) -> list[str]:
        return list(dict.fromkeys(self.data.labels))

    def labels(self) -> list[str]:
        """The ticked labels, in order of appearance."""
        return [self.label_list.item(i).data(Qt.UserRole) for i in range(self.label_list.count())
                if self.label_list.item(i).checkState() == Qt.Checked]

    def times_of(self, label: str) -> np.ndarray:
        d = self.data
        return d.times[[j for j, s in enumerate(d.labels) if s == label]]

    def redraw(self):
        d = self.data
        labels = self.labels()
        n = max(len(self.all_labels()), 1)
        colour = {lab: channel_color(i, n) for i, lab in enumerate(self.all_labels())}
        self._raster(labels, colour)
        self._rate(labels, colour)
        self._intervals(labels, colour)
        self._table(labels)
        counts = ", ".join(f"{lab or '(no label)'}: {c}" for lab, c in d.label_counts().items())
        self.info.setText(f"{d.n_events} events — {counts}" if d.n_events else "no events")

    def _raster(self, labels, colour):
        d = self.data
        self.plot.clear()
        dur = np.asarray(d.durations, float) if len(d.durations) == d.n_events else np.zeros(d.n_events)
        for i, lab in enumerate(labels):
            idx = [j for j, s in enumerate(d.labels) if s == lab]
            t = d.times[idx]
            x = np.repeat(t, 3)
            y = np.tile([-i - 0.4, -i + 0.4, np.nan], len(t))
            self.plot.plot(x, y, pen=pg.mkPen(colour[lab], width=2), connect="finite")
            long_ = dur[idx] > 0
            if long_.any():
                c = pg.mkColor(colour[lab])
                c.setAlpha(90)
                self.plot.addItem(pg.BarGraphItem(x0=t[long_], width=dur[idx][long_], y0=-i - 0.3, height=0.6,
                                                  brush=pg.mkBrush(c), pen=pg.mkPen(None)))
        self.plot.getAxis("left").setTicks([[(-i, lab or "(no label)") for i, lab in enumerate(labels)]])
        self.plot.setYRange(-max(len(labels), 1) + 0.4, 0.6, padding=0.05)

    def _rate(self, labels, colour):
        p = self.rate_plot.plotItem
        p.clear()
        if p.legend is not None:
            p.legend.clear()
        d = self.data
        if not d.n_events:
            return
        width = float(self.bin_s.value())
        lo, hi = float(d.times.min()), float(d.times.max())
        edges = np.arange(lo, hi + width, width) if hi > lo else np.array([lo, lo + width])
        for lab in labels:
            counts, _ = np.histogram(self.times_of(lab), bins=edges)
            p.plot(edges, counts / width, stepMode="center", pen=pg.mkPen(colour[lab], width=1.6),
                   name=lab or "(no label)")

    def _intervals(self, labels, colour):
        p = self.iv_plot.plotItem
        p.clear()
        if p.legend is not None:
            p.legend.clear()
        ivs = {lab: np.diff(np.sort(self.times_of(lab))) for lab in labels}
        every = np.concatenate([v for v in ivs.values() if len(v)]) if any(len(v) for v in ivs.values()) else None
        if every is None:
            return
        edges = np.linspace(0.0, float(every.max()) * 1.05 or 1.0, int(self.iv_bins.value()) + 1)
        for lab, iv in ivs.items():
            if len(iv):
                counts, _ = np.histogram(iv, bins=edges)
                p.plot(edges, counts, stepMode="center", pen=pg.mkPen(colour[lab], width=1.6),
                       name=f"{lab or '(no label)'} (n={len(iv)})")

    def _table(self, labels):
        d = self.data
        dur = np.asarray(d.durations, float) if len(d.durations) == d.n_events else np.zeros(d.n_events)
        self.table.setSortingEnabled(False)
        self.table.setRowCount(len(labels))
        for r, lab in enumerate(labels):
            st = interval_stats(self.times_of(lab))
            idx = [j for j, s in enumerate(d.labels) if s == lab]
            mean_dur = float(dur[idx].mean()) if st["count"] else np.nan
            values = [lab or "(no label)", st["count"], st["first"], st["last"], st["mean"], st["sd"], st["min"],
                      st["cv"], st["rate"], mean_dur, _channels_text([d.event_channels[j] for j in idx])]
            for c, v in enumerate(values):
                text = v if isinstance(v, str) else (str(v) if isinstance(v, (int, np.integer)) else
                                                     ("–" if not np.isfinite(v) else f"{v:.4g}"))
                item = _Cell(text)
                if not isinstance(v, str):
                    item.setData(Qt.UserRole, float(v) if np.isfinite(v) else float("inf"))
                self.table.setItem(r, c, item)
        self.table.setSortingEnabled(True)


def _channels_text(channels: list) -> str:
    """ "common", "5", "3, 5, 7" or "12 channels" (+ " + common" when some events are common)."""
    ids = list(dict.fromkeys(c for c in channels if c is not None))
    if not ids:
        return "common"
    text = ", ".join(str(c) for c in ids) if len(ids) <= 3 else f"{len(ids)} channels"
    return text + (" + common" if None in channels else "")


@register_view(BLOCK_NAME, order=10)
def open_events(data: EventData, title: str, parent):
    return EventsScope(data, parent)
