"""The window of the ICA blocks (FastICA artifact removal, Extended Infomax ICA): double-click the block.

The settings of the block (number of components, reference channel, threshold, classification, its fit settings)
and a table of the components IC1..ICn: tick the ones to remove. Each row shows a small preview of the component's
time course and, when a reference channel is chosen, its correlation with that channel (rows that reach the
threshold are removed automatically and say so). With Classify components on, each row also shows the
component's class (ICLabel: with its probability; rows removed by their class say so). Click a row to see the
component below, with the reference channel drawn behind it in grey (both scaled to unit variance).
The previews come from the block's `sources` output (the classes from its `labels` output); until it
is computed the table lists the components without previews.
"""
from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QPointF, QSize, Qt
from PySide6.QtGui import QColor, QPainter, QPainterPath, QPen, QPixmap
from PySide6.QtWidgets import (QAbstractItemView, QHBoxLayout, QHeaderView, QLabel, QPushButton, QTableWidget,
                               QTableWidgetItem, QVBoxLayout, QWidget)

from nims.api import Pick, SignalData, TableData
from nims.api.gui import PickControl, SettingsFormWindow, link_time_axis
from nims.modlib.internal.preprocess.ica_common import ALL, component_correlations
from nims.modlib.internal.preprocess.shared import find_channel


PREVIEW_W, PREVIEW_H = 170, 30
MAX_PREVIEW_SAMPLES = 400_000
PLOT_POINTS = 4000


def envelope(y: np.ndarray, width: int) -> tuple[np.ndarray, np.ndarray]:
    """(min, max) of `width` equal pieces of y (thinned first when very long)."""
    y = np.asarray(y, np.float64)
    if len(y) > MAX_PREVIEW_SAMPLES:
        y = y[:: int(np.ceil(len(y) / MAX_PREVIEW_SAMPLES))]
    width = max(1, min(width, len(y)))
    n = len(y) // width * width
    if n == 0:
        return np.zeros(1), np.zeros(1)
    blocks = y[:n].reshape(width, -1)
    return blocks.min(axis=1), blocks.max(axis=1)


def sparkline(y: np.ndarray, color=QColor("#1e88e5")) -> QPixmap:
    pm = QPixmap(PREVIEW_W, PREVIEW_H)
    pm.fill(Qt.transparent)
    lo, hi = envelope(y, PREVIEW_W)
    top, bottom = float(np.max(hi)), float(np.min(lo))
    span = (top - bottom) or 1.0
    p = QPainter(pm)
    p.setRenderHint(QPainter.Antialiasing, True)
    p.setPen(QPen(color, 1))
    path = QPainterPath()
    for i, (a, b) in enumerate(zip(lo, hi)):
        x = i * (PREVIEW_W - 1) / max(1, len(lo) - 1)
        ya = (top - a) / span * (PREVIEW_H - 3) + 1
        yb = (top - b) / span * (PREVIEW_H - 3) + 1
        path.moveTo(QPointF(x, ya))
        path.lineTo(QPointF(x, yb + 0.6))
    p.drawPath(path)
    p.end()
    return pm


class ComponentTable(PickControl):
    """IC1..ICn with a remove tick, a preview, the correlation with the reference channel and the class."""

    COLS = ["Remove", "Preview", "r with reference", "Class", ""]

    def __init__(self, pick: Pick, on_current=None, parent=None):
        super().__init__(pick, parent)
        self.on_current = on_current or (lambda j: None)
        self.table = QTableWidget(0, len(self.COLS))
        self.table.setHorizontalHeaderLabels(self.COLS)
        h = self.table.horizontalHeader()
        h.setSectionResizeMode(0, QHeaderView.ResizeToContents)
        h.setSectionResizeMode(1, QHeaderView.Fixed)
        h.setSectionResizeMode(2, QHeaderView.ResizeToContents)
        h.setSectionResizeMode(3, QHeaderView.ResizeToContents)
        h.setStretchLastSection(True)
        self.table.setColumnWidth(1, PREVIEW_W + 10)
        self.table.verticalHeader().setVisible(False)
        self.table.verticalHeader().setDefaultSectionSize(PREVIEW_H + 6)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.setIconSize(QSize(PREVIEW_W, PREVIEW_H))
        self.table.setStyleSheet("QTableWidget { selection-background-color: #e3f2fd; selection-color: #263238; }")
        self.table.itemChanged.connect(lambda item: self.changed.emit() if item.column() == 0 else None)
        self.table.currentCellChanged.connect(lambda r, *_: self.on_current(r))
        self.none_button = QPushButton("Untick all")
        self.none_button.setAutoDefault(False)
        self.none_button.clicked.connect(self.untick_all)
        self.hint = QLabel()
        self.hint.setWordWrap(True)
        self.hint.setStyleSheet("color:#78909c; font-size:8pt;")
        row = QHBoxLayout()
        row.addWidget(self.none_button)
        row.addWidget(self.hint, 1)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(self.table)
        lay.addLayout(row)
        self.k = 0

    def set_state(self, value, options, has_data):
        chosen = set(self.pick.split(value))
        k = len(options)
        self.table.blockSignals(True)
        try:
            if k != self.table.rowCount():
                cur = self.table.currentRow()
                self.table.setRowCount(k)
                for r in range(k):
                    item = QTableWidgetItem(f"IC{r + 1}")
                    item.setFlags(Qt.ItemIsEnabled | Qt.ItemIsUserCheckable | Qt.ItemIsSelectable)
                    self.table.setItem(r, 0, item)
                    for c in range(1, len(self.COLS)):
                        cell = QTableWidgetItem("")
                        cell.setFlags(Qt.ItemIsEnabled | Qt.ItemIsSelectable)
                        self.table.setItem(r, c, cell)
                if 0 <= cur < k:
                    self.table.setCurrentCell(cur, 0)
            for r in range(k):
                self.table.item(r, 0).setCheckState(Qt.Checked if str(r + 1) in chosen else Qt.Unchecked)
        finally:
            self.table.blockSignals(False)
        self.k = k
        rows_h = self.table.horizontalHeader().height() + (PREVIEW_H + 6) * max(k, 2) + 4
        self.table.setFixedHeight(min(rows_h, 360))
        missing = sorted(c for c in chosen if not c.isdigit() or not 1 <= int(c) <= k)
        self.hint.setText((f"Not in 1..{k}: {', '.join(missing)}. " if missing and has_data else "") +
                          ("" if k else "Connect a signal to list its components."))

    def set_details(self, previews: list | None, corr: np.ndarray | None, threshold: float, auto: bool,
                    labels: list | None = None):
        """labels: per row (text, removed by its class), or None when classification is off / not computed."""
        self.table.blockSignals(True)
        try:
            for r in range(self.table.rowCount()):
                prev = self.table.item(r, 1)
                if previews is not None and r < len(previews):
                    prev.setData(Qt.DecorationRole, previews[r])
                else:
                    prev.setData(Qt.DecorationRole, None)
                    prev.setText("" if previews is not None else "…")
                rc, lab, note = self.table.item(r, 2), self.table.item(r, 3), self.table.item(r, 4)
                notes = []
                hit = False
                if corr is not None and r < len(corr):
                    rc.setText(f"{corr[r]:+.2f}")
                    hit = auto and abs(corr[r]) >= threshold
                    if hit:
                        notes.append(f"removed automatically (|r| ≥ {threshold:g})")
                else:
                    rc.setText("–")
                rc.setForeground(QColor("#c62828") if hit else QColor("#37474f"))
                labelled = labels is not None and r < len(labels)
                lab.setText(labels[r][0] if labelled else "–")
                by_label = labelled and labels[r][1]
                if by_label:
                    notes.append("removed by its class")
                lab.setForeground(QColor("#c62828") if by_label else QColor("#37474f"))
                note.setText("; ".join(notes))
                note.setForeground(QColor("#c62828") if notes else QColor("#37474f"))
        finally:
            self.table.blockSignals(False)

    def value(self) -> str:
        return Pick.join(str(r + 1) for r in range(self.table.rowCount())
                         if self.table.item(r, 0).checkState() == Qt.Checked)

    def tick(self, numbers, only: bool = True):
        """Tick components (1-based) as the user would (tests / scripts)."""
        numbers = {int(n) for n in numbers}
        self.table.blockSignals(True)
        for r in range(self.table.rowCount()):
            if r + 1 in numbers:
                self.table.item(r, 0).setCheckState(Qt.Checked)
            elif only:
                self.table.item(r, 0).setCheckState(Qt.Unchecked)
        self.table.blockSignals(False)
        self.changed.emit()

    def untick_all(self):
        self.tick([], only=True)


class IcaComponentsWindow(SettingsFormWindow):
    """The window of an ICA block; a block's window module subclasses it with its own fit settings
    (`order`) and fitting samples (`max_fit_samples`) and registers it."""
    shows_plot = True
    wide_fields = {"remove"}
    order = ["n_components", "ref_channel", "threshold", "classify", "rules_remove", "line_freq", "iclabel_remove",
             "iclabel_threshold", "max_iter", "remove"]
    size = (760, 820)
    max_fit_samples: int | None = ALL       # the samples the block correlates on (as its automatic removal)

    def build(self, body: QWidget):
        self.sources: SignalData | None = None
        self.previews: list | None = None
        self.corr: np.ndarray | None = None
        self._corr_key = None
        self.ic_labels: list | None = None  # (text, removed) per component from the labels output
        super().build(body)
        self.export_button.setVisible(True)

    def make_control(self, f):
        if f.name == "remove":
            w = ComponentTable(f.pick, on_current=self._show_component)
            w.changed.connect(lambda n=f.name: self._finished(n))
            return w
        return super().make_control(f)

    @property
    def components(self) -> ComponentTable:
        return self.controls["remove"]

    def add_extra(self, lay: QVBoxLayout):
        self.plot_title = QLabel("Click a component to see it here.")
        self.plot_title.setStyleSheet("color:#607d8b;")
        self.plot = pg.PlotWidget()
        self.plot.setBackground("w")
        self.plot.setMenuEnabled(False)
        self.plot.setMinimumHeight(180)
        self.plot.setLabel("bottom", "time", "s")
        link_time_axis(self.plot)   # Link time (window header)
        self.ref_curve = pg.PlotCurveItem(pen=pg.mkPen((176, 190, 197), width=1))
        self.comp_curve = pg.PlotCurveItem(pen=pg.mkPen((21, 101, 192), width=1))
        self.plot.addItem(self.ref_curve)
        self.plot.addItem(self.comp_curve)
        lay.addWidget(self.plot_title)
        lay.addWidget(self.plot)

    # data ---------------------------------------------------------------------------------
    def on_outputs(self, outputs: dict):
        super().on_outputs(outputs)
        src = outputs.get("sources")
        if isinstance(src, SignalData) and src is not self.sources:
            self.sources = src
            self.previews = [sparkline(src.data[j]) for j in range(src.n_channels)]
            self._corr_key = None
        table = outputs.get("labels")
        self.ic_labels = None
        if isinstance(table, TableData) and self.params.classify != "Off" and "label" in table.df:
            df = table.df
            prob = df["probability"] if "probability" in df else None
            self.ic_labels = [(str(df["label"][i]) + (f" {prob[i]:.2f}" if prob is not None else ""),
                               bool(df["removed"][i])) for i in range(len(df))]
        self.sync()

    def _correlations(self):
        x, src, ref = self.inputs.get("in"), self.sources, str(self.params.ref_channel or "").strip()
        if not ref or not isinstance(x, SignalData) or src is None or src.n_samples != x.n_samples:
            return None
        key = (id(x), id(src), ref)
        if key != self._corr_key:
            try:
                self.corr = component_correlations(x, src, ref, self.max_fit_samples)
            except ValueError:
                self.corr = None
            self._corr_key = key
        return self.corr

    def sync_extra(self):
        if not hasattr(self, "plot"):
            return
        table = self.components
        k = table.table.rowCount()
        previews = self.previews if self.sources is not None and self.sources.n_channels == k else None
        corr = self._correlations()
        if corr is not None and len(corr) != k:
            corr = None
        labels = self.ic_labels if self.ic_labels is not None and len(self.ic_labels) == k else None
        table.set_details(previews, corr, float(self.params.threshold), bool(str(self.params.ref_channel).strip()),
                          labels)
        self._show_component(table.table.currentRow())

    def _show_component(self, row: int):
        src = self.sources
        if src is None or not 0 <= row < src.n_channels:
            self.comp_curve.setData([], [])
            self.ref_curve.setData([], [])
            return
        t, y = self._curve(src, src.data[row])
        self.comp_curve.setData(t, y)
        title = f"IC{row + 1}"
        x, ref = self.inputs.get("in"), str(self.params.ref_channel or "").strip()
        if ref and isinstance(x, SignalData) and x.n_samples == src.n_samples:
            try:
                i = find_channel(x, ref)
                r = np.asarray(x.data[i], np.float64)
                sd = r.std() or 1.0
                tr, yr = self._curve(x, (r - r.mean()) / sd)
                self.ref_curve.setData(tr, yr)
                title += f"  (grey: reference channel {x.channel_label(i)}, scaled)"
                if self.corr is not None and row < len(self.corr):
                    title += f"   r = {self.corr[row]:+.2f}"
            except ValueError:
                self.ref_curve.setData([], [])
        else:
            self.ref_curve.setData([], [])
        self.plot_title.setText(title)

    @staticmethod
    def _curve(sig: SignalData, y) -> tuple[np.ndarray, np.ndarray]:
        lo, hi = envelope(y, PLOT_POINTS // 2)
        n = len(lo)
        t = sig.t0 + np.repeat(np.linspace(0, sig.duration, n), 2)
        return t, np.column_stack([lo, hi]).ravel()
