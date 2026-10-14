"""Scope: spike clusters of one channel — PC1/PC2 scatter, quality table, cluster means.

Legacy nClusteringWidget + clusterToggled: ticking a cluster highlights its points and
overlays its mean waveform on the spike plot.
"""
from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from PySide6.QtWidgets import QCheckBox, QGridLayout, QHBoxLayout, QLabel, QVBoxLayout, QWidget

from nims.data import ClusterData
from nims.analysis.spike.quality import RECOMMENDED

from .. import plot_theme
from .plot_helpers import ChannelPicker, channel_color, controls_row
from .registry import register_scope
from .silhouette_jobs import PENDING, SilhouetteJobs
from .spike_plot import SpikePlot


def _fmt(v) -> str:
    return "n/a" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:.2f}"


class ClustersScope(QWidget):
    def __init__(self, data: ClusterData, parent=None):
        super().__init__(parent)
        self.data = data
        self.sil_cells: dict[int, QLabel] = {}
        self.jobs = SilhouetteJobs(self)
        self.jobs.ready.connect(self._show_silhouette)
        self.picker = ChannelPicker(data, lambda r: self.show_row(r), rows=self._rows(data))

        self.scatter = pg.PlotWidget()
        self.scatter.setLabel("bottom", "PC1")
        self.scatter.setLabel("left", "PC2")
        self.waves = SpikePlot()
        self.table = QGridLayout()
        self.checks: dict[int, QCheckBox] = {}
        self.scatter_items: dict[int, pg.PlotDataItem] = {}
        self.mean_items: dict[int, pg.PlotDataItem] = {}

        plots = QHBoxLayout()
        plots.addWidget(self.scatter, 1)
        plots.addWidget(self.waves, 1)
        lay = QVBoxLayout(self)
        algo = data.clustering.get("algorithm", "")
        lay.addLayout(controls_row(self.picker, f"Algorithm: {algo}"))
        lay.addLayout(plots, 3)
        lay.addWidget(QLabel("Cluster quality"))
        lay.addLayout(self.table)
        rec = QLabel(RECOMMENDED)
        rec.setStyleSheet("color:#607d8b;")
        lay.addWidget(rec)
        self.show_row(self.picker.current_row())

    @staticmethod
    def _rows(data: ClusterData):
        clustered = {m["channel"] for m in data.metrics}
        return [i for i, c in enumerate(data.channels) if c in clustered] or list(range(data.n_channels))

    def update_data(self, data: ClusterData):
        """Live update: keep the selected channel and the ticked clusters (when they still exist)."""
        ticked = [k for k, box in self.checks.items() if box.isChecked()]
        self.data = data
        row = self.picker.set_data(data, self._rows(data))
        self.show_row(row)
        for k in ticked:
            if k in self.checks:
                self.checks[k].setChecked(True)

    def show_row(self, row: int):
        if row < 0:
            return
        d = self.data
        ch = d.channels[row]
        m = d.mask(ch)
        labels, pcs = d.labels[m], d.features[m]
        ks = d.cluster_ids(ch)
        n_k = max(len(ks), 1)
        self.scatter.plotItem.clear()
        self.scatter_items.clear()
        self.mean_items.clear()
        for k in ks:
            sel = labels == k
            self.scatter_items[k] = self.scatter.plot(pcs[sel, 0], pcs[sel, 1], pen=None, symbol="o",
                                                      symbolBrush=channel_color(k, n_k), symbolPen=None, symbolSize=7)
        self.waves.show_channel(d, ch)
        self._fill_table(ch)

    def _fill_table(self, ch):
        while self.table.count():
            w = self.table.takeAt(0).widget()
            if w is not None:
                w.deleteLater()
        self.checks.clear()
        self.sil_cells = {}
        for c, head in enumerate(["Cluster", "Peak to peak", "Isolation Dist.", "L-ratio", "Silhouette"]):
            self.table.addWidget(QLabel(f"<b>{head}</b>"), 0, c)
        rows = [r for r in self.data.metrics if r["channel"] == ch]
        for i, r in enumerate(rows, start=1):
            box = QCheckBox(f"Cluster {r['label']} (n={r['n']})")
            box.toggled.connect(lambda on, k=r["label"]: self.toggle(k, on))
            self.checks[r["label"]] = box
            self.table.addWidget(box, i, 0)
            for c, key in enumerate(["p2p", "iso", "lratio", "sil"], start=1):
                cell = QLabel(PENDING if key == "sil" and r.get(key) is None else _fmt(r.get(key)))
                self.table.addWidget(cell, i, c)
                if key == "sil":
                    self.sil_cells[r["label"]] = cell
        values = self.jobs.request(self.data, ch)   # silhouette on demand (None: being computed)
        if values is not None:
            self._show_silhouette(self.data, ch, values)

    def _show_silhouette(self, data, ch, values: dict):
        if data is not self.data or ch != self.data.channels[self.picker.current_row()]:
            return   # another channel / newer data is shown meanwhile
        for k, cell in self.sil_cells.items():
            if k in values:
                cell.setText(_fmt(values[k]))

    def toggle(self, k: int, on: bool):
        item = self.scatter_items.get(k)
        if item is not None:
            item.setSymbolPen(pg.mkPen(plot_theme.DARK, width=2) if on else None)
            item.setSymbolSize(11 if on else 7)
        if on:
            d = self.data
            ch = d.channels[self.picker.current_row()]
            sel = d.mask(ch) & (d.labels == k)
            if sel.any():
                n_k = max(len(d.cluster_ids(ch)), 1)
                self.mean_items[k] = self.waves.add_mean(d.waveform_time(), d.waveforms[sel].mean(axis=0),
                                                         channel_color(k, n_k))
        else:
            item = self.mean_items.pop(k, None)
            if item is not None:
                self.waves.removeItem(item)


@register_scope("Clusters (PCA + quality)", ClusterData, order=5)
def open_clusters(data: ClusterData, title: str, parent):
    return ClustersScope(data, parent)
