"""Widget of the Cluster view block: spike clusters of one channel — PCA scatter, waveforms, quality table and
the inter-spike intervals.

The scatter shows any two principal components (X / Y axis pickers: PC1, PC2, PC3 …). Ticking a cluster in the
table highlights its points, overlays its mean on the waveforms and draws its ISI histogram (with the
refractory period shaded; none ticked: every cluster). The table lists, per cluster, its size, peak to peak,
isolation distance, L-ratio and silhouette, and — after Spike Curation — its label (good / MUA / noise),
firing rate, ISI violations and SNR. Legacy nClusteringWidget + clusterToggled.
"""
from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from PySide6.QtWidgets import QCheckBox, QComboBox, QGridLayout, QHBoxLayout, QLabel, QVBoxLayout, QWidget

from nims.api import ClusterData
from nims.api.gui import NothingToShow, channel_color, plot_theme, register_view
from nims.modlib.internal.plots.plot_helpers import ChannelPicker, controls_row
from nims.modlib.internal.plots.silhouette_jobs import PENDING, SilhouetteJobs
from nims.modlib.internal.plots.spike_plot import SpikePlot
from nims.modlib.internal.spike.quality import RECOMMENDED
from nims.modules.viewer.cluster_view import BLOCK_NAME

REFRACTORY_MS = 1.5
ISI_MAX_MS = 100.0
ISI_BIN_MS = 1.0
COLUMNS = [("Peak to peak", "p2p"), ("Isolation Dist.", "iso"), ("L-ratio", "lratio"), ("Silhouette", "sil"),
           ("Label", "group"), ("Rate (Hz)", "rate_hz"), ("ISI viol (%)", "isi_viol"), ("SNR", "snr")]


def _fmt(v) -> str:
    if isinstance(v, str):
        return v
    return "–" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:.2f}"


NO_WAVEFORMS = ("These spikes have no waveforms (spike times only, e.g. units read from a file): this view draws the clusters' waveforms and PCA — the Firing Rate, ISI / Correlogram and Signal view blocks work with spike times.")


def _check(data):
    if not data.has_waveforms:
        raise NothingToShow(NO_WAVEFORMS)


class ClustersScope(QWidget):
    def __init__(self, data: ClusterData, parent=None):
        _check(data)
        super().__init__(parent)
        self.data = data
        self.sil_cells: dict[int, QLabel] = {}
        self.jobs = SilhouetteJobs(self)
        self.jobs.ready.connect(self._show_silhouette)
        self.picker = ChannelPicker(data, lambda r: self.show_row(r), rows=self._rows(data))
        self.pc_x, self.pc_y = QComboBox(), QComboBox()
        for box, tip in ((self.pc_x, "Principal component on the x axis"), (self.pc_y, "… and on the y axis")):
            box.setToolTip(tip)
            box.currentIndexChanged.connect(lambda _: self.show_row(self.picker.current_row()))
        self._fill_pcs()

        self.scatter = pg.PlotWidget()
        self.waves = SpikePlot()
        self.isi = pg.PlotWidget(title="Inter-spike intervals")
        self.isi.setLabel("bottom", "Interval", units="ms")
        self.isi.setLabel("left", "Spikes")
        self.table = QGridLayout()
        self.checks: dict[int, QCheckBox] = {}
        self.scatter_items: dict[int, pg.PlotDataItem] = {}
        self.mean_items: dict[int, pg.PlotDataItem] = {}

        plots = QHBoxLayout()
        plots.addWidget(self.scatter, 1)
        plots.addWidget(self.waves, 1)
        plots.addWidget(self.isi, 1)
        lay = QVBoxLayout(self)
        algo = data.clustering.get("algorithm", "")
        lay.addLayout(controls_row(self.picker, "X", self.pc_x, "Y", self.pc_y, f"Algorithm: {algo}"))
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

    def _fill_pcs(self):
        f = self.data.features
        n = f.shape[1] if f.ndim == 2 else 0
        names = [f"PC{i + 1}" for i in range(max(n, 1))]
        for box, default in ((self.pc_x, 0), (self.pc_y, min(1, len(names) - 1))):
            keep = box.currentIndex() if box.count() else default
            box.blockSignals(True)
            box.clear()
            box.addItems(names)
            box.setCurrentIndex(min(max(keep, 0), len(names) - 1))
            box.blockSignals(False)

    def update_data(self, data: ClusterData):
        """Live update: keep the selected channel, the PC axes and the ticked clusters (when they still exist)."""
        _check(data)
        ticked = [k for k, box in self.checks.items() if box.isChecked()]
        self.data = data
        self._fill_pcs()
        row = self.picker.set_data(data, self._rows(data))
        self.show_row(row)
        for k in ticked:
            if k in self.checks:
                self.checks[k].setChecked(True)

    def _xy(self, pcs: np.ndarray):
        if pcs.ndim != 2 or pcs.shape[1] == 0:
            return np.zeros(len(pcs)), np.zeros(len(pcs))
        i, j = self.pc_x.currentIndex(), self.pc_y.currentIndex()
        i, j = min(max(i, 0), pcs.shape[1] - 1), min(max(j, 0), pcs.shape[1] - 1)
        return pcs[:, i], pcs[:, j]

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
        self.scatter.setLabel("bottom", self.pc_x.currentText())
        self.scatter.setLabel("left", self.pc_y.currentText())
        self.scatter_items.clear()
        self.mean_items.clear()
        x, y = self._xy(pcs)
        for k in ks:
            sel = labels == k
            self.scatter_items[k] = self.scatter.plot(x[sel], y[sel], pen=None, symbol="o",
                                                      symbolBrush=channel_color(k, n_k), symbolPen=None, symbolSize=7)
        self.waves.show_channel(d, ch)
        self._fill_table(ch)
        self._draw_isi()

    def _fill_table(self, ch):
        while self.table.count():
            w = self.table.takeAt(0).widget()
            if w is not None:
                w.deleteLater()
        self.checks.clear()
        self.sil_cells = {}
        self.table.addWidget(QLabel("<b>Cluster</b>"), 0, 0)
        for c, (head, _) in enumerate(COLUMNS, start=1):
            self.table.addWidget(QLabel(f"<b>{head}</b>"), 0, c)
        rows = [r for r in self.data.metrics if r["channel"] == ch]
        for i, r in enumerate(rows, start=1):
            box = QCheckBox(f"Cluster {r['label']} (n={r['n']})")
            box.toggled.connect(lambda on, k=r["label"]: self.toggle(k, on))
            self.checks[r["label"]] = box
            self.table.addWidget(box, i, 0)
            for c, (_, key) in enumerate(COLUMNS, start=1):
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

    def _draw_isi(self):
        """ISI histogram of the ticked clusters (none ticked: every cluster), refractory period shaded."""
        p = self.isi.plotItem
        p.clear()
        d = self.data
        row = self.picker.current_row()
        if row < 0:
            return
        ch = d.channels[row]
        ks = d.cluster_ids(ch)
        ticked = [k for k, box in self.checks.items() if box.isChecked()] or ks
        n_k = max(len(ks), 1)
        edges = np.arange(0.0, ISI_MAX_MS + ISI_BIN_MS, ISI_BIN_MS)
        band = pg.LinearRegionItem((0, REFRACTORY_MS), movable=False, brush=pg.mkBrush(229, 57, 53, 40),
                                   pen=pg.mkPen(None))
        p.addItem(band)
        for k in ticked:
            t = np.sort(d.peak_index[d.mask(ch) & (d.labels == k)]) / d.fs * 1000.0
            if len(t) < 2:
                continue
            counts, _ = np.histogram(np.diff(t), bins=edges)
            p.plot(edges, counts, stepMode="center", pen=pg.mkPen(channel_color(k, n_k), width=1.6))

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
        self._draw_isi()


@register_view(BLOCK_NAME, order=5)
def open_clusters(data: ClusterData, title: str, parent):
    return ClustersScope(data, parent)
