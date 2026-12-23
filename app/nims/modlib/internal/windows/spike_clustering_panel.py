"""Spike Clustering part: settings, PCA scatter and quality table of the current channel.

Legacy nClusteringWidget + pushButton_runClustering_pressed + clusterToggled: algorithm, cluster
count, Run Clustering, PC1/PC2 scatter, quality table (Isolation distance / L-ratio / Silhouette)
with the recommended thresholds, and one check box per cluster that highlights it (scatter and the
window's waveform panel). The clustering itself runs in the block.

Per channel: Run Clustering clusters every channel ("All channels") or the current one, keeping the
channels clustered before. "Own settings for this channel" keeps this channel's algorithm / cluster
count / PCs apart from the settings for all channels. Clear removes the current channel's clusters
(when not clustering every channel). Settings apply when Run Clustering is pressed.
"""
from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import Signal
from PySide6.QtWidgets import (QCheckBox, QComboBox, QGridLayout, QHBoxLayout, QLabel, QPushButton, QSpinBox,
                               QVBoxLayout, QWidget)

from nims.api.gui import plot_theme
from nims.modlib.internal.plots.silhouette_jobs import PENDING
from nims.modlib.internal.spike.quality import RECOMMENDED
from nims.modlib.internal.spike.spike_settings import ALGORITHMS, ALL, FROM_FILE, editable_clustering
from nims.modlib.internal.windows.spike_clustering_style import ClusterStyle, default_style


def _fmt(v) -> str:
    return "n/a" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:.2f}"


class ClusteringPanel(QWidget):
    runRequested = Signal(dict)          # {algorithm, n_clusters, n_pcs, own, all}
    clearRequested = Signal()            # remove the shown channel's clusters
    silhouetteAllToggled = Signal(bool)  # silhouette of every channel in the output
    clusterToggled = Signal(int, bool)   # legacy sigClusterToggled

    def __init__(self, parent=None):
        super().__init__(parent)
        self.algorithm = QComboBox()
        self.algorithm.addItems(ALGORITHMS)
        self.algorithm.currentTextChanged.connect(lambda t: self.n_clusters.setEnabled(t != "Isosplit"))
        self.n_clusters = QSpinBox()
        self.n_clusters.setRange(1, 20)
        self.n_pcs = QSpinBox()
        self.n_pcs.setRange(1, 10)
        self.own = QCheckBox("Own settings for this channel")
        self.own.setToolTip("On: these settings are used for the shown channel only.\n"
                            "Off: the shown channel uses the settings for all channels.")
        self.cluster_all = QCheckBox("All channels")
        self.cluster_all.setToolTip("Cluster every channel (off: the shown channel, keeping the ones clustered before)")
        self.source = QLabel("")
        self.source.setStyleSheet("color:#607d8b;")
        self.sil_all = QCheckBox("Silhouette for all channels")
        self.sil_all.setToolTip("On: the 'clusters' output carries the silhouette of every channel (e.g. before saving).\n"
                                "Off: it is computed only for the channel shown here, when you look at it.")
        self.sil_all.toggled.connect(self.silhouetteAllToggled)
        self.run = QPushButton("Run Clustering")
        self.run.clicked.connect(self._run)
        self.clear = QPushButton("Clear")
        self.clear.setToolTip("Remove the shown channel's clusters (the other channels keep theirs)")
        self.clear.clicked.connect(self.clearRequested)

        self.scatter = pg.PlotWidget()
        self.scatter.setLabel("bottom", "PC1")
        self.scatter.setLabel("left", "PC2")
        self.scatter.setMinimumHeight(180)
        self.message = QLabel("")
        self.message.setStyleSheet("color:#607d8b;")
        self.table = QGridLayout()
        self.checks: dict[int, QCheckBox] = {}
        self.sil_cells: dict[int, QLabel] = {}
        self.scatter_items: dict[int, pg.PlotDataItem] = {}
        self.point_size = default_style().point_size

        controls = QGridLayout()
        controls.addWidget(self.own, 0, 0, 1, 2)
        controls.addWidget(QLabel("Algorithm"), 1, 0)
        controls.addWidget(self.algorithm, 1, 1)
        controls.addWidget(QLabel("Clusters"), 2, 0)
        controls.addWidget(self.n_clusters, 2, 1)
        controls.addWidget(QLabel("PCA components"), 3, 0)
        controls.addWidget(self.n_pcs, 3, 1)
        controls.addWidget(self.cluster_all, 4, 0, 1, 2)
        controls.addWidget(self.sil_all, 5, 0, 1, 2)
        controls.addWidget(self.source, 6, 0, 1, 2)
        buttons = QHBoxLayout()
        buttons.addWidget(self.run, 1)
        buttons.addWidget(self.clear)
        rec = QLabel(RECOMMENDED)
        rec.setWordWrap(True)
        rec.setStyleSheet("color:#607d8b;")
        lay = QVBoxLayout(self)
        lay.addWidget(QLabel("<b>Spike Clustering</b>"))
        lay.addLayout(controls)
        lay.addLayout(buttons)
        lay.addWidget(self.message)
        lay.addWidget(self.scatter, 1)
        lay.addWidget(QLabel("<b>Cluster Quality</b>"))
        lay.addLayout(self.table)
        lay.addWidget(rec)

    # parameters ---------------------------------------------------------------
    def load(self, p, setting: dict | None = None, clustered: bool = False, can_edit: bool = True):
        """Show the settings of the shown channel (`setting` = channel_clustering(p, channel)).
        Unapplied edits stay while the same settings come back (e.g. after a threshold change)."""
        if setting is None:
            setting = dict(algorithm=p.algorithm, n_clusters=p.n_clusters, n_pcs=p.n_pcs, source=ALL)
        e = editable_clustering(setting)
        key = (tuple(sorted(e.items())), setting["source"], p.cluster_all)
        widgets = (self.algorithm, self.n_clusters, self.n_pcs, self.cluster_all, self.own)
        if key != getattr(self, "_loaded", None):
            self._loaded = key
            for w in widgets:
                w.blockSignals(True)
            self.algorithm.setCurrentText(e["algorithm"])
            self.n_clusters.setValue(e["n_clusters"])
            self.n_clusters.setEnabled(e["algorithm"] != "Isosplit")
            self.n_pcs.setValue(e["n_pcs"])
            self.cluster_all.setChecked(p.cluster_all)
            self.own.setChecked(setting["source"] != ALL)
            for w in widgets:
                w.blockSignals(False)
        self.sil_all.blockSignals(True)
        self.sil_all.setChecked(bool(p.silhouette_all))
        self.sil_all.blockSignals(False)
        self.source.setText("Clusters as saved in the sorting file." if setting["source"] == FROM_FILE else "")
        self.clear.setEnabled(clustered and not p.cluster_all)
        for w in widgets + (self.run,):
            w.setEnabled(can_edit and (w is not self.n_clusters or e["algorithm"] != "Isosplit"))

    def settings(self) -> dict:
        """The settings chosen in the panel (run or not)."""
        return dict(algorithm=self.algorithm.currentText(), n_clusters=int(self.n_clusters.value()),
                    n_pcs=int(self.n_pcs.value()), cluster_all=self.cluster_all.isChecked())

    def forget_edits(self):
        """The next load() shows the block's settings, also over edits not run yet."""
        self._loaded = None

    def _run(self):
        self.runRequested.emit(dict(algorithm=self.algorithm.currentText(), n_clusters=int(self.n_clusters.value()),
                                    n_pcs=int(self.n_pcs.value()), own=self.own.isChecked(),
                                    all=self.cluster_all.isChecked()))

    # results ------------------------------------------------------------------
    def show_channel(self, clusters, channel_id, message: str = "", checked: set | None = None,
                     style: ClusterStyle | None = None):
        """Draw the scatter and the quality table of one channel (clusters may be None)."""
        style = style or default_style()
        self.point_size = style.point_size
        self.scatter.plotItem.clear()
        self.scatter_items.clear()
        self._clear_table()
        self.message.setText(message)
        if clusters is None:
            return
        m = clusters.mask(channel_id)
        labels, pcs = clusters.labels[m], clusters.features[m]
        for k in clusters.cluster_ids(channel_id):
            sel = labels == k
            x = pcs[sel, 0]
            y = pcs[sel, 1] if pcs.shape[1] > 1 else np.zeros(len(x))
            self.scatter_items[k] = self.scatter.plot(x, y, pen=None, symbol="o", symbolBrush=style.color(k),
                                                      symbolPen=None, symbolSize=self.point_size)
        rows = [r for r in clusters.metrics if r["channel"] == channel_id]
        for i, r in enumerate(rows, start=1):
            box = QCheckBox(f"Cluster {r['label']} (n={r['n']})")
            self.checks[r["label"]] = box
            self.table.addWidget(box, i, 0)
            for c, key in enumerate(["p2p", "iso", "lratio", "sil"], start=1):
                cell = QLabel(PENDING if key == "sil" and r.get(key) is None else _fmt(r.get(key)))
                self.table.addWidget(cell, i, c)
                if key == "sil":
                    self.sil_cells[r["label"]] = cell
            if checked and r["label"] in checked:
                box.setChecked(True)
                self._highlight(r["label"], True)
            box.toggled.connect(lambda on, k=r["label"]: self._toggled(k, on))

    def set_silhouette(self, values: dict):
        """Fill the Silhouette column once it is computed (see silhouette_jobs.py)."""
        for k, cell in self.sil_cells.items():
            if k in values:
                cell.setText(_fmt(values[k]))

    def _clear_table(self):
        while self.table.count():
            w = self.table.takeAt(0).widget()
            if w is not None:
                w.deleteLater()
        self.checks.clear()
        self.sil_cells = {}
        for c, head in enumerate(["Cluster", "Peak to peak", "Isolation Dist.", "L-ratio", "Silhouette"]):
            self.table.addWidget(QLabel(f"<b>{head}</b>"), 0, c)

    def _toggled(self, k: int, on: bool):
        self._highlight(k, on)
        self.clusterToggled.emit(k, on)

    def _highlight(self, k: int, on: bool):
        item = self.scatter_items.get(k)
        if item is not None:
            item.setSymbolPen(pg.mkPen(plot_theme.DARK, width=2) if on else None)
            item.setSymbolSize(self.point_size + 4 if on else self.point_size)

    def checked(self) -> set[int]:
        return {k for k, b in self.checks.items() if b.isChecked()}
