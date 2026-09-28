"""Spike Viewer part: "Clustering" tab.

Legacy nClusteringWidget + pushButton_runClustering_pressed + clusterToggled: algorithm, cluster
count, Run Clustering, PC1/PC2 scatter, quality table (Isolation distance / L-ratio / Silhouette)
with the recommended thresholds, and one check box per cluster that highlights its points (the
window overlays the cluster mean on the spike scope). The clustering itself runs in the block.
"""
from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import Signal
from PySide6.QtWidgets import (QCheckBox, QComboBox, QGridLayout, QHBoxLayout, QLabel, QPushButton, QSpinBox,
                               QVBoxLayout, QWidget)

from nims.processing.spike.quality import RECOMMENDED
from nims.viewers.spike_viewer import ALGORITHMS

from ..scopes.plot_helpers import channel_color


def _fmt(v) -> str:
    return "n/a" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:.2f}"


class ClusteringPanel(QWidget):
    runRequested = Signal(dict)          # parameter changes (clustering=True, algorithm, ...)
    stopRequested = Signal()             # clustering=False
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
        self.cluster_all = QCheckBox("All channels")
        self.cluster_all.setToolTip("Cluster every channel (off: only the shown channel, like the legacy app)")
        self.run = QPushButton("Run Clustering")
        self.run.clicked.connect(self._run)
        self.stop = QPushButton("Off")
        self.stop.setToolTip("Turn clustering off (removes the block's 'clusters' output)")
        self.stop.clicked.connect(self.stopRequested)

        self.scatter = pg.PlotWidget()
        self.scatter.setLabel("bottom", "PC1")
        self.scatter.setLabel("left", "PC2")
        self.scatter.setMinimumHeight(180)
        self.message = QLabel("")
        self.message.setStyleSheet("color:#607d8b;")
        self.table = QGridLayout()
        self.checks: dict[int, QCheckBox] = {}
        self.scatter_items: dict[int, pg.PlotDataItem] = {}

        controls = QGridLayout()
        controls.addWidget(QLabel("Algorithm"), 0, 0)
        controls.addWidget(self.algorithm, 0, 1)
        controls.addWidget(QLabel("Clusters"), 1, 0)
        controls.addWidget(self.n_clusters, 1, 1)
        controls.addWidget(QLabel("PCA components"), 2, 0)
        controls.addWidget(self.n_pcs, 2, 1)
        controls.addWidget(self.cluster_all, 3, 0, 1, 2)
        buttons = QHBoxLayout()
        buttons.addWidget(self.run, 1)
        buttons.addWidget(self.stop)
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
    def load(self, p):
        for w in (self.algorithm, self.n_clusters, self.n_pcs, self.cluster_all):
            w.blockSignals(True)
        self.algorithm.setCurrentText(p.algorithm)
        self.n_clusters.setValue(p.n_clusters)
        self.n_clusters.setEnabled(p.algorithm != "Isosplit")
        self.n_pcs.setValue(p.n_pcs)
        self.cluster_all.setChecked(p.cluster_all)
        for w in (self.algorithm, self.n_clusters, self.n_pcs, self.cluster_all):
            w.blockSignals(False)
        self.stop.setEnabled(p.clustering)

    def _run(self):
        self.runRequested.emit(dict(clustering=True, algorithm=self.algorithm.currentText(),
                                    n_clusters=int(self.n_clusters.value()), n_pcs=int(self.n_pcs.value()),
                                    cluster_all=self.cluster_all.isChecked()))

    # results ------------------------------------------------------------------
    def show_channel(self, clusters, channel_id, message: str = "", checked: set | None = None):
        """Draw the scatter and the quality table of one channel (clusters may be None)."""
        self.scatter.plotItem.clear()
        self.scatter_items.clear()
        self._clear_table()
        self.message.setText(message)
        if clusters is None:
            return
        m = clusters.mask(channel_id)
        labels, pcs = clusters.labels[m], clusters.features[m]
        ks = clusters.cluster_ids(channel_id)
        n_k = max(len(ks), 1)
        for k in ks:
            sel = labels == k
            x = pcs[sel, 0]
            y = pcs[sel, 1] if pcs.shape[1] > 1 else np.zeros(len(x))
            self.scatter_items[k] = self.scatter.plot(x, y, pen=None, symbol="o", symbolBrush=channel_color(k, n_k),
                                                      symbolPen=None, symbolSize=7)
        rows = [r for r in clusters.metrics if r["channel"] == channel_id]
        for i, r in enumerate(rows, start=1):
            box = QCheckBox(f"Cluster {r['label']} (n={r['n']})")
            self.checks[r["label"]] = box
            self.table.addWidget(box, i, 0)
            for c, key in enumerate(["p2p", "iso", "lratio", "sil"], start=1):
                self.table.addWidget(QLabel(_fmt(r[key])), i, c)
            if checked and r["label"] in checked:
                box.setChecked(True)
                self._highlight(r["label"], True)
            box.toggled.connect(lambda on, k=r["label"]: self._toggled(k, on))

    def _clear_table(self):
        while self.table.count():
            w = self.table.takeAt(0).widget()
            if w is not None:
                w.deleteLater()
        self.checks.clear()
        for c, head in enumerate(["Cluster", "Peak to peak", "Isolation Dist.", "L-ratio", "Silhouette"]):
            self.table.addWidget(QLabel(f"<b>{head}</b>"), 0, c)

    def _toggled(self, k: int, on: bool):
        self._highlight(k, on)
        self.clusterToggled.emit(k, on)

    def _highlight(self, k: int, on: bool):
        item = self.scatter_items.get(k)
        if item is not None:
            item.setSymbolPen(pg.mkPen("w", width=2) if on else None)
            item.setSymbolSize(11 if on else 7)

    def checked(self) -> set[int]:
        return {k for k, b in self.checks.items() if b.isChecked()}
