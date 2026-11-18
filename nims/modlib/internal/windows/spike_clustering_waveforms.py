"""Spike Clustering part: the current channel's clusters side by side — one panel of waveforms per cluster.

Each panel overlays the cluster's waveforms in its colour with the average on top. The more waveforms a
cluster has, the thinner and more transparent the lines (nims/modlib/internal/spike/waveform_stats.draw_style),
so a dense cluster shows where most waveforms run. Large clusters draw a random subset (the average and
counts use every spike). Colours, widths and opacity can be set in the window's Lines & colours
(spike_clustering_style.py). Panels share the x- and y-range (zoom one, the others follow); a ticked
cluster (quality table) is highlighted.
"""
from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from PySide6.QtWidgets import QGridLayout, QLabel, QVBoxLayout, QWidget

from nims.modlib.internal.spike.waveform_stats import average_waveform
from nims.framework.datatype import ClusterData

from nims.modlib.internal.plots.plot_helpers import RangeSync, snippets_path
from nims.modlib.internal.windows.spike_clustering_style import ClusterStyle, default_style

MAX_DRAWN = 1500
COLUMNS = 4
BG, BG_HIGHLIGHT = "#ffffff", "#fff8e1"


class ClusterWaveforms(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.message = QLabel("")
        self.message.setStyleSheet("color:#607d8b;")
        self.grid_widget = QWidget()
        self.grid = QGridLayout(self.grid_widget)
        self.grid.setSpacing(4)
        self.grid.setContentsMargins(0, 0, 0, 0)
        self.panels: dict[int, pg.PlotWidget] = {}
        self.sync = RangeSync()     # zoom / pan one panel: the others follow
        lay = QVBoxLayout(self)
        lay.setContentsMargins(2, 2, 2, 2)
        lay.addWidget(self.message)
        lay.addWidget(self.grid_widget, 1)

    def _clear(self):
        for p in self.panels.values():
            p.setParent(None)
            p.deleteLater()
        self.panels = {}

    def show_channel(self, s, ch, stat: str = "mean", highlight: set | None = None, message: str = "",
                     style: ClusterStyle | None = None):
        """s: ClusterData / SpikeData (or None). One panel per cluster (or one for unclustered spikes)."""
        style = style or default_style()
        self._clear()
        self.message.setText(message)
        if s is None:
            return
        m = s.mask(ch)
        waves = s.waveforms[m]
        if len(waves) == 0:
            self.message.setText(message or "No spikes on this channel.")
            return
        labels = s.labels[m] if isinstance(s, ClusterData) and len(s.labels) == s.n_spikes else None
        groups = [(-1, np.ones(len(waves), bool))]
        if labels is not None and (labels >= 0).any():
            groups = [(int(k), labels == k) for k in sorted(set(labels[labels >= 0].tolist()))]
            if (labels < 0).any():
                groups.append((-1, labels < 0))
        t_ms = s.waveform_time() * 1000
        st = "median" if stat.lower().startswith("median") else "mean"
        rng = np.random.default_rng(0)
        lo, hi = [], []
        for i, (k, sel) in enumerate(groups):
            w = waves[sel]
            n = len(w)
            pick = np.sort(rng.choice(n, MAX_DRAWN, replace=False)) if n > MAX_DRAWN else np.arange(n)
            p = pg.PlotWidget()
            p.setAntialiasing(True)
            p.setMenuEnabled(False)
            p.setMinimumSize(140, 110)
            p.plotItem.setDownsampling(ds=1, auto=False)
            x, y = snippets_path(t_ms, w[pick])
            p.plot(x, y, pen=style.wave_pen(k, len(pick)), connect="finite")
            c, se = average_waveform(w, st)
            p.plot(t_ms, c, pen=style.mean_pen())
            share = 100.0 * n / len(waves)
            name = "Not clustered" if k < 0 else f"Cluster {k}"
            drawn = f", {len(pick)} drawn" if len(pick) < n else ""
            p.setTitle(f"{name} · n = {n} ({share:.0f} %){drawn}", size="8pt")
            p.setLabel("bottom", "ms")
            lo.append(float(np.percentile(w[pick], 0.5)))
            hi.append(float(np.percentile(w[pick], 99.5)))
            self.grid.addWidget(p, i // COLUMNS, i % COLUMNS)
            self.panels[k] = p
        self.sync.set_plots(self.panels.values())
        if self.panels:
            pad, span = 0.05 * (max(hi) - min(lo) or 1), 0.02 * (t_ms[-1] - t_ms[0] or 1)
            self.sync.set_range((float(t_ms[0]) - span, float(t_ms[-1]) + span), (min(lo) - pad, max(hi) + pad))
        for k in highlight or ():
            self.highlight(k, True)

    def highlight(self, k: int, on: bool):
        p = self.panels.get(k)
        if p is not None:
            p.setBackground(BG_HIGHLIGHT if on else BG)
