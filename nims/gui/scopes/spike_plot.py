"""Shared widget: overlaid spike waveforms + mean + peak-to-peak label (legacy nSpikeScopeWidget)."""
from __future__ import annotations

import numpy as np
import pyqtgraph as pg

from nims.data import ClusterData, SpikeData

from .. import plot_theme
from .plot_helpers import channel_color, snippets_path


class SpikePlot(pg.PlotWidget):
    """Draws one channel of a SpikeData. With ClusterData, spikes are coloured by cluster."""

    def __init__(self, compact: bool = False, parent=None):
        super().__init__(parent=parent)
        # no fast_plot(): clip-to-view and peak downsampling assume increasing x, but overlaid snippets
        # repeat the same time axis thousands of times (they would be clipped away)
        self.plotItem.setDownsampling(ds=1, auto=False)
        self.plotItem.setClipToView(False)
        self.compact = compact
        self.text = pg.TextItem("", color=plot_theme.DARK, anchor=(1, 1))
        self.text.setParentItem(self.plotItem.getViewBox())
        self.plotItem.getViewBox().sigResized.connect(self._place_text)
        if compact:
            self.hideAxis("bottom")
            self.hideAxis("left")
            self.setMenuEnabled(False)
        else:
            self.setLabel("bottom", "Time", units="s")
            self.setLabel("left", "Amplitude (µV)")
        self._place_text()

    def _place_text(self):
        r = self.plotItem.getViewBox().rect()
        self.text.setPos(r.width() - 10, r.height() - 10)

    def show_channel(self, s: SpikeData, channel_id, max_spikes: int = 5000, highlight: set | None = None,
                     title: str | None = None):
        self.plotItem.clear()
        m = s.mask(channel_id)
        waves = s.waveforms[m]
        t = s.waveform_time()
        if title is not None:
            self.setTitle(title, size="8pt" if self.compact else "10pt")
        if len(waves) == 0:
            self.text.setText("no spikes")
            return None
        pick = np.arange(len(waves))
        if len(pick) > max_spikes:  # draw a random subset, keep the mean exact
            pick = np.sort(np.random.default_rng(0).choice(len(waves), max_spikes, replace=False))
        n_ch = max(s.n_channels, 1)
        if isinstance(s, ClusterData) and len(s.labels[m]) and s.labels[m].max() >= 0:  # channel was clustered
            labels = s.labels[m]
            n_k = max(int(labels.max()) + 1, 1) if len(labels) else 1
            for k in sorted(set(labels[pick].tolist())):
                sel = pick[labels[pick] == k]
                alpha = 150 if highlight and k in highlight else 60
                x, y = snippets_path(t, waves[sel])
                self.plot(x, y, pen=pg.mkPen(channel_color(max(k, 0), n_k, alpha)), connect="finite")
        else:
            x, y = snippets_path(t, waves[pick])
            row = s.channels.index(channel_id) if channel_id in s.channels else 0
            self.plot(x, y, pen=pg.mkPen(channel_color(row, n_ch, 60)), connect="finite")
        mean = waves.mean(axis=0)
        self.plot(t, mean, pen=pg.mkPen(plot_theme.DARK, width=2))
        p2p = round(float(mean.max() - mean.min()), 2)
        self.text.setText(f"{p2p} µV" if self.compact else f"Peak to peak: {p2p} µV")
        return mean

    def add_mean(self, t, mean, color, width=3):
        return self.plot(t, mean, pen=pg.mkPen(color, width=width))
