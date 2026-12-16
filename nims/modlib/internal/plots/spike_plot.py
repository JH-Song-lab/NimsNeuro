"""Shared widget: overlaid spike waveforms + mean + peak-to-peak label (legacy nSpikeScopeWidget)."""
from __future__ import annotations

import numpy as np
import pyqtgraph as pg

from nims.api import ClusterData, SpikeData
from nims.api.gui import channel_color, plot_theme
from nims.modlib.internal.plots.plot_helpers import snippets_path


UNCLUSTERED_COLOR = (144, 164, 174)


def unit_color(k: int, n: int, alpha: int = 255):
    """Colour of cluster k (grey for unclustered spikes, k = -1)."""
    return pg.mkColor(*UNCLUSTERED_COLOR, alpha) if k < 0 else channel_color(k, max(n, 1), alpha)


def unit_waves(s: ClusterData, channel_id, hide: set = frozenset()) -> list[tuple[int, np.ndarray]]:
    """[(cluster number, its waveforms)] of one channel, clusters first, unclustered (-1) last."""
    m = s.mask(channel_id)
    waves = s.waveforms[m]
    labels = s.labels[m] if len(s.labels) == s.n_spikes else np.full(len(waves), -1)
    ks = sorted(int(k) for k in np.unique(labels) if k >= 0) + ([-1] if (labels < 0).any() else [])
    return [(k, waves[labels == k]) for k in ks if k not in hide]


def unit_text(means: dict, compact: bool, unit: str = "µV") -> str:
    clustered = [k for k in means if k >= 0]
    big = max(float(v.max() - v.min()) for v in means.values())
    if not clustered:
        return f"{round(big, 1)} {unit}"
    n = f"{len(clustered)} unit{'s' if len(clustered) != 1 else ''}"
    return f"{n} · {round(big, 1)} {unit}" if compact else f"{n}, largest peak to peak {round(big, 1)} {unit}"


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
                     title: str | None = None, unit_means: bool = False, n_units: int | None = None,
                     hide: set | None = None):
        """unit_means: with ClusterData, draw each cluster's own mean in its colour (not one mean of all);
        n_units: number of colours (the same unit number gets the same colour on every channel);
        hide: cluster numbers left out (-1 = unclustered)."""
        if unit_means and isinstance(s, ClusterData):
            return self._show_units(s, channel_id, max_spikes, title, n_units, hide or set())
        self.plotItem.clear()
        unit = s.unit_of(channel_id)
        if not self.compact:
            self.setLabel("left", f"Amplitude ({unit})")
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
        self.text.setText(f"{p2p} {unit}" if self.compact else f"Peak to peak: {p2p} {unit}")
        return mean

    def _show_units(self, s: ClusterData, channel_id, max_spikes, title, n_units, hide):
        self.plotItem.clear()
        if title is not None:
            self.setTitle(title, size="8pt" if self.compact else "10pt")
        units = unit_waves(s, channel_id, hide)
        if not units:
            self.text.setText("no spikes")
            return None
        t = s.waveform_time()
        n_k = n_units or max([k for k, _ in units] + [0]) + 1
        per_unit = max(1, max_spikes // len(units))
        means = {}
        for k, waves in units:
            pick = np.arange(len(waves))
            if len(pick) > per_unit:
                pick = np.sort(np.random.default_rng(0).choice(len(waves), per_unit, replace=False))
            x, y = snippets_path(t, waves[pick])
            self.plot(x, y, pen=pg.mkPen(unit_color(k, n_k, 45)), connect="finite")
            means[k] = waves.mean(axis=0)
        for k, mean in means.items():
            self.plot(t, mean, pen=pg.mkPen(unit_color(k, n_k), width=2.2 if not self.compact else 1.8))
        self.text.setText(unit_text(means, self.compact, s.unit_of(channel_id)))
        return means

    def add_mean(self, t, mean, color, width=3):
        return self.plot(t, mean, pen=pg.mkPen(color, width=width))
