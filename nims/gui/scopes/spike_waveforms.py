"""Widget of the Spike waveform view block: the spike waveforms of one channel (legacy "Spike analysis" spike
scope), and how their amplitude is spread and drifts over the recording.

Display: lines (every waveform, clusters in their colours, the mean on top), density (time × amplitude
histogram: where most waveforms run), or mean ± SD. Align: as detected, or each waveform shifted so its
negative / positive peak sits at the detection point (display only). "Max drawn" draws a random subset
(the mean, the density and the plots below use every spike). Below: the histogram of the peak-to-peak
amplitudes, and each spike's amplitude against its time in the recording (a slow drift, a step when the
electrode moved, two clouds for two units). Above the plot: spikes, rate and mean peak-to-peak.
The channel and every choice are kept when the data update (Live mode).
"""
from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QRectF, Qt
from PySide6.QtWidgets import QComboBox, QLabel, QSpinBox, QSplitter, QVBoxLayout, QWidget

from nims.data import ClusterData, SpikeData
from nims.viewers.views.spike_waveforms import BLOCK_NAME

from .. import plot_theme
from ..views.registry import register_view
from .plot_helpers import ChannelPicker, channel_color, controls_row
from .spike_plot import SpikePlot

LINES, DENSITY, MEAN_SD = "Lines", "Density", "Mean ± SD"
AS_DETECTED, TO_MIN, TO_MAX = "As detected", "To negative peak", "To positive peak"
AMP_BINS = 60
DENSITY_BINS = 120


def align(waves: np.ndarray, pre: int, how: str) -> np.ndarray:
    """Waveforms shifted so their negative / positive peak sits at sample `pre` (the parts shifted in are NaN)."""
    if how == AS_DETECTED or not len(waves):
        return waves
    w = np.asarray(waves, np.float64)
    peak = np.argmin(w, axis=1) if how == TO_MIN else np.argmax(w, axis=1)
    out = np.full_like(w, np.nan)
    n = w.shape[1]
    for k, shift in enumerate(pre - peak):
        if shift >= 0:
            out[k, shift:] = w[k, :n - shift]
        else:
            out[k, :n + shift] = w[k, -shift:]
    return out


class SpikeWaveformsScope(QWidget):
    def __init__(self, data: SpikeData, parent=None):
        super().__init__(parent)
        self.data = data
        rows, labels = self._rows(data)
        self.picker = ChannelPicker(data, lambda r: self.refresh(), rows=rows)
        for i, text in enumerate(labels):
            self.picker.combo.setItemText(i, text)
        self.max_spikes = QSpinBox()
        self.max_spikes.setRange(10, 1_000_000)
        self.max_spikes.setValue(5000)
        self.max_spikes.setToolTip("Draw at most this many spikes (random subset); the mean uses all")
        self.max_spikes.valueChanged.connect(lambda _: self.refresh())
        self.display = self._combo([LINES, DENSITY, MEAN_SD], "Every waveform, where most of them run, or mean ± SD")
        self.align_box = self._combo([AS_DETECTED, TO_MIN, TO_MAX], "Shift each waveform onto its peak (display only)")
        self.plot = SpikePlot()
        self.amp_hist = pg.PlotWidget(title="Peak-to-peak amplitude")
        self.amp_hist.setLabel("bottom", "Peak to peak", units="µV")
        self.amp_hist.setLabel("left", "Spikes")
        self.amp_time = pg.PlotWidget(title="Amplitude over the recording")
        self.amp_time.setLabel("bottom", "Time", units="s")
        self.amp_time.setLabel("left", "Peak to peak", units="µV")
        self.info = QLabel("")
        self.info.setStyleSheet("color:#455a64;")
        below = QSplitter(Qt.Horizontal)
        below.addWidget(self.amp_hist)
        below.addWidget(self.amp_time)
        below.setSizes([300, 600])
        body = QSplitter(Qt.Vertical)
        body.addWidget(self.plot)
        body.addWidget(below)
        body.setSizes([480, 220])
        lay = QVBoxLayout(self)
        lay.addLayout(controls_row(self.picker, "Display", self.display, "Align", self.align_box, "Max drawn",
                                   self.max_spikes))
        lay.addWidget(self.info)
        lay.addWidget(body, 1)
        self.refresh()

    def _combo(self, items, tip):
        c = QComboBox()
        c.addItems(items)
        c.setToolTip(tip)
        c.currentIndexChanged.connect(lambda _: self.refresh())
        return c

    @staticmethod
    def _rows(data: SpikeData):
        counts = data.counts()
        rows = [i for i, c in enumerate(data.channels) if counts.get(c, 0) > 0] or list(range(data.n_channels))
        return rows, [f"{data.channel_label(r)}  (n={counts.get(data.channels[r], 0)})" for r in rows]

    def update_data(self, data: SpikeData):
        """Live update: keep the selected channel (if it still has spikes), the choices and the zoom."""
        self.data = data
        rows, labels = self._rows(data)
        self.picker.set_data(data, rows, labels)
        self.refresh()

    def refresh(self):
        row = self.picker.current_row()
        if row < 0:
            return
        d = self.data
        ch = d.channels[row]
        m = d.mask(ch)
        waves = align(d.waveforms[m], d.pre, self.align_box.currentText())
        t = d.waveform_time()
        how = self.display.currentText()
        if how == LINES and self.align_box.currentText() == AS_DETECTED:
            self.plot.show_channel(d, ch, self.max_spikes.value())
        else:
            self._draw_custom(waves, t, how, row)
        self._amplitudes(d, m, waves)

    def _draw_custom(self, waves, t, how, row):
        p = self.plot
        p.plotItem.clear()
        if not len(waves):
            p.text.setText("no spikes")
            return
        with np.errstate(invalid="ignore"):
            mean, sd = np.nanmean(waves, axis=0), np.nanstd(waves, axis=0)
        if how == DENSITY:
            finite = waves[np.isfinite(waves)]
            lo, hi = np.percentile(finite, [0.5, 99.5]) if finite.size else (0.0, 1.0)
            edges = np.linspace(lo, hi, DENSITY_BINS + 1)
            img = np.zeros((len(t), DENSITY_BINS))
            for j in range(len(t)):
                col = waves[:, j]
                img[j], _ = np.histogram(col[np.isfinite(col)], bins=edges)
            item = pg.ImageItem(np.log1p(img))
            item.setColorMap(pg.colormap.get("inferno"))
            dt = (t[1] - t[0]) if len(t) > 1 else 1.0
            item.setRect(QRectF(float(t[0]), float(lo), dt * len(t), float(hi - lo)))
            p.addItem(item)
        elif how == MEAN_SD:
            up = pg.PlotDataItem(t, mean + sd, pen=pg.mkPen(None))
            down = pg.PlotDataItem(t, mean - sd, pen=pg.mkPen(None))
            p.addItem(up)
            p.addItem(down)
            c = pg.mkColor(channel_color(row, max(self.data.n_channels, 1)))
            c.setAlpha(70)
            p.addItem(pg.FillBetweenItem(up, down, brush=pg.mkBrush(c)))
        else:                                                   # lines, aligned
            pick = np.arange(len(waves))
            if len(pick) > self.max_spikes.value():
                pick = np.sort(np.random.default_rng(0).choice(len(waves), self.max_spikes.value(), replace=False))
            x = np.tile(np.append(t, np.nan), len(pick))
            y = np.hstack([waves[pick], np.full((len(pick), 1), np.nan)]).ravel()
            p.plot(x, y, pen=pg.mkPen(channel_color(row, max(self.data.n_channels, 1), 60)), connect="finite")
        p.plot(t, mean, pen=pg.mkPen(plot_theme.DARK if how != DENSITY else "#ffffff", width=2))
        p2p = round(float(np.nanmax(mean) - np.nanmin(mean)), 2)
        p.text.setText(f"Peak to peak: {p2p} µV")

    def _amplitudes(self, d: SpikeData, m: np.ndarray, waves: np.ndarray):
        h, s = self.amp_hist.plotItem, self.amp_time.plotItem
        h.clear()
        s.clear()
        if not len(waves):
            self.info.setText("no spikes on this channel")
            return
        with np.errstate(invalid="ignore"):
            amp = np.nanmax(waves, axis=1) - np.nanmin(waves, axis=1)
        times = d.peak_times[m] if hasattr(d, "peak_times") else d.peak_index[m] / d.fs
        clustered = isinstance(d, ClusterData) and len(d.labels) == d.n_spikes and (d.labels[m] >= 0).any()
        if clustered:
            labels = d.labels[m]
            n_k = max(int(labels.max()) + 1, 1)
            for k in sorted(set(labels.tolist())):
                sel = labels == k
                color = channel_color(max(k, 0), n_k)
                cnt, edges = np.histogram(amp[sel], bins=AMP_BINS, range=(0, float(np.nanmax(amp)) or 1.0))
                h.plot(edges, cnt, stepMode="center", pen=pg.mkPen(color, width=1.5))
                s.addItem(pg.ScatterPlotItem(times[sel], amp[sel], size=3, pen=None, brush=pg.mkBrush(color)))
        else:
            cnt, edges = np.histogram(amp[np.isfinite(amp)], bins=AMP_BINS)
            h.plot(edges, cnt, stepMode="center", fillLevel=0, brush=pg.mkBrush(30, 136, 229, 90),
                   pen=pg.mkPen("#1e88e5", width=1.5))
            s.addItem(pg.ScatterPlotItem(times, amp, size=3, pen=None, brush=pg.mkBrush(30, 136, 229, 140)))
        span = float(times.max() - times.min()) if len(times) > 1 else 0.0
        rate = f", {len(times) / span:.2f} Hz" if span > 0 else ""
        self.info.setText(f"{len(waves)} spikes{rate} · mean peak to peak {np.nanmean(amp):.1f} µV "
                          f"(SD {np.nanstd(amp):.1f})")


@register_view(BLOCK_NAME, order=10)
def open_spike_waveforms(data: SpikeData, title: str, parent):
    return SpikeWaveformsScope(data, parent)
