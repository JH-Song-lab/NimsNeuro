"""Scope: PSD in dB + band power bar chart (legacy "Frequency analysis" tab, plotPSD)."""
from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from PySide6.QtWidgets import QDoubleSpinBox, QHBoxLayout, QVBoxLayout, QWidget

from nims.data import SpectrumData
from nims.analysis.spectral.band_power import band_powers

from .plot_helpers import ChannelPicker, channel_color, controls_row, fast_plot
from .registry import register_scope


class SpectrumScope(QWidget):
    def __init__(self, data: SpectrumData, parent=None):
        super().__init__(parent)
        self.data = data
        self.psd_plot = pg.PlotWidget()
        fast_plot(self.psd_plot)
        self.psd_plot.setLabel("left", "Power", units="dB/Hz")
        self.psd_plot.setLabel("bottom", "Frequency", units="Hz")
        self.band_plot = pg.PlotWidget()
        self.band_plot.setLabel("left", "Band power")

        self.picker = ChannelPicker(data, lambda r: self.show_row(r), "Channel" if not data.averaged else "Rows")
        fmax = float(data.freqs[-1]) if len(data.freqs) else 1.0
        self.f_lo, self.f_hi = QDoubleSpinBox(), QDoubleSpinBox()
        for w, v in ((self.f_lo, 0.0), (self.f_hi, min(2000.0, fmax))):  # legacy freqRange [0, 2000]
            w.setRange(0, fmax)
            w.setDecimals(1)
            w.setSuffix(" Hz")
            w.setValue(v)
            w.valueChanged.connect(self._range)

        lay = QVBoxLayout(self)
        lay.addLayout(controls_row(self.picker, "Frequency range", self.f_lo, "–", self.f_hi))
        row = QHBoxLayout()
        row.addWidget(self.psd_plot, 3)
        row.addWidget(self.band_plot, 2)
        lay.addLayout(row)
        self.show_row(0)

    def update_data(self, data: SpectrumData):
        """Live update: keep the selected channel and the frequency range."""
        self.data = data
        row = self.picker.set_data(data)
        fmax = float(data.freqs[-1]) if len(data.freqs) else 1.0
        for w in (self.f_lo, self.f_hi):
            w.blockSignals(True)
            w.setMaximum(fmax)
            w.blockSignals(False)
        self.show_row(max(row, 0))

    def _range(self):
        self.psd_plot.setXRange(self.f_lo.value(), self.f_hi.value())

    def show_row(self, row: int):
        if row < 0 or row >= len(self.data.psd):
            return
        freqs, pxx = self.data.freqs, self.data.psd[row]
        n = max(self.data.n_channels, 1)
        self.psd_plot.plotItem.clear()
        with np.errstate(divide="ignore"):
            self.psd_plot.plot(freqs, 10 * np.log10(pxx), pen=pg.mkPen(channel_color(row, n), width=2))
        self._range()

        bp = band_powers(freqs, pxx)
        win = self.band_plot
        win.plotItem.clear()
        if win.plotItem.legend is not None:
            win.plotItem.legend.clear()
        names = [b for b, _ in bp]
        powers = [0.0 if not np.isfinite(p) else p for _, p in bp]
        x = np.arange(len(names))
        win.getAxis("bottom").setTicks([list(zip(x, names))])
        legend = win.plotItem.legend or win.addLegend(offset=(10, 10))
        for i, (name, power) in enumerate(bp):
            bar = pg.BarGraphItem(x=[x[i]], height=[powers[i]], width=0.5, brush=pg.mkBrush(channel_color(i, len(names))),
                                  pen=pg.mkPen("k", width=0.8))
            win.addItem(bar)
            legend.addItem(pg.ItemSample(bar), f"{name} ({power:.1f})" if np.isfinite(power) else f"{name} (n/a)")
        if max(powers) > 0:
            win.setYRange(0, max(powers) * 1.2)


@register_scope("Spectrum (PSD + bands)", SpectrumData, order=10)
def open_spectrum(data: SpectrumData, title: str, parent):
    return SpectrumScope(data, parent)
