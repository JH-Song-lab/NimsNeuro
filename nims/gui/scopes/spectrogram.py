"""Scope: spectrogram image with colour bar (legacy plotSpectrogram, viridis, dB)."""
from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QRectF
from PySide6.QtWidgets import QComboBox, QDoubleSpinBox, QVBoxLayout, QWidget

from nims.data import SpectrogramData

from .plot_helpers import ChannelPicker, ScrollPlot, controls_row
from .registry import register_scope

COLORMAPS = ["viridis", "plasma", "inferno", "magma", "turbo", "CET-L17"]


class SpectrogramScope(QWidget):
    def __init__(self, data: SpectrogramData, parent=None):
        super().__init__(parent)
        self.data = data
        t = data.times
        self.view = ScrollPlot(float(t[0]) if len(t) else 0.0, float(t[-1]) if len(t) else 1.0,
                               window=max(10.0, float(t[-1] - t[0]) if len(t) else 1.0))
        self.plot = self.view.plot
        self.plot.setLabel("left", "Frequency", units="Hz")
        self.plot.setLabel("bottom", "Time", units="s")
        self.image = pg.ImageItem()
        self.plot.addItem(self.image)
        self.colorbar = pg.ColorBarItem(colorMap="viridis", label="dB")
        self.colorbar.setImageItem(self.image, insert_in=self.plot.plotItem)

        self.picker = ChannelPicker(data, self.show_row)
        self.cmap = QComboBox()
        self.cmap.addItems(COLORMAPS)
        self.cmap.currentTextChanged.connect(lambda name: self.colorbar.setColorMap(pg.colormap.get(name)))
        fmax = float(data.freqs[-1]) if len(data.freqs) else 1.0
        self.f_hi = QDoubleSpinBox()
        self.f_hi.setRange(1, fmax)
        self.f_hi.setSuffix(" Hz")
        self.f_hi.setValue(min(2000.0, fmax))  # legacy freqRange [0, 2000]
        self.f_hi.valueChanged.connect(lambda v: self.plot.setYRange(0, v, padding=0))

        lay = QVBoxLayout(self)
        lay.addLayout(controls_row(self.picker, "Max frequency", self.f_hi, "Colour map", self.cmap))
        lay.addWidget(self.view)
        self.show_row(0)

    def update_data(self, data: SpectrogramData):
        """Live update: keep the selected channel, colour map, frequency limit and time window."""
        self.data = data
        t = data.times
        if len(t):
            self.view.set_bounds(float(t[0]), float(t[-1]))
        fmax = float(data.freqs[-1]) if len(data.freqs) else 1.0
        self.f_hi.blockSignals(True)
        self.f_hi.setMaximum(fmax)
        self.f_hi.blockSignals(False)
        self.show_row(max(self.picker.set_data(data), 0))

    def show_row(self, row: int):
        d = self.data
        if row < 0 or row >= len(d.sxx):
            return
        sxx_db = 10 * np.log10(d.sxx[row].astype(np.float64) + 1e-10)
        self.image.setImage(sxx_db.T, autoLevels=False)
        if len(d.times) > 1 and len(d.freqs) > 1:
            self.image.setRect(QRectF(d.times[0], d.freqs[0], d.times[-1] - d.times[0], d.freqs[-1] - d.freqs[0]))
        finite = sxx_db[np.isfinite(sxx_db)]  # frames over bad intervals are NaN
        self.colorbar.setLevels(values=(float(finite.min()), float(finite.max())) if finite.size else (0.0, 1.0))
        self.plot.setYRange(0, self.f_hi.value(), padding=0)


@register_scope("Spectrogram", SpectrogramData, order=10)
def open_spectrogram(data: SpectrogramData, title: str, parent):
    return SpectrogramScope(data, parent)
