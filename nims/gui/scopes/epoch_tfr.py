"""Scope: epoch time-frequency image of one channel — ERSP (power change from the baseline) or ITC
(inter-trial coherence, 0…1), time from the event onset × frequency.

Frequencies may be log-spaced, so the image has one equal-height row per frequency and the left
axis is labelled with the frequencies. ERSP with a baseline uses a blue–red map centred on 0.
"""
from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QRectF
from PySide6.QtWidgets import QComboBox, QLabel, QVBoxLayout, QWidget

from nims.data.epoch_tfr import EpochTfrData

from .plot_helpers import ChannelPicker, controls_row
from .registry import register_scope

SHOW = ["ERSP", "ITC"]


class EpochTfrScope(QWidget):
    def __init__(self, data: EpochTfrData, parent=None):
        super().__init__(parent)
        self.data = data
        self.plot = pg.PlotWidget()
        self.plot.setLabel("bottom", "Time from onset", units="s")
        self.plot.setLabel("left", "Frequency (Hz)")
        self.image = pg.ImageItem()
        self.plot.addItem(self.image)
        self.onset = self.plot.addLine(x=0, pen=pg.mkPen((255, 255, 255), style=pg.QtCore.Qt.DashLine))
        self.colorbar = pg.ColorBarItem(colorMap="viridis", label="")
        self.colorbar.setImageItem(self.image, insert_in=self.plot.plotItem)
        self.picker = ChannelPicker(data, lambda r: self.redraw())
        self.show_combo = QComboBox()
        self.show_combo.addItems(SHOW)
        self.show_combo.currentIndexChanged.connect(lambda *_: self.redraw())
        self.info = QLabel()
        self.info.setStyleSheet("color:#607d8b;")
        lay = QVBoxLayout(self)
        lay.addLayout(controls_row(self.picker, "Show", self.show_combo, self.info))
        lay.addWidget(self.plot)
        self.redraw()

    def update_data(self, data: EpochTfrData):
        self.data = data
        self.picker.set_data(data)
        self.redraw()

    def show_itc(self, on: bool = True):
        self.show_combo.setCurrentIndex(1 if on else 0)

    def values(self) -> np.ndarray | None:
        d, row = self.data, self.picker.current_row()
        if row < 0 or row >= len(d.ersp):
            return None
        return (d.itc if self.show_combo.currentText() == "ITC" else d.ersp)[row].astype(np.float64)

    def redraw(self):
        d = self.data
        z = self.values()
        if z is None or not z.size:
            self.image.clear()
            return
        itc = self.show_combo.currentText() == "ITC"
        t, f = d.times, d.freqs
        if itc:
            levels, cmap, unit = (0.0, max(float(np.nanmax(z)), 1e-6)), "viridis", "ITC"
        elif d.baseline == "none":
            levels, cmap, unit = (float(np.nanmin(z)), float(np.nanmax(z)) or 1.0), "viridis", "power"
        else:
            lim = float(np.nanpercentile(np.abs(z), 99.5)) or 1.0
            levels, cmap, unit = (-lim, lim), "CET-D1", d.unit
        self.image.setImage(z.T, autoLevels=False)
        dt = (t[1] - t[0]) if len(t) > 1 else 1.0
        self.image.setRect(QRectF(t[0] - dt / 2, 0, dt * len(t), len(f)))
        self.colorbar.setColorMap(pg.colormap.get(cmap))
        self.colorbar.setLevels(values=levels)
        self.colorbar.axis.setLabel(unit)
        step = max(1, len(f) // 8)
        self.plot.getAxis("left").setTicks([[(i + 0.5, f"{f[i]:.3g}") for i in range(0, len(f), step)]])
        self.plot.setYRange(0, len(f), padding=0)
        self.plot.setXRange(t[0], t[-1], padding=0)
        self.info.setText(f"{d.n_epochs} epochs · baseline: {d.baseline}")


@register_scope("Epoch time-frequency", EpochTfrData, order=10)
def open_epoch_tfr(data: EpochTfrData, title: str, parent):
    return EpochTfrScope(data, parent)
