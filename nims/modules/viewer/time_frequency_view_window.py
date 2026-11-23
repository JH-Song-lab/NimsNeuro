"""Widget of the Time-frequency view block: epoch time-frequency results — ERSP (power change from the
baseline) or ITC (inter-trial coherence, 0…1), time from the event onset × frequency.

Show: one channel, a grid of the ticked channels (one colour range for all), or their mean. Colour map and
colour range (auto: 99.5th percentile of |ERSP|, centred on 0 with a baseline; full; fixed). Frequency and
time ranges. Below: the mean of a band (Delta … High Gamma, or your own) over time. Right: the values over
frequency at the clicked time (dashed line on the image). The mouse shows time, frequency and value.

Wavelet frequencies may be log-spaced: then the image has one equal-height row per frequency and the left
axis is labelled with round frequencies at their place; evenly spaced frequencies (linear wavelets, STFT,
multitaper) are drawn on a plain Hz axis (draw_tf_image, nims/modlib/internal/plots/tf_image.py). STFT / multitaper
time points whose window does not fit inside the epoch are NaN and stay blank.
"""
from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QComboBox, QDoubleSpinBox, QLabel, QSplitter, QStackedWidget, QVBoxLayout,
                               QWidget)

from nims.api import EpochTfrData
from nims.api.gui import TIME_EVENT, link_time_axis, register_view
from nims.modlib.internal.plots.plot_helpers import ChannelPicker, controls_row
from nims.modlib.internal.plots.tf_image import COLORMAPS, FreqAxis, draw_tf_image
from nims.modlib.internal.spectral.band_power import BANDS
from nims.modlib.internal.widgets.channel_checklist import ChannelChecklist
from nims.modules.viewer.time_frequency_view import BLOCK_NAME

SHOW = ["ERSP", "ITC"]
ONE, GRID, MEAN = "One channel", "Grid", "Mean of channels"
AUTO, FULL, FIXED = "Auto", "Full", "Fixed"
NO_BAND, CUSTOM = "(none)", "Custom"
MAX_GRID = 36


class EpochTfrScope(QWidget):
    def __init__(self, data: EpochTfrData, parent=None):
        super().__init__(parent)
        self.data = data
        self.axis = FreqAxis(data.freqs)
        self.clicked_t: float | None = None
        self.plot = pg.PlotWidget()
        self.plot.setLabel("bottom", "Time from onset", units="s")
        link_time_axis(self.plot, TIME_EVENT)   # Link time (window header)
        self.plot.setLabel("left", "Frequency (Hz)")
        self.image = pg.ImageItem()
        self.plot.addItem(self.image)
        self.onset = self.plot.addLine(x=0, pen=pg.mkPen((255, 255, 255), style=Qt.DashLine))
        self.cursor = pg.InfiniteLine(angle=90, pen=pg.mkPen("#ffeb3b", width=1, style=Qt.DashLine))
        self.cursor.setVisible(False)
        self.plot.addItem(self.cursor, ignoreBounds=True)
        self.colorbar = pg.ColorBarItem(colorMap="viridis", label="")
        self.colorbar.setImageItem(self.image, insert_in=self.plot.plotItem)
        self.grid = pg.GraphicsLayoutWidget()
        self.stack = QStackedWidget()
        self.stack.addWidget(self.plot)
        self.stack.addWidget(self.grid)
        self.slice_plot = pg.PlotWidget(title="At the clicked time")
        self.slice_plot.setLabel("bottom", "Frequency", units="Hz")
        self.band_plot = pg.PlotWidget()
        self.band_plot.setLabel("bottom", "Time from onset", units="s")
        link_time_axis(self.band_plot, TIME_EVENT)
        self.band_plot.setMaximumHeight(170)
        self.band_plot.addLine(x=0, pen=pg.mkPen((150, 150, 150), style=Qt.DashLine))
        self.info = QLabel()
        self.info.setStyleSheet("color:#607d8b;")
        self.readout = QLabel("")
        self.readout.setStyleSheet("color:#455a64;")

        self.mode = self._combo([ONE, GRID, MEAN], "One channel, every ticked channel small, or their mean")
        self.picker = ChannelPicker(data, lambda r: self.redraw())
        self.channels = ChannelChecklist()
        self.channels.changed.connect(self.redraw)
        self.show_combo = self._combo(SHOW, "ERSP: power change from the baseline; ITC: phase consistency 0…1")
        self.cmap = self._combo(["(automatic)"] + COLORMAPS, "Colour map (automatic: blue–red for changes)")
        self.range_box = self._combo([AUTO, FULL, FIXED], "Colour range")
        self.lvl_lo, self.lvl_hi = self._spin(-1.0, ""), self._spin(1.0, "")
        t, f = data.times, data.freqs
        self.f_lo = self._spin(float(f[0]) if len(f) else 0.0, " Hz")
        self.f_hi = self._spin(float(f[-1]) if len(f) else 1.0, " Hz")
        self.t_lo = self._spin(float(t[0]) if len(t) else 0.0, " s")
        self.t_hi = self._spin(float(t[-1]) if len(t) else 1.0, " s")
        self.band = self._combo([NO_BAND] + [b for b, _, _ in BANDS] + [CUSTOM], "Mean of a band over time, below")
        self.band_lo, self.band_hi = self._spin(8.0, " Hz"), self._spin(13.0, " Hz")
        self.plot.scene().sigMouseClicked.connect(self._clicked)
        self.plot.scene().sigMouseMoved.connect(self._moved)

        top = QSplitter(Qt.Horizontal)
        top.addWidget(self.stack)
        top.addWidget(self.slice_plot)
        top.setSizes([760, 280])
        lay = QVBoxLayout(self)
        lay.addLayout(controls_row("Show", self.mode, self.picker, self.show_combo, self.info))
        lay.addLayout(controls_row("Colour map", self.cmap, "Range", self.range_box, self.lvl_lo, self.lvl_hi,
                                   "Frequency", self.f_lo, "–", self.f_hi, "Time", self.t_lo, "–", self.t_hi))
        lay.addWidget(self.channels)
        lay.addWidget(self.readout)
        lay.addWidget(top, 1)
        lay.addLayout(controls_row("Band over time", self.band, self.band_lo, self.band_hi))
        lay.addWidget(self.band_plot)
        self._fill_channels()
        self.redraw()

    def _combo(self, items, tip):
        c = QComboBox()
        c.addItems(items)
        c.setToolTip(tip)
        c.currentIndexChanged.connect(lambda _: self.redraw())
        return c

    def _spin(self, value: float, suffix: str) -> QDoubleSpinBox:
        w = QDoubleSpinBox()
        w.setRange(-1e9, 1e9)
        w.setDecimals(3)
        w.setSuffix(suffix)
        w.setValue(value)
        w.setKeyboardTracking(False)
        w.valueChanged.connect(lambda _: self.redraw())
        return w

    def update_data(self, data: EpochTfrData):
        self.data = data
        self.picker.set_data(data)
        self._fill_channels()
        self.redraw()

    def _fill_channels(self):
        d = self.data
        self.channels.blockSignals(True)
        self.channels.set_channels(list(range(len(d.ersp))), [d.channel_label(i) if i < d.n_channels else str(i)
                                                               for i in range(len(d.ersp))])
        self.channels.blockSignals(False)

    def show_itc(self, on: bool = True):
        self.show_combo.setCurrentIndex(1 if on else 0)

    def rows(self) -> list[int]:
        if self.mode.currentText() == ONE:
            r = self.picker.current_row()
            return [r] if 0 <= r < len(self.data.ersp) else []
        return [r for r in self.channels.checked() if r < len(self.data.ersp)]

    def values(self, rows=None) -> np.ndarray | None:
        """(n_freqs, n_times) of the shown channel (or the mean of `rows`)."""
        d = self.data
        rows = self.rows() if rows is None else rows
        if not rows:
            return None
        src = d.itc if self.show_combo.currentText() == "ITC" else d.ersp
        z = np.asarray(src[rows], np.float64)
        if len(rows) == 1:
            return z[0]
        with np.errstate(invalid="ignore"):
            return np.nanmean(z, axis=0)

    def _levels(self, z: np.ndarray) -> tuple[tuple[float, float], str, str]:
        d = self.data
        itc = self.show_combo.currentText() == "ITC"
        mode = self.range_box.currentText()
        finite = z[np.isfinite(z)]
        if mode == FIXED:
            levels = (self.lvl_lo.value(), self.lvl_hi.value())
        elif not finite.size:
            levels = (0.0, 1.0)
        elif itc:
            top = max(float(finite.max()), 1e-6)
            levels = (0.0, top) if mode == AUTO else (float(finite.min()), top)
        elif d.baseline == "none":
            levels = (float(finite.min()), float(finite.max()) or 1.0)
        else:
            lim = float(np.percentile(np.abs(finite), 99.5)) if mode == AUTO else float(np.abs(finite).max())
            levels = (-(lim or 1.0), lim or 1.0)
        if not levels[1] > levels[0]:
            levels = (levels[0], levels[0] + 1.0)
        auto_cmap = "viridis" if itc or d.baseline == "none" else "CET-D1"
        cmap = auto_cmap if self.cmap.currentIndex() == 0 else self.cmap.currentText()
        unit = "ITC" if itc else ("power" if d.baseline == "none" else d.unit)
        return levels, cmap, unit

    def redraw(self):
        d = self.data
        mode = self.mode.currentText()
        self.picker.setVisible(mode == ONE)
        self.channels.setVisible(mode != ONE)
        self.stack.setCurrentIndex(1 if mode == GRID else 0)
        for w in (self.lvl_lo, self.lvl_hi):
            w.setVisible(self.range_box.currentText() == FIXED)
        for w in (self.band_lo, self.band_hi):
            w.setVisible(self.band.currentText() == CUSTOM)
        rows = self.rows()
        z = self.values(rows)
        if z is None or not z.size or not np.isfinite(z).any():
            self.image.clear()
            return
        t, f = d.times, d.freqs
        if mode == GRID:
            self._draw_grid(rows)
        else:
            levels, cmap, unit = self._levels(z)
            self.axis = draw_tf_image(self.plot, self.image, t, f, z, levels, centred=True)
            if self.axis.even:
                self.plot.setLabel("left", "Frequency (Hz)", units=None)
            self.colorbar.setColorMap(pg.colormap.get(cmap))
            self.colorbar.setLevels(values=levels)
            self.colorbar.axis.setLabel(unit)
            self.plot.setYRange(*self.axis.y_range(self.f_lo.value(), self.f_hi.value()), padding=0)
            self.plot.setXRange(self.t_lo.value(), self.t_hi.value(), padding=0)
        self._draw_band(z)
        self._draw_slice(z)
        what = f"{len(rows)} channels" if mode != ONE else ""
        self.info.setText(f"{d.n_epochs} epochs · {d.method} · baseline: {d.baseline}"
                          + (f" · {what}" if what else ""))

    def _draw_grid(self, rows):
        d = self.data
        self.grid.clear()
        rows = rows[:MAX_GRID]
        zs = [self.values([r]) for r in rows]
        levels, cmap, _ = self._levels(np.concatenate([z.ravel() for z in zs]))
        cols = max(1, int(np.ceil(np.sqrt(len(rows)))))
        first = None
        for k, r in enumerate(rows):
            if k and k % cols == 0:
                self.grid.nextRow()
            plot = self.grid.addPlot(title=d.channel_label(r) if r < d.n_channels else str(r))
            link_time_axis(plot, TIME_EVENT)
            plot.titleLabel.setText(plot.titleLabel.text, size="8pt")
            img = pg.ImageItem()
            plot.addItem(img)
            ax = draw_tf_image(plot, img, d.times, d.freqs, zs[k], levels, centred=True)
            img.setColorMap(pg.colormap.get(cmap))
            plot.addLine(x=0, pen=pg.mkPen((255, 255, 255), style=Qt.DashLine))
            plot.setYRange(*ax.y_range(self.f_lo.value(), self.f_hi.value()), padding=0)
            plot.setXRange(self.t_lo.value(), self.t_hi.value(), padding=0)
            if len(rows) > 9:
                plot.hideAxis("left")
                plot.hideAxis("bottom")
            if first is None:
                first = plot
            else:
                plot.setXLink(first)
                plot.setYLink(first)

    def _draw_band(self, z: np.ndarray):
        p = self.band_plot.plotItem
        for it in [i for i in p.items if isinstance(i, pg.PlotDataItem)]:
            p.removeItem(it)
        name = self.band.currentText()
        self.band_plot.setVisible(name != NO_BAND)
        if name == NO_BAND:
            return
        lo, hi = ((self.band_lo.value(), self.band_hi.value()) if name == CUSTOM else
                  next((a, b) for n, a, b in BANDS if n == name))
        f = self.data.freqs
        sel = (f >= lo) & (f <= hi)
        if not sel.any():
            p.setTitle(f"No frequency in {lo:g}–{hi:g} Hz", size="9pt")
            return
        with np.errstate(invalid="ignore"):
            y = np.nanmean(z[sel], axis=0)
        p.plot(self.data.times, y, pen=pg.mkPen("#1e88e5", width=1.8), connect="finite")
        p.setTitle(f"{name if name != CUSTOM else 'Band'} {lo:g}–{hi:g} Hz ({self.show_combo.currentText()})",
                   size="9pt")
        p.setXRange(self.t_lo.value(), self.t_hi.value(), padding=0)

    def _draw_slice(self, z: np.ndarray):
        p = self.slice_plot.plotItem
        p.clear()
        if self.clicked_t is None or not len(self.data.times):
            return
        i = int(np.argmin(np.abs(self.data.times - self.clicked_t)))
        p.plot(self.data.freqs, z[:, i], pen=pg.mkPen("#e53935", width=2))
        p.setTitle(f"At {self.data.times[i] * 1000:.0f} ms", size="9pt")

    def _clicked(self, ev):
        if ev.button() != Qt.LeftButton or self.stack.currentIndex() != 0:
            return
        vb = self.plot.plotItem.getViewBox()
        if vb.sceneBoundingRect().contains(ev.scenePos()):
            self.show_time(vb.mapSceneToView(ev.scenePos()).x())

    def show_time(self, t: float):
        """The values over frequency at time t (s from the onset), on the right."""
        self.clicked_t = float(t)
        self.cursor.setValue(self.clicked_t)
        self.cursor.setVisible(True)
        z = self.values()
        if z is not None:
            self._draw_slice(z)

    def _moved(self, pos):
        vb = self.plot.plotItem.getViewBox()
        d = self.data
        if self.stack.currentIndex() != 0 or not vb.sceneBoundingRect().contains(pos) or not len(d.times):
            return
        pt = vb.mapSceneToView(pos)
        z = self.values()
        if z is None:
            return
        i = int(np.argmin(np.abs(d.times - pt.x())))
        j = (int(np.argmin(np.abs(d.freqs - pt.y()))) if self.axis.even
             else int(np.clip(np.floor(pt.y()), 0, len(d.freqs) - 1)))
        self.readout.setText(f"{d.times[i] * 1000:.0f} ms · {d.freqs[j]:.3g} Hz · {z[j, i]:.3g}")


@register_view(BLOCK_NAME, order=10)
def open_epoch_tfr(data: EpochTfrData, title: str, parent):
    return EpochTfrScope(data, parent)
