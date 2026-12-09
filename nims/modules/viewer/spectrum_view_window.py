"""Widget of the Spectrum view block: the power spectra (PSD) of every channel, looked at in several ways.

Show
  One channel   the PSD of the channel picked in the drop-down
  Overlay       the ticked channels on one plot, each in its colour (legend)
  Grid          one small plot per ticked channel, same axes (spot the odd channel)
  Mean ± SD     the mean of the ticked channels with a ± SD band
  Heatmap       channels × frequency as an image (colour = power): the whole probe at once
Power: dB (10·log10), linear, or linear on a log axis. Normalise: none, or relative (% of each channel's
total power per Hz) to compare channels of different gain. Frequency axis linear or log, range from – to.
Bands: the standard bands (Delta … High Gamma) shaded with their names. Peak: the highest local maximum in
the range (a rhythm, not the 1/f low end) is marked and written next to it. Right: band power bars of the
shown channel (several channels: mean ± SD over them). Below: per channel, the peak frequency, its power
and the strongest band (sortable).
The mouse shows frequency and value under it. Choices are kept when the data update (Live mode).
"""
from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QRectF, Qt
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDoubleSpinBox, QHeaderView, QLabel, QSplitter,
                               QStackedWidget, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget)

from nims.api import SpectrumData
from nims.api.gui import channel_color, register_view
from nims.modlib.internal.plots.plot_helpers import ChannelPicker, controls_row, fast_plot
from nims.modlib.internal.spectral.band_power import BANDS, band_powers
from nims.modlib.internal.widgets.channel_checklist import ChannelChecklist
from nims.modules.viewer.spectrum_view import BLOCK_NAME

ONE, OVERLAY, GRID, MEAN, HEATMAP = "One channel", "Overlay", "Grid", "Mean ± SD", "Heatmap"
SHOWS = [ONE, OVERLAY, GRID, MEAN, HEATMAP]
DB, LINEAR, LOG = "dB", "Linear", "Log axis"
NORM_NONE, NORM_REL = "None", "Relative (% of total)"
MAX_GRID = 64
BAND_ALPHA = 28


class _Cell(QTableWidgetItem):
    """A table cell that sorts by its number (Qt.UserRole) when it has one."""

    def __lt__(self, other):
        a, b = self.data(Qt.UserRole), other.data(Qt.UserRole)
        if a is not None and b is not None:
            return a < b
        return self.text() < other.text()      # (super().__lt__ would call back into this)


def transform(psd: np.ndarray, freqs: np.ndarray, power: str, norm: str) -> np.ndarray:
    """PSD rows as drawn: optionally relative (% of each row's total power per Hz), then dB or linear."""
    y = np.asarray(psd, np.float64)
    if norm == NORM_REL and len(freqs) > 1:
        total = np.trapezoid(y, freqs, axis=-1)
        y = 100.0 * y / np.where(total > 0, total, np.nan)[..., None]
    if power == DB:
        with np.errstate(divide="ignore", invalid="ignore"):
            y = 10 * np.log10(y)
    return y


def peak_index(f: np.ndarray, y: np.ndarray) -> int:
    """The spectral peak: the highest local maximum above 0 Hz (a 1/f spectrum is always highest at its low end,
    so the plain maximum would be no rhythm), else the highest point; -1 without values."""
    ok = np.isfinite(y) & (f > 0)
    if not ok.any():
        return -1
    yy = np.where(ok, y, -np.inf)
    local = np.flatnonzero((yy[1:-1] > yy[:-2]) & (yy[1:-1] >= yy[2:])) + 1
    return int(local[np.argmax(yy[local])]) if len(local) else int(np.argmax(yy))


def unit_of(power: str, norm: str, density: str = "µV²/Hz") -> tuple[str, str]:
    """(left-axis label, units) of the drawn values; density: the spectrum's own unit (SpectrumData.unit)."""
    if norm == NORM_REL:
        return ("Relative power (dB)", None) if power == DB else ("Relative power", "%/Hz")
    return ("Power", "dB/Hz") if power == DB else ("Power", density)


class SpectrumScope(QWidget):
    def __init__(self, data: SpectrumData, parent=None):
        super().__init__(parent)
        self.data = data
        self.show_box = self._combo(SHOWS, "How to show the channels")
        self.picker = ChannelPicker(data, lambda r: self.redraw(), "Channel" if not data.averaged else "Row")
        self.power = self._combo([DB, LINEAR, LOG], "dB = 10·log10(power); Log axis = linear power on a log scale")
        self.norm = self._combo([NORM_NONE, NORM_REL], "Relative: each channel divided by its total power")
        self.faxis = self._combo(["Linear", "Log"], "Frequency axis")
        fmax = float(data.freqs[-1]) if len(data.freqs) else 1.0
        self.f_lo, self.f_hi = QDoubleSpinBox(), QDoubleSpinBox()
        for w, v in ((self.f_lo, 0.0), (self.f_hi, min(2000.0, fmax))):  # legacy freqRange [0, 2000]
            w.setRange(0, fmax)
            w.setDecimals(1)
            w.setSuffix(" Hz")
            w.setValue(v)
            w.setKeyboardTracking(False)
            w.valueChanged.connect(lambda _: self.redraw())
        self.bands = QCheckBox("Bands")
        self.bands.setToolTip("Shade the standard bands (Delta … High Gamma)")
        self.peak = QCheckBox("Peak")
        self.peak.setToolTip("Mark the spectral peak in the frequency range (highest local maximum)")
        for c in (self.bands, self.peak):
            c.toggled.connect(lambda _: self.redraw())
        self.channels = ChannelChecklist()
        self.channels.changed.connect(self.redraw)
        self.channels.setToolTip("Channels of Overlay / Grid / Mean / Heatmap")

        self.plot = pg.PlotWidget()
        fast_plot(self.plot)
        self.plot.setLabel("bottom", "Frequency", units="Hz")
        self.plot.addLegend(offset=(-10, 10))
        self.grid = pg.GraphicsLayoutWidget()
        self.stack = QStackedWidget()
        self.stack.addWidget(self.plot)
        self.stack.addWidget(self.grid)
        self.band_plot = pg.PlotWidget()
        self.band_plot.setLabel("left", "Band power")
        self.band_plot.setMouseEnabled(x=False, y=False)
        self.readout = QLabel("")
        self.readout.setStyleSheet("color:#455a64;")
        self.table = QTableWidget(0, 4)
        self.table.setHorizontalHeaderLabels(["Channel", "Peak (Hz)", "Peak power", "Strongest band"])
        self.table.verticalHeader().setVisible(False)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.table.setSortingEnabled(True)
        self.plot.scene().sigMouseMoved.connect(self._moved)

        top = QSplitter(Qt.Horizontal)
        top.addWidget(self.stack)
        top.addWidget(self.band_plot)
        top.setSizes([700, 300])
        body = QSplitter(Qt.Vertical)
        body.addWidget(top)
        body.addWidget(self.table)
        body.setSizes([520, 160])
        lay = QVBoxLayout(self)
        lay.addLayout(controls_row("Show", self.show_box, self.picker, self.bands, self.peak))
        lay.addLayout(controls_row("Power", self.power, "Normalise", self.norm, "Frequency", self.faxis,
                                   self.f_lo, "–", self.f_hi))
        lay.addWidget(self.channels)
        lay.addWidget(self.readout)
        lay.addWidget(body, 1)
        self._fill_channels()
        self.redraw()

    def _combo(self, items, tip):
        c = QComboBox()
        c.addItems(items)
        c.setToolTip(tip)
        c.currentIndexChanged.connect(lambda _: self.redraw())
        return c

    # data ------------------------------------------------------------------------------------------------
    def update_data(self, data: SpectrumData):
        """Live update: keep the channel, the ticked channels, the way of showing and the frequency range."""
        self.data = data
        self.picker.set_data(data)
        fmax = float(data.freqs[-1]) if len(data.freqs) else 1.0
        for w in (self.f_lo, self.f_hi):
            w.blockSignals(True)
            w.setMaximum(fmax)
            w.blockSignals(False)
        self._fill_channels()
        self.redraw()

    def _fill_channels(self):
        d = self.data
        self.channels.blockSignals(True)
        self.channels.set_channels(list(range(len(d.psd))), [d.channel_label(i) if i < d.n_channels else str(i)
                                                              for i in range(len(d.psd))])
        self.channels.blockSignals(False)

    def show_row(self, row: int):
        """Show one channel (row of the PSD)."""
        if 0 <= row < len(self.data.psd):
            self.picker.set_row(row)
            self.show_box.setCurrentText(ONE)
            self.redraw()

    # helpers -----------------------------------------------------------------------------------------------
    def rows(self) -> list[int]:
        """Rows drawn: the picked one (One channel) or the ticked ones."""
        if self.show_box.currentText() == ONE:
            r = self.picker.current_row()
            return [r] if 0 <= r < len(self.data.psd) else []
        return [r for r in self.channels.checked() if r < len(self.data.psd)]

    def _mask(self) -> np.ndarray:
        f = self.data.freqs
        m = (f >= self.f_lo.value()) & (f <= self.f_hi.value())
        if self.faxis.currentText() == "Log":
            m &= f > 0
        return m

    def values(self, rows=None) -> np.ndarray:
        rows = self.rows() if rows is None else rows
        power = DB if self.power.currentText() == DB else LINEAR
        return transform(self.data.psd[rows], self.data.freqs, power, self.norm.currentText())

    def _style(self, plot: pg.PlotItem):
        log_x = self.faxis.currentText() == "Log"
        log_y = self.power.currentText() == LOG
        plot.setLogMode(x=log_x, y=log_y)
        label, units = unit_of(DB if self.power.currentText() == DB else LINEAR, self.norm.currentText(),
                               self.data.common_unit() if hasattr(self.data, "common_unit") else "µV²/Hz")
        plot.setLabel("left", label, units=units)
        lo, hi = self.f_lo.value(), self.f_hi.value()
        if log_x:
            f = self.data.freqs
            lo = max(lo, float(f[f > 0][0]) if (f > 0).any() else 1.0)
            plot.setXRange(np.log10(lo), np.log10(max(hi, lo * 1.01)), padding=0)
        else:
            plot.setXRange(lo, hi, padding=0)

    def _bands(self, plot: pg.PlotItem):
        if not self.bands.isChecked():
            return
        log_x = self.faxis.currentText() == "Log"
        for i, (name, lo, hi) in enumerate(BANDS):
            a, b = (np.log10(lo), np.log10(hi)) if log_x else (lo, hi)
            color = pg.mkColor(channel_color(i, len(BANDS)))
            color.setAlpha(BAND_ALPHA)
            region = pg.LinearRegionItem((a, b), movable=False, brush=pg.mkBrush(color), pen=pg.mkPen(None))
            region.setZValue(-20)
            plot.addItem(region)
            label = pg.TextItem(name, color="#607d8b", anchor=(0.5, 0))
            label.setPos((a + b) / 2, plot.getViewBox().viewRange()[1][1])
            plot.addItem(label, ignoreBounds=True)

    # drawing ----------------------------------------------------------------------------------------------
    def redraw(self):
        d = self.data
        show = self.show_box.currentText()
        self.picker.setVisible(show == ONE)
        self.channels.setVisible(show != ONE)
        self.stack.setCurrentIndex(1 if show == GRID else 0)
        p = self.plot.plotItem
        p.clear()
        if p.legend is not None:
            p.legend.clear()
        rows = self.rows()
        if not len(d.freqs) or not rows:
            self.readout.setText("No channel to show — tick channels (Channels ▸)")
            self._band_bars([])
            self._peak_table([])
            return
        m = self._mask()
        f = d.freqs[m]
        y = self.values(rows)[:, m]
        n = max(len(d.psd), 1)
        if show == GRID:
            self._draw_grid(rows, f, y)
        elif show == HEATMAP:
            self._draw_heatmap(rows, f, y)
        else:
            self._style(p)
            if show == MEAN:
                mean, sd = np.nanmean(y, axis=0), np.nanstd(y, axis=0)
                up = pg.PlotDataItem(f, mean + sd, pen=pg.mkPen(None))
                down = pg.PlotDataItem(f, mean - sd, pen=pg.mkPen(None))
                p.addItem(up)
                p.addItem(down)
                p.addItem(pg.FillBetweenItem(up, down, brush=pg.mkBrush(30, 136, 229, 60)))
                p.plot(f, mean, pen=pg.mkPen("#1e88e5", width=2.2), name=f"mean of {len(rows)} channels")
            else:
                for k, r in enumerate(rows):
                    name = d.channel_label(r) if r < d.n_channels else str(r)
                    p.plot(f, y[k], pen=pg.mkPen(channel_color(r, n), width=2 if show == ONE else 1.3),
                           name=name if show == OVERLAY and len(rows) <= 16 else None)
            self._bands(p)
            if self.peak.isChecked():
                self._mark_peak(p, f, np.nanmean(y, axis=0) if show != ONE else y[0])
        self._band_bars(rows)
        self._peak_table(rows)
        self.readout.setText(self._summary(rows))

    def _summary(self, rows) -> str:
        show = self.show_box.currentText()
        what = (self.data.channel_label(rows[0]) if show == ONE and rows[0] < self.data.n_channels else
                f"{len(rows)} of {len(self.data.psd)} channels")
        return f"{show}: {what} · {self.f_lo.value():g}–{self.f_hi.value():g} Hz"

    def _mark_peak(self, plot: pg.PlotItem, f: np.ndarray, y: np.ndarray):
        if not len(f) or not np.isfinite(y).any():
            return
        i = peak_index(f, y)
        if i < 0:
            return
        log_x = self.faxis.currentText() == "Log"
        x = np.log10(f[i]) if log_x else f[i]
        yy = np.log10(y[i]) if self.power.currentText() == LOG and y[i] > 0 else y[i]
        plot.addItem(pg.ScatterPlotItem([x], [yy], size=10, brush=pg.mkBrush("#e53935"), pen=pg.mkPen("w")))
        t = pg.TextItem(f"{f[i]:.3g} Hz", color="#c62828", anchor=(0, 1))
        t.setPos(x, yy)
        plot.addItem(t)

    def _draw_grid(self, rows, f, y):
        self.grid.clear()
        d = self.data
        n = min(len(rows), MAX_GRID)
        cols = max(1, int(np.ceil(np.sqrt(n))))
        lo = float(np.nanmin(y)) if np.isfinite(y).any() else 0.0
        hi = float(np.nanmax(y)) if np.isfinite(y).any() else 1.0
        first = None
        for k in range(n):
            if k and k % cols == 0:
                self.grid.nextRow()
            r = rows[k]
            plot = self.grid.addPlot(title=d.channel_label(r) if r < d.n_channels else str(r))
            plot.titleLabel.setText(plot.titleLabel.text, size="8pt")
            self._style(plot)
            plot.plot(f, y[k], pen=pg.mkPen(channel_color(r, max(len(d.psd), 1)), width=1.2))
            if self.power.currentText() != LOG:
                plot.setYRange(lo, hi, padding=0.05)
            if n > 16:
                plot.hideAxis("left")
                plot.hideAxis("bottom")
            if first is None:
                first = plot
            else:
                plot.setXLink(first)
                plot.setYLink(first)

    def _draw_heatmap(self, rows, f, y):
        p = self.plot.plotItem
        p.setLogMode(x=False, y=False)
        img = pg.ImageItem(np.nan_to_num(y.T, nan=float(np.nanmin(y)) if np.isfinite(y).any() else 0.0))
        img.setColorMap(pg.colormap.get("viridis"))
        if len(f) > 1:
            img.setRect(QRectF(float(f[0]), 0.0, float(f[-1] - f[0]), float(len(rows))))
        p.addItem(img)
        d = self.data
        ticks = [(k + 0.5, d.channel_label(r) if r < d.n_channels else str(r)) for k, r in enumerate(rows)]
        step = max(1, len(ticks) // 24)
        p.getAxis("left").setTicks([ticks[::step]])
        p.setLabel("left", "Channel", units=None)
        p.setXRange(float(f[0]) if len(f) else 0.0, float(f[-1]) if len(f) else 1.0, padding=0)
        p.setYRange(0, len(rows), padding=0)

    def _band_bars(self, rows):
        win = self.band_plot.plotItem
        win.clear()
        d = self.data
        if not rows or not len(d.freqs):
            return
        names = [b for b, _, _ in BANDS]
        per = np.array([[p for _, p in band_powers(d.freqs, d.psd[r])] for r in rows], float)
        mean = np.nanmean(per, axis=0)
        x = np.arange(len(names))
        self.band_plot.getAxis("bottom").setTicks([list(zip(x, names))])
        for i in range(len(names)):
            win.addItem(pg.BarGraphItem(x=[x[i]], height=[0.0 if not np.isfinite(mean[i]) else mean[i]], width=0.6,
                                        brush=pg.mkBrush(channel_color(i, len(names))), pen=pg.mkPen("k", width=0.6)))
        if len(rows) > 1:
            sd = np.nanstd(per, axis=0)
            win.addItem(pg.ErrorBarItem(x=x, y=np.nan_to_num(mean), height=2 * np.nan_to_num(sd), beam=0.2,
                                        pen=pg.mkPen("#37474f", width=1.2)))
        win.setTitle("Band power" + (f" (mean ± SD of {len(rows)})" if len(rows) > 1 else ""), size="9pt")
        top = np.nanmax(mean + (np.nanstd(per, axis=0) if len(rows) > 1 else 0)) if np.isfinite(mean).any() else 1
        if np.isfinite(top) and top > 0:
            win.setYRange(0, float(top) * 1.15, padding=0)

    def _peak_table(self, rows):
        d = self.data
        m = self._mask() & (d.freqs > 0)
        self.table.setSortingEnabled(False)
        self.table.setRowCount(len(rows))
        names = [b for b, _, _ in BANDS]
        for k, r in enumerate(rows):
            psd = np.asarray(d.psd[r], float)
            f = d.freqs[m]
            i = peak_index(f, psd[m]) if m.any() else -1
            bp = [p for _, p in band_powers(d.freqs, psd)]
            strongest = names[int(np.nanargmax(bp))] if np.isfinite(bp).any() else "–"
            cells = [(d.channel_label(r) if r < d.n_channels else str(r), r),
                     (f"{f[i]:.3g}" if i >= 0 else "–", float(f[i]) if i >= 0 else None),
                     (f"{10 * np.log10(psd[m][i]):.1f} dB" if i >= 0 and psd[m][i] > 0 else "–",
                      float(psd[m][i]) if i >= 0 else None), (strongest, None)]
            for c, (text, num) in enumerate(cells):
                item = _Cell(text)
                if num is not None:
                    item.setData(Qt.UserRole, num)
                self.table.setItem(k, c, item)
        self.table.setSortingEnabled(True)

    def _moved(self, pos):
        vb = self.plot.plotItem.getViewBox()
        if self.stack.currentIndex() != 0 or not vb.sceneBoundingRect().contains(pos):
            return
        pt = vb.mapSceneToView(pos)
        x, y = pt.x(), pt.y()
        if self.faxis.currentText() == "Log":
            x = 10 ** x
        if self.show_box.currentText() == HEATMAP:
            rows = self.rows()
            k = int(y)
            name = self.data.channel_label(rows[k]) if 0 <= k < len(rows) and rows[k] < self.data.n_channels else ""
            self.readout.setText(f"{x:.3g} Hz · channel {name}")
            return
        if self.power.currentText() == LOG:
            y = 10 ** y
        label, units = unit_of(DB if self.power.currentText() == DB else LINEAR, self.norm.currentText(),
                               self.data.common_unit() if hasattr(self.data, "common_unit") else "µV²/Hz")
        self.readout.setText(f"{x:.3g} Hz · {label.lower()} {y:.3g} {units or ''}".rstrip())


@register_view(BLOCK_NAME, order=10)
def open_spectrum(data: SpectrumData, title: str, parent):
    return SpectrumScope(data, parent)
