"""Widget of the Spectrogram view block: the spectrograms of every channel, looked at in several ways.

Show: one channel (picked in the drop-down), a grid of the ticked channels (one colour range for all), or the
mean of the ticked channels. Scale dB or linear; normalise: none, the change from each frequency's time
average (dB), a z-score per frequency, or the % change from a baseline time window. Colour map; colour range
1st–99th percentile, everything or fixed (changes are centred on 0). Frequency range from – to. Below: the
power of a band (Delta … High Gamma, or your own) over time, following the image's time. Right: the spectrum
at the clicked time (dashed line on the image) and the mean over the visible time window. The mouse shows
time, frequency and value. Every choice is kept when the data update (Live mode).

Evenly spaced frequencies (STFT, multitaper, linear wavelets) are drawn on a plain Hz axis.
Log-spaced frequencies (wavelets) get one equal-height image row per frequency, and the left axis is
labelled with round frequencies (1, 2, 5, 10, 20, 50 … Hz) at their place; `FreqAxis` converts Hz
to the plot's y coordinate either way, so frequency limits work the same for every method.
The Spectral analysis window uses the same helpers (draw_tf_image / FreqAxis).
"""
from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QRectF, Qt
from PySide6.QtWidgets import QComboBox, QDoubleSpinBox, QLabel, QSplitter, QStackedWidget, QVBoxLayout, QWidget

from nims.modlib.internal.spectral.band_power import BANDS
from nims.framework.datatype import SpectrogramData
from nims.modules.viewer.spectrogram_view import BLOCK_NAME

from nims.framework.gui.views.registry import register_view
from nims.framework.gui.widgets.channel_checklist import ChannelChecklist
from nims.modlib.internal.plots.plot_helpers import ChannelPicker, ScrollPlot, controls_row

COLORMAPS = ["viridis", "plasma", "inferno", "magma", "turbo", "CET-L17"]
ONE, GRID, MEAN = "One channel", "Grid", "Mean of channels"
DB, LINEAR = "dB", "Linear"
NORM_NONE, NORM_CHANGE = "None", "Change from time mean (dB)"
NORM_Z, NORM_BASE = "z-score per frequency", "Baseline (% change)"
NORMS = [NORM_NONE, NORM_CHANGE, NORM_Z, NORM_BASE]
AUTO, FULL, FIXED = "Auto (1–99 %)", "Full", "Fixed"
RANGES = [AUTO, FULL, FIXED]
NO_BAND, CUSTOM = "(none)", "Custom"
MAX_GRID = 36


def uniform(freqs) -> bool:
    f = np.asarray(freqs, float)
    if len(f) < 3:
        return True
    d = np.diff(f)
    return bool(np.allclose(d, d[0], rtol=1e-3, atol=1e-9))


def nice_ticks(lo: float, hi: float) -> list[float]:
    """Round frequencies 1, 2, 5 × 10^k between lo and hi (log axis labels)."""
    if not (hi > 0) or hi < lo:
        return []
    lo = max(lo, hi * 1e-6, 1e-9)
    out = []
    for k in range(int(np.floor(np.log10(lo))) - 1, int(np.ceil(np.log10(hi))) + 1):
        for m in (1, 2, 5):
            v = m * 10.0 ** k
            if lo <= v <= hi:
                out.append(v)
    return out


class FreqAxis:
    """Hz ↔ y coordinate of a time–frequency image (Hz itself when the frequencies are even)."""

    def __init__(self, freqs):
        self.freqs = np.asarray(freqs, float)
        self.even = uniform(self.freqs)
        f = self.freqs
        self._log = not self.even and len(f) > 1 and f[0] > 0
        if not self.even:
            g = np.log(f) if self._log else f
            # row i spans [i, i+1]; its centre (i + 0.5) is frequency i; the outer edges half a step out
            self._g = np.concatenate([[g[0] - (g[1] - g[0]) / 2], g, [g[-1] + (g[-1] - g[-2]) / 2]])
            self._y = np.concatenate([[0.0], np.arange(len(f)) + 0.5, [float(len(f))]])

    @property
    def step(self) -> float:
        """Frequency step of even frequencies (1 Hz for a single frequency)."""
        f = self.freqs
        return float(f[1] - f[0]) if len(f) > 1 else 1.0

    @property
    def lowest(self) -> float:
        f = self.freqs
        if not len(f):
            return 0.0
        if self.even:
            return float(f[0]) - self.step / 2   # outer pixel edge
        return float(np.exp(self._g[0]) if self._log else self._g[0])

    @property
    def highest(self) -> float:
        f = self.freqs
        if not len(f):
            return 1.0
        if self.even:
            return float(f[-1]) + self.step / 2
        return float(np.exp(self._g[-1]) if self._log else self._g[-1])

    def y(self, hz: float) -> float:
        if self.even:
            return float(hz)
        g = np.log(max(float(hz), 1e-12)) if self._log else float(hz)
        return float(np.interp(g, self._g, self._y))

    def y_range(self, lo: float, hi: float) -> tuple[float, float]:
        """y limits for the frequency range lo … hi Hz, clipped to the frequencies present."""
        a, b = max(lo, self.lowest), min(hi, self.highest)
        if b <= a:
            a, b = self.lowest, self.highest
        return self.y(a), self.y(b)

    def ticks(self) -> list[tuple[float, str]] | None:
        """Left-axis ticks (None = the plot's own Hz ticks)."""
        if self.even:
            return None
        values = nice_ticks(self.lowest, self.highest)
        if len(values) < 3:   # narrow range: label some of the frequencies themselves
            step = max(1, len(self.freqs) // 8)
            return [(i + 0.5, f"{self.freqs[i]:.3g}") for i in range(0, len(self.freqs), step)]
        return [(self.y(v), f"{v:g}") for v in values]


def draw_tf_image(plot: pg.PlotWidget, image: pg.ImageItem, times, freqs, z_db: np.ndarray,
                  levels: tuple[float, float], centred: bool = True) -> FreqAxis:
    """Show z_db (n_freqs, n_times) at the given times / frequencies; returns the FreqAxis.
    centred: pixel centres on the frame times / frequencies (else the image spans first … last)."""
    axis = FreqAxis(freqs)
    image.setImage(z_db.T, autoLevels=False, levels=levels)
    t, f = np.asarray(times, float), axis.freqs
    left = plot.getAxis("left")
    if axis.even:
        left.setTicks(None)
        plot.setLabel("left", "Frequency", units="Hz")
        if len(t) and len(f) and (len(t) == 1 or len(f) == 1):   # a single frame or frequency
            dt = (t[1] - t[0]) if len(t) > 1 else 1.0
            image.setRect(QRectF(t[0] - dt / 2, f[0] - axis.step / 2, dt * len(t), axis.step * len(f)))
        elif len(t) > 1 and len(f) > 1:
            dt, df = t[1] - t[0], f[1] - f[0]
            if centred:
                image.setRect(QRectF(t[0] - dt / 2, f[0] - df / 2, t[-1] - t[0] + dt, f[-1] - f[0] + df))
            else:
                image.setRect(QRectF(t[0], f[0], t[-1] - t[0], f[-1] - f[0]))
    else:
        plot.setLabel("left", "Frequency (Hz)", units=None)
        left.setTicks([axis.ticks()])
        dt = (t[1] - t[0]) if len(t) > 1 else 1.0
        image.setRect(QRectF(t[0] - dt / 2, 0.0, dt * len(t), float(len(f))))
    return axis


def db_levels(sxx_db: np.ndarray) -> tuple[float, float]:
    finite = sxx_db[np.isfinite(sxx_db)]  # frames over bad intervals are NaN
    if not finite.size:
        return 0.0, 1.0
    lo, hi = float(finite.min()), float(finite.max())
    return (lo, hi) if hi > lo else (lo, lo + 1.0)


class SpectrogramScope(QWidget):
    def __init__(self, data: SpectrogramData, parent=None):
        super().__init__(parent)
        self.data = data
        self.axis = FreqAxis(data.freqs)
        self.clicked_t: float | None = None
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
        self.cursor = pg.InfiniteLine(angle=90, pen=pg.mkPen("w", width=1, style=Qt.DashLine))
        self.cursor.setVisible(False)
        self.plot.addItem(self.cursor, ignoreBounds=True)
        self.grid = pg.GraphicsLayoutWidget()
        self.stack = QStackedWidget()
        self.stack.addWidget(self.view)
        self.stack.addWidget(self.grid)
        self.slice_plot = pg.PlotWidget(title="Spectrum")
        self.slice_plot.setLabel("bottom", "Frequency", units="Hz")
        self.slice_plot.addLegend(offset=(-10, 10))
        self.band_plot = pg.PlotWidget()
        self.band_plot.setLabel("bottom", "Time", units="s")
        self.band_plot.setMouseEnabled(x=False, y=True)
        self.band_plot.setMaximumHeight(170)
        self.readout = QLabel("")
        self.readout.setStyleSheet("color:#455a64;")

        self.show_box = self._combo([ONE, GRID, MEAN], "One channel large, every ticked channel small, or their mean")
        self.picker = ChannelPicker(data, lambda r: self.redraw())
        self.channels = ChannelChecklist()
        self.channels.changed.connect(self.redraw)
        self.scale = self._combo([DB, LINEAR], "Power in dB (10·log10) or linear")
        self.norm = self._combo(NORMS, "Change: dB from each frequency's time average; z-score per frequency; "
                                       "baseline: % change from a time window")
        self.base_lo, self.base_hi = self._spin(0.0, " s"), self._spin(1.0, " s")
        self.cmap = QComboBox()
        self.cmap.addItems(COLORMAPS)
        self.cmap.currentTextChanged.connect(lambda name: self.colorbar.setColorMap(pg.colormap.get(name)))
        self.cmap.currentTextChanged.connect(lambda _: self.redraw())
        self.range_box = self._combo(RANGES, "Colour range: 1st–99th percentile, everything, or your own")
        self.lvl_lo, self.lvl_hi = self._spin(-10.0, ""), self._spin(10.0, "")
        for w in (self.lvl_lo, self.lvl_hi):
            w.setRange(-1e9, 1e9)
        fmax = float(data.freqs[-1]) if len(data.freqs) else 1.0
        self.f_lo, self.f_hi = self._spin(0.0, " Hz"), self._spin(min(2000.0, fmax), " Hz")  # legacy [0, 2000]
        for w in (self.f_lo, self.f_hi):
            w.setRange(0.0, fmax)
        self.f_hi.setValue(min(2000.0, fmax))
        self.band = self._combo([NO_BAND] + [b for b, _, _ in BANDS] + [CUSTOM], "Power of a band over time, below")
        self.band_lo, self.band_hi = self._spin(8.0, " Hz"), self._spin(13.0, " Hz")
        for w in (self.band_lo, self.band_hi):
            w.setRange(0.0, max(fmax, 1.0))

        self.plot.plotItem.sigXRangeChanged.connect(self._follow_time)
        self.plot.scene().sigMouseClicked.connect(self._clicked)
        self.plot.scene().sigMouseMoved.connect(self._moved)
        top = QSplitter(Qt.Horizontal)
        top.addWidget(self.stack)
        top.addWidget(self.slice_plot)
        top.setSizes([760, 280])
        self.base_row = controls_row("Baseline", self.base_lo, "–", self.base_hi)
        self.fixed_row = controls_row("from", self.lvl_lo, "to", self.lvl_hi)
        self.custom_row = controls_row("from", self.band_lo, "to", self.band_hi)
        row1 = controls_row("Show", self.show_box, self.picker, "Scale", self.scale, "Normalise", self.norm)
        row1.insertLayout(row1.count() - 1, self.base_row)
        row2 = controls_row("Colour map", self.cmap, "Range", self.range_box)
        row2.insertLayout(row2.count() - 1, self.fixed_row)
        row2.insertWidget(row2.count() - 1, QLabel("   Frequency"))
        row2.insertWidget(row2.count() - 1, self.f_lo)
        row2.insertWidget(row2.count() - 1, QLabel("–"))
        row2.insertWidget(row2.count() - 1, self.f_hi)
        row3 = controls_row("Band over time", self.band)
        row3.insertLayout(row3.count() - 1, self.custom_row)
        lay = QVBoxLayout(self)
        lay.addLayout(row1)
        lay.addLayout(row2)
        lay.addWidget(self.channels)
        lay.addWidget(self.readout)
        lay.addWidget(top, 1)
        lay.addLayout(row3)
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
        w.setRange(-1e6, 1e6)
        w.setDecimals(2)
        w.setSuffix(suffix)
        w.setValue(value)
        w.setKeyboardTracking(False)
        w.valueChanged.connect(lambda _: self.redraw())
        return w

    # data ------------------------------------------------------------------------------------------------
    def update_data(self, data: SpectrogramData):
        """Live update: keep the channel, the ticks, every choice and the time window."""
        self.data = data
        t = data.times
        if len(t):
            self.view.set_bounds(float(t[0]), float(t[-1]))
        fmax = float(data.freqs[-1]) if len(data.freqs) else 1.0
        for w in (self.f_lo, self.f_hi):
            w.blockSignals(True)
            w.setRange(0.0, fmax)
            w.blockSignals(False)
        self.picker.set_data(data)
        self._fill_channels()
        self.redraw()

    def _fill_channels(self):
        d = self.data
        self.channels.blockSignals(True)
        self.channels.set_channels(list(range(len(d.sxx))), [d.channel_label(i) if i < d.n_channels else str(i)
                                                              for i in range(len(d.sxx))])
        self.channels.blockSignals(False)

    def show_row(self, row: int):
        if 0 <= row < len(self.data.sxx):
            self.picker.set_row(row)
            self.show_box.setCurrentText(ONE)
            self.redraw()

    # values -----------------------------------------------------------------------------------------------
    def rows(self) -> list[int]:
        if self.show_box.currentText() == ONE:
            r = self.picker.current_row()
            return [r] if 0 <= r < len(self.data.sxx) else []
        return [r for r in self.channels.checked() if r < len(self.data.sxx)]

    def linear(self, rows) -> np.ndarray:
        """Linear power (n_freqs, n_times) of one row, or the mean of several."""
        d = self.data
        if len(rows) == 1:
            return np.asarray(d.sxx[rows[0]], np.float64)
        with np.errstate(invalid="ignore"):
            return np.nanmean(np.asarray(d.sxx[rows], np.float64), axis=0)

    def values(self, sxx: np.ndarray) -> np.ndarray:
        """What the image shows: dB / linear, normalised as chosen."""
        return tf_values(sxx, self.data.times, self.scale.currentText(), self.norm.currentText(),
                         (self.base_lo.value(), self.base_hi.value()))

    def levels(self, z: np.ndarray) -> tuple[float, float]:
        mode = self.range_box.currentText()
        if mode == FIXED:
            lo, hi = self.lvl_lo.value(), self.lvl_hi.value()
            return (lo, hi) if hi > lo else (lo, lo + 1.0)
        finite = z[np.isfinite(z)]
        if not finite.size:
            return 0.0, 1.0
        if mode == FULL:
            lo, hi = float(finite.min()), float(finite.max())
        else:
            lo, hi = float(np.percentile(finite, 1)), float(np.percentile(finite, 99))
            if not hi > lo:                    # a small feature (< 1 % of the image): the whole range instead
                lo, hi = float(finite.min()), float(finite.max())
        if self.norm.currentText() != NORM_NONE:      # changes: centred on 0
            m = max(abs(lo), abs(hi))
            lo, hi = -m, m
        return (lo, hi) if hi > lo else (lo, lo + 1.0)

    def unit(self) -> str:
        norm = self.norm.currentText()
        if norm == NORM_CHANGE:
            return "dB change"
        if norm == NORM_Z:
            return "z"
        if norm == NORM_BASE:
            return "% change"
        return "dB" if self.scale.currentText() == DB else "power"

    # drawing ----------------------------------------------------------------------------------------------
    def redraw(self):
        d = self.data
        show = self.show_box.currentText()
        self.picker.setVisible(show == ONE)
        self.channels.setVisible(show != ONE)
        _show_layout(self.base_row, self.norm.currentText() == NORM_BASE)
        _show_layout(self.fixed_row, self.range_box.currentText() == FIXED)
        _show_layout(self.custom_row, self.band.currentText() == CUSTOM)
        self.stack.setCurrentIndex(1 if show == GRID else 0)
        rows = self.rows()
        if not rows or not len(d.times) or not len(d.freqs):
            self.image.clear()
            self.readout.setText("No channel to show — tick channels (Channels ▸)")
            return
        if show == GRID:
            self._draw_grid(rows)
        else:
            z = self.values(self.linear(rows))
            lv = self.levels(z)
            self.axis = draw_tf_image(self.plot, self.image, d.times, d.freqs, z, lv, centred=False)
            self.image.setColorMap(pg.colormap.get(self.cmap.currentText()))
            self.colorbar.setLevels(values=lv)
            self.colorbar.axis.setLabel(self.unit())
            self.plot.setYRange(*self.axis.y_range(self.f_lo.value(), self.f_hi.value()), padding=0)
        self._draw_band(rows)
        self._draw_slice(rows)
        what = (d.channel_label(rows[0]) if show == ONE and rows[0] < d.n_channels
                else f"{len(rows)} of {len(d.sxx)} channels")
        self.readout.setText(f"{show}: {what} · {self.unit()} · {d.method}")

    def _draw_grid(self, rows):
        d = self.data
        self.grid.clear()
        n = min(len(rows), MAX_GRID)
        cols = max(1, int(np.ceil(np.sqrt(n))))
        zs = [self.values(self.linear([r])) for r in rows[:n]]
        lv = self.levels(np.concatenate([z.ravel() for z in zs]))     # one colour range for every channel
        cmap = pg.colormap.get(self.cmap.currentText())
        first = None
        for k in range(n):
            if k and k % cols == 0:
                self.grid.nextRow()
            r = rows[k]
            plot = self.grid.addPlot(title=d.channel_label(r) if r < d.n_channels else str(r))
            plot.titleLabel.setText(plot.titleLabel.text, size="8pt")
            img = pg.ImageItem()
            plot.addItem(img)
            ax = draw_tf_image(plot, img, d.times, d.freqs, zs[k], lv, centred=False)
            img.setColorMap(cmap)
            plot.setYRange(*ax.y_range(self.f_lo.value(), self.f_hi.value()), padding=0)
            if n > 9:
                plot.hideAxis("left")
                plot.hideAxis("bottom")
            if first is None:
                first = plot
            else:
                plot.setXLink(first)
                plot.setYLink(first)

    def _draw_band(self, rows):
        p = self.band_plot.plotItem
        p.clear()
        name = self.band.currentText()
        self.band_plot.setVisible(name != NO_BAND)
        if name == NO_BAND:
            return
        lo, hi = ((self.band_lo.value(), self.band_hi.value()) if name == CUSTOM else
                  next((a, b) for n, a, b in BANDS if n == name))
        d = self.data
        sel = (d.freqs >= lo) & (d.freqs <= hi)
        if sel.sum() < 1:
            p.setTitle(f"No frequency of the spectrogram is in {lo:g}–{hi:g} Hz", size="9pt")
            return
        sxx = self.linear(rows)[sel]
        power = np.trapezoid(sxx, d.freqs[sel], axis=0) if sel.sum() > 1 else sxx[0]
        y = power
        unit = "power"
        if self.scale.currentText() == DB:
            with np.errstate(divide="ignore", invalid="ignore"):
                y, unit = 10 * np.log10(power), "dB"
        p.plot(d.times, y, pen=pg.mkPen("#1e88e5", width=1.6), connect="finite")
        p.setTitle(f"{name if name != CUSTOM else 'Band'} {lo:g}–{hi:g} Hz over time", size="9pt")
        p.setLabel("left", unit)
        self._follow_time()

    def _draw_slice(self, rows):
        """Right: the spectrum at the clicked time and the mean over the visible time window."""
        p = self.slice_plot.plotItem
        p.clear()
        if p.legend is not None:
            p.legend.clear()
        d = self.data
        sxx = self.linear(rows)
        db = self.scale.currentText() == DB
        conv = (lambda v: 10 * np.log10(v)) if db else (lambda v: v)
        a, b = self.plot.viewRange()[0]
        vis = (d.times >= a) & (d.times <= b)
        with np.errstate(divide="ignore", invalid="ignore"):
            if vis.any():
                p.plot(d.freqs, conv(np.nanmean(sxx[:, vis], axis=1)), pen=pg.mkPen("#78909c", width=1.4),
                       name="mean of the view")
            if self.clicked_t is not None and len(d.times):
                i = int(np.argmin(np.abs(d.times - self.clicked_t)))
                p.plot(d.freqs, conv(sxx[:, i]), pen=pg.mkPen("#e53935", width=2), name=f"at {d.times[i]:.3f} s")
        p.setLabel("left", "dB" if db else "power")
        p.setXRange(self.f_lo.value(), min(self.f_hi.value(), float(d.freqs[-1])), padding=0)

    # interaction -------------------------------------------------------------------------------------------
    def _follow_time(self, *_):
        a, b = self.plot.viewRange()[0]
        self.band_plot.setXRange(a, b, padding=0)

    def _clicked(self, ev):
        if ev.button() != Qt.LeftButton or self.stack.currentIndex() != 0:
            return
        vb = self.plot.plotItem.getViewBox()
        if not vb.sceneBoundingRect().contains(ev.scenePos()):
            return
        self.show_time(vb.mapSceneToView(ev.scenePos()).x())

    def show_time(self, t: float):
        """The spectrum at time t (s) on the right; a dashed line marks it on the image."""
        self.clicked_t = float(t)
        self.cursor.setValue(self.clicked_t)
        self.cursor.setVisible(True)
        rows = self.rows()
        if rows:
            self._draw_slice(rows)

    def _moved(self, pos):
        vb = self.plot.plotItem.getViewBox()
        if self.stack.currentIndex() != 0 or not vb.sceneBoundingRect().contains(pos):
            return
        d = self.data
        pt = vb.mapSceneToView(pos)
        if not len(d.times) or not len(d.freqs):
            return
        i = int(np.argmin(np.abs(d.times - pt.x())))
        if self.axis.even:
            j = int(np.argmin(np.abs(d.freqs - pt.y())))
        else:
            j = int(np.clip(np.floor(pt.y()), 0, len(d.freqs) - 1))
        rows = self.rows()
        if not rows:
            return
        z = self.values(self.linear(rows))
        self.readout.setText(f"{d.times[i]:.3f} s · {d.freqs[j]:.3g} Hz · {z[j, i]:.3g} {self.unit()}")


def _show_layout(layout, on: bool):
    for i in range(layout.count()):
        w = layout.itemAt(i).widget()
        if w is not None:
            w.setVisible(on)


def tf_values(sxx: np.ndarray, times: np.ndarray, scale: str, norm: str, baseline: tuple) -> np.ndarray:
    """A time-frequency image (n_freqs, n_times, linear power) as shown: dB or linear, or normalised —
    change from each frequency's time average (dB), z-score per frequency, or % change from a baseline window."""
    z = np.asarray(sxx, np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        if norm == NORM_CHANGE:
            return 10 * np.log10(z / np.nanmean(z, axis=1, keepdims=True))
        if norm == NORM_BASE:
            sel = (times >= baseline[0]) & (times <= baseline[1])
            if not sel.any():
                sel = np.ones(len(times), bool)
            b = np.nanmean(z[:, sel], axis=1, keepdims=True)
            return 100.0 * (z - b) / b
        zz = 10 * np.log10(z + 1e-30) if scale == DB else z
        if norm == NORM_Z:
            return (zz - np.nanmean(zz, axis=1, keepdims=True)) / np.nanstd(zz, axis=1, keepdims=True)
        return zz


@register_view(BLOCK_NAME, order=10)
def open_spectrogram(data: SpectrogramData, title: str, parent):
    return SpectrogramScope(data, parent)
