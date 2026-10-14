"""Window of the Spectral Viewer block (legacy "Frequency analysis" tab + its left-panel section).

Left: the legacy "Frequency Analysis" controls (Raw / Filtered data for PSD and spectrogram,
averaging, spectrogram window / overlap) plus channel, frequency range and colour map. Every edit
goes to the block params (self.set_params) and the block recomputes live.
Right: PSD in dB | band power bars with legend (legacy plotPSD), and the spectrogram image with a
colour bar and a time scrollbar (legacy plotSpectrogram / nSingleChannelWidget).

The channel follows / broadcasts the linked channel (Signal Viewer clicks, spike sorting windows, ...).
"""
from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QRectF
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDoubleSpinBox, QFormLayout, QFrame, QGroupBox, QHBoxLayout,
                               QLabel, QSpinBox, QVBoxLayout, QWidget)

from nims.analysis.spectral.band_power import band_powers
from nims.viewers.spectral_viewer import BLOCK_NAME, COLORMAPS, RAW, SOURCES, channel_row

from ..scopes.plot_helpers import ScrollPlot, channel_color, fast_plot
from .base import ViewerWindow
from .registry import register_window

LEGACY_VIEW_S = 10.0  # nSingleChannelWidget initial x range


def draw_band_powers(win: pg.PlotWidget, freqs: np.ndarray, pxx: np.ndarray):
    """Legacy plotPSD band chart: one coloured bar per band + legend 'Name (power)'."""
    win.plotItem.clear()
    legend = win.plotItem.legend or win.addLegend(offset=(10, 10))
    legend.clear()
    bp = band_powers(freqs, pxx)
    names = [b for b, _ in bp]
    powers = [p if np.isfinite(p) else 0.0 for _, p in bp]
    x = np.arange(len(names))
    win.getAxis("bottom").setTicks([list(zip(x, names))])
    win.setXRange(-0.6, len(names) - 0.4, padding=0)
    for i, (name, power) in enumerate(bp):
        bar = pg.BarGraphItem(x=[x[i]], height=[powers[i]], width=0.5, brush=pg.mkBrush(channel_color(i, len(names))),
                              pen=pg.mkPen("k", width=0.8))
        win.addItem(bar)
        legend.addItem(pg.ItemSample(bar), f"{name} ({power:.1f})" if np.isfinite(power) else f"{name} (n/a)")
    top = max(powers) if powers else 0
    win.setYRange(0, top * 1.2 if top > 0 else 1)
    return bp


@register_window(BLOCK_NAME)
class SpectralViewerWindow(ViewerWindow):
    wants_inputs = True
    wants_outputs = True

    # UI ---------------------------------------------------------------------------
    def build(self, body: QWidget):
        self._syncing = False
        self._x_in = None
        self._raw = None
        self._psd = None
        self._sg = None
        self._sg_drawn = False
        self._channel_ids: list = []

        # --- controls (legacy nFrequencyAnalysisPanel) ---
        self.psd_source = QComboBox()
        self.psd_source.addItems(SOURCES)
        self.segment = QDoubleSpinBox()
        self.segment.setRange(0.001, 1e5)
        self.segment.setDecimals(3)
        self.segment.setSuffix(" s")
        self.average = QCheckBox("Average all channels")
        self.spec_source = QComboBox()
        self.spec_source.addItems(SOURCES)
        self.window_pts = QSpinBox()
        self.window_pts.setRange(8, 1_000_000)
        self.window_pts.setSuffix(" pts")
        self.overlap = QSpinBox()
        self.overlap.setRange(0, 99)
        self.overlap.setSuffix(" %")
        self.channel = QComboBox()
        self.f_min, self.f_max = QDoubleSpinBox(), QDoubleSpinBox()
        for w in (self.f_min, self.f_max):
            w.setRange(0, 1e6)
            w.setDecimals(1)
            w.setSuffix(" Hz")
        self.cmap = QComboBox()
        self.cmap.addItems(COLORMAPS)
        for spin in (self.segment, self.window_pts, self.overlap, self.f_min, self.f_max):
            spin.setKeyboardTracking(False)  # one recompute per finished edit, not per keystroke

        psd_box = QGroupBox("Power Spectrum Density")
        f1 = QFormLayout(psd_box)
        f1.addRow("Data", self.psd_source)
        f1.addRow("Segment length", self.segment)
        f1.addRow(self.average)
        sg_box = QGroupBox("Spectrogram")
        f2 = QFormLayout(sg_box)
        f2.addRow("Data", self.spec_source)
        f2.addRow("Window size", self.window_pts)
        f2.addRow("Overlap", self.overlap)
        view_box = QGroupBox("Display")
        f3 = QFormLayout(view_box)
        f3.addRow("Channel", self.channel)
        f3.addRow("Freq. from", self.f_min)
        f3.addRow("Freq. to", self.f_max)
        f3.addRow("Colour map", self.cmap)
        self.raw_hint = QLabel("Connect the 'raw' input to compare Raw / Filtered data.")
        self.raw_hint.setWordWrap(True)
        self.raw_hint.setStyleSheet("color:#78909c;")
        panel = QWidget()
        panel.setFixedWidth(260)
        col = QVBoxLayout(panel)
        col.setContentsMargins(4, 4, 4, 4)
        for w in (psd_box, sg_box, view_box, self.raw_hint):
            col.addWidget(w)
        col.addStretch()

        # --- plots (legacy nFrequencyAnalysisWidget) ---
        self.title = QLabel()
        self.title.setStyleSheet("font-weight:bold; color:#37474f;")
        self.psd_plot = pg.PlotWidget()
        fast_plot(self.psd_plot)
        self.psd_plot.setLabel("left", "Power", units="dB/Hz")
        self.psd_plot.setLabel("bottom", "Frequency", units="Hz")
        self.psd_msg = pg.TextItem(color="#e57373", anchor=(0.5, 0.5))
        self.band_plot = pg.PlotWidget()
        self.band_plot.setLabel("left", "Band power")
        self.band_plot.setMouseEnabled(x=False, y=False)
        self.sg_view = ScrollPlot(0.0, 1.0)
        self.sg_plot = self.sg_view.plot
        self.sg_plot.setLabel("left", "Frequency", units="Hz")
        self.sg_plot.setLabel("bottom", "Time", units="s")
        self.image = pg.ImageItem()
        self.sg_plot.addItem(self.image)
        self.colorbar = pg.ColorBarItem(colorMap="viridis", label="dB")
        self.colorbar.setImageItem(self.image, insert_in=self.sg_plot.plotItem)

        row = QHBoxLayout()
        row.addWidget(self.psd_plot, 3)
        row.addWidget(self.band_plot, 2)
        line = QFrame()
        line.setFrameShape(QFrame.HLine)
        line.setFrameShadow(QFrame.Sunken)
        right = QVBoxLayout()
        right.addWidget(self.title)
        right.addLayout(row, 1)
        right.addWidget(line)
        right.addWidget(self.sg_view, 1)
        lay = QHBoxLayout(body)
        lay.setContentsMargins(4, 0, 4, 4)
        lay.addWidget(panel)
        lay.addLayout(right, 1)

        self._sync_controls()
        self.psd_source.currentTextChanged.connect(lambda v: self._edit(psd_source=v))
        self.spec_source.currentTextChanged.connect(lambda v: self._edit(spec_source=v))
        self.segment.valueChanged.connect(lambda v: self._edit(segment=float(v)))
        self.average.toggled.connect(lambda v: self._edit(average=bool(v)))
        self.window_pts.valueChanged.connect(lambda v: self._edit(window=int(v)))
        self.overlap.valueChanged.connect(lambda v: self._edit(overlap=float(v)))
        self.f_min.valueChanged.connect(lambda _: self._freq_changed())
        self.f_max.valueChanged.connect(lambda _: self._freq_changed())
        self.cmap.currentTextChanged.connect(self._cmap_changed)
        self.channel.currentIndexChanged.connect(self._channel_picked)

    # params <-> controls ----------------------------------------------------------
    def _sync_controls(self):
        p = self.params
        self._syncing = True
        try:
            self.psd_source.setCurrentText(p.psd_source)
            self.spec_source.setCurrentText(p.spec_source)
            self.segment.setValue(p.segment)
            self.average.setChecked(p.average)
            self.window_pts.setValue(p.window)
            self.overlap.setValue(int(round(p.overlap)))
            self.f_min.setValue(p.f_min)
            self.f_max.setValue(p.f_max)
            self.cmap.setCurrentText(p.colormap)
        finally:
            self._syncing = False

    def _edit(self, **changes):
        if self._syncing:
            return
        self.status("computing…")
        self.set_params(**changes)

    def _freq_changed(self):
        if self._syncing:
            return
        self._apply_freq_range()
        self._edit(f_min=float(self.f_min.value()), f_max=float(self.f_max.value()))

    def _cmap_changed(self, name: str):
        if self._syncing:
            return
        self.colorbar.setColorMap(pg.colormap.get(name))
        self._edit(colormap=name)

    def _channel_picked(self, index: int):
        if self._syncing or index < 0 or index >= len(self._channel_ids):
            return
        ch = self._channel_ids[index]
        self.select_channel(ch)
        self._show_channel(ch)

    def _show_channel(self, ch):
        """Switch channel: PSD redraws now (all channels are computed), spectrogram on recompute."""
        self._draw_psd(str(ch))
        self._edit(channel=str(ch))

    def on_channel(self, channel_id):
        if channel_id in self._channel_ids and str(channel_id) != self._current_channel():
            self._syncing = True
            self.channel.setCurrentIndex(self._channel_ids.index(channel_id))
            self._syncing = False
            self._show_channel(channel_id)

    def _current_channel(self) -> str:
        x = self._x_in
        if x is None or x.n_channels == 0:
            return str(self.params.channel)
        return str(x.channels[channel_row(x, self.params.channel)])

    # data -------------------------------------------------------------------------
    def on_data(self, result: dict):
        ins, outs = result.get("inputs", {}), result.get("outputs", {})
        self._x_in, self._raw = ins.get("in"), ins.get("raw")
        self._psd, self._sg = outs.get("psd"), outs.get("spectrogram")
        x = self._x_in
        if x is None:
            return
        self._syncing = True
        try:
            ids = list(x.channels)
            if ids != self._channel_ids or self.channel.count() != len(ids):
                self._channel_ids = ids
                bad = set(x.bad_channels)
                self.channel.clear()
                self.channel.addItems([x.channel_label(i) + (" (bad)" if c in bad else "")
                                       for i, c in enumerate(ids)])
            if ids:
                self.channel.setCurrentIndex(channel_row(x, self.params.channel))
            has_raw = self._raw is not None
            for combo in (self.psd_source, self.spec_source):
                item = combo.model().item(SOURCES.index(RAW))
                item.setEnabled(has_raw)
            self.raw_hint.setVisible(not has_raw)
            nyq = x.fs / 2
            self.f_min.setMaximum(nyq)
            self.f_max.setMaximum(nyq)
        finally:
            self._syncing = False
        self._sync_controls()
        self._draw_psd(self._current_channel())
        self._draw_spectrogram()
        notes = []
        if x.bad_intervals:
            notes.append(f"{len(x.bad_intervals)} bad interval(s) excluded")
        if x.bad_channels:
            notes.append(f"bad channels {', '.join(map(str, x.bad_channels))} skipped")
        want_raw = RAW in (self.params.psd_source, self.params.spec_source)
        if want_raw and self._raw is None:
            self.status("'Raw data' selected but the 'raw' input is not connected — showing 'in'", error=True)
        elif notes:
            self.status("up to date · " + "; ".join(notes))

    def _apply_freq_range(self):
        lo, hi = float(self.f_min.value()), float(self.f_max.value())
        if hi <= lo:
            return
        self.psd_plot.setXRange(lo, hi, padding=0)
        self.sg_plot.setYRange(lo, hi, padding=0)

    def _draw_psd(self, channel: str):
        s = self._psd
        self.psd_plot.plotItem.clear()
        if s is None or not len(s.freqs):
            return
        n_all = max(self._x_in.n_channels if self._x_in is not None else s.n_channels, 1)
        if s.averaged:
            row, color_i = 0, 0
            label = (s.channel_names[0] if s.channel_names else "mean").capitalize()
        else:
            ids = [str(c) for c in s.channels]
            if channel not in ids:
                self.band_plot.plotItem.clear()
                if self.band_plot.plotItem.legend is not None:
                    self.band_plot.plotItem.legend.clear()
                self.psd_msg.setText(f"Channel {channel} is marked bad — excluded from the PSD")
                self.psd_plot.addItem(self.psd_msg)
                self.psd_msg.setPos(float(np.mean(self.psd_plot.viewRange()[0])), float(np.mean(self.psd_plot.viewRange()[1])))
                self.title.setText(f"Channel {channel}")
                return
            row = ids.index(channel)
            x = self._x_in
            color_i = x.channels.index(s.channels[row]) if x is not None and s.channels[row] in x.channels else row
            label = f"Channel {s.channel_label(row)}"
        pxx = s.psd[row]
        with np.errstate(divide="ignore"):
            self.psd_plot.plot(s.freqs, 10 * np.log10(pxx), pen=pg.mkPen(channel_color(color_i, n_all), width=2))
        self._apply_freq_range()
        draw_band_powers(self.band_plot, s.freqs, pxx)
        p = self.params
        self.title.setText(f"{label}  —  PSD: {p.psd_source}, {p.segment:g} s segments"
                           f"{', averaged' if s.averaged else ''}   |   Spectrogram: {p.spec_source}, "
                           f"{p.window} pts, {p.overlap:g} % overlap")

    def _draw_spectrogram(self):
        d = self._sg
        if d is None or d.sxx.size == 0:
            self.image.clear()
            return
        with np.errstate(divide="ignore", invalid="ignore"):
            sxx_db = 10 * np.log10(d.sxx[0].astype(np.float64) + 1e-10)
        finite = sxx_db[np.isfinite(sxx_db)]
        lo, hi = (float(finite.min()), float(finite.max())) if finite.size else (0.0, 1.0)
        self.image.setImage(sxx_db.T, autoLevels=False, levels=(lo, hi))
        t, f = d.times, d.freqs
        if len(t) > 1 and len(f) > 1:
            dt, df = t[1] - t[0], f[1] - f[0]
            # pixel centres at the frame times / frequencies (legacy stretched first..last)
            self.image.setRect(QRectF(t[0] - dt / 2, f[0] - df / 2, t[-1] - t[0] + dt, f[-1] - f[0] + df))
        self.colorbar.setColorMap(pg.colormap.get(self.params.colormap))
        self.colorbar.setLevels(values=(lo, hi))
        x = self._x_in
        t0 = x.t0 if x is not None else float(t[0])
        t1 = t0 + x.duration if x is not None else float(t[-1])
        view = self.sg_view
        keep = self.sg_plot.viewRange()[0] if self._sg_drawn else None
        view.x_min, view.x_max = t0, t1
        self.sg_plot.setLimits(xMin=t0, xMax=t1)
        a, b = (t0, min(t1, t0 + LEGACY_VIEW_S)) if keep is None else (max(t0, keep[0]), min(t1, keep[1]))
        if b <= a:
            a, b = t0, min(t1, t0 + LEGACY_VIEW_S)
        self.sg_plot.setXRange(a, b, padding=0)
        self._sg_drawn = True
        self._apply_freq_range()
