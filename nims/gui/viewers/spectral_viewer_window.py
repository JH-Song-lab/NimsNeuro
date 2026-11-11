"""Window of the Spectral analysis block (legacy "Frequency analysis" tab + its left-panel section).

Left, top to bottom (scrolls when the window is small): Display (channel, frequency range), Power
Spectrum Density (Raw / Filtered data, segment, averaging), Spectrogram (data, channels of the output, method and its settings,
colour map) and Band power. Every edit goes to the block params (self.set_params) and the block
recomputes live. The spectrogram method (STFT / Morlet wavelet / Multitaper) shows only its own
settings: the rows follow the params' `show` conditions (nims/viewers/spectral_viewer.py).
Right: PSD in dB | band power bars with legend (legacy plotPSD), and the spectrogram image with a
colour bar and a time scrollbar (legacy plotSpectrogram / nSingleChannelWidget). Log-spaced wavelet frequencies are drawn one row per frequency with Hz labels
(nims/gui/scopes/spectrogram.py).

The "Band power" box sets up the block's "bands" table (and the bars, so both agree): a tick box and
from / to edges per band (Delta … High Gamma and two custom bands with a name of their own),
absolute power (also in dB), relative power with its total (sum of the bands / whole spectrum / a
range of your own) and the integration rule (Trapezoid / Simpson (legacy)). These are result
settings: an edit recomputes the table and the bars, and blocks fed by "bands".

The channel follows / broadcasts the linked channel (Signal view clicks, spike sorting windows, ...).
"""
from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDoubleSpinBox, QFormLayout, QFrame, QGridLayout, QGroupBox,
                               QHBoxLayout, QLabel, QLineEdit, QListWidget, QListWidgetItem, QScrollArea, QSpinBox,
                               QVBoxLayout, QWidget)

from nims.analysis.spectral.band_fields import BAND_KEYS, CUSTOM_KEYS, band_name, chosen_bands
from nims.analysis.spectral.band_power import BANDS, INTEGRATION_HELP, INTEGRATIONS, TRAPEZOID, band_power
from nims.analysis.spectral.band_table import TOTALS
from nims.analysis.spectral.tfr_methods import METHODS, MULTITAPER, WAVELET
from nims.analysis.spectral.wavelet import CYCLE_MODES, SPACINGS
from nims.core.params import describe
from nims.viewers.spectral_viewer import (BLOCK_NAME, COLORMAPS, RAW, SG_CHANNELS, SG_CHOSEN, SOURCES,
                                          SpectralViewerParams, channel_row, integration_of)

from ..scopes.plot_helpers import ScrollPlot, channel_color, fast_plot
from ..scopes.spectrogram import FreqAxis, db_levels, draw_tf_image
from .base import ViewerWindow
from .registry import register_window

LEGACY_VIEW_S = 10.0  # nSingleChannelWidget initial x range


def usable(bands) -> list[tuple[str, float, float]]:
    """The bands whose 'to' is above their 'from' (the block warns about the others)."""
    return [(n, lo, hi) for n, lo, hi in bands if hi > lo]


def draw_band_powers(win: pg.PlotWidget, freqs: np.ndarray, pxx: np.ndarray, method: str = TRAPEZOID,
                     bands=None):
    """Legacy plotPSD band chart: one coloured bar per band + legend 'Name (power)'.
    `bands` = [(name, from Hz, to Hz)] (default: the standard bands)."""
    win.plotItem.clear()
    legend = win.plotItem.legend or win.addLegend(offset=(10, 10))
    legend.clear()
    bp = [(name, band_power(freqs, pxx, lo, hi, method)) for name, lo, hi in (BANDS if bands is None else bands)]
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


def method_text(p) -> str:
    """Short description of the spectrogram settings for the title line."""
    if p.spec_method == WAVELET:
        cyc = (f"{p.wl_cycles:g}–{p.wl_cycles_max:g} cycles" if p.wl_cycles_mode == "increasing"
               else f"{p.wl_cycles:g} cycles")
        return (f"Morlet wavelet {p.wl_fmin:g}–{p.wl_fmax:g} Hz ({p.wl_n_freqs}, {p.wl_spacing}), {cyc}, "
                f"{p.wl_step_ms:g} ms step")
    text = f"{p.window} pts, {p.overlap:g} % overlap"
    if p.spec_method == MULTITAPER:
        tapers = p.mt_tapers if p.mt_tapers > 0 else "auto"
        text = f"multitaper NW {p.mt_nw:g}, {tapers} tapers, " + text
    return text


@register_window(BLOCK_NAME)
class SpectralViewerWindow(ViewerWindow):
    shows_plot = True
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
        self._axis = FreqAxis([])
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
        self.sg_channels = QComboBox()
        self.sg_channels.addItems(SG_CHANNELS)
        self.sg_chosen = QListWidget()
        self.sg_chosen.setMaximumHeight(110)
        self.sg_chosen.setToolTip("Tick the channels of the 'spectrogram' output")
        self.window_pts = QSpinBox()
        self.window_pts.setRange(8, 1_000_000)
        self.window_pts.setSuffix(" pts")
        self.overlap = QSpinBox()
        self.overlap.setRange(0, 99)
        self.overlap.setSuffix(" %")
        self.method = QComboBox()
        self.method.addItems(METHODS)
        self.mt_nw = QDoubleSpinBox()
        self.mt_nw.setRange(0.5, 100.0)
        self.mt_nw.setDecimals(1)
        self.mt_nw.setSingleStep(0.5)
        self.mt_tapers = QSpinBox()
        self.mt_tapers.setRange(0, 200)
        self.mt_tapers.setSpecialValueText("auto (2·NW − 1)")
        self.wl_fmin, self.wl_fmax = QDoubleSpinBox(), QDoubleSpinBox()
        for w in (self.wl_fmin, self.wl_fmax):
            w.setRange(0.01, 1e6)
            w.setDecimals(2)
            w.setSuffix(" Hz")
        self.wl_n = QSpinBox()
        self.wl_n.setRange(1, 500)
        self.wl_spacing = QComboBox()
        self.wl_spacing.addItems(SPACINGS)
        self.wl_cycles_mode = QComboBox()
        self.wl_cycles_mode.addItems(CYCLE_MODES)
        self.wl_cycles, self.wl_cycles_max = QDoubleSpinBox(), QDoubleSpinBox()
        for w, top in ((self.wl_cycles, 100.0), (self.wl_cycles_max, 200.0)):
            w.setRange(1.0, top)
            w.setDecimals(1)
        self.wl_step = QDoubleSpinBox()
        self.wl_step.setRange(0.01, 1e6)
        self.wl_step.setDecimals(2)
        self.wl_step.setSuffix(" ms")
        self.channel = QComboBox()
        self.f_min, self.f_max = QDoubleSpinBox(), QDoubleSpinBox()
        for w in (self.f_min, self.f_max):
            w.setRange(0, 1e6)
            w.setDecimals(1)
            w.setSuffix(" Hz")
        self.cmap = QComboBox()
        self.cmap.addItems(COLORMAPS)
        for spin in (self.segment, self.window_pts, self.overlap, self.f_min, self.f_max, self.mt_nw, self.mt_tapers,
                     self.wl_fmin, self.wl_fmax, self.wl_n, self.wl_cycles, self.wl_cycles_max, self.wl_step):
            spin.setKeyboardTracking(False)  # one recompute per finished edit, not per keystroke

        psd_box = QGroupBox("Power Spectrum Density")
        f1 = QFormLayout(psd_box)
        f1.addRow("Data", self.psd_source)
        f1.addRow("Segment length", self.segment)
        f1.addRow(self.average)
        sg_box = QGroupBox("Spectrogram")
        f2 = QFormLayout(sg_box)
        f2.addRow("Data", self.spec_source)
        f2.addRow("Channels", self.sg_channels)
        f2.addRow("", self.sg_chosen)
        f2.addRow("Method", self.method)
        f2.addRow("Window size", self.window_pts)
        f2.addRow("Overlap", self.overlap)
        f2.addRow("Time-bandwidth NW", self.mt_nw)
        f2.addRow("Tapers", self.mt_tapers)
        f2.addRow("From", self.wl_fmin)
        f2.addRow("To", self.wl_fmax)
        f2.addRow("Frequencies", self.wl_n)
        f2.addRow("Spacing", self.wl_spacing)
        f2.addRow("Cycles", self.wl_cycles_mode)
        f2.addRow("Cycles (lowest)", self.wl_cycles)
        f2.addRow("Cycles (highest)", self.wl_cycles_max)
        f2.addRow("Time step", self.wl_step)
        f2.addRow("Colour map", self.cmap)
        self._sg_form = f2
        # editor -> param name; a row is shown when its param's `show` condition holds
        self._method_rows = {self.window_pts: "window", self.overlap: "overlap", self.mt_nw: "mt_nw",
                             self.mt_tapers: "mt_tapers", self.wl_fmin: "wl_fmin", self.wl_fmax: "wl_fmax",
                             self.wl_n: "wl_n_freqs", self.wl_spacing: "wl_spacing",
                             self.wl_cycles_mode: "wl_cycles_mode", self.wl_cycles: "wl_cycles",
                             self.wl_cycles_max: "wl_cycles_max", self.wl_step: "wl_step_ms"}
        self._fields = {f.name: f for f in describe(SpectralViewerParams)}
        for w, name in self._method_rows.items():
            w.setToolTip(self._fields[name].help)
        view_box = QGroupBox("Display")
        f3 = QFormLayout(view_box)
        f3.addRow("Channel", self.channel)
        f3.addRow("Freq. from", self.f_min)
        f3.addRow("Freq. to", self.f_max)
        self.raw_hint = QLabel("Connect the 'raw' input to compare Raw / Filtered data.")
        self.raw_hint.setWordWrap(True)
        self.raw_hint.setStyleSheet("color:#78909c;")
        # left: what is shown first, then the settings of each result, top to bottom as the plots on the right
        panel = QWidget()
        col = QVBoxLayout(panel)
        col.setContentsMargins(4, 4, 4, 4)
        for w in (view_box, psd_box, sg_box, self._build_band_box(), self.raw_hint):
            col.addWidget(w)
        col.addStretch()
        side = QScrollArea()                       # taller than a small window: scrolls, never cut off
        side.setWidget(panel)
        side.setWidgetResizable(True)
        side.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        side.setFrameShape(QFrame.NoFrame)
        side.setFixedWidth(max(260, panel.sizeHint().width()) + side.verticalScrollBar().sizeHint().width() + 4)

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
        lay.addWidget(side)
        lay.addLayout(right, 1)

        self._sync_controls()
        self.psd_source.currentTextChanged.connect(lambda v: self._edit(psd_source=v))
        self.spec_source.currentTextChanged.connect(lambda v: self._edit(spec_source=v))
        self.sg_channels.currentTextChanged.connect(self._sg_channels_changed)
        self.sg_chosen.itemChanged.connect(lambda _: self._sg_chosen_changed())
        self.segment.valueChanged.connect(lambda v: self._edit(segment=float(v)))
        self.average.toggled.connect(lambda v: self._edit(average=bool(v)))
        self.window_pts.valueChanged.connect(lambda v: self._edit(window=int(v)))
        self.overlap.valueChanged.connect(lambda v: self._edit(overlap=float(v)))
        self.method.currentTextChanged.connect(lambda v: self._edit(spec_method=v))
        self.mt_nw.valueChanged.connect(lambda v: self._edit(mt_nw=float(v)))
        self.mt_tapers.valueChanged.connect(lambda v: self._edit(mt_tapers=int(v)))
        self.wl_fmin.valueChanged.connect(lambda v: self._edit(wl_fmin=float(v)))
        self.wl_fmax.valueChanged.connect(lambda v: self._edit(wl_fmax=float(v)))
        self.wl_n.valueChanged.connect(lambda v: self._edit(wl_n_freqs=int(v)))
        self.wl_spacing.currentTextChanged.connect(lambda v: self._edit(wl_spacing=v))
        self.wl_cycles_mode.currentTextChanged.connect(lambda v: self._edit(wl_cycles_mode=v))
        self.wl_cycles.valueChanged.connect(lambda v: self._edit(wl_cycles=float(v)))
        self.wl_cycles_max.valueChanged.connect(lambda v: self._edit(wl_cycles_max=float(v)))
        self.wl_step.valueChanged.connect(lambda v: self._edit(wl_step_ms=float(v)))
        self.f_min.valueChanged.connect(lambda _: self._freq_changed())
        self.f_max.valueChanged.connect(lambda _: self._freq_changed())
        self.cmap.currentTextChanged.connect(self._cmap_changed)
        self.channel.currentIndexChanged.connect(self._channel_picked)
        for key in BAND_KEYS:
            self.band_on[key].toggled.connect(lambda v, k=key: self._edit_band(**{k: bool(v)}))
            self.band_lo[key].valueChanged.connect(lambda v, k=key: self._edit_band(**{f"{k}_lo": float(v)}))
            self.band_hi[key].valueChanged.connect(lambda v, k=key: self._edit_band(**{f"{k}_hi": float(v)}))
        for key, edit in self.band_name.items():
            edit.editingFinished.connect(lambda k=key, e=edit: self._edit_band(**{f"{k}_name": e.text()}))
        self.absolute.toggled.connect(lambda v: self._edit_band(absolute=bool(v)))
        self.db.toggled.connect(lambda v: self._edit_band(db=bool(v)))
        self.relative.toggled.connect(lambda v: self._edit_band(relative=bool(v)))
        self.relative_to.currentTextChanged.connect(lambda v: self._edit_band(relative_to=v))
        self.total_lo.valueChanged.connect(lambda v: self._edit_band(total_lo=float(v)))
        self.total_hi.valueChanged.connect(lambda v: self._edit_band(total_hi=float(v)))
        self.integration.currentTextChanged.connect(lambda v: self._edit_band(band_integration=v))

    def _build_band_box(self) -> QWidget:
        """The "Band power" box of the left panel: bands (tick + edges), power columns, total and integration rule."""
        def hz_spin():
            w = QDoubleSpinBox()
            w.setRange(0.0, 1e6)
            w.setDecimals(2)
            w.setKeyboardTracking(False)
            w.setFixedWidth(66)
            return w

        self.band_on, self.band_lo, self.band_hi, self.band_name = {}, {}, {}, {}
        box = QGroupBox("Band power")
        col = QVBoxLayout(box)
        col.setContentsMargins(6, 4, 6, 4)
        grid = QGridLayout()
        grid.setHorizontalSpacing(4)
        grid.setVerticalSpacing(2)
        for c, text in enumerate(("Band", "from (Hz)", "to (Hz)")):
            head = QLabel(text)
            head.setStyleSheet("color:#78909c;")
            grid.addWidget(head, 0, c)
        for r, key in enumerate(BAND_KEYS, start=1):
            if key in CUSTOM_KEYS:
                on = QCheckBox()
                on.setToolTip("A band of your own: tick it, name it and set its edges")
                name = QLineEdit()
                name.setPlaceholderText(key.replace("custom", "Custom "))
                name.setFixedWidth(78)
                self.band_name[key] = name
                cell = QHBoxLayout()
                cell.setSpacing(2)
                cell.addWidget(on)
                cell.addWidget(name)
                cell.addStretch()
                grid.addLayout(cell, r, 0)
            else:
                on = QCheckBox(band_name(self.params, key))
                on.setToolTip(f"Include the {band_name(self.params, key)} band")
                grid.addWidget(on, r, 0)
            lo, hi = hz_spin(), hz_spin()
            grid.addWidget(lo, r, 1)
            grid.addWidget(hi, r, 2)
            self.band_on[key], self.band_lo[key], self.band_hi[key] = on, lo, hi
        col.addLayout(grid)

        self.absolute = QCheckBox("Absolute power")
        self.db = QCheckBox("Also in dB")
        self.relative = QCheckBox("Relative power")
        self.relative_to = QComboBox()
        self.relative_to.addItems(TOTALS)
        self.total_lo, self.total_hi = hz_spin(), hz_spin()
        self.integration = QComboBox()
        self.integration.addItems(INTEGRATIONS)
        self.integration.setToolTip(INTEGRATION_HELP)
        form = QFormLayout()
        form.setVerticalSpacing(2)
        form.addRow(self.absolute)
        form.addRow("   ", self.db)
        form.addRow(self.relative)
        form.addRow("Total", self.relative_to)
        form.addRow("Total from", self.total_lo)
        form.addRow("Total to", self.total_hi)
        form.addRow("Integration", self.integration)
        col.addLayout(form)
        col.addStretch()
        self._band_form = form
        # editor -> param name, for tool tips and the `show` conditions
        self._band_rows = {self.absolute: "absolute", self.db: "db", self.relative: "relative",
                           self.relative_to: "relative_to", self.total_lo: "total_lo", self.total_hi: "total_hi",
                           self.integration: "band_integration"}
        fields = {f.name: f for f in describe(SpectralViewerParams)}
        for w, name in self._band_rows.items():
            w.setToolTip(fields[name].help)
        self.band_note = QLabel("Sets the bars and the block's 'bands' table.")
        self.band_note.setWordWrap(True)
        self.band_note.setStyleSheet("color:#78909c;")
        col.addWidget(self.band_note)

        return box

    # params <-> controls ----------------------------------------------------------
    def _sync_controls(self):
        p = self.params
        self._syncing = True
        try:
            self.psd_source.setCurrentText(p.psd_source)
            self.spec_source.setCurrentText(p.spec_source)
            self.sg_channels.setCurrentText(p.sg_channels)
            self.segment.setValue(p.segment)
            self.average.setChecked(p.average)
            self.window_pts.setValue(p.window)
            self.overlap.setValue(int(round(p.overlap)))
            self.method.setCurrentText(p.spec_method)
            self.mt_nw.setValue(p.mt_nw)
            self.mt_tapers.setValue(p.mt_tapers)
            self.wl_fmin.setValue(p.wl_fmin)
            self.wl_fmax.setValue(p.wl_fmax)
            self.wl_n.setValue(p.wl_n_freqs)
            self.wl_spacing.setCurrentText(p.wl_spacing)
            self.wl_cycles_mode.setCurrentText(p.wl_cycles_mode)
            self.wl_cycles.setValue(p.wl_cycles)
            self.wl_cycles_max.setValue(p.wl_cycles_max)
            self.wl_step.setValue(p.wl_step_ms)
            self.f_min.setValue(p.f_min)
            self.f_max.setValue(p.f_max)
            self.cmap.setCurrentText(p.colormap)
            for key in BAND_KEYS:
                self.band_on[key].setChecked(bool(getattr(p, key)))
                self.band_lo[key].setValue(float(getattr(p, f"{key}_lo")))
                self.band_hi[key].setValue(float(getattr(p, f"{key}_hi")))
            for key, edit in self.band_name.items():
                if edit.text() != str(getattr(p, f"{key}_name")):
                    edit.setText(str(getattr(p, f"{key}_name")))
            self.absolute.setChecked(p.absolute)
            self.db.setChecked(p.db)
            self.relative.setChecked(p.relative)
            self.relative_to.setCurrentText(p.relative_to)
            self.total_lo.setValue(p.total_lo)
            self.total_hi.setValue(p.total_hi)
            self.integration.setCurrentText(integration_of(p))
        finally:
            self._syncing = False
        self._show_method_rows()
        self._show_band_rows()

    def _show_band_rows(self):
        """Edges only for ticked bands; dB / total rows only when they apply (the params' show)."""
        p = self.params
        for key in BAND_KEYS:
            on = bool(getattr(p, key))
            self.band_lo[key].setEnabled(on)
            self.band_hi[key].setEnabled(on)
            if key in self.band_name:
                self.band_name[key].setEnabled(on)
        for w, name in self._band_rows.items():
            self._band_form.setRowVisible(w, self._fields[name].shown(p))

    def _edit_band(self, **changes):
        """A band power setting: a result param (the table and the bars follow on recompute)."""
        if self._syncing:
            return
        self._edit(**changes)
        self._show_band_rows()

    def bands(self) -> list[tuple[str, float, float]]:
        """The bands drawn as bars: the ticked ones with usable edges (as in the 'bands' table)."""
        return usable(chosen_bands(self.params, check=False))

    def _show_method_rows(self):
        """Only the settings of the chosen spectrogram method (the params' show conditions)."""
        p = self.params
        for w, name in self._method_rows.items():
            self._sg_form.setRowVisible(w, self._fields[name].shown(p))

    def _edit(self, **changes):
        if self._syncing:
            return
        self.status("computing…")
        self.set_params(**changes)
        if "spec_method" in changes or "wl_cycles_mode" in changes:
            self._show_method_rows()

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

    def _sg_channels_changed(self, text: str):
        self._sg_form.setRowVisible(self.sg_chosen, text == SG_CHOSEN)
        self._edit(sg_channels=text)

    def _sg_chosen_changed(self):
        if self._syncing:
            return
        ticked = [self.sg_chosen.item(i).data(Qt.UserRole) for i in range(self.sg_chosen.count())
                  if self.sg_chosen.item(i).checkState() == Qt.Checked]
        self._edit(sg_chosen=", ".join(ticked))

    def _fill_sg_chosen(self, x):
        """The tick list of channels for "Chosen channels" (keeps the ticks)."""
        chosen = {t.strip() for t in str(self.params.sg_chosen).split(",") if t.strip()}
        self.sg_chosen.blockSignals(True)
        self.sg_chosen.clear()
        for i, c in enumerate(x.channels):
            it = QListWidgetItem(x.channel_label(i))
            it.setData(Qt.UserRole, str(c))
            it.setFlags(it.flags() | Qt.ItemIsUserCheckable)
            it.setCheckState(Qt.Checked if str(c) in chosen else Qt.Unchecked)
            self.sg_chosen.addItem(it)
        self.sg_chosen.blockSignals(False)
        self._sg_form.setRowVisible(self.sg_chosen, self.params.sg_channels == SG_CHOSEN)

    def _show_channel(self, ch):
        """Switch channel: PSD and spectrogram redraw now when the output holds that channel (all channels are
        computed by default), else on recompute."""
        self._draw_psd(str(ch))
        self._edit(channel=str(ch))
        self._draw_spectrogram()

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
                self._fill_sg_chosen(x)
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
        self.sg_plot.setYRange(*self._axis.y_range(lo, hi), padding=0)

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
        draw_band_powers(self.band_plot, s.freqs, pxx, integration_of(self.params), self.bands())
        p = self.params
        self.title.setText(f"{label}  —  PSD: {p.psd_source}, {p.segment:g} s segments"
                           f"{', averaged' if s.averaged else ''}   |   Spectrogram: {p.spec_source}, "
                           f"{method_text(p)}")

    def _draw_spectrogram(self):
        d = self._sg
        if d is None or d.sxx.size == 0:
            self.image.clear()
            return
        shown = self._current_channel()
        ids = [str(c) for c in d.channels]
        if shown not in ids:
            self.image.clear()
            self.sg_plot.setTitle(f"Channel {shown} is not in the spectrogram output (Spectrogram ▸ Channels)",
                                  color="#e57373", size="9pt")
            return
        self.sg_plot.setTitle(None)
        with np.errstate(divide="ignore", invalid="ignore"):
            sxx_db = 10 * np.log10(d.sxx[ids.index(shown)].astype(np.float64) + 1e-10)
        lo, hi = db_levels(sxx_db)
        t = d.times
        # pixel centres at the frame times / frequencies (legacy stretched first..last)
        self._axis = draw_tf_image(self.sg_plot, self.image, t, d.freqs, sxx_db, (lo, hi), centred=True)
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
