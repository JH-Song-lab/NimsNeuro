"""Widget of the Spike waveform view block: the spike waveforms of one channel (legacy "Spike analysis" spike
scope), and how their amplitude is spread and drifts over the recording.

Display: lines (every waveform, units in their colours, each unit's mean on top), density (time × amplitude
histogram: where most waveforms run), mean ± SD or mean ± SEM (standard error of the mean, SD / √n): a band per
unit in its colour. Align: as detected, or each waveform shifted so its negative / positive peak sits at the
detection point (display only). "Max drawn" draws a random subset (the means, bands, density and the plots below
use every spike).
Clusters (Spike Clustering / Curation): "Unit" shows all units of the channel or one of them (the plots below
follow), and "One panel per unit" draws each unit in a panel of its own (same amplitude scale) instead of on top
of each other. Below: the histogram of the peak-to-peak amplitudes, and each spike's amplitude against its time
in the recording (a slow drift, a step when the electrode moved, two clouds for two units). Above the plot:
spikes, rate and mean peak-to-peak.
The channel, the unit and every choice are kept when the data update (Live mode).
"""
from __future__ import annotations

import math

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QRectF, Qt
from PySide6.QtWidgets import QCheckBox, QComboBox, QLabel, QSpinBox, QSplitter, QStackedWidget, QVBoxLayout, QWidget

from nims.api import ClusterData, SpikeData
from nims.api.gui import NothingToShow, channel_color, link_time_axis, plot_theme, register_view
from nims.modlib.internal.plots.plot_helpers import ChannelPicker, controls_row, snippets_path
from nims.modlib.internal.plots.spike_plot import SpikePlot
from nims.modules.viewer.spike_waveform_view import BLOCK_NAME

LINES, DENSITY, MEAN_SD, MEAN_SEM = "Lines", "Density", "Mean ± SD", "Mean ± SEM"
DISPLAYS = [LINES, DENSITY, MEAN_SD, MEAN_SEM]
AS_DETECTED, TO_MIN, TO_MAX = "As detected", "To negative peak", "To positive peak"
ALL_UNITS = "All units"
UNCLUSTERED = -1
AMP_BINS = 60
DENSITY_BINS = 120
GREY = (150, 150, 150)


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


def mean_spread(waves: np.ndarray, how: str) -> tuple[np.ndarray, np.ndarray]:
    """(mean, half-width of the band) per sample: SD, or SEM = SD / √n with n the spikes at that sample (aligned
    waveforms have NaN where they were shifted in)."""
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = np.nanmean(waves, axis=0)
        sd = np.nanstd(waves, axis=0, ddof=1) if len(waves) > 1 else np.zeros(waves.shape[1])
        if how == MEAN_SEM:
            n = np.sum(np.isfinite(waves), axis=0)
            sd = sd / np.sqrt(np.maximum(n, 1))
    return mean, np.nan_to_num(sd)


def _unit_color(k: int, n_colors: int, alpha: int = 255):
    if k < 0:
        return pg.mkColor(*GREY, alpha)
    return channel_color(k, max(n_colors, 1), alpha)


NO_WAVEFORMS = ("These spikes have no waveforms (spike times only, e.g. units read from a file): there are no waveforms to draw — the Firing Rate, ISI / Correlogram and Signal view blocks work with spike times.")


def _check(data):
    if not data.has_waveforms:
        raise NothingToShow(NO_WAVEFORMS)


class SpikeWaveformsScope(QWidget):
    def __init__(self, data: SpikeData, parent=None):
        _check(data)
        super().__init__(parent)
        self.data = data
        rows, labels = self._rows(data)
        self.picker = ChannelPicker(data, lambda r: self._channel_changed(), rows=rows)
        for i, text in enumerate(labels):
            self.picker.combo.setItemText(i, text)
        self.unit_box = QComboBox()
        self.unit_box.setToolTip("Every unit of the channel, or one of them (the plots below follow)")
        self.unit_box.currentIndexChanged.connect(lambda _: self.refresh())
        self.unit_label = QLabel("Unit")
        self.panels_box = QCheckBox("One panel per unit")
        self.panels_box.setToolTip("Each unit in a panel of its own, on the same amplitude scale")
        self.panels_box.toggled.connect(lambda _: self.refresh())
        self.max_spikes = QSpinBox()
        self.max_spikes.setRange(10, 1_000_000)
        self.max_spikes.setValue(5000)
        self.max_spikes.setToolTip("Draw at most this many spikes (random subset); the means use all")
        self.max_spikes.valueChanged.connect(lambda _: self.refresh())
        self.display = self._combo(DISPLAYS, "Every waveform, where most of them run, or the mean with a band of "
                                             "± SD (spread of the spikes) or ± SEM (certainty of the mean)")
        self.align_box = self._combo([AS_DETECTED, TO_MIN, TO_MAX], "Shift each waveform onto its peak (display only)")
        self.plot = SpikePlot()
        self.grid = pg.GraphicsLayoutWidget()
        self.panels: list[pg.PlotItem] = []
        self.stack = QStackedWidget()
        self.stack.addWidget(self.plot)
        self.stack.addWidget(self.grid)
        self.amp_hist = pg.PlotWidget(title="Peak-to-peak amplitude")
        self.amp_hist.setLabel("bottom", "Peak to peak", units="µV")
        self.amp_hist.setLabel("left", "Spikes")
        self.amp_time = pg.PlotWidget(title="Amplitude over the recording")
        self.amp_time.setLabel("bottom", "Time", units="s")
        link_time_axis(self.amp_time)   # Link time (window header)
        self.amp_time.setLabel("left", "Peak to peak", units="µV")
        self.info = QLabel("")
        self.info.setStyleSheet("color:#455a64;")
        below = QSplitter(Qt.Horizontal)
        below.addWidget(self.amp_hist)
        below.addWidget(self.amp_time)
        below.setSizes([300, 600])
        body = QSplitter(Qt.Vertical)
        body.addWidget(self.stack)
        body.addWidget(below)
        body.setSizes([480, 220])
        lay = QVBoxLayout(self)
        lay.addLayout(controls_row(self.picker, self.unit_label, self.unit_box, self.panels_box))
        lay.addLayout(controls_row("Display", self.display, "Align", self.align_box, "Max drawn", self.max_spikes))
        lay.addWidget(self.info)
        lay.addWidget(body, 1)
        self._fill_units()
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
        """Live update: keep the selected channel (if it still has spikes), the unit, the choices and the zoom."""
        _check(data)
        self.data = data
        rows, labels = self._rows(data)
        self.picker.set_data(data, rows, labels)
        self._fill_units()
        self.refresh()

    # units --------------------------------------------------------------------------------------------
    def _labels(self, m: np.ndarray) -> np.ndarray | None:
        """Cluster number of each spike of the channel (None: not clustered)."""
        d = self.data
        if isinstance(d, ClusterData) and len(d.labels) == d.n_spikes and (d.labels[m] >= 0).any():
            return d.labels[m].astype(int)
        return None

    def units(self) -> list[int]:
        """Unit numbers of the current channel (−1 = not in a cluster), [] when it is not clustered."""
        row = self.picker.current_row()
        if row < 0:
            return []
        labels = self._labels(self.data.mask(self.data.channels[row]))
        return [] if labels is None else sorted(set(labels.tolist()))

    @staticmethod
    def _unit_text(k: int, n: int) -> str:
        return f"{'Unclustered' if k < 0 else f'Unit {k}'}  (n={n})"

    def _fill_units(self):
        """The unit list of the current channel; keeps the chosen unit when the channel still has it."""
        keep = self.unit_box.currentData()
        row = self.picker.current_row()
        labels = self._labels(self.data.mask(self.data.channels[row])) if row >= 0 else None
        self.unit_box.blockSignals(True)
        self.unit_box.clear()
        self.unit_box.addItem(ALL_UNITS, None)
        if labels is not None:
            for k in sorted(set(labels.tolist())):
                self.unit_box.addItem(self._unit_text(k, int((labels == k).sum())), k)
        i = self.unit_box.findData(keep) if keep is not None else 0
        self.unit_box.setCurrentIndex(max(i, 0))
        self.unit_box.blockSignals(False)
        clustered = labels is not None
        for w in (self.unit_label, self.unit_box, self.panels_box):
            w.setVisible(clustered)

    def _channel_changed(self):
        self._fill_units()
        self.refresh()

    def set_unit(self, k: int | None):
        """Show unit k of the channel (None: all units)."""
        i = self.unit_box.findData(k) if k is not None else 0
        if i >= 0:
            self.unit_box.setCurrentIndex(i)

    # drawing ------------------------------------------------------------------------------------------
    def refresh(self):
        row = self.picker.current_row()
        if row < 0:
            return
        d = self.data
        m = d.mask(d.channels[row])
        labels = self._labels(m)
        unit = self.unit_box.currentData() if labels is not None else None
        waves = align(d.waveforms[m], d.pre, self.align_box.currentText())
        if unit is not None:
            keep = labels == unit
            waves, labels = waves[keep], labels[keep]
            idx = np.flatnonzero(m)[keep]
            m = np.zeros_like(m)
            m[idx] = True
        n_colors = max(int(labels.max()) + 1, 1) if labels is not None and len(labels) else 1
        if labels is None:
            groups = [(None, pg.mkColor(channel_color(row, max(d.n_channels, 1))), waves)]
        else:
            groups = [(k, _unit_color(k, n_colors), waves[labels == k]) for k in sorted(set(labels.tolist()))]
        t = d.waveform_time()
        how = self.display.currentText()
        if self.panels_box.isChecked() and labels is not None and len(groups) > 1:
            self._draw_panels(groups, t, how)
        else:
            self.stack.setCurrentWidget(self.plot)
            item = self.plot.plotItem
            item.clear()
            item.setTitle(None)
            self.plot.text.setText(self._draw(item, groups, t, how, self.max_spikes.value(), self._unit()))
        self._amplitudes(d, m, waves, labels, n_colors)

    def _draw_panels(self, groups, t, how):
        """One panel per unit, in a grid, sharing the amplitude axis."""
        self.stack.setCurrentWidget(self.grid)
        self.grid.clear()
        self.panels = []
        cols = max(1, math.ceil(math.sqrt(len(groups))))
        per = max(10, self.max_spikes.value() // len(groups))
        for i, group in enumerate(groups):
            item = self.grid.addPlot(row=i // cols, col=i % cols)
            item.setDownsampling(ds=1, auto=False)
            item.setClipToView(False)
            item.showGrid(x=False, y=True, alpha=0.15)
            item.setLabel("bottom", "Time", units="s")
            if i % cols == 0:
                item.setLabel("left", f"Amplitude ({self._unit()})")
            if self.panels:
                item.setYLink(self.panels[0])
                item.setXLink(self.panels[0])
            note = self._draw(item, [group], t, how, per, self._unit())
            k, _, w = group
            item.setTitle(f"{self._unit_text(k, len(w))}  ·  {note}", size="9pt")
            self.panels.append(item)
        # the linked axes would take the first panel's range: give every panel the range of all of them
        spans = [p.getViewBox().childrenBounds() for p in self.panels]
        ys = [b[1] for b in spans if b[1] is not None]
        xs = [b[0] for b in spans if b[0] is not None]
        if ys and xs:
            self.panels[0].setYRange(min(y[0] for y in ys), max(y[1] for y in ys), padding=0.05)
            self.panels[0].setXRange(min(x[0] for x in xs), max(x[1] for x in xs), padding=0.02)

    @staticmethod
    def _draw(item: pg.PlotItem, groups, t, how, max_spikes: int, unit: str = "µV") -> str:
        """Draw the groups [(unit or None, colour, waveforms)] in one plot; returns the note for its corner."""
        everything = [w for _, _, w in groups if len(w)]
        if not everything:
            return "no spikes"
        single = len(groups) == 1
        if how == DENSITY:
            waves = np.vstack(everything)
            finite = waves[np.isfinite(waves)]
            lo, hi = np.percentile(finite, [0.5, 99.5]) if finite.size else (0.0, 1.0)
            if hi <= lo:
                lo, hi = lo - 1.0, hi + 1.0
            edges = np.linspace(lo, hi, DENSITY_BINS + 1)
            img = np.zeros((len(t), DENSITY_BINS))
            for j in range(len(t)):
                col = waves[:, j]
                img[j], _ = np.histogram(col[np.isfinite(col)], bins=edges)
            image = pg.ImageItem(np.log1p(img))
            image.setColorMap(pg.colormap.get("inferno"))
            dt = (t[1] - t[0]) if len(t) > 1 else 1.0
            image.setRect(QRectF(float(t[0]), float(lo), dt * len(t), float(hi - lo)))
            item.addItem(image)
        elif how == LINES:
            total = sum(len(w) for w in everything)
            share = min(1.0, max_spikes / total)
            rng = np.random.default_rng(0)
            for _, color, w in groups:
                if not len(w):
                    continue
                n = max(1, int(round(len(w) * share)))
                pick = np.sort(rng.choice(len(w), n, replace=False)) if n < len(w) else np.arange(len(w))
                c = pg.mkColor(color)
                c.setAlpha(60)
                x, y = snippets_path(t, w[pick])
                item.plot(x, y, pen=pg.mkPen(c), connect="finite")
        notes = []
        for k, color, w in groups:
            if not len(w):
                continue
            mean, spread = mean_spread(w, how)
            if how in (MEAN_SD, MEAN_SEM):
                up = pg.PlotDataItem(t, mean + spread, pen=pg.mkPen(None))
                down = pg.PlotDataItem(t, mean - spread, pen=pg.mkPen(None))
                item.addItem(up)
                item.addItem(down)
                c = pg.mkColor(color)
                c.setAlpha(70)
                item.addItem(pg.FillBetweenItem(up, down, brush=pg.mkBrush(c)))
            if how == DENSITY:
                pen = pg.mkPen("#ffffff", width=2)
            elif single:
                pen = pg.mkPen(plot_theme.DARK if k is None else color, width=2)
            else:
                pen = pg.mkPen(color, width=2.5)
            name = "mean" if k is None else ("unclustered" if k < 0 else f"unit {k}")
            item.plot(t, mean, pen=pen, name=name)
            p2p = float(np.nanmax(mean) - np.nanmin(mean)) if np.isfinite(mean).any() else float("nan")
            notes.append(p2p)
        if single:
            return f"Peak to peak: {round(notes[0], 2)} {unit}" if notes else "no spikes"
        return f"{len(groups)} units"

    def _unit(self) -> str:
        """The unit of the shown channel's spikes (µV for spikes of a signal in µV)."""
        d, row = self.data, self.picker.current_row()
        if d is None or not hasattr(d, "unit_of"):
            return "µV"
        return d.unit_of(d.channels[row]) if 0 <= row < d.n_channels else d.common_unit() or d.unit

    def _amplitudes(self, d: SpikeData, m: np.ndarray, waves: np.ndarray, labels, n_colors: int):
        h, s = self.amp_hist.plotItem, self.amp_time.plotItem
        self.amp_hist.setLabel("bottom", "Peak to peak", units=self._unit())
        self.amp_time.setLabel("left", "Peak to peak", units=self._unit())
        h.clear()
        s.clear()
        if not len(waves):
            self.info.setText("no spikes on this channel")
            return
        with np.errstate(invalid="ignore"):
            amp = np.nanmax(waves, axis=1) - np.nanmin(waves, axis=1)
        times = d.peak_times[m] if hasattr(d, "peak_times") else d.peak_index[m] / d.fs
        if labels is not None:
            top = float(np.nanmax(amp)) or 1.0
            for k in sorted(set(labels.tolist())):
                sel = labels == k
                color = _unit_color(k, n_colors)
                cnt, edges = np.histogram(amp[sel], bins=AMP_BINS, range=(0, top))
                h.plot(edges, cnt, stepMode="center", pen=pg.mkPen(color, width=1.5))
                s.addItem(pg.ScatterPlotItem(times[sel], amp[sel], size=3, pen=None, brush=pg.mkBrush(color)))
        else:
            cnt, edges = np.histogram(amp[np.isfinite(amp)], bins=AMP_BINS)
            h.plot(edges, cnt, stepMode="center", fillLevel=0, brush=pg.mkBrush(30, 136, 229, 90),
                   pen=pg.mkPen("#1e88e5", width=1.5))
            s.addItem(pg.ScatterPlotItem(times, amp, size=3, pen=None, brush=pg.mkBrush(30, 136, 229, 140)))
        span = float(times.max() - times.min()) if len(times) > 1 else 0.0
        rate = f", {len(times) / span:.2f} Hz" if span > 0 else ""
        self.info.setText(f"{len(waves)} spikes{rate} · mean peak to peak {np.nanmean(amp):.1f} {self._unit()} "
                          f"(SD {np.nanstd(amp):.1f})")


@register_view(BLOCK_NAME, order=10)
def open_spike_waveforms(data: SpikeData, title: str, parent):
    return SpikeWaveformsScope(data, parent)
