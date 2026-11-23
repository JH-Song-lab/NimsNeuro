"""Widget of the Epochs view block: epochs around events (time 0 = event onset), looked at in several ways.

Show
  One channel   the epochs of the picked channel overlaid (thin, optional) with their average (thick)
  Butterfly     the averages of every ticked channel on one plot (where on the probe the response is)
  Grid          one small plot per ticked channel: its average with the chosen band
Average: mean or median; band: none, ± SEM or ± SD. Baseline: subtract each epoch's mean before 0 s.
The label box keeps only the epochs of one event label; "Compare labels" draws the average (with its band)
of each label in its own colour, with the number of epochs. "Image" shows every epoch as a row under the plot
(colour = amplitude), sorted in recording order, by label or by the time of each epoch's peak. Above the plot:
the peak of the average (largest |value| in the shown time range) and its latency.
Every choice is kept when the data update (Live mode).
"""
from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QRectF, Qt
from PySide6.QtWidgets import QCheckBox, QComboBox, QLabel, QStackedWidget, QVBoxLayout, QWidget

from nims.api import EpochedData
from nims.api.gui import TIME_EVENT, channel_color, link_time_axis, register_view
from nims.modlib.internal.plots.plot_helpers import ChannelPicker, controls_row, snippets_path
from nims.modlib.internal.widgets.channel_checklist import ChannelChecklist
from nims.modules.viewer.epochs_view import BLOCK_NAME

MAX_LINES = 500  # epochs drawn individually (the average always uses every epoch)
MAX_GRID = 64
ONE, BUTTERFLY, GRID = "One channel", "Butterfly", "Grid"
MEAN, MEDIAN = "Mean", "Median"
NO_BAND, SEM, SD = "No band", "± SEM", "± SD"
ORDER, BY_LABEL, BY_PEAK = "Recording order", "By label", "By peak time"


def average(waves: np.ndarray, stat: str, band: str) -> tuple[np.ndarray, np.ndarray | None]:
    """(average, half-width of the band or None) over the epochs (axis 0)."""
    w = np.asarray(waves, np.float64)
    avg = np.nanmedian(w, axis=0) if stat == MEDIAN else np.nanmean(w, axis=0)
    if band == NO_BAND or len(w) < 2:
        return avg, None
    sd = np.nanstd(w, axis=0, ddof=1)
    return avg, (sd / np.sqrt(len(w)) if band == SEM else sd)


def shade(plot, t, avg, half, color, alpha: int = 55):
    """A band avg ± half under a curve."""
    up = pg.PlotDataItem(t, avg + half, pen=pg.mkPen(None))
    down = pg.PlotDataItem(t, avg - half, pen=pg.mkPen(None))
    c = pg.mkColor(color)
    c.setAlpha(alpha)
    plot.addItem(up)
    plot.addItem(down)
    fill = pg.FillBetweenItem(up, down, brush=pg.mkBrush(c))
    plot.addItem(fill)
    return [up, down, fill]


class EpochsScope(QWidget):
    def __init__(self, data: EpochedData, parent=None):
        super().__init__(parent)
        self.data = data
        self.plot = pg.PlotWidget()
        self.plot.setLabel("bottom", "Time from onset", units="s")
        link_time_axis(self.plot, TIME_EVENT)   # Link time (window header); the image follows
        self.plot.addLine(x=0, pen=pg.mkPen((120, 120, 120), style=Qt.DashLine))
        self.lines = pg.PlotCurveItem(pen=pg.mkPen((96, 125, 139, 60)), connect="finite")
        self.mean = pg.PlotCurveItem(pen=pg.mkPen((30, 136, 229), width=2.5))
        self.plot.addItem(self.lines)
        self.plot.addItem(self.mean)
        self.legend = self.plot.addLegend(offset=(-10, 10))
        self.extra: list = []           # curves / bands added for the current drawing
        self.label_curves: list = []
        self.grid = pg.GraphicsLayoutWidget()
        self.stack = QStackedWidget()
        self.stack.addWidget(self.plot)
        self.stack.addWidget(self.grid)
        self.image_plot = pg.PlotWidget()
        self.image_plot.setLabel("left", "Epoch")
        self.image_plot.setXLink(self.plot)
        self.image = pg.ImageItem()
        self.image_plot.addItem(self.image)
        self.image_plot.setVisible(False)
        self.info = QLabel("")
        self.info.setStyleSheet("color:#455a64;")

        self.show_box = self._combo([ONE, BUTTERFLY, GRID], "One channel with its epochs, every channel's average "
                                                            "on one plot, or one small plot per channel")
        self.picker = ChannelPicker(data, lambda r: self.redraw())
        self.channels = ChannelChecklist()
        self.channels.changed.connect(self.redraw)
        self.label_combo = QComboBox()
        self.label_combo.currentIndexChanged.connect(lambda *_: self.redraw())
        self.stat_box = self._combo([MEAN, MEDIAN], "Average of the epochs")
        self.band_box = self._combo([SEM, SD, NO_BAND], "Band around the average")
        self.baseline = QCheckBox("Baseline")
        self.baseline.setToolTip("Subtract each epoch's mean before 0 s")
        self.epochs_box = QCheckBox("Epochs")
        self.epochs_box.setChecked(True)
        self.epochs_box.setToolTip("Draw every epoch (thin) behind the average")
        self.overlay_box = QCheckBox("Compare labels")
        self.overlay_box.setToolTip("Average of each event label in its own colour")
        self.overlay_box.toggled.connect(self._toggle_overlay)
        self.image_box = QCheckBox("Image")
        self.image_box.toggled.connect(self._toggle_image)
        self.sort_box = self._combo([ORDER, BY_LABEL, BY_PEAK], "Order of the epochs in the image")
        for c in (self.baseline, self.epochs_box):
            c.toggled.connect(lambda _: self.redraw())
        self._fill_labels()
        self._fill_channels()

        lay = QVBoxLayout(self)
        lay.addLayout(controls_row("Show", self.show_box, self.picker, "Label", self.label_combo, self.overlay_box))
        lay.addLayout(controls_row("Average", self.stat_box, self.band_box, self.baseline, self.epochs_box,
                                   self.image_box, "sorted", self.sort_box))
        lay.addWidget(self.channels)
        lay.addWidget(self.info)
        lay.addWidget(self.stack, 3)
        lay.addWidget(self.image_plot, 2)
        self.redraw()

    def _combo(self, items, tip):
        c = QComboBox()
        c.addItems(items)
        c.setToolTip(tip)
        c.currentIndexChanged.connect(lambda _: self.redraw())
        return c

    def _fill_labels(self):
        keep = self.label_combo.currentText()
        self.label_combo.blockSignals(True)
        self.label_combo.clear()
        self.label_combo.addItem("all")
        self.label_combo.addItems(sorted({s for s in self.data.epoch_labels if s}))
        i = self.label_combo.findText(keep)
        self.label_combo.setCurrentIndex(max(i, 0))
        self.label_combo.blockSignals(False)

    def _fill_channels(self):
        d = self.data
        self.channels.blockSignals(True)
        self.channels.set_channels(list(range(d.n_channels)), [d.channel_label(i) for i in range(d.n_channels)])
        self.channels.blockSignals(False)

    def update_data(self, data: EpochedData):
        self.data = data
        self.picker.set_data(data)
        self._fill_labels()
        self._fill_channels()
        self.redraw()

    def _toggle_image(self, on: bool):
        self.image_plot.setVisible(on)
        self.redraw()

    def _toggle_overlay(self, on: bool):
        self.label_combo.setEnabled(not on)
        self.redraw()

    def labels(self) -> list[str]:
        """Event labels in order of appearance."""
        return list(dict.fromkeys(self.data.epoch_labels))

    def epoch_rows(self) -> list[int]:
        if self.overlay_box.isChecked():
            return list(range(self.data.n_epochs))
        label = self.label_combo.currentText()
        if label in ("", "all"):
            return list(range(self.data.n_epochs))
        return [i for i, s in enumerate(self.data.epoch_labels) if s == label]

    def waves(self, rows: list[int], channel_row: int) -> np.ndarray:
        """Epochs (n, time) of one channel, baseline-corrected when asked."""
        w = np.asarray(self.data.data[rows, channel_row, :], dtype=np.float64)
        if self.baseline.isChecked():
            pre = self.data.epoch_time() < 0
            if pre.any():
                w = w - np.nanmean(w[:, pre], axis=1, keepdims=True)
        return w

    # drawing ------------------------------------------------------------------------------------------
    def _clear(self):
        for c in self.extra + self.label_curves:
            self.plot.removeItem(c)
        self.extra, self.label_curves = [], []
        self.legend.clear()
        self.lines.setData([], [])
        self.mean.setData([], [])

    def redraw(self):
        d = self.data
        show = self.show_box.currentText()
        self.picker.setVisible(show == ONE)
        self.channels.setVisible(show != ONE)
        self.stack.setCurrentIndex(1 if show == GRID else 0)
        self._clear()
        row = self.picker.current_row()
        rows = self.epoch_rows()
        if row < 0 or not rows or d.data.ndim != 3:
            self.info.setText("No epochs to show")
            return
        t = d.epoch_time()
        stat, band = self.stat_box.currentText(), self.band_box.currentText()
        if show == BUTTERFLY:
            self._draw_butterfly(rows, t, stat, band)
        elif show == GRID:
            self._draw_grid(rows, t, stat, band)
        elif self.overlay_box.isChecked():
            self._draw_label_averages(row, t, stat, band)
        else:
            waves = self.waves(rows, row)
            if self.epochs_box.isChecked():
                shown = waves[:: max(1, len(waves) // MAX_LINES)]
                x, y = snippets_path(t, shown)
                self.lines.setData(x, y)
            avg, half = average(waves, stat, band)
            if half is not None:
                self.extra += shade(self.plot, t, avg, half, (30, 136, 229))
            self.mean.setData(t, avg)
            drawn = max(1, len(waves) // MAX_LINES)
            self.plot.setTitle(f"{len(rows)} epochs" + (f" (every {drawn}th drawn)" if drawn > 1 else ""))
            self._peak_info(t, avg, d.channel_label(row))
        if self.image_box.isChecked():
            self._draw_image(rows, row, t)

    def _draw_butterfly(self, rows, t, stat, band):
        d = self.data
        chans = self.channels.checked()
        best = (0.0, None, None)
        for c in chans:
            avg, half = average(self.waves(rows, c), stat, band)
            color = channel_color(c, max(d.n_channels, 1))
            if half is not None and len(chans) <= 8:
                self.extra += shade(self.plot, t, avg, half, color, alpha=35)
            self.extra.append(self.plot.plot(t, avg, pen=pg.mkPen(color, width=1.6),
                                             name=d.channel_label(c) if len(chans) <= 16 else None))
            k = int(np.nanargmax(np.abs(avg))) if np.isfinite(avg).any() else None
            if k is not None and abs(avg[k]) > abs(best[0]):
                best = (float(avg[k]), float(t[k]), d.channel_label(c))
        self.plot.setTitle(f"{stat.lower()} of {len(rows)} epochs on {len(chans)} channels")
        if best[1] is not None:
            self.info.setText(f"Largest response: {best[0]:.3g} at {best[1] * 1000:.1f} ms on channel {best[2]}")

    def _draw_grid(self, rows, t, stat, band):
        d = self.data
        self.grid.clear()
        chans = self.channels.checked()[:MAX_GRID]
        cols = max(1, int(np.ceil(np.sqrt(len(chans)))))
        first = None
        for k, c in enumerate(chans):
            if k and k % cols == 0:
                self.grid.nextRow()
            plot = self.grid.addPlot(title=d.channel_label(c))
            link_time_axis(plot, TIME_EVENT)
            plot.titleLabel.setText(plot.titleLabel.text, size="8pt")
            avg, half = average(self.waves(rows, c), stat, band)
            color = channel_color(c, max(d.n_channels, 1))
            if half is not None:
                shade(plot, t, avg, half, color)
            plot.plot(t, avg, pen=pg.mkPen(color, width=1.4))
            plot.addLine(x=0, pen=pg.mkPen((150, 150, 150), style=Qt.DashLine))
            if len(chans) > 16:
                plot.hideAxis("left")
                plot.hideAxis("bottom")
            if first is None:
                first = plot
            else:
                plot.setXLink(first)
                plot.setYLink(first)
        self.info.setText(f"{stat} {band if band != NO_BAND else ''} of {len(rows)} epochs, {len(chans)} channels")

    def _draw_label_averages(self, row: int, t, stat, band):
        names = self.labels()
        d = self.data
        for k, name in enumerate(names):
            rows = [i for i, s in enumerate(d.epoch_labels) if s == name]
            avg, half = average(self.waves(rows, row), stat, band)
            color = channel_color(k, len(names))
            if half is not None:
                self.extra += shade(self.plot, t, avg, half, color, alpha=40)    # label_curves: the averages
            c = self.plot.plot(t, avg, pen=pg.mkPen(color, width=2.5), name=f"{name or '(no label)'} (n={len(rows)})")
            self.label_curves.append(c)
        self.plot.setTitle(f"{stat.lower()} of each label ({len(names)} labels)")
        self.info.setText(f"Channel {d.channel_label(row)} · {len(names)} labels")

    def _peak_info(self, t, avg, channel: str):
        a, b = self.plot.viewRange()[0]
        sel = (t >= a) & (t <= b) & np.isfinite(avg)
        if not sel.any():
            sel = np.isfinite(avg)
        if not sel.any():
            self.info.setText("")
            return
        idx = np.flatnonzero(sel)
        k = idx[int(np.argmax(np.abs(avg[sel])))]
        self.info.setText(f"Channel {channel}: peak {avg[k]:.3g} at {t[k] * 1000:.1f} ms "
                          f"(largest |value| of the average in the view)")

    def _draw_image(self, rows, row, t):
        waves = self.waves(rows, row)
        order = np.arange(len(rows))
        mode = self.sort_box.currentText()
        if mode == BY_LABEL:
            labels = [self.data.epoch_labels[i] for i in rows]
            order = np.argsort(np.array(labels, dtype=object), kind="stable")
        elif mode == BY_PEAK:
            order = np.argsort(np.nanargmax(np.abs(np.nan_to_num(waves)), axis=1), kind="stable")
        waves = waves[order]
        lim = float(np.nanpercentile(np.abs(waves), 99)) or 1.0
        self.image.setImage(waves.T, levels=(-lim, lim), autoLevels=False)
        self.image.setColorMap(pg.colormap.get("CET-D1"))
        dt = (t[1] - t[0]) if len(t) > 1 else 1.0
        self.image.setRect(QRectF(t[0], 0, dt * len(t), len(rows)))


@register_view(BLOCK_NAME, order=10)
def open_epochs(data: EpochedData, title: str, parent):
    return EpochsScope(data, parent)
