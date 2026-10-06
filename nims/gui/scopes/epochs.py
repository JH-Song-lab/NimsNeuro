"""Scope: epochs of one channel overlaid (thin) with their average (thick), time 0 = event onset.

The label box shows only the epochs of one event label; "Image" shows every epoch as a row
(epochs × time, colour = amplitude) under the overlay. "Compare labels" draws the average of each
event label in its own colour (with a legend and the number of epochs) to compare conditions.
"""
from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from PySide6.QtWidgets import QCheckBox, QComboBox, QVBoxLayout, QWidget

from nims.data import EpochedData

from .plot_helpers import ChannelPicker, channel_color, controls_row, snippets_path
from .registry import register_scope

MAX_LINES = 500  # epochs drawn individually (the average always uses every epoch)


class EpochsScope(QWidget):
    def __init__(self, data: EpochedData, parent=None):
        super().__init__(parent)
        self.data = data
        self.plot = pg.PlotWidget()
        self.plot.setLabel("bottom", "Time from onset", units="s")
        self.plot.addLine(x=0, pen=pg.mkPen((120, 120, 120), style=pg.QtCore.Qt.DashLine))
        self.lines = pg.PlotCurveItem(pen=pg.mkPen((96, 125, 139, 60)), connect="finite")
        self.mean = pg.PlotCurveItem(pen=pg.mkPen((30, 136, 229), width=2.5))
        self.plot.addItem(self.lines)
        self.plot.addItem(self.mean)
        self.legend = self.plot.addLegend(offset=(-10, 10))
        self.label_curves: list = []
        self.image_plot = pg.PlotWidget()
        self.image_plot.setLabel("left", "Epoch")
        self.image_plot.setXLink(self.plot)
        self.image = pg.ImageItem()
        self.image_plot.addItem(self.image)
        self.image_plot.setVisible(False)

        self.picker = ChannelPicker(data, lambda r: self.redraw())
        self.label_combo = QComboBox()
        self.label_combo.currentIndexChanged.connect(lambda *_: self.redraw())
        self.image_box = QCheckBox("Image")
        self.image_box.toggled.connect(self._toggle_image)
        self.overlay_box = QCheckBox("Compare labels")
        self.overlay_box.setToolTip("Average of each event label in its own colour")
        self.overlay_box.toggled.connect(self._toggle_overlay)
        self._fill_labels()

        lay = QVBoxLayout(self)
        lay.addLayout(controls_row(self.picker, "Label", self.label_combo, self.overlay_box, self.image_box))
        lay.addWidget(self.plot, 3)
        lay.addWidget(self.image_plot, 2)
        self.redraw()

    def _fill_labels(self):
        keep = self.label_combo.currentText()
        self.label_combo.blockSignals(True)
        self.label_combo.clear()
        self.label_combo.addItem("all")
        self.label_combo.addItems(sorted({s for s in self.data.epoch_labels if s}))
        i = self.label_combo.findText(keep)
        self.label_combo.setCurrentIndex(max(i, 0))
        self.label_combo.blockSignals(False)

    def update_data(self, data: EpochedData):
        self.data = data
        self.picker.set_data(data)
        self._fill_labels()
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

    def _clear_label_curves(self):
        for c in self.label_curves:
            self.plot.removeItem(c)
        self.label_curves = []
        self.legend.clear()

    def _draw_label_averages(self, row: int):
        d, t = self.data, self.data.epoch_time()
        names = self.labels()
        for k, name in enumerate(names):
            rows = [i for i, s in enumerate(d.epoch_labels) if s == name]
            avg = np.asarray(d.data[rows, row, :], dtype=np.float64).mean(axis=0)
            c = self.plot.plot(t, avg, pen=pg.mkPen(channel_color(k, len(names)), width=2.5),
                               name=f"{name or '(no label)'} (n={len(rows)})")
            self.label_curves.append(c)
        self.plot.setTitle(f"average of each label ({len(names)} labels)")

    def epoch_rows(self) -> list[int]:
        if self.overlay_box.isChecked():
            return list(range(self.data.n_epochs))
        label = self.label_combo.currentText()
        if label in ("", "all"):
            return list(range(self.data.n_epochs))
        return [i for i, s in enumerate(self.data.epoch_labels) if s == label]

    def redraw(self):
        d = self.data
        row = self.picker.current_row()
        rows = self.epoch_rows()
        self._clear_label_curves()
        if row < 0 or not rows or d.data.ndim != 3:
            self.lines.setData([], [])
            self.mean.setData([], [])
            return
        t = d.epoch_time()
        waves = np.asarray(d.data[rows, row, :], dtype=np.float64)
        if self.overlay_box.isChecked():
            self.lines.setData([], [])
            self.mean.setData([], [])
            self._draw_label_averages(row)
        else:
            shown = waves[:: max(1, len(waves) // MAX_LINES)]
            x, y = snippets_path(t, shown)
            self.lines.setData(x, y)
            self.mean.setData(t, waves.mean(axis=0))
            self.plot.setTitle(f"{len(rows)} epochs" + (f" (every {len(waves) // len(shown)}th drawn)"
                                                       if len(shown) < len(waves) else ""))
        if self.image_box.isChecked():
            lim = float(np.nanpercentile(np.abs(waves), 99)) or 1.0
            self.image.setImage(waves.T, levels=(-lim, lim), autoLevels=False)
            self.image.setColorMap(pg.colormap.get("CET-D1"))
            dt = (t[1] - t[0]) if len(t) > 1 else 1.0
            self.image.setRect(pg.QtCore.QRectF(t[0], 0, dt * len(t), len(rows)))


@register_scope("Epochs (overlay + average)", EpochedData, order=10)
def open_epochs(data: EpochedData, title: str, parent):
    return EpochsScope(data, parent)
