"""Spike Clustering part: lines & colours of the window (cluster colours, line widths, opacity).

Kept as view-only parameters of the block (nims/modules/processor/spike/spike_clustering.py): saved with the workspace,
undone like any edit, and never a reason to cluster again. ClusterStyle turns them into the colours / pens of
the overview, the waveform panels and the PCA scatter; LinesColoursDialog ("Lines & colours…" in the window)
edits them while the window redraws.

A colour belongs to a cluster number and is the same on every channel (clusters are numbered by amplitude:
cluster 0 = largest peak to peak). Waveform width / opacity "Auto" follow the number of lines drawn
(draw_style: thinner and fainter the more waveforms). Export figure… saves the plots as shown.
"""
from __future__ import annotations

from dataclasses import dataclass, fields

import pyqtgraph as pg
from PySide6.QtCore import Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (QColorDialog, QDialog, QDoubleSpinBox, QFormLayout, QGridLayout, QHBoxLayout, QLabel,
                               QPushButton, QSpinBox, QVBoxLayout, QWidget)

from nims.modlib.internal.spike.waveform_stats import draw_style
from nims.framework.datatype import ClusterData
from nims.modlib.internal.spike.spike_settings import CLUSTER_STYLE_DEFAULTS

from nims.framework.gui import plot_theme

NOT_CLUSTERED = -1
GREY = (120, 144, 156)
SWATCH_COLUMNS = 10


def n_colors(data) -> int:
    """Colours in the palette: the highest cluster number of any channel + 1, so colours match everywhere."""
    if isinstance(data, ClusterData) and len(data.labels) == data.n_spikes and len(data.labels):
        return max(int(data.labels.max()) + 1, 1)
    return 1


def cluster_numbers(data) -> list[int]:
    """Every cluster number of the data (all channels), lowest first."""
    if isinstance(data, ClusterData) and len(data.labels) == data.n_spikes:
        return sorted({int(k) for k in set(data.labels.tolist()) if k >= 0})
    return []


@dataclass(frozen=True)
class ClusterStyle:
    colors: dict           # {"k": "#rrggbb"}: the colours chosen; the others come from the palette
    wave_width: float      # 0 = automatic
    wave_opacity: int
    mean_width: float
    mean_color: str        # "" = dark grey
    overview_width: float
    band_opacity: int
    point_size: float
    n_colors: int = 1

    @classmethod
    def of(cls, p, data=None) -> "ClusterStyle":
        names = [f.name for f in fields(cls) if f.name != "n_colors"]
        return cls(**{k: getattr(p, k) for k in names}, n_colors=n_colors(data))

    def default_color(self, k: int) -> QColor:
        return QColor(*GREY) if k < 0 else plot_theme.channel_color(k, self.n_colors)

    def color(self, k: int, alpha: int = 255) -> QColor:
        name = self.colors.get(str(int(k)))
        c = QColor(name) if name and QColor(name).isValid() else self.default_color(k)
        c.setAlpha(alpha)
        return c

    def wave_pen(self, k: int, n_lines: int):
        """Pen of a cluster's overlaid waveforms (`n_lines` drawn)."""
        alpha, width = draw_style(n_lines)
        if self.wave_width > 0:
            width = self.wave_width
        if self.wave_opacity > 0:
            alpha = round(255 * self.wave_opacity / 100)
        return pg.mkPen(self.color(k, alpha), width=width)

    def mean_qcolor(self) -> QColor:
        return QColor(self.mean_color) if QColor(self.mean_color).isValid() else QColor(plot_theme.DARK)

    def mean_pen(self):
        return pg.mkPen(self.mean_qcolor(), width=self.mean_width)

    def band_brush(self, k: int):
        return pg.mkBrush(self.color(k, round(255 * self.band_opacity / 100)))


def default_style() -> ClusterStyle:
    return ClusterStyle(**{k: (dict(v) if isinstance(v, dict) else v) for k, v in CLUSTER_STYLE_DEFAULTS.items()})


def _spin(lo, hi, step, suffix: str, auto: bool = False, decimals: int | None = 1):
    box = QDoubleSpinBox() if decimals is not None else QSpinBox()
    if decimals is not None:
        box.setDecimals(decimals)
    box.setRange(lo, hi)
    box.setSingleStep(step)
    box.setSuffix(suffix)
    box.setKeyboardTracking(False)   # typed values apply on Enter / leaving the box
    box.setMaximumWidth(110)
    if auto:
        box.setSpecialValueText("Auto")   # shown at the minimum (0)
    return box


class _Swatch(QPushButton):
    def __init__(self, text: str, tip: str, parent=None):
        super().__init__(text, parent)
        self.setToolTip(tip)
        self.setFixedSize(36, 24)

    def show_color(self, c: QColor):
        ink = "#000000" if c.lightnessF() > 0.6 else "#ffffff"
        self.setStyleSheet(f"QPushButton {{ background:{c.name()}; color:{ink}; border:1px solid #78909c; "
                           f"border-radius:3px; }}")


class LinesColoursDialog(QDialog):
    """Non-modal: every change is sent at once as parameter changes (changed(dict))."""
    changed = Signal(dict)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Lines & colours")
        self.style_ = default_style()
        self.swatches: dict[int, _Swatch] = {}
        self._numbers: list[int] = []

        self.swatch_box = QWidget()
        self.swatch_grid = QGridLayout(self.swatch_box)
        self.swatch_grid.setContentsMargins(0, 0, 0, 0)
        self.swatch_grid.setSpacing(3)
        self.swatch_grid.setColumnStretch(SWATCH_COLUMNS, 1)   # buttons stay together on the left
        self.no_clusters = QLabel("No clusters yet.")
        self.no_clusters.setStyleSheet("color:#607d8b;")
        default_colors = QPushButton("Default colours")
        default_colors.setToolTip("Every cluster back to the standard palette")
        default_colors.clicked.connect(lambda: self.changed.emit({"colors": {}}))
        colours = QVBoxLayout()
        colours.setContentsMargins(0, 0, 0, 0)
        colours.addWidget(self.swatch_box)
        colours.addWidget(self.no_clusters)
        hint = QLabel("Click a cluster to choose its colour (the same number has the same colour on every channel).")
        hint.setWordWrap(True)
        hint.setStyleSheet("color:#607d8b;")
        colours.addWidget(hint)
        row = QHBoxLayout()
        row.addWidget(default_colors)
        row.addStretch()
        colours.addLayout(row)
        self.unclustered = _Swatch("", "Colour of the spikes that are not in a cluster")
        self.unclustered.clicked.connect(lambda: self._choose(NOT_CLUSTERED))

        self.wave_width = _spin(0.0, 8.0, 0.1, " px", auto=True)
        self.wave_width.setToolTip("Auto: thinner the more waveforms are drawn")
        self.wave_opacity = _spin(0, 100, 5, " %", auto=True, decimals=None)
        self.wave_opacity.setToolTip("Auto: fainter the more waveforms are drawn, so dense clusters show where most run")
        self.mean_width = _spin(0.5, 8.0, 0.5, " px")
        self.mean_color = _Swatch("", "Colour of the average line drawn over the waveforms")
        self.mean_color.clicked.connect(self._choose_mean)
        mean = QHBoxLayout()
        mean.addWidget(self.mean_width)
        mean.addWidget(QLabel("colour"))
        mean.addWidget(self.mean_color)
        mean.addStretch()
        self.overview_width = _spin(0.5, 8.0, 0.5, " px")
        self.band_opacity = _spin(0, 100, 5, " %", decimals=None)
        self.band_opacity.setToolTip("0 % hides the band")
        self.point_size = _spin(1.0, 30.0, 1.0, " px", decimals=0)
        for name in ("wave_width", "wave_opacity", "mean_width", "overview_width", "band_opacity", "point_size"):
            box = getattr(self, name)
            box.valueChanged.connect(lambda v, k=name: self.changed.emit({k: v}))

        form = QFormLayout()
        form.addRow(QLabel("<b>Colours</b>"))
        form.addRow("Clusters", colours)
        form.addRow("Not clustered", self.unclustered)
        form.addRow(QLabel("<b>Cluster panels</b>"))
        form.addRow("Waveform lines", self.wave_width)
        form.addRow("Waveform opacity", self.wave_opacity)
        form.addRow("Average line", mean)
        form.addRow(QLabel("<b>Overview (all channels)</b>"))
        form.addRow("Average lines", self.overview_width)
        form.addRow("± SEM band", self.band_opacity)
        form.addRow(QLabel("<b>PCA scatter</b>"))
        form.addRow("Point size", self.point_size)
        reset = QPushButton("Reset all")
        reset.setToolTip("All lines and colours back to the defaults")
        reset.clicked.connect(self.reset)
        close = QPushButton("Close")
        close.clicked.connect(self.close)
        buttons = QHBoxLayout()
        buttons.addWidget(reset)
        buttons.addStretch()
        buttons.addWidget(close)
        lay = QVBoxLayout(self)
        lay.addLayout(form)
        lay.addLayout(buttons)

    def load(self, style: ClusterStyle, numbers: list[int]):
        """Show `style`; one colour button per cluster number in `numbers`."""
        self.style_ = style
        if numbers != self._numbers:
            self._numbers = list(numbers)
            for b in self.swatches.values():
                b.setParent(None)
                b.deleteLater()
            self.swatches = {}
            for i, k in enumerate(numbers):
                b = _Swatch(str(k), f"Colour of cluster {k}")
                b.clicked.connect(lambda _=False, k=k: self._choose(k))
                self.swatch_grid.addWidget(b, i // SWATCH_COLUMNS, i % SWATCH_COLUMNS)
                self.swatches[k] = b
        self.no_clusters.setVisible(not numbers)
        for k, b in self.swatches.items():
            b.show_color(style.color(k))
        self.unclustered.show_color(style.color(NOT_CLUSTERED))
        self.mean_color.show_color(style.mean_qcolor())
        for name in ("wave_width", "wave_opacity", "mean_width", "overview_width", "band_opacity", "point_size"):
            box = getattr(self, name)
            box.blockSignals(True)
            box.setValue(getattr(style, name))
            box.blockSignals(False)

    # colours ------------------------------------------------------------------------------------------
    def _choose(self, k: int):
        name = "the spikes not in a cluster" if k < 0 else f"cluster {k}"
        c = QColorDialog.getColor(self.style_.color(k), self, f"Colour of {name}")
        if c.isValid():
            self.set_color(k, c.name())

    def set_color(self, k: int, name: str):
        """Colour of cluster number k (-1: not clustered), e.g. "#d03535"."""
        colors = dict(self.style_.colors)
        colors[str(int(k))] = QColor(name).name()
        self.changed.emit({"colors": colors})

    def _choose_mean(self):
        c = QColorDialog.getColor(self.style_.mean_qcolor(), self, "Colour of the average line")
        if c.isValid():
            self.set_mean_color(c.name())

    def set_mean_color(self, name: str):
        self.changed.emit({"mean_color": QColor(name).name()})

    def reset(self):
        self.changed.emit({k: (dict(v) if isinstance(v, dict) else v) for k, v in CLUSTER_STYLE_DEFAULTS.items()})
