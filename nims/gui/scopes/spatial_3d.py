"""Scope: 3D surface of the probe grid over time (legacy "Spatial Signal" tab, nSpatialSignalWidget).

Needs PyOpenGL (pyqtgraph.opengl). Use a Select block upstream to pick the time range.
Fixes the legacy double division by the z-scale after the first frame.
"""
from __future__ import annotations

import numpy as np
from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QSurfaceFormat
from PySide6.QtWidgets import QComboBox, QDoubleSpinBox, QLabel, QPushButton, QScrollBar, QSpinBox, QVBoxLayout, QWidget

from nims.data import SignalData
from nims.data.probe import layouts_for, row_grid

from .plot_helpers import controls_row
from .registry import register_scope


def gl_format() -> QSurfaceFormat:
    """Core-profile OpenGL 3.3 (legacy _glCompatFormat: avoids a black GLViewWidget on some drivers)."""
    fmt = QSurfaceFormat()
    fmt.setVersion(3, 3)
    fmt.setProfile(QSurfaceFormat.OpenGLContextProfile.CoreProfile)
    return fmt


class Spatial3DScope(QWidget):
    def __init__(self, data: SignalData, gl, parent=None):
        super().__init__(parent)
        import matplotlib
        self.data = data
        self.gl = gl
        self.cmap = matplotlib.colormaps["jet"]
        self.t = data.time()
        self.layouts = layouts_for(data.channels)

        self.view = gl.GLViewWidget()
        self.view.setFormat(gl_format())
        grid = gl.GLGridItem()
        grid.setSize(x=10, y=10, z=0)
        self.view.addItem(grid)
        self.surface = None

        self.layout_box = QComboBox()
        self.layout_box.addItems([l.name for l in self.layouts])
        self.layout_box.currentIndexChanged.connect(lambda _: self.build())
        self.scale = QDoubleSpinBox()
        self.scale.setRange(0.001, 1e6)
        self.scale.setValue(30.0)  # legacy downScale
        self.scale.setToolTip("Amplitude is divided by this value for the surface height")
        self.scale.valueChanged.connect(lambda _: self.build())
        self.fps = QSpinBox()
        self.fps.setRange(1, 1000)
        self.fps.setValue(30)
        self.step = QSpinBox()
        self.step.setRange(1, 1_000_000)
        self.step.setValue(max(1, int(data.fs / 1000)))
        self.step.setToolTip("Samples advanced per frame while playing")
        self.play = QPushButton("▶ Play")
        self.play.setCheckable(True)
        self.play.toggled.connect(self._play)
        self.time_label = QLabel()
        self.scroll = QScrollBar(Qt.Horizontal)
        self.scroll.valueChanged.connect(self.show_frame)
        self.timer = QTimer(self)
        self.timer.timeout.connect(self._tick)

        lay = QVBoxLayout(self)
        lay.addLayout(controls_row("Probe layout", self.layout_box, "Z scale ÷", self.scale, self.play,
                                   "FPS", self.fps, "Step", self.step, self.time_label))
        lay.addWidget(self.view, 1)
        lay.addWidget(self.scroll)
        self.build()

    def update_data(self, data: SignalData):
        """Live update: keep the probe layout, z scale and the current time position."""
        same_channels = list(data.channels) == list(self.data.channels)
        self.data = data
        self.t = data.time()
        if not same_channels:
            name = self.layout_box.currentText()
            self.layouts = layouts_for(data.channels)
            self.layout_box.blockSignals(True)
            self.layout_box.clear()
            self.layout_box.addItems([l.name for l in self.layouts])
            self.layout_box.setCurrentIndex(max(0, self.layout_box.findText(name)))
            self.layout_box.blockSignals(False)
        self.scroll.blockSignals(True)
        self.scroll.setRange(0, max(0, data.n_samples - 1))
        self.scroll.blockSignals(False)
        self.build()

    def build(self):
        layout = self.layouts[self.layout_box.currentIndex()]
        self.rows = row_grid(layout, self.data.channels)
        k = float(self.scale.value())
        sample = self.data.data[:, :: max(1, self.data.n_samples // 200000)] / k
        self.lo, self.hi = np.percentile(sample, 5), np.percentile(sample, 95)
        if self.hi <= self.lo:
            self.hi = self.lo + 1
        gx, gy = self.rows.shape
        self.x = np.linspace(-gx, gx, gx)
        self.y = np.linspace(-gy, gy, gy)
        if self.surface is not None:
            self.view.removeItem(self.surface)
        z = self._frame(self.scroll.value())
        self.surface = self.gl.GLSurfacePlotItem(x=self.x, y=self.y, z=z, colors=self._colors(z), shader=None,
                                                 smooth=True)
        self.view.addItem(self.surface)
        self.scroll.setRange(0, max(0, self.data.n_samples - 1))
        self.show_frame(self.scroll.value())

    def _frame(self, i: int) -> np.ndarray:
        rows = self.rows
        z = np.zeros(rows.shape)
        valid = rows >= 0
        z[valid] = self.data.data[rows[valid], i] / float(self.scale.value())
        return z

    def _colors(self, z):
        c = self.cmap(np.clip((z - self.lo) / (self.hi - self.lo), 0.0, 1.0))
        c[..., 3] = 0.9
        return c

    def show_frame(self, i: int):
        if self.surface is None or self.data.n_samples == 0:
            return
        z = self._frame(i)
        self.surface.setData(z=z, colors=self._colors(z))
        self.time_label.setText(f"t = {self.t[i]:.4f} s")

    def _play(self, on: bool):
        self.play.setText("⏸ Pause" if on else "▶ Play")
        if on:
            self.timer.start(int(1000 / self.fps.value()))
        else:
            self.timer.stop()

    def _tick(self):
        nxt = self.scroll.value() + self.step.value()
        if nxt > self.scroll.maximum():
            self.play.setChecked(False)
            return
        self.scroll.setValue(nxt)


@register_scope("Spatial 3D (probe surface)", SignalData, order=30)
def open_spatial_3d(data: SignalData, title: str, parent):
    try:
        import pyqtgraph.opengl as gl
    except Exception as e:  # PyOpenGL missing or no GL
        w = QLabel(f"3D view needs PyOpenGL:\n    pip install PyOpenGL\n\n({type(e).__name__}: {e})")
        w.setMargin(20)
        return w
    return Spatial3DScope(data, gl, parent)
