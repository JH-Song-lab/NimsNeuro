"""Shared widget: how overlaid waveforms are drawn — opacity, line width, how many lines — set while looking.

    Lines  Opacity ──●──── Auto (2 %)   Width ─●───── 1.0 px   Drawn [1200 ▾]   [Auto]

The plot redraws while a slider moves (previewed); the values are sent once it rests (committed, after
COMMIT_MS), e.g. to keep them as view settings of the block. 0 = automatic (draw_style: the more lines, the
thinner and fainter). In Auto a slider shows the automatic value of the shown lines (show_auto), and moving it
fixes that value; Auto puts both back.

    alpha, width = controls.draw_style(n_lines)   # what to draw n lines with
"""
from __future__ import annotations

from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtWidgets import QComboBox, QHBoxLayout, QLabel, QPushButton, QSlider, QWidget

from nims.modlib.internal.spike.waveform_stats import draw_style

DRAWN = (300, 600, 1200, 2500, 5000)
DEFAULT_DRAWN = 1200
WIDTH_STEP = 0.1     # px per slider step
MAX_WIDTH = 4.0
COMMIT_MS = 300


class LineControls(QWidget):
    previewed = Signal()        # a value changed: redraw with draw_style() / drawn
    committed = Signal(dict)    # {"opacity": % (0 = auto), "width": px (0 = auto), "drawn": lines}

    def __init__(self, parent=None):
        super().__init__(parent)
        self.opacity_pct = 0
        self.width_px = 0.0
        self.drawn = DEFAULT_DRAWN
        self._auto = (0, 0.0)
        self.opacity_slider = QSlider(Qt.Horizontal)
        self.opacity_slider.setRange(1, 100)
        self.opacity_slider.setToolTip("Opacity of the waveform lines behind the average")
        self.opacity_slider.valueChanged.connect(self._opacity_moved)
        self.opacity_text = QLabel("")
        self.width_slider = QSlider(Qt.Horizontal)
        self.width_slider.setRange(1, round(MAX_WIDTH / WIDTH_STEP))
        self.width_slider.setToolTip("Width of the waveform lines behind the average")
        self.width_slider.valueChanged.connect(self._width_moved)
        self.width_text = QLabel("")
        for s in (self.opacity_slider, self.width_slider):
            s.setMinimumWidth(70)
            s.setMaximumWidth(200)
        for t in (self.opacity_text, self.width_text):
            t.setMinimumWidth(78)
            t.setStyleSheet("color:#37474f;")
        self.drawn_box = QComboBox()
        for n in DRAWN:
            self.drawn_box.addItem(f"{n} lines", n)
        self.drawn_box.setToolTip("Waveforms drawn per unit at most (a random subset; picking uses every spike)")
        self.drawn_box.currentIndexChanged.connect(self._drawn_changed)
        self.auto = QPushButton("Auto")
        self.auto.setToolTip("Opacity and width follow the number of lines (the more lines, the thinner and fainter)")
        self.auto.clicked.connect(self.reset)
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.setInterval(COMMIT_MS)
        self._timer.timeout.connect(self._commit)
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(QLabel("Lines"))
        lay.addWidget(QLabel("opacity"))
        lay.addWidget(self.opacity_slider)
        lay.addWidget(self.opacity_text)
        lay.addWidget(QLabel("width"))
        lay.addWidget(self.width_slider)
        lay.addWidget(self.width_text)
        lay.addWidget(self.drawn_box)
        lay.addWidget(self.auto)
        lay.addStretch()
        self._show()

    # values -------------------------------------------------------------------------------------------
    def draw_style(self, n_lines: int) -> tuple[int, float]:
        """(alpha 0–255, width px) for n overlaid lines: the fixed values, else the automatic ones."""
        alpha, width = draw_style(n_lines)
        if self.opacity_pct > 0:
            alpha = round(255 * self.opacity_pct / 100)
        if self.width_px > 0:
            width = self.width_px
        return alpha, width

    def values(self) -> dict:
        return {"opacity": self.opacity_pct, "width": self.width_px, "drawn": self.drawn}

    def set_values(self, opacity: int, width: float, drawn: int):
        """Show stored values (e.g. after undo); ignored while a change of the user's is about to be sent."""
        if self._timer.isActive():
            return
        self.opacity_pct, self.width_px = int(opacity), float(width)
        self.drawn = int(drawn) if int(drawn) > 0 else DEFAULT_DRAWN
        self._show()

    def show_auto(self, n_lines: int):
        """Automatic values for `n_lines` lines, shown where a value is automatic."""
        alpha, width = draw_style(n_lines)
        self._auto = (max(1, round(100 * alpha / 255)), width)
        self._show()

    def pending(self) -> bool:
        return self._timer.isActive()

    def reset(self):
        self.opacity_pct, self.width_px = 0, 0.0
        self._changed()

    # internals ----------------------------------------------------------------------------------------
    def _show(self):
        op = self.opacity_pct or self._auto[0]
        wd = self.width_px or self._auto[1]
        for slider, v in ((self.opacity_slider, op), (self.width_slider, round(wd / WIDTH_STEP))):
            slider.blockSignals(True)
            slider.setValue(int(v))
            slider.blockSignals(False)
        self.opacity_text.setText(f"{self.opacity_pct} %" if self.opacity_pct else f"Auto ({op} %)")
        self.width_text.setText(f"{self.width_px:.1f} px" if self.width_px else f"Auto ({wd:.1f} px)")
        i = self.drawn_box.findData(self.drawn)
        if i < 0:
            self.drawn_box.addItem(f"{self.drawn} lines", self.drawn)
            i = self.drawn_box.count() - 1
        self.drawn_box.blockSignals(True)
        self.drawn_box.setCurrentIndex(i)
        self.drawn_box.blockSignals(False)
        self.auto.setEnabled(bool(self.opacity_pct or self.width_px))

    def _opacity_moved(self, v: int):
        self.opacity_pct = int(v)
        self._changed()

    def _width_moved(self, v: int):
        self.width_px = round(v * WIDTH_STEP, 1)
        self._changed()

    def _drawn_changed(self, i: int):
        self.drawn = int(self.drawn_box.itemData(i))
        self._changed()

    def _changed(self):
        self._show()
        self._timer.start()
        self.previewed.emit()

    def _commit(self):
        self.committed.emit(self.values())

    def flush(self):
        """Send a waiting change now (e.g. when the window closes)."""
        if self._timer.isActive():
            self._timer.stop()
            self._commit()
