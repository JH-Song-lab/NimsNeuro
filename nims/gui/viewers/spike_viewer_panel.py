"""Spike Viewer part: compact detection panel mirroring the block parameters.

Legacy nSpikeDetectWidget: High / Low threshold check boxes + values (both ticked = Both mode),
merge window, pre / post interval, "Apply to all channels", Run Detection. Every edit emits
`changed(dict)` with the parameter changes; `load(params)` refreshes the widgets silently.
"""
from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDoubleSpinBox, QFrame, QGridLayout, QLabel, QPushButton,
                               QVBoxLayout)


def _spin(lo, hi, decimals=1, step=1.0):
    s = QDoubleSpinBox()
    s.setRange(lo, hi)
    s.setDecimals(decimals)
    s.setSingleStep(step)
    s.setKeyboardTracking(False)   # emit when editing is finished (or on arrow steps)
    s.setAlignment(Qt.AlignRight)
    return s


class DetectionPanel(QFrame):
    changed = Signal(dict)
    channelPicked = Signal(object)
    runPressed = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFrameShape(QFrame.StyledPanel)
        self._loading = False
        self._channel_ids: list = []

        self.channel_box = QComboBox()
        self.channel_box.currentIndexChanged.connect(self._channel_changed)
        self.high_on = QCheckBox("High threshold")
        self.low_on = QCheckBox("Low threshold")
        self.high = _spin(-1e6, 1e6)
        self.low = _spin(-1e6, 1e6)
        self.merge = _spin(0, 1000, 2, 0.5)
        self.pre = _spin(0, 1000, 2, 0.5)
        self.post = _spin(0, 1000, 2, 0.5)
        self.all_channels = QCheckBox("Apply to all channels")
        self.run = QPushButton("Run Detection")
        self.run.setToolTip("Recompute now (needed only when Live mode is off)")
        self.run.clicked.connect(self.runPressed)

        grid = QGridLayout()
        grid.setContentsMargins(0, 0, 0, 0)
        rows = [(QLabel("Channel"), self.channel_box, None),
                (self.high_on, self.high, "µV"), (self.low_on, self.low, "µV"),
                (QLabel("Merge window"), self.merge, "ms"), (QLabel("Pre interval"), self.pre, "ms"),
                (QLabel("Post interval"), self.post, "ms")]
        for r, (a, b, unit) in enumerate(rows):
            grid.addWidget(a, r, 0)
            grid.addWidget(b, r, 1)
            if unit:
                grid.addWidget(QLabel(unit), r, 2)
        title = QLabel("<b>Spike Detection</b>")
        lay = QVBoxLayout(self)
        lay.addWidget(title)
        lay.addLayout(grid)
        lay.addWidget(self.all_channels)
        lay.addWidget(self.run)
        lay.addStretch()

        self.high_on.toggled.connect(lambda on: self._mode_toggled(self.high_on, on))
        self.low_on.toggled.connect(lambda on: self._mode_toggled(self.low_on, on))
        self.high.valueChanged.connect(lambda v: self._emit(high=float(v)))
        self.low.valueChanged.connect(lambda v: self._emit(low=float(v)))
        self.merge.valueChanged.connect(lambda v: self._emit(merge_ms=float(v)))
        self.pre.valueChanged.connect(lambda v: self._emit(pre_ms=float(v)))
        self.post.valueChanged.connect(lambda v: self._emit(post_ms=float(v)))
        self.all_channels.toggled.connect(lambda on: self._emit(all_channels=bool(on)))

    # parameters -> widgets ------------------------------------------------------
    def load(self, p):
        self._loading = True
        try:
            self.high_on.setChecked(p.mode in ("High", "Both"))
            self.low_on.setChecked(p.mode in ("Low", "Both"))
            self.high.setValue(p.high)
            self.low.setValue(p.low)
            self.merge.setValue(p.merge_ms)
            self.merge.setEnabled(p.mode == "Both")
            self.pre.setValue(p.pre_ms)
            self.post.setValue(p.post_ms)
            self.all_channels.setChecked(p.all_channels)
        finally:
            self._loading = False

    def set_channels(self, ids: list, labels: list[str], current):
        if list(ids) != self._channel_ids:
            self._channel_ids = list(ids)
            self.channel_box.blockSignals(True)
            self.channel_box.clear()
            self.channel_box.addItems(labels)
            self.channel_box.blockSignals(False)
        self.show_channel(current)

    def show_channel(self, channel_id):
        if channel_id in self._channel_ids:
            self.channel_box.blockSignals(True)
            self.channel_box.setCurrentIndex(self._channel_ids.index(channel_id))
            self.channel_box.blockSignals(False)

    def show_threshold(self, which: str, value: float):
        """Live feedback while a threshold line is dragged (legacy *_positionChanged → lineEdit)."""
        box = self.high if which == "high" else self.low
        box.blockSignals(True)
        box.setValue(value)
        box.blockSignals(False)

    # widgets -> parameters ------------------------------------------------------
    def mode(self) -> str:
        h, l = self.high_on.isChecked(), self.low_on.isChecked()
        return "Both" if h and l else ("High" if h else "Low")

    def _mode_toggled(self, box, on):
        if self._loading:
            return
        if not self.high_on.isChecked() and not self.low_on.isChecked():
            # detection needs at least one threshold: keep this one ticked
            box.blockSignals(True)
            box.setChecked(True)
            box.blockSignals(False)
            return
        self.merge.setEnabled(self.mode() == "Both")
        self._emit(mode=self.mode())

    def _emit(self, **changes):
        if not self._loading:
            self.changed.emit(changes)

    def _channel_changed(self, i):
        if 0 <= i < len(self._channel_ids):
            self.channelPicked.emit(self._channel_ids[i])
