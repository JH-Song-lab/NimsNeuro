"""Spike Detection part: threshold panel for the current channel.

Legacy nSpikeDetectWidget: High / Low threshold check boxes + values (both ticked = Both mode),
merge window, pre / post interval, Run Detection. Added per channel:

    [ ] Own threshold for this channel   off: the values edit the threshold for all channels
                                         on:  they edit this channel only
    Unit  µV / MAD                       MAD: the values are multiples of the channel's noise σ
    Use for all channels                 this channel's threshold becomes everyone's (own ones cleared)
    Revert to saved                      back to the spikes of the connected sorting file

Threshold edits emit `detectionEdited(dict)` with method / mode / high / low in the units shown (the
window decides whether they go to the channel or to all channels); other edits emit `changed(dict)`
with parameter changes. `load(...)` refreshes the widgets silently.
"""
from __future__ import annotations

import math

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDoubleSpinBox, QFrame, QGridLayout, QHBoxLayout, QLabel,
                               QPushButton, QVBoxLayout)

from nims.modlib.internal.spike.detect import ALIGNS, AS_DETECTED
from nims.modlib.internal.spike.spike_settings import ALL, FROM_FILE, MAD, METHODS, UV, default_detection, editable

UNIT_TEXT = {UV: "µV", MAD: "× σ"}
METHOD_TEXT = {UV: "µV (fixed)", MAD: "MAD (× noise σ)"}
SOURCE_TEXT = {ALL: "Uses the threshold for all channels.", "own": "Own threshold (this channel only).",
               FROM_FILE: "As saved in the sorting file (not recomputed)."}


def _spin(lo, hi, decimals=1, step=1.0):
    s = QDoubleSpinBox()
    s.setRange(lo, hi)
    s.setDecimals(decimals)
    s.setSingleStep(step)
    s.setKeyboardTracking(False)   # emit when editing is finished (or on arrow steps)
    s.setAlignment(Qt.AlignRight)
    return s


class DetectionPanel(QFrame):
    changed = Signal(dict)            # parameter changes (merge / pre / post)
    detectionEdited = Signal(dict)    # threshold changes of the shown setting (method, mode, high, low)
    ownToggled = Signal(bool)
    applyAllRequested = Signal()
    revertRequested = Signal()
    channelPicked = Signal(object)
    runPressed = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFrameShape(QFrame.StyledPanel)
        self._loading = False
        self._channel_ids: list = []
        self._method = UV
        self.sigma = math.nan

        self.channel_box = QComboBox()
        self.channel_box.currentIndexChanged.connect(self._channel_changed)
        self.own = QCheckBox("Own threshold for this channel")
        self.own.setToolTip("Off: the values below set the threshold of every channel without its own.\n"
                            "On: they set this channel's threshold only.")
        self.source = QLabel("")
        self.source.setWordWrap(True)
        self.source.setStyleSheet("color:#607d8b;")
        self.method = QComboBox()
        for m in METHODS:
            self.method.addItem(METHOD_TEXT[m], m)
        self.method.setToolTip("µV: a fixed value.\nMAD: a multiple of the channel's noise level "
                               "σ = median(|x|) / 0.6745,\nso each channel gets a threshold that fits its noise.")
        self.high_on = QCheckBox("High threshold")
        self.low_on = QCheckBox("Low threshold")
        self.high = _spin(-1e6, 1e6)
        self.low = _spin(-1e6, 1e6)
        self.high_unit, self.low_unit = QLabel("µV"), QLabel("µV")
        self.noise = QLabel("")
        self.noise.setStyleSheet("color:#607d8b;")
        self.apply_all = QPushButton("Use for all channels")
        self.apply_all.setToolTip("Every channel uses this channel's threshold (own thresholds are cleared)")
        self.apply_all.clicked.connect(self.applyAllRequested)
        self.revert = QPushButton("Revert to saved")
        self.revert.setToolTip("Show this channel's spikes and clusters from the sorting file again")
        self.revert.clicked.connect(self.revertRequested)
        self.merge = _spin(0, 1000, 2, 0.5)
        self.pre = _spin(0, 1000, 2, 0.5)
        self.post = _spin(0, 1000, 2, 0.5)
        self.align = QComboBox()
        self.align.addItems(ALIGNS)
        self.align.setToolTip("With both thresholds some spikes are marked on their trough, others on their peak.\n"
                              "Negative / Positive peak puts every spike on that phase (searched within ± the\n"
                              "time next to it), so the averages and the clustering line them up.")
        self.align_ms = _spin(0.05, 10, 2, 0.1)
        self.run = QPushButton("Run Detection")
        self.run.setToolTip("Recompute now (needed only when Live mode is off)")
        self.run.clicked.connect(self.runPressed)

        grid = QGridLayout()
        grid.setContentsMargins(0, 0, 0, 0)
        rows = [(QLabel("Unit"), self.method, None),
                (self.high_on, self.high, self.high_unit), (self.low_on, self.low, self.low_unit)]
        for r, (a, b, unit) in enumerate(rows):
            grid.addWidget(a, r, 0)
            grid.addWidget(b, r, 1)
            if unit:
                grid.addWidget(unit, r, 2)
        common = QGridLayout()
        common.setContentsMargins(0, 0, 0, 0)
        for r, (text, box) in enumerate([("Merge window", self.merge), ("Pre interval", self.pre),
                                         ("Post interval", self.post)]):
            common.addWidget(QLabel(text), r, 0)
            common.addWidget(box, r, 1)
            common.addWidget(QLabel("ms"), r, 2)
        common.addWidget(QLabel("Align on"), 3, 0)
        common.addWidget(self.align, 3, 1, 1, 2)
        common.addWidget(QLabel("within ±"), 4, 0)
        common.addWidget(self.align_ms, 4, 1)
        common.addWidget(QLabel("ms"), 4, 2)
        buttons = QVBoxLayout()
        buttons.setSpacing(2)
        buttons.addWidget(self.apply_all)
        buttons.addWidget(self.revert)
        chan = QHBoxLayout()
        chan.addWidget(QLabel("Channel"))
        chan.addWidget(self.channel_box, 1)

        lay = QVBoxLayout(self)
        lay.addWidget(QLabel("<b>Spike Detection</b>"))
        lay.addLayout(chan)
        lay.addWidget(self.own)
        lay.addWidget(self.source)
        lay.addLayout(grid)
        lay.addWidget(self.noise)
        lay.addLayout(buttons)
        line = QFrame()
        line.setFrameShape(QFrame.HLine)
        line.setStyleSheet("color:#cfd8dc;")
        lay.addWidget(line)
        lay.addWidget(QLabel("All channels"))
        lay.addLayout(common)
        lay.addWidget(self.run)
        lay.addStretch()
        self._threshold_widgets = [self.own, self.method, self.high_on, self.low_on, self.high, self.low,
                                   self.apply_all]

        self.own.toggled.connect(lambda on: None if self._loading else self.ownToggled.emit(bool(on)))
        self.method.currentIndexChanged.connect(lambda _: self._emit_detection(method=self.method.currentData()))
        self.high_on.toggled.connect(lambda on: self._mode_toggled(self.high_on, on))
        self.low_on.toggled.connect(lambda on: self._mode_toggled(self.low_on, on))
        self.high.valueChanged.connect(lambda v: self._emit_detection(high=float(v)))
        self.low.valueChanged.connect(lambda v: self._emit_detection(low=float(v)))
        self.merge.valueChanged.connect(lambda v: self._emit(merge_ms=float(v)))
        self.pre.valueChanged.connect(lambda v: self._emit(pre_ms=float(v)))
        self.post.valueChanged.connect(lambda v: self._emit(post_ms=float(v)))
        self.align.currentTextChanged.connect(lambda t: self._emit(align=t))
        self.align_ms.valueChanged.connect(lambda v: self._emit(align_ms=float(v)))

    # parameters -> widgets ------------------------------------------------------
    def load(self, p, setting: dict | None = None, sigma: float | None = None, can_revert: bool = False,
             can_edit: bool = True):
        """Show the block parameters; `setting` = channel_detection(p, shown channel) (None: all channels)."""
        if setting is None:
            setting = dict(default_detection(p), source=ALL)
        e = editable(setting)
        self._method = e["method"]
        self.sigma = math.nan if sigma is None else float(sigma)
        self._loading = True
        try:
            self.own.setChecked(setting["source"] != ALL)
            self.source.setText(SOURCE_TEXT.get(setting["source"], ""))
            self.method.setCurrentIndex(max(0, METHODS.index(e["method"])))
            self.high_on.setChecked(e["mode"] in ("High", "Both"))
            self.low_on.setChecked(e["mode"] in ("Low", "Both"))
            mad = e["method"] == MAD
            for box in (self.high, self.low):
                box.setDecimals(2 if mad else 1)
                box.setSingleStep(0.5 if mad else 1.0)
            high, low = (e["high_sd"], e["low_sd"]) if mad else (e["high"], e["low"])
            self.high.setValue(float(high))
            self.low.setValue(float(low))
            for lab in (self.high_unit, self.low_unit):
                lab.setText(UNIT_TEXT[e["method"]])
            self.noise.setText(self._noise_text(e))
            self.noise.setVisible(mad)
            self.revert.setVisible(can_revert)
            self.merge.setValue(p.merge_ms)
            self.pre.setValue(p.pre_ms)
            self.post.setValue(p.post_ms)
            self.align.setCurrentText(p.align)
            self.align_ms.setValue(p.align_ms)
            # without a recording only the saved sorting can be shown: nothing to edit
            for w in self._threshold_widgets + [self.merge, self.pre, self.post, self.align, self.align_ms]:
                w.setEnabled(can_edit)
            self.align_ms.setEnabled(can_edit and p.align != AS_DETECTED)
            if can_edit:
                self.high.setEnabled(e["mode"] != "Low")
                self.low.setEnabled(e["mode"] != "High")
                self.merge.setEnabled(e["mode"] == "Both")
                self.apply_all.setEnabled(setting["source"] != ALL)
        finally:
            self._loading = False

    def _noise_text(self, e: dict) -> str:
        s = self.sigma
        if not math.isfinite(s):
            return "Noise σ: computing…"
        parts = []
        if e["mode"] != "Low":
            parts.append(f"{e['high_sd'] * s:+.1f}")
        if e["mode"] != "High":
            parts.append(f"{e['low_sd'] * s:+.1f}")
        return f"Noise σ = {s:.2f} µV  →  {' / '.join(parts)} µV"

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

    def show_threshold(self, which: str, value_uv: float):
        """Live feedback while a threshold line is dragged (legacy *_positionChanged → lineEdit)."""
        if self._method == MAD:
            if not (math.isfinite(self.sigma) and self.sigma > 0):
                return
            value_uv = value_uv / self.sigma
        box = self.high if which == "high" else self.low
        box.blockSignals(True)
        box.setValue(value_uv)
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
        self._emit_detection(mode=self.mode())

    def _emit_detection(self, **changes):
        if not self._loading:
            self.detectionEdited.emit(changes)

    def _emit(self, **changes):
        if not self._loading:
            self.changed.emit(changes)

    def _channel_changed(self, i):
        if 0 <= i < len(self._channel_ids):
            self.channelPicked.emit(self._channel_ids[i])
