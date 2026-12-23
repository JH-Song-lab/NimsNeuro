"""Editor window of the "Measure" block (double-click the block, or "Edit…" on it).

  * Top: which waveform to look at — a channel and, for epochs, the average of one event label (or
    of every epoch). A signal input is shown as it is (time from the start of the data).
  * Plot: drag the shaded window (or its two edges = the cursors) over the waveform; Start / End
    boxes show and set the same numbers. The peak found in the window is marked.
  * Measurements: tick what goes into the table (peak amplitude with max / min / abs, peak latency,
    mean, area, RMS), choose the rows (each epoch, or each label's average) and whether bad channels
    are skipped.
  * Preview: the numbers for the waveform shown, updated while dragging.

Every change is stored in the block right away (Live mode recomputes downstream); dragging stores the
window when the drag ends.
"""
from __future__ import annotations

import dataclasses

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QTimer
from PySide6.QtWidgets import (QAbstractSpinBox, QCheckBox, QComboBox, QDoubleSpinBox, QHBoxLayout, QLabel,
                               QVBoxLayout, QWidget)

from nims.api import EpochedData, LazyArray, collect_warnings as collect, warn
from nims.api.gui import TIME_EVENT, TIME_RECORDING, ViewerWindow, link_time_axis, register_window
from nims.modlib.internal.widgets.trace_feed import TraceFeed
from nims.modules.processor.events.measure import (BLOCK_NAME, MEASURES, POLARITIES, ROWS, measure_waves,
                                                   window_index)


MAX_POINTS = 6000  # min/max pairs drawn for a long signal
BIG = 1e7
CHECK_LABELS = {"m_peak": "Peak amplitude", "m_latency": "Peak latency", "m_mean": "Mean", "m_area": "Area",
                "m_rms": "RMS"}
UNITS = {"peak": "", "peak_latency_s": " s", "mean": "", "area": " ·s", "rms": ""}


def _spin() -> QDoubleSpinBox:
    w = QDoubleSpinBox()
    w.setRange(-BIG, BIG)
    w.setDecimals(4)
    w.setSuffix(" s")
    w.setSingleStep(0.01)
    w.setKeyboardTracking(False)
    w.setButtonSymbols(QAbstractSpinBox.UpDownArrows)
    w.setMinimumWidth(110)
    return w


@register_window(BLOCK_NAME)
class MeasureWindow(ViewerWindow):
    shows_plot = True
    wants_inputs = True
    accepts_lazy = True    # a signal still in its file: the plot reads what is around the view, the preview its window
    wants_outputs = False  # the preview is computed here from the input

    def build(self, body: QWidget):
        self.input = None
        self.t = np.zeros(0)
        self.wave = np.zeros(0)
        self._syncing = True
        self.link_box.setVisible(False)
        self.resize(1050, 720)

        # what to look at
        self.channel_combo = QComboBox()
        self.channel_combo.currentIndexChanged.connect(lambda *_: self._draw_wave())
        self.label_combo = QComboBox()
        self.label_combo.currentIndexChanged.connect(lambda *_: self._draw_wave())
        self.label_title = QLabel("Average of")
        self.info = QLabel("no input yet")
        self.info.setStyleSheet("color:#607d8b;")
        top = QHBoxLayout()
        top.addWidget(QLabel("<b>Waveform:</b> channel"))
        top.addWidget(self.channel_combo)
        top.addWidget(self.label_title)
        top.addWidget(self.label_combo)
        top.addStretch()
        top.addWidget(self.info)

        # window
        self.start_spin, self.end_spin = _spin(), _spin()
        self.start_spin.valueChanged.connect(lambda v: self._typed("start"))
        self.end_spin.valueChanged.connect(lambda v: self._typed("end"))
        win_row = QHBoxLayout()
        win_row.addWidget(QLabel("<b>Window:</b> start"))
        win_row.addWidget(self.start_spin)
        win_row.addWidget(QLabel("end"))
        win_row.addWidget(self.end_spin)
        self.axis_note = QLabel()
        self.axis_note.setStyleSheet("color:#607d8b;")
        win_row.addWidget(self.axis_note)
        win_row.addStretch()

        # measurements
        self.checks: dict[str, QCheckBox] = {}
        m_row = QHBoxLayout()
        m_row.addWidget(QLabel("<b>Measure:</b>"))
        for key, _, _ in MEASURES:
            box = QCheckBox(CHECK_LABELS[key])
            box.toggled.connect(lambda on, k=key: self._option(**{k: bool(on)}))
            self.checks[key] = box
            m_row.addWidget(box)
            if key == "m_peak":
                self.polarity = QComboBox()
                self.polarity.addItems(POLARITIES)
                self.polarity.setToolTip("max = most positive, min = most negative, abs = largest in size")
                self.polarity.currentTextChanged.connect(lambda v: self._option(polarity=v))
                m_row.addWidget(self.polarity)
        m_row.addStretch()
        r_row = QHBoxLayout()
        r_row.addWidget(QLabel("<b>Rows:</b>"))
        self.rows_combo = QComboBox()
        self.rows_combo.addItems(ROWS)
        self.rows_combo.setToolTip("each epoch: one row per channel × epoch; label average: measure the "
                                   "average waveform of each event label")
        self.rows_combo.currentTextChanged.connect(lambda v: self._option(rows=v))
        r_row.addWidget(self.rows_combo)
        self.skip_bad = QCheckBox("Skip bad channels")
        self.skip_bad.toggled.connect(lambda on: self._option(skip_bad=bool(on)))
        r_row.addSpacing(20)
        r_row.addWidget(self.skip_bad)
        r_row.addStretch()

        # plot with the two cursors
        self.plot = pg.PlotWidget()
        self.plot.setMenuEnabled(False)
        self.plot.addLine(x=0, pen=pg.mkPen((120, 120, 120), style=pg.QtCore.Qt.DashLine))
        self.curve = pg.PlotCurveItem(pen=pg.mkPen((30, 136, 229), width=1.5))
        self.plot.addItem(self.curve)
        self.feed = TraceFeed(self.plot.plotItem.getViewBox())   # a signal still in its file: around the view
        self._file_row = None    # that signal's channel shown (its samples are read where needed)
        self._from_zero = None   # (input, the same signal with its time from 0: this plot's time axis)
        self.region = pg.LinearRegionItem(values=(0.0, 0.1), brush=pg.mkBrush(255, 167, 38, 50),
                                          pen=pg.mkPen((239, 108, 0), width=2),
                                          hoverBrush=pg.mkBrush(255, 167, 38, 90))
        self.region.setZValue(10)
        self.region.sigRegionChanged.connect(self._region_moving)
        self.region.sigRegionChangeFinished.connect(self._region_moved)
        self.plot.addItem(self.region)
        self.peak_mark = pg.ScatterPlotItem(size=11, brush=pg.mkBrush(229, 57, 53), pen=pg.mkPen("w"))
        self.peak_mark.setZValue(20)
        self.plot.addItem(self.peak_mark)

        self.preview = QLabel()
        self.preview.setWordWrap(True)
        self.preview.setStyleSheet("font-size:13px; padding:4px;")

        lay = QVBoxLayout(body)
        lay.setContentsMargins(8, 0, 8, 8)
        lay.addLayout(top)
        lay.addLayout(win_row)
        lay.addLayout(m_row)
        lay.addLayout(r_row)
        lay.addWidget(QLabel("<b>Drag the shaded window</b> (or its edges) over the waveform."))
        lay.addWidget(self.plot, 1)
        lay.addWidget(self.preview)
        self._syncing = False
        self.sync_from_params()

    # data -------------------------------------------------------------------------------
    @property
    def is_epochs(self) -> bool:
        return isinstance(self.input, EpochedData)

    def on_data(self, result: dict):
        inputs = result.get("inputs") or {}
        x = inputs.get("epochs") if inputs.get("epochs") is not None else inputs.get("signal")
        if x is not self.input:
            self.input = x
            self._fill_combos()
            if x is None:
                self.info.setText("connect epochs or a signal")
            elif self.is_epochs:
                self.info.setText(f"{x.n_epochs} epochs · {x.n_channels} channels · {x.fs:g} Hz")
            else:
                self.info.setText(f"signal: {x.duration:g} s · {x.n_channels} channels · {x.fs:g} Hz")
            self._draw_wave()
        self.sync_from_params()

    def _fill_combos(self):
        x = self.input
        for combo, items in ((self.channel_combo, [(x.channel_label(i), i) for i in range(x.n_channels)]
                              if x is not None else []),
                             (self.label_combo, [("every epoch", None)] + [(s or "(no label)", s) for s in
                                                                         dict.fromkeys(x.epoch_labels)]
                              if self.is_epochs else [])):
            keep = combo.currentData()
            combo.blockSignals(True)
            combo.clear()
            for text, data in items:
                combo.addItem(text, data)
            combo.setCurrentIndex(max(combo.findData(keep), 0) if items else -1)
            combo.blockSignals(False)
        for w in (self.label_combo, self.label_title, self.rows_combo):
            w.setVisible(self.is_epochs)
        self.axis_note.setText("s from the event onset" if self.is_epochs else "s from the start of the data")
        self.plot.setLabel("bottom", "Time from onset" if self.is_epochs else "Time from the start of the data",
                           units="s")

    def _draw_wave(self):
        x, row = self.input, self.channel_combo.currentData()
        self._file_row = None
        if x is None or row is None or self.is_epochs or not isinstance(x.data, LazyArray):
            self.feed.set_signal(None)
        if x is None or row is None:
            self.t, self.wave = np.zeros(0), np.zeros(0)
            self.curve.setData([], [])
            self._update_preview()
            return
        # Link time (window header): epochs in time from the onset, else from the start of the data (0 here)
        link_time_axis(self.plot, TIME_EVENT if self.is_epochs else TIME_RECORDING,
                       offset=0.0 if self.is_epochs else float(getattr(x, "t0", 0.0)))
        if self.is_epochs:
            label = self.label_combo.currentData() if self.label_combo.currentIndex() > 0 else None
            rows = [i for i, s in enumerate(x.epoch_labels) if label is None or s == label] \
                if len(x.epoch_labels) == x.n_epochs and label is not None else list(range(x.n_epochs))
            self.t = x.epoch_time()
            self.wave = np.asarray(x.data[rows, row, :], np.float64).mean(axis=0) if rows else np.zeros(len(self.t))
            self.curve.setData(self.t, self.wave)
        elif isinstance(x.data, LazyArray):
            # a signal still in its file: drawn around the view; the preview reads the window only
            if self._from_zero is None or self._from_zero[0] is not x:
                self._from_zero = (x, x.derive(x.data, t0=0.0))
            self.feed.set_signal(self._from_zero[1])
            self._file_row = row
            self.t, self.wave = self.feed.t, np.zeros(0)
            self.feed.show({row: self.curve})
        else:
            self.t = np.arange(x.n_samples) / x.fs
            self.wave = np.asarray(x.data[row], np.float64)
            step = max(1, len(self.wave) // MAX_POINTS)
            n = len(self.wave) // step * step
            if step > 1 and n:
                blocks = self.wave[:n].reshape(-1, step)
                self.curve.setData(np.repeat(self.t[:n:step], 2),
                                   np.column_stack([blocks.min(axis=1), blocks.max(axis=1)]).ravel())
            else:
                self.curve.setData(self.t, self.wave)
        if len(self.t):
            self.region.setBounds((float(self.t[0]), float(self.t[-1])))
            self.plot.setXRange(float(self.t[0]), float(self.t[-1]), padding=0.01)
        self.plot.enableAutoRange(axis="y")
        self._update_preview()

    # params <-> widgets --------------------------------------------------------------------
    def show_params(self):
        self.sync_from_params()

    def sync_from_params(self):
        p = self.params
        self._syncing = True
        try:
            self.start_spin.setValue(float(p.start))
            self.end_spin.setValue(float(p.end))
            for key, box in self.checks.items():
                box.setChecked(bool(getattr(p, key)))
            self.polarity.setCurrentText(p.polarity)
            self.rows_combo.setCurrentText(p.rows)
            self.skip_bad.setChecked(bool(p.skip_bad))
            self.region.blockSignals(True)
            self.region.setRegion((float(p.start), float(p.end)))
            self.region.blockSignals(False)
        finally:
            self._syncing = False
        self.polarity.setEnabled(bool(p.m_peak or p.m_latency))
        self._update_preview()

    def _option(self, **changes):
        if self._syncing:
            return
        if any(getattr(self.params, k) != v for k, v in changes.items()):
            self.set_params(**changes)
        self.sync_from_params()

    def set_window(self, start: float, end: float):
        """Store the measuring window (seconds; tests / scripts)."""
        a, b = sorted((float(start), float(end)))
        if b - a < 1e-9:
            b = a + (1.0 / self.input.fs if self.input is not None and self.input.fs else 0.001)
        self._option(start=round(a, 6), end=round(b, 6))

    def _typed(self, which: str):
        if self._syncing:
            return
        a, b = self.start_spin.value(), self.end_spin.value()
        if b <= a:  # keep the window valid while typing: push the other end
            step = 1.0 / self.input.fs if self.input is not None and self.input.fs else 0.001
            if which == "start":
                b = a + step
            else:
                a = b - step
        self.set_window(a, b)

    def _region_moving(self):
        """While dragging: numbers and preview follow (the block is updated when the drag ends)."""
        a, b = self.region.getRegion()
        self._syncing = True
        try:
            self.start_spin.setValue(a)
            self.end_spin.setValue(b)
        finally:
            self._syncing = False
        self._update_preview(a, b)

    def _region_moved(self):
        a, b = self.region.getRegion()
        QTimer.singleShot(0, lambda: self.set_window(a, b))

    # preview ----------------------------------------------------------------------------
    def _measure(self, p) -> dict:
        """measure_waves of the waveform shown for p's window: the whole waveform in memory; a signal still in its
        file: the window's samples only, with the same values, errors and clipping warning as in memory (the
        recording's span, not the part's)."""
        if self._file_row is None:
            return measure_waves(self.t, self.wave[None, :], p) if len(self.wave) else {}
        start, end = float(p.start), float(p.end)
        t0, t1 = self.feed.t_span()
        ends = np.array([t0, t1])
        if end <= start or end < t0 - 1e-12 or start > t1 + 1e-12:
            return measure_waves(ends, np.zeros((1, 2)), p)   # raises as it does in memory
        clipped = start < t0 - 1e-9 or end > t1 + 1e-9
        if clipped:
            window_index(ends, start, end)                    # the clipping warning
        t, wave = self.feed.part(self._file_row, max(start, t0), min(end, t1))
        with collect() as inner:                              # the part's own clipping warning: not shown
            found = measure_waves(t, wave[None, :], p)
        for msg in inner.messages:
            if not (clipped and "was clipped" in msg):
                warn(msg)
        return found

    def preview_values(self, start: float | None = None, end: float | None = None) -> dict[str, float]:
        """Measurements of the waveform shown, for the given window (default: the block's)."""
        p = self.params
        if start is not None:
            p = dataclasses.replace(p, start=float(start), end=float(end))
        return {k: float(v[0]) for k, v in self._measure(p).items()}

    def _update_preview(self, start: float | None = None, end: float | None = None):
        p = self.params
        if self.input is None:
            self.preview.setText("Connect epochs (Epochs block) or a signal to the block.")
            self.peak_mark.setData([], [])
            return
        if not any(getattr(p, k) for k, _, _ in MEASURES):
            self.preview.setText("<span style='color:#e65100'>Tick at least one measurement.</span>")
            self.peak_mark.setData([], [])
            return
        window = {} if start is None else {"start": float(start), "end": float(end)}
        try:
            with collect() as w:
                q = dataclasses.replace(p, m_peak=True, m_latency=True, **window)
                found = self._measure(q)
        except ValueError as e:
            self.preview.setText(f"<span style='color:#e65100'>{str(e).split(': ', 1)[-1]}</span>")
            self.peak_mark.setData([], [])
            return
        if not found:
            self.preview.setText("")
            self.peak_mark.setData([], [])
            return
        self.peak_mark.setData([float(found["peak_latency_s"][0])], [float(found["peak"][0])])
        vals = {col: float(found[col][0]) for key, col, _ in MEASURES if getattr(p, key)}
        names = {col: label for _, col, label in MEASURES}
        parts = [f"<b>{names[k]}{' (' + p.polarity + ')' if k == 'peak' else ''}</b> {v:.4g}{UNITS[k]}"
                 for k, v in vals.items()]
        shown = "average of every epoch" if self.is_epochs and self.label_combo.currentIndex() <= 0 else (
            f"average of “{self.label_combo.currentText()}”" if self.is_epochs else "the signal")
        note = f"  <span style='color:#e65100'>({w.messages[0].split(': ', 1)[-1]})</span>" if w.messages else ""
        self.preview.setText(f"Channel {self.channel_combo.currentText()}, {shown}:  " + "  ·  ".join(parts) + note)
