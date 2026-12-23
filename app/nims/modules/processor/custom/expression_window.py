"""Editor window of the "Expression" block (double-click the block, or "Edit…" on it).

    out = [ formula field                                        ]   ✓ / error in plain words
    [+] [−] [×] [÷] [^] [(] [)]   [x] [y] [t] [fs] [pi]   Channel [3 (CA1) ▾] [Insert]   Examples ▾
    [abs] [sqrt] [log] … [mean] [std] … [chmean] …          (tooltips say what each one does)
    preview: one channel of the input (grey) and of the result (blue)

Function buttons wrap the selected text (or put the cursor between the brackets). The formula is
checked as it is typed and written to the block when it is valid (Live mode then recomputes the result
shown in the preview); the block's own errors (unknown channel, y not connected, …) appear here too.
"""
from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QFont
from PySide6.QtWidgets import (QComboBox, QGridLayout, QHBoxLayout, QLabel, QLineEdit, QPushButton, QVBoxLayout,
                               QWidget)

from nims.api import SignalData
from nims.api.gui import ResultEditorWindow, link_time_axis, register_window
from nims.modules.processor.custom.expression import BLOCK_NAME, EXAMPLES, FUNCTIONS, FUNCTION_HELP, parse


OPERATORS = [("+", " + ", "add"), ("−", " - ", "subtract"), ("×", " * ", "multiply"), ("÷", " / ", "divide"),
             ("^", " ** ", "power, e.g. x ** 2"), ("(", "(", ""), (")", ")", "")]
NAMES = [("x", "the input signal (every channel)"), ("y", "the second signal (connect the y input)"),
         ("t", "time of each sample (s)"), ("fs", "sampling rate (Hz)"), ("pi", "3.14159…")]
PREVIEW_SECONDS = 10.0
PREVIEW_POINTS = 20000
OK_STYLE = "color:#2e7d32;"
ERR_STYLE = "color:#c62828;"


SAME_UNIT = "same as x"


@register_window(BLOCK_NAME)
class ExpressionWindow(ResultEditorWindow):
    shows_plot = True
    def build(self, body: QWidget):
        self.x: SignalData | None = None
        self.y: SignalData | None = None
        self.resize(1000, 640)
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.setInterval(300)
        self._timer.timeout.connect(self.commit)

        self.edit = QLineEdit(self.params.formula)
        font = QFont("Consolas")
        font.setStyleHint(QFont.Monospace)
        font.setPointSizeF(12)
        self.edit.setFont(font)
        self.edit.setPlaceholderText("e.g. x * 2   ·   abs(x)   ·   x - mean(x)   ·   x - y")
        self.edit.textEdited.connect(lambda *_: self._timer.start())
        self.edit.returnPressed.connect(self.commit)
        self.message = QLabel()
        self.message.setWordWrap(True)
        top = QHBoxLayout()
        out_label = QLabel("out =")
        out_label.setFont(font)
        top.addWidget(out_label)
        top.addWidget(self.edit, 1)
        top.addWidget(QLabel("Unit"))
        self.unit_combo = QComboBox()
        self.unit_combo.setEditable(True)            # a unit not in the list can be typed
        self.unit_combo.addItems([SAME_UNIT, "µV", "a.u.", "µV²", "rad", "%", "V"])
        self.unit_combo.setCurrentText(self.params.unit or SAME_UNIT)
        self.unit_combo.setToolTip("The unit of the result: the same as x, or another (e.g. µV² for x ** 2)")
        self.unit_combo.currentTextChanged.connect(self._unit_changed)
        top.addWidget(self.unit_combo)

        tools = QHBoxLayout()
        for text, insert, tip in OPERATORS:
            tools.addWidget(self._button(text, tip, lambda _=False, s=insert: self.insert(s)))
        tools.addSpacing(10)
        for name, tip in NAMES:
            tools.addWidget(self._button(name, tip, lambda _=False, s=name: self.insert(s)))
        tools.addSpacing(10)
        tools.addWidget(QLabel("Channel"))
        self.chan_combo = QComboBox()
        self.chan_combo.setMinimumWidth(110)
        self.chan_combo.setToolTip("Insert one channel of x, e.g. x - ch1 subtracts channel 1 from every channel")
        tools.addWidget(self.chan_combo)
        tools.addWidget(self._button("Insert", "Insert the chosen channel", self.insert_channel))
        tools.addStretch()
        self.examples = QComboBox()
        self.examples.addItem("Examples…", "")
        for formula, text in EXAMPLES:
            self.examples.addItem(f"{formula}    — {text}", formula)
        self.examples.activated.connect(self._example_chosen)
        tools.addWidget(self.examples)

        funcs = QGridLayout()
        funcs.setHorizontalSpacing(4)
        for i, name in enumerate(FUNCTIONS):
            funcs.addWidget(self._button(name, FUNCTION_HELP.get(name, ""),
                                         lambda _=False, n=name: self.insert_function(n)), i // 10, i % 10)

        self.preview_chan = QComboBox()
        self.preview_chan.currentIndexChanged.connect(lambda *_: self.draw())
        self.plot = pg.PlotWidget()
        self.plot.addLegend(offset=(10, 10))
        self.plot.setLabel("bottom", "Time", units="s")
        link_time_axis(self.plot)   # Link time (window header)
        self.plot.plotItem.setDownsampling(ds=True, auto=True, mode="peak")
        self.plot.plotItem.setClipToView(True)
        prev_head = QHBoxLayout()
        prev_head.addWidget(QLabel(f"<b>Preview</b> (first {PREVIEW_SECONDS:g} s) — channel"))
        prev_head.addWidget(self.preview_chan)
        prev_head.addStretch()

        lay = QVBoxLayout(body)
        lay.setContentsMargins(8, 4, 8, 8)
        lay.addLayout(top)
        lay.addWidget(self.message)
        lay.addLayout(tools)
        lay.addLayout(funcs)
        lay.addLayout(prev_head)
        lay.addWidget(self.plot, 1)
        self.validate()

    @staticmethod
    def _button(text, tip, fn) -> QPushButton:
        b = QPushButton(text)
        b.setToolTip(tip)
        b.setMinimumWidth(34)
        b.setFocusPolicy(Qt.NoFocus)  # keep the cursor in the formula field
        b.clicked.connect(fn)
        return b

    # editing -----------------------------------------------------------------------------
    def insert(self, text: str):
        self.edit.insert(text)
        self.edit.setFocus()
        self._timer.start()

    def insert_function(self, name: str):
        sel = self.edit.selectedText()
        if sel:
            self.edit.insert(f"{name}({sel})")
        else:
            self.edit.insert(f"{name}()")
            self.edit.cursorBackward(False)
        self.edit.setFocus()
        self._timer.start()

    def insert_channel(self):
        ref = self.chan_combo.currentData()
        if ref:
            self.insert(ref)

    def _example_chosen(self, i: int):
        formula = self.examples.itemData(i)
        self.examples.setCurrentIndex(0)
        if formula:
            self.set_formula(formula)

    def _unit_changed(self, text: str):
        unit = "" if text.strip() in ("", SAME_UNIT) else text.strip()
        if unit != self.params.unit:
            self.set_params(unit=unit)

    def set_formula(self, text: str):
        """Type a formula (tests / examples) and write it when it is valid."""
        self.edit.setText(text)
        self.commit()

    def validate(self) -> str:
        """Check the typed formula; returns the error ("" when it can be written)."""
        try:
            parse(self.edit.text())
        except ValueError as e:
            self._show(str(e), error=True)
            return str(e)
        self._show("✓ valid formula", error=False)
        return ""

    def commit(self):
        self._timer.stop()
        if self.validate():
            return
        text = " ".join(self.edit.text().split())
        if text != self.params.formula:
            self.set_params(formula=text)

    def typed_params(self):
        problem = self.validate()
        if problem:
            raise ValueError(problem)
        self.commit()
        return self.params

    def show_params(self):
        self._timer.stop()
        self.edit.setText(self.params.formula)
        self.unit_combo.blockSignals(True)
        self.unit_combo.setCurrentText(self.params.unit or SAME_UNIT)
        self.unit_combo.blockSignals(False)
        self.validate()

    def _show(self, text: str, error: bool):
        self.message.setStyleSheet(ERR_STYLE if error else OK_STYLE)
        self.message.setText(text)

    # data ------------------------------------------------------------------------------------
    def on_inputs(self, inputs: dict):
        x, self.y = inputs.get("x"), inputs.get("y")
        if x is not self.x:
            self.x = x
            self._fill_channels()
        if not self.edit.hasFocus() and " ".join(self.edit.text().split()) != self.params.formula:
            self.edit.setText(self.params.formula)  # changed elsewhere (undo, dialog)
        if self.x is None:
            self.status("connect a signal to the x input")

    def _fill_channels(self):
        keep = self.preview_chan.currentIndex()
        for combo in (self.chan_combo, self.preview_chan):
            combo.blockSignals(True)
            combo.clear()
        x = self.x
        if x is not None:
            for i, c in enumerate(x.channels):
                is_int = isinstance(c, (int, np.integer)) and not isinstance(c, bool)
                self.chan_combo.addItem(x.channel_label(i), f"ch{c}" if is_int else f"{{{c}}}")
                self.preview_chan.addItem(x.channel_label(i), i)
        self.preview_chan.setCurrentIndex(min(max(keep, 0), self.preview_chan.count() - 1))
        for combo in (self.chan_combo, self.preview_chan):
            combo.blockSignals(False)

    def on_outputs(self, outputs: dict):
        out = outputs.get("out")
        if isinstance(out, SignalData) and not self.validate():
            self._show(f"✓ out = {self.params.formula}   →   {out.n_channels} channels × {out.n_samples} "
                       f"samples", False)
        self.draw()

    def on_error(self, message: str):
        text = message.split(f"{BLOCK_NAME}: ", 1)[-1]
        self._show(text, error=True)
        self.draw()

    def draw(self):
        self.plot.clear()
        x, out = self.x, (self.last_outputs or {}).get("out")
        i = self.preview_chan.currentData()
        if x is None or i is None:
            return
        n = min(x.n_samples, int(PREVIEW_SECONDS * x.fs) if x.fs else x.n_samples)
        step = max(1, n // PREVIEW_POINTS)
        t = x.time()[:n:step]
        self.plot.plot(t, np.asarray(x.data[i, :n:step], float), pen=pg.mkPen("#9e9e9e", width=1), name="input x")
        if isinstance(out, SignalData) and i < out.n_channels and out.n_samples >= n:
            self.plot.plot(t, np.asarray(out.data[i, :n:step], float), pen=pg.mkPen("#1e88e5", width=1.5),
                           name="result")
