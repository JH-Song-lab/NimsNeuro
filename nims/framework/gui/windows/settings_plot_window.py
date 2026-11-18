"""Base of block windows that show a block's settings next to a picture of its result (PSTH, Coherence,
Cross-correlation, Firing Rate, ISI Histogram, Correlogram, Spike-triggered average): the "Settings form" on
the left — as wide as its widest row (up to FORM_SHARE of the window), so nothing is cut off — plots on
the right.

The settings part is the Settings form itself (nims/framework/gui/windows/settings_form_window.py: every setting,
lists filled from the block's inputs, each change written to the block at once). The block outputs one
table and attaches what the plots need to it (nims/framework/core/block_plot.py); whenever the block has
computed (Live mode: after every change of a setting) the plots are redrawn from that attachment, so the
window never computes anything itself. Choices above the plots (which unit / pair, what to show) only
change the drawing, are kept while the results change, and are not saved with the block.
"Export figure…" in the header saves the plots (as shown, or with the Pro editor).

    @register_window("My block")
    class MyWindow(SettingsPlotWindow):
        def build_plot(self, panel: QWidget): ...   # create the plot widgets once
        def draw(self, view): ...                   # view = what the block attached (None: no result)
"""
from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QComboBox, QHBoxLayout, QLabel, QScrollArea, QSplitter, QVBoxLayout, QWidget

from nims.framework.core.block_plot import plot_of

from nims.framework.gui.windows.settings_form_window import SettingsFormWindow

FORM_WIDTH = 450
FORM_SHARE = 0.45      # at most this part of the window for the settings


def keep_choice(combo: QComboBox, items: list[str], fallback: int = 0):
    """Fill a combo box with `items`, keeping the current text when it is still there (no signals)."""
    keep = combo.currentText()
    combo.blockSignals(True)
    if [combo.itemText(i) for i in range(combo.count())] != list(items):
        combo.clear()
        combo.addItems(list(items))
    i = combo.findText(keep)
    combo.setCurrentIndex(i if i >= 0 else (min(fallback, combo.count() - 1) if combo.count() else -1))
    combo.blockSignals(False)


def form_width(form: QWidget) -> int:
    """Width the settings form needs without a horizontal scroll bar (its scrolled content + the bar)."""
    areas = form.findChildren(QScrollArea)
    if not areas:
        return form.sizeHint().width()
    area = areas[0]
    inner = area.widget().sizeHint().width() if area.widget() is not None else 0
    return inner + area.verticalScrollBar().sizeHint().width() + 2 * area.frameWidth() + 16


def controls_row(*widgets) -> QHBoxLayout:
    """A row of controls above the plots; text items become labels."""
    lay = QHBoxLayout()
    lay.setContentsMargins(4, 2, 4, 2)
    for w in widgets:
        lay.addWidget(QLabel(w) if isinstance(w, str) else w)
    lay.addStretch()
    return lay


class SettingsPlotWindow(SettingsFormWindow):
    shows_plot = True
    size = (1200, 720)

    def build(self, body: QWidget):
        self.view = None
        self.draws = 0              # number of redraws (tests)
        self.info = QLabel("waiting for the result…")
        self.info.setStyleSheet("color:#607d8b;")
        form = QWidget()
        super().build(form)         # the Settings form, into the left part
        self.export_button.setVisible(True)
        panel = QWidget()
        self.build_plot(panel)
        split = QSplitter(Qt.Horizontal)
        split.addWidget(form)
        split.addWidget(panel)
        split.setStretchFactor(0, 0)
        split.setStretchFactor(1, 1)
        width = min(max(FORM_WIDTH, form_width(form)), int(FORM_SHARE * self.size[0]))   # the plot keeps most of it
        split.setSizes([width, self.size[0] - width])
        lay = QVBoxLayout(body)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(split)
        self.redraw()

    # to override ------------------------------------------------------------------------------
    def build_plot(self, panel: QWidget):
        pass

    def draw(self, view):
        pass

    # results ----------------------------------------------------------------------------------
    def on_outputs(self, outputs: dict):
        super().on_outputs(outputs)
        self.view = plot_of(outputs.get("table"))
        self.redraw()

    def on_error(self, message: str):
        super().on_error(message)
        self.view = None
        self.redraw()
        self.info.setText(f"no result: {message}")

    def redraw(self):
        """Draw the last result again (after a display choice changed)."""
        self.draws += 1
        self.draw(self.view)
