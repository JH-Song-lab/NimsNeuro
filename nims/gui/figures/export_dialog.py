"""Quick figure export from viewer / scope windows: pick a plot, type a name, Save.

    export_figure_dialog(window, preselect)   the dialog ("Export figure…" button, right-click on a plot)
    save_figure(window, path, target, ...)    the same without dialogs (scripts / tests)
    hook_plot_menus(window)                   right-click on any plot: "Export figure…" and "Figure editor (Pro)…"

Only graphs are exported, never buttons, tables or panels. Quick export saves the plot as shown
(PNG 1x / 2x / 4x or SVG) into the project's figures folder; "Pro editor…" opens the editor that
redraws the plot from its data (size in mm, dpi, fonts, colours: nims/gui/figures/editor.py).
"""
from __future__ import annotations

import pyqtgraph as pg
from PySide6.QtWidgets import QCheckBox, QComboBox, QDialog, QDialogButtonBox, QFormLayout, QLabel, QMessageBox, QWidget

from .plots import find_plots, plot_label, plot_of, safe_name
from .quick import SCALES, export_plot
from .target import FigureTarget


def save_figure(window: QWidget, path: str, target=0, scale: float = 1.0, white: bool = True) -> str:
    """Save one plot of `window` as shown. target: a PlotItem or its index in find_plots()."""
    if not isinstance(target, pg.PlotItem):
        plots = find_plots(window)
        if not plots:
            raise ValueError("This window has no plot to export.")
        target = plots[int(target or 0)][1]
    return export_plot(target, path, scale, white)


def default_name(window: QWidget, label: str) -> str:
    title = window.windowTitle() or "figure"
    return safe_name(f"{title} - {label}" if label and not label.startswith("Plot ") else title)


class FigureExportDialog(QDialog):
    def __init__(self, window: QWidget, preselect=None, parent=None):
        super().__init__(parent or window)
        self.setWindowTitle("Export figure")
        self.setMinimumWidth(560)
        self.window_widget = window
        self.plots = find_plots(window)
        self.pro = False
        form = QFormLayout(self)
        self.what = QComboBox()
        for label, item in self.plots:
            self.what.addItem(label, item)
        if preselect is not None:
            i = self.what.findData(preselect)
            if i >= 0:
                self.what.setCurrentIndex(i)
        self.fmt = QComboBox()
        self.fmt.addItem("PNG image", "png")
        self.fmt.addItem("SVG (vector)", "svg")
        self.scale = QComboBox()
        for s in SCALES:
            self.scale.addItem(f"{s}×" + ("  (screen size)" if s == 1 else ""), s)
        self.scale.setCurrentIndex(1)
        self.white = QCheckBox("White background")
        self.white.setChecked(True)
        form.addRow("Graph", self.what)
        self.target = FigureTarget(default_name(window, self.what.currentText()), self, form)
        form.addRow("Format", self.fmt)
        form.addRow("Resolution", self.scale)
        form.addRow("", self.white)
        hint = QLabel("Saved as shown on screen. For journal sizes, fonts and colours use Pro editor…")
        hint.setStyleSheet("color:#78909c;")
        hint.setWordWrap(True)
        form.addRow(hint)
        buttons = QDialogButtonBox(QDialogButtonBox.Save | QDialogButtonBox.Cancel)
        self.save_button = buttons.button(QDialogButtonBox.Save)
        pro = buttons.addButton("Pro editor…", QDialogButtonBox.ActionRole)
        pro.clicked.connect(self._pro)
        buttons.accepted.connect(self._save)
        buttons.rejected.connect(self.reject)
        form.addRow(buttons)
        self.what.currentIndexChanged.connect(self._plot_changed)
        self.fmt.currentIndexChanged.connect(self._sync)
        self.target.changed.connect(self._sync)
        self.written: str | None = None
        self._auto_name = self.target.name.text()
        self._sync()
        if not self.plots:
            self.save_button.setEnabled(False)
            pro.setEnabled(False)
            hint.setText("This window has no graph to export.")

    def _plot_changed(self):
        if self.target.name.text() == self._auto_name:   # the user did not type a name: follow the plot
            self._auto_name = default_name(self.window_widget, self.what.currentText())
            self.target.name.setText(self._auto_name)

    def _sync(self):
        if self.target.ext != self.fmt.currentData():
            self.target.set_ext(self.fmt.currentData())
        self.scale.setEnabled(self.fmt.currentData() == "png")
        self.save_button.setEnabled(bool(self.plots) and not self.target.problem())

    def plot(self) -> pg.PlotItem | None:
        return self.what.currentData()

    def _save(self):
        path = self.target.resolve()
        if not path:
            return
        try:
            self.written = export_plot(self.plot(), path, self.scale.currentData(), self.white.isChecked())
        except Exception as e:
            QMessageBox.warning(self, "Export figure", f"Could not export the figure:\n{type(e).__name__}: {e}")
            return
        self.accept()

    def _pro(self):
        self.pro = True
        self.accept()


def export_figure_dialog(window: QWidget, preselect=None) -> str | None:
    """Ask which plot and the name, then save; returns the written path (None if cancelled or Pro editor)."""
    dlg = FigureExportDialog(window, preselect)
    if not dlg.exec():
        return None
    if dlg.pro:
        open_editor(window, dlg.plot(), dlg.target.name.text().strip(), dlg.target.category_name())
        return None
    return dlg.written


def open_editor(window: QWidget, item: pg.PlotItem | None, name: str = "", category: str = ""):
    if item is None:
        return None
    from .editor import FigureEditor
    plots = find_plots(window)
    label = next((lab for lab, it in plots if it is item), plot_label(item, 1))
    ed = FigureEditor(item, name or default_name(window, label), category, window)
    ed.show()
    return ed


def hook_plot_menus(window: QWidget):
    """Right-click on any plot of `window`: "Export figure…" (quick) and "Figure editor (Pro)…"."""
    for view in window.findChildren(pg.GraphicsView):
        scene = view.scene()
        if scene is None or getattr(scene, "_nims_export", False) or not getattr(scene, "contextMenu", None):
            continue
        action = scene.contextMenu[0]
        try:
            action.triggered.disconnect()
        except (RuntimeError, TypeError):
            pass
        action.setText("Export figure…")
        action.triggered.connect(
            lambda *_, s=scene: export_figure_dialog(window, plot_of(getattr(s, "contextMenuItem", None))))
        pro = pg.QtGui.QAction("Figure editor (Pro)…", scene)
        pro.triggered.connect(lambda *_, s=scene: open_editor(window, plot_of(getattr(s, "contextMenuItem", None))))
        scene.contextMenu.append(pro)
        scene._nims_export = True
