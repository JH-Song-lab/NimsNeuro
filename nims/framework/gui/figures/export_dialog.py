"""Quick figure export from block and view windows: tick the plots, type a name, Save.

    export_figure_dialog(window, preselect)   the dialog ("Export figure…" button, right-click on a plot)
    save_figure(window, path, target, ...)    the same without dialogs (scripts / tests)
    hook_plot_menus(window)                   right-click on any plot: "Export figure…" and "Figure editor (Pro)…"

Only graphs are exported, never buttons, tables or panels. Quick export saves the plots as shown
(PNG 1x / 2x / 4x or SVG) into the project's figures folder. Several ticked plots (e.g. every channel of a
probe map; All / None) go into one image laid out as on screen, or into one file per graph named
"<name> - <graph>". "Pro editor…" (one plot) opens the editor that redraws the plot from its data (size in
mm, dpi, fonts, colours: nims/framework/gui/figures/editor.py).
"""
from __future__ import annotations

import os

import pyqtgraph as pg
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QAbstractItemView, QCheckBox, QComboBox, QDialog, QDialogButtonBox, QFormLayout,
                               QHBoxLayout, QLabel, QListWidget, QListWidgetItem, QMessageBox, QPushButton, QVBoxLayout,
                               QWidget)

from nims.framework.graph.project import free_file_path

from .plots import find_plots, plot_label, plot_of, safe_name
from .quick import SCALES, export_plot, export_plots
from .target import FigureTarget

ONE_IMAGE, EACH_FILE = "one", "each"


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
        self.what = QListWidget()
        self.what.setSelectionMode(QAbstractItemView.NoSelection)
        self.what.setMaximumHeight(170 if len(self.plots) > 1 else 40)
        chosen = preselect if any(it is preselect for _, it in self.plots) else (self.plots[0][1] if self.plots else None)
        for label, item in self.plots:
            row = QListWidgetItem(label)
            row.setData(Qt.UserRole, item)
            row.setFlags(Qt.ItemIsEnabled | Qt.ItemIsUserCheckable)
            row.setCheckState(Qt.Checked if item is chosen else Qt.Unchecked)
            self.what.addItem(row)
        all_b, none_b = QPushButton("All"), QPushButton("None")
        all_b.setToolTip("Tick every graph of the window (e.g. every channel of a probe map)")
        all_b.clicked.connect(lambda: self.check_all(True))
        none_b.clicked.connect(lambda: self.check_all(False))
        self.count = QLabel()
        self.count.setStyleSheet("color:#607d8b;")
        pick_row = QHBoxLayout()
        pick_row.setContentsMargins(0, 0, 0, 0)
        pick_row.addWidget(self.count, 1)
        pick_row.addWidget(all_b)
        pick_row.addWidget(none_b)
        graphs = QVBoxLayout()
        graphs.setContentsMargins(0, 0, 0, 0)
        graphs.addWidget(self.what)
        if len(self.plots) > 1:
            graphs.addLayout(pick_row)
        self.layout_box = QComboBox()
        self.layout_box.addItem("One image, laid out as on screen", ONE_IMAGE)
        self.layout_box.addItem("One file per graph (<name> - <graph>)", EACH_FILE)
        self.layout_box.setToolTip("How several ticked graphs are saved")
        self.files_note = QLabel()
        self.files_note.setWordWrap(True)
        self.files_note.setStyleSheet("color:#607d8b;")
        self.fmt = QComboBox()
        self.fmt.addItem("PNG image", "png")
        self.fmt.addItem("SVG (vector)", "svg")
        self.scale = QComboBox()
        for s in SCALES:
            self.scale.addItem(f"{s}×" + ("  (screen size)" if s == 1 else ""), s)
        self.scale.setCurrentIndex(1)
        self.white = QCheckBox("White background")
        self.white.setChecked(True)
        form.addRow("Graphs", graphs)
        form.addRow("Save as", self.layout_box)
        self.target = FigureTarget(self._default_name(), self, form)
        form.addRow("", self.files_note)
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
        pro.setToolTip("Redraw one graph from its data (journal size, fonts, colours)")
        pro.clicked.connect(self._pro)
        self.pro_button = pro
        buttons.accepted.connect(self._save)
        buttons.rejected.connect(self.reject)
        form.addRow(buttons)
        self.what.itemChanged.connect(self._plot_changed)
        self.layout_box.currentIndexChanged.connect(self._sync)
        self.fmt.currentIndexChanged.connect(self._sync)
        self.target.changed.connect(self._sync)
        self.written: str | None = None
        self.written_all: list[str] = []
        self._auto_name = self.target.name.text()
        self._sync()
        if not self.plots:
            self.save_button.setEnabled(False)
            pro.setEnabled(False)
            self.layout_box.setEnabled(False)
            hint.setText("This window has no graph to export.")

    # graphs -------------------------------------------------------------------------------------
    def _rows(self) -> list[QListWidgetItem]:
        return [self.what.item(i) for i in range(self.what.count())]

    def checked(self) -> list[tuple[str, pg.PlotItem]]:
        """The ticked graphs as (label, PlotItem), in the window's order."""
        return [(r.text(), r.data(Qt.UserRole)) for r in self._rows() if r.checkState() == Qt.Checked]

    def check(self, items):
        """Tick exactly these PlotItems."""
        self.what.blockSignals(True)
        for r in self._rows():
            r.setCheckState(Qt.Checked if any(r.data(Qt.UserRole) is it for it in items) else Qt.Unchecked)
        self.what.blockSignals(False)
        self._plot_changed()

    def check_all(self, on: bool):
        self.check([it for _, it in self.plots] if on else [])

    def plot(self) -> pg.PlotItem | None:
        """The (first) ticked graph."""
        chosen = self.checked()
        return chosen[0][1] if chosen else None

    def _default_name(self) -> str:
        chosen = self.checked()
        return default_name(self.window_widget, chosen[0][0] if len(chosen) == 1 else "")

    def _plot_changed(self, *_):
        if self.target.name.text() == self._auto_name:   # the user did not type a name: follow the plots
            self._auto_name = self._default_name()
            self.target.name.setText(self._auto_name)
        self._sync()

    def _each(self) -> bool:
        return len(self.checked()) > 1 and self.layout_box.currentData() == EACH_FILE

    def _sync(self):
        if not hasattr(self, "pro_button"):     # still building the dialog
            return
        if self.target.ext != self.fmt.currentData():
            self.target.set_ext(self.fmt.currentData())
        n = len(self.checked())
        self.count.setText(f"{n} of {len(self.plots)} graphs ticked")
        self.layout_box.setEnabled(n > 1)
        name = self.target.name.text().strip()
        self.files_note.setText(f"Saves {n} files: “{name} - <graph>.{self.target.ext}” (numbered when taken)"
                                if self._each() else "")
        self.files_note.setVisible(self._each())
        self.scale.setEnabled(self.fmt.currentData() == "png")
        self.save_button.setEnabled(n > 0 and not self.target.problem())
        self.pro_button.setEnabled(n == 1)

    def _save(self):
        chosen = self.checked()
        path = self.target.resolve() if chosen else None
        if not path:
            return
        scale, white = self.scale.currentData(), self.white.isChecked()
        try:
            if self._each():
                folder, name = os.path.dirname(path), self.target.name.text().strip()
                self.written_all = [export_plot(item, free_file_path(os.path.join(
                    folder, f"{safe_name(f'{name} - {label}')}.{self.target.ext}")), scale, white)
                    for label, item in chosen]
            else:
                self.written_all = [export_plots([item for _, item in chosen], path, scale, white)]
        except Exception as e:
            QMessageBox.warning(self, "Export figure", f"Could not export the figure:\n{type(e).__name__}: {e}")
            return
        self.written = self.written_all[0]
        self.accept()

    def _pro(self):
        self.pro = True
        self.accept()


def export_figure_dialog(window: QWidget, preselect=None) -> str | None:
    """Ask which plots and the name, then save; returns the (first) written path (None if cancelled or Pro editor)."""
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
