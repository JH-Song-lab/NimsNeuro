"""Export figures from viewer and scope windows: PNG (1x / 2x / 4x resolution) or SVG.

    export_figure_dialog(window)      # "Export figure…": pick a plot (or the whole window), format, size
    save_figure(window, path, ...)    # the same without dialogs (scripts / tests)
    hook_plot_menus(window)           # pyqtgraph's right-click "Export..." opens the same dialog

One plot is exported with pyqtgraph's exporters (SVG keeps lines as vectors); the whole window is a
picture of the window (PNG only), so every plot, label and table in it is included.
"""
from __future__ import annotations

import os
import re

import pyqtgraph as pg
import pyqtgraph.exporters  # noqa: F401  (registers pg.exporters)
from PySide6.QtCore import QRectF, Qt
from PySide6.QtGui import QColor, QPainter, QPixmap
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDialog, QDialogButtonBox, QFileDialog, QFormLayout, QLabel,
                               QMessageBox, QWidget)

SCALES = (1, 2, 4)
WINDOW = "window"
_last_dir = {"path": ""}


# finding plots ------------------------------------------------------------------------------------
def _plain(text: str) -> str:
    return re.sub(r"<[^>]+>", "", text or "").replace("&nbsp;", " ").strip()


def plot_label(item: pg.PlotItem, index: int) -> str:
    title = _plain(getattr(item.titleLabel, "text", "")) if item.titleLabel.isVisible() else ""
    if title:
        return title
    axes = []
    for side in ("left", "bottom"):
        ax = item.getAxis(side)
        if ax is not None and ax.isVisible() and _plain(ax.labelText):
            axes.append(_plain(ax.labelText))
    return " vs ".join(axes) if axes else f"Plot {index}"


def find_plots(root: QWidget) -> list[tuple[str, pg.PlotItem]]:
    """Visible pyqtgraph plots inside `root` as (label, PlotItem), in creation order."""
    out = []
    for view in root.findChildren(pg.GraphicsView):
        if not (view.isVisibleTo(root) or view.isVisible()) or view.scene() is None:
            continue
        for item in view.scene().items():
            if isinstance(item, pg.PlotItem) and item.isVisible():
                out.append(item)
    seen, plots = set(), []
    for item in out:
        if id(item) not in seen:
            seen.add(id(item))
            plots.append(item)
    labels, result = {}, []
    for i, item in enumerate(plots, 1):
        label = plot_label(item, i)
        labels[label] = labels.get(label, 0) + 1
        result.append((label if labels[label] == 1 else f"{label} ({labels[label]})", item))
    return result


# saving -------------------------------------------------------------------------------------------------
def export_plot(item: pg.PlotItem, path: str, scale: float = 1.0, white: bool = True):
    """One plot to PNG (scaled) or SVG."""
    if path.lower().endswith(".svg"):
        try:
            exp = pg.exporters.SVGExporter(item)
            if white:
                exp.parameters()["background"] = QColor("white")
            exp.export(path)
        except Exception:  # pyqtgraph's SVG writer fails on some Qt versions: let Qt write the SVG
            _qt_svg(item, path, white)
        return
    exp = pg.exporters.ImageExporter(item)
    width = max(1, int(round(item.sceneBoundingRect().width() * scale)))
    exp.parameters()["width"] = width
    if white:
        exp.parameters()["background"] = QColor("white")
    exp.export(path)


def _qt_svg(item: pg.PlotItem, path: str, white: bool):
    """Vector SVG of one plot through Qt's SVG paint engine."""
    from PySide6.QtSvg import QSvgGenerator
    src = item.sceneBoundingRect()
    target = QRectF(0, 0, src.width(), src.height())
    gen = QSvgGenerator()
    gen.setFileName(path)
    gen.setSize(target.size().toSize())
    gen.setViewBox(target)
    gen.setTitle("NIMS figure")
    p = QPainter(gen)
    try:
        if white:
            p.fillRect(target, QColor("white"))
        else:
            views = item.scene().views()
            if views:
                p.fillRect(target, views[0].backgroundBrush())
        item.scene().render(p, target, src)
    finally:
        p.end()


def export_window(widget: QWidget, path: str, scale: float = 1.0, white: bool = True):
    """Picture of the whole window (PNG). `white` paints the plot backgrounds white while rendering."""
    views = widget.findChildren(pg.GraphicsView) if white else []
    saved = [(v, v.backgroundBrush()) for v in views]
    try:
        for v in views:
            v.setBackground("w")
        pm = QPixmap(widget.size() * scale)
        pm.setDevicePixelRatio(scale)
        pm.fill(QColor("white"))
        widget.render(pm)
    finally:
        for v, brush in saved:
            v.setBackgroundBrush(brush)
    if not pm.save(path, "PNG"):
        raise OSError(f"Could not write {path}")


def save_figure(window: QWidget, path: str, target=WINDOW, scale: float = 1.0, white: bool = True) -> str:
    """Export without dialogs. target: WINDOW, a PlotItem, or the index of a plot in find_plots()."""
    if isinstance(target, int):
        target = find_plots(window)[target][1]
    if target == WINDOW or target is None:
        if path.lower().endswith(".svg"):
            raise ValueError("The whole window can only be saved as PNG; choose one plot for SVG.")
        export_window(window, path, scale, white)
    else:
        export_plot(target, path, scale, white)
    return path


# dialog ---------------------------------------------------------------------------------------------
class FigureExportDialog(QDialog):
    def __init__(self, window: QWidget, preselect=None, parent=None):
        super().__init__(parent or window)
        self.setWindowTitle("Export figure")
        self.window_widget = window
        self.plots = find_plots(window)
        form = QFormLayout(self)
        self.what = QComboBox()
        self.what.addItem("Whole window (PNG)", WINDOW)
        for label, item in self.plots:
            self.what.addItem(label, item)
        if preselect is not None:
            i = self.what.findData(preselect)
            if i >= 0:
                self.what.setCurrentIndex(i)
        elif len(self.plots) == 1:
            self.what.setCurrentIndex(1)
        self.fmt = QComboBox()
        self.fmt.addItem("PNG image", "png")
        self.fmt.addItem("SVG (vector, for papers / editing)", "svg")
        self.scale = QComboBox()
        for s in SCALES:
            self.scale.addItem(f"{s}×" + ("  (screen size)" if s == 1 else ""), s)
        self.scale.setCurrentIndex(1)
        self.white = QCheckBox("White background")
        self.white.setChecked(True)
        form.addRow("Figure:", self.what)
        form.addRow("Format:", self.fmt)
        form.addRow("Resolution:", self.scale)
        form.addRow("", self.white)
        hint = QLabel("Tip: right-click a plot → Export… picks that plot.")
        hint.setStyleSheet("color:#78909c;")
        form.addRow(hint)
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.button(QDialogButtonBox.Ok).setText("Save…")
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        form.addRow(buttons)
        self.what.currentIndexChanged.connect(self._sync)
        self.fmt.currentIndexChanged.connect(self._sync)
        self._sync()

    def _sync(self):
        whole = self.what.currentData() == WINDOW
        if whole and self.fmt.currentData() == "svg":
            self.fmt.setCurrentIndex(0)
        self.fmt.model().item(1).setEnabled(not whole)
        self.scale.setEnabled(self.fmt.currentData() == "png")

    def options(self) -> dict:
        return {"target": self.what.currentData(), "format": self.fmt.currentData(),
                "scale": self.scale.currentData(), "white": self.white.isChecked()}


def _default_name(window: QWidget, fmt: str) -> str:
    name = re.sub(r'[\\/:*?"<>|]+', "_", window.windowTitle() or "figure").strip(" ._") or "figure"
    return os.path.join(_last_dir["path"] or os.getcwd(), f"{name}.{fmt}")


def export_figure_dialog(window: QWidget, preselect=None) -> str | None:
    """Ask what to export and where; returns the written path (None if cancelled)."""
    dlg = FigureExportDialog(window, preselect)
    if not dlg.exec():
        return None
    o = dlg.options()
    filt = "PNG image (*.png)" if o["format"] == "png" else "SVG image (*.svg)"
    path, _ = QFileDialog.getSaveFileName(window, "Export figure", _default_name(window, o["format"]), filt)
    if not path:
        return None
    if not path.lower().endswith("." + o["format"]):
        path += "." + o["format"]
    try:
        save_figure(window, path, o["target"], o["scale"], o["white"])
    except Exception as e:
        QMessageBox.warning(window, "Export figure", f"Could not export the figure:\n{type(e).__name__}: {e}")
        return None
    _last_dir["path"] = os.path.dirname(path)
    return path


def _plot_of(item):
    while item is not None and not isinstance(item, pg.PlotItem):
        item = item.parentItem()
    return item


def hook_plot_menus(window: QWidget):
    """Route pyqtgraph's right-click "Export..." of every plot in `window` to export_figure_dialog."""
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
            lambda *_, s=scene: export_figure_dialog(window, _plot_of(getattr(s, "contextMenuItem", None))))
        scene._nims_export = True


__all__ = ["export_figure_dialog", "export_plot", "export_window", "find_plots", "hook_plot_menus", "save_figure",
           "FigureExportDialog"]
