"""Quick save: one plot exactly as shown on screen (PNG at 1x / 2x / 4x, or SVG). Graph only, no window parts."""
from __future__ import annotations

import pyqtgraph as pg
import pyqtgraph.exporters  # noqa: F401  (registers pg.exporters)
from PySide6.QtCore import QRectF
from PySide6.QtGui import QColor, QPainter

SCALES = (1, 2, 4)


def export_plot(item: pg.PlotItem, path: str, scale: float = 1.0, white: bool = True) -> str:
    """One plot to PNG (scaled) or SVG."""
    if path.lower().endswith(".svg"):
        try:
            exp = pg.exporters.SVGExporter(item)
            if white:
                exp.parameters()["background"] = QColor("white")
            exp.export(path)
        except Exception:  # pyqtgraph's SVG writer fails on some Qt versions: let Qt write the SVG
            _qt_svg(item, path, white)
        return path
    exp = pg.exporters.ImageExporter(item)
    exp.parameters()["width"] = max(1, int(round(item.sceneBoundingRect().width() * scale)))
    if white:
        exp.parameters()["background"] = QColor("white")
    exp.export(path)
    return path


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
