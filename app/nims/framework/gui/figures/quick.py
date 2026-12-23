"""Quick save: plots exactly as shown on screen (PNG at 1x / 2x / 4x, or SVG). Graphs only, no window parts.

    export_plot(item, path)       one plot
    export_plots(items, path)     several plots in one file, placed as they are on screen (e.g. a probe map)
"""
from __future__ import annotations

import pyqtgraph as pg
import pyqtgraph.exporters  # noqa: F401  (registers pg.exporters)
from PySide6.QtCore import QPointF, QRectF
from PySide6.QtGui import QColor, QImage, QPainter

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


def screen_rect(item: pg.PlotItem) -> QRectF:
    """Where a plot is in its window, in px (plots of different widgets in the same coordinates)."""
    view = item.scene().views()[0]
    r = view.mapFromScene(item.sceneBoundingRect()).boundingRect()
    top_left = view.mapTo(view.window(), r.topLeft())
    return QRectF(QPointF(top_left), item.sceneBoundingRect().size())


def export_plots(items: list, path: str, scale: float = 1.0, white: bool = True) -> str:
    """Several plots in one PNG (scaled) or SVG, each where it is on screen; the gaps between them stay empty."""
    if len(items) == 1:
        return export_plot(items[0], path, scale, white)
    rects = [screen_rect(it) for it in items]
    box = rects[0]
    for r in rects[1:]:
        box = box.united(r)
    if path.lower().endswith(".svg"):
        from PySide6.QtSvg import QSvgGenerator
        gen = QSvgGenerator()
        gen.setFileName(path)
        gen.setSize(box.size().toSize())
        gen.setViewBox(QRectF(0, 0, box.width(), box.height()))
        gen.setTitle("NIMS figure")
        p = QPainter(gen)
        try:
            if white:
                p.fillRect(QRectF(0, 0, box.width(), box.height()), QColor("white"))
            for it, r in zip(items, rects):
                target = r.translated(-box.left(), -box.top())
                if not white:
                    p.fillRect(target, it.scene().views()[0].backgroundBrush())
                it.scene().render(p, target, it.sceneBoundingRect())
        finally:
            p.end()
        return path
    img = QImage(max(1, round(box.width() * scale)), max(1, round(box.height() * scale)), QImage.Format_ARGB32)
    img.fill(QColor("white") if white else QColor(0, 0, 0, 0))
    p = QPainter(img)
    try:
        for it, r in zip(items, rects):
            exp = pg.exporters.ImageExporter(it)
            exp.parameters()["width"] = max(1, int(round(r.width() * scale)))
            if white:
                exp.parameters()["background"] = QColor("white")
            p.drawImage(QPointF((r.left() - box.left()) * scale, (r.top() - box.top()) * scale),
                        exp.export(toBytes=True))
    finally:
        p.end()
    if not img.save(path):
        raise OSError(f"Could not write {path}")
    return path
