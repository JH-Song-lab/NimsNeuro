"""Find the pyqtgraph plots of a window (graphs only: no buttons, tables or panels)."""
from __future__ import annotations

import re

import pyqtgraph as pg
from PySide6.QtWidgets import QWidget


def plain(text: str) -> str:
    return re.sub(r"<[^>]+>", "", text or "").replace("&nbsp;", " ").strip()


def plot_label(item: pg.PlotItem, index: int) -> str:
    title = plain(getattr(item.titleLabel, "text", "")) if item.titleLabel.isVisible() else ""
    if title:
        return title
    axes = []
    for side in ("left", "bottom"):
        ax = item.getAxis(side)
        if ax is not None and ax.isVisible() and plain(ax.labelText):
            axes.append(plain(ax.labelText))
    return " vs ".join(axes) if axes else f"Plot {index}"


def find_plots(root: QWidget) -> list[tuple[str, pg.PlotItem]]:
    """Visible pyqtgraph plots inside `root` as (label, PlotItem), in creation order (colour bars left out)."""
    out = []
    views = ([root] if isinstance(root, pg.GraphicsView) else []) + root.findChildren(pg.GraphicsView)
    for view in views:
        if not (view.isVisibleTo(root) or view.isVisible()) or view.scene() is None:
            continue
        for item in view.scene().items():
            # a colour bar is a PlotItem too, but it belongs to its plot (inserted in its layout, exported with it)
            if isinstance(item, pg.PlotItem) and not isinstance(item, pg.ColorBarItem) and item.isVisible():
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


def plot_of(item):
    """The PlotItem an item belongs to (None if it is not in a plot)."""
    while item is not None and not isinstance(item, pg.PlotItem):
        item = item.parentItem()
    return item


def safe_name(text: str) -> str:
    return re.sub(r'[\\/:*?"<>|\x00-\x1f]+', "_", text or "").strip(" ._") or "figure"
