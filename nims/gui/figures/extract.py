"""Read what a pyqtgraph plot shows as plain data (not a picture), for the Pro figure editor to redraw.

extract(plot_item) -> PlotSpec with every visible item in view coordinates:

    Line      curves (PlotDataItem / PlotCurveItem): full-resolution data (not the screen's
              downsampled copy), pen colour / width / style, markers, fill under the curve
    Points    ScatterPlotItem (marker sizes in screen px, or in data units when the plot draws them so)
    Bars      BarGraphItem (spike boxes, bar charts)
    Line      ErrorBarItem too: each error bar as line segments (the bar and its two beams)
    Span      LinearRegionItem (artifacts, selected ranges); almost transparent bands are skipped
    Band      FillBetweenItem (mean ± SD / SEM): the area between its two curves
    RefLine   InfiniteLine (thresholds, markers) with its label
    Image     ImageItem (spectrograms) with its levels and colour table
    Text      TextItem

Item offsets (stacked traces use setPos) are applied, so the data sits where it is drawn. A curve
moved onto a custom y tick (stacked channels) is named after that tick. Log axes keep raw values and
set `log` on the axis. Items of other types are listed in `skipped`.
Also read: a locked aspect ratio (maps, probe layouts: squares stay square) and the plot's colour scale — a
pyqtgraph ColorBarItem in the plot, or any item in the plot's layout with `figure_scale()` returning
(colour table N x 4 in 0..1, (low, high), label) — so the redrawn figure gets the same colour bar for coloured
cells / points, not only for images.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import Qt

from .plots import plain

RGBA = tuple  # (r, g, b, a) in 0..1
MIN_SPAN_ALPHA = 0.04   # bands fainter than this are click targets, not drawing (Signal view channel bands)

_STYLES = {Qt.SolidLine: "-", Qt.DashLine: "--", Qt.DotLine: ":", Qt.DashDotLine: "-.", Qt.DashDotDotLine: "-."}


@dataclass
class Line:
    x: np.ndarray
    y: np.ndarray
    color: RGBA | None            # None: no line (markers only)
    width: float = 1.0            # screen px
    style: str = "-"
    name: str = ""
    marker: str | None = None
    marker_size: float = 5.0
    marker_color: RGBA | None = None
    fill_level: float | None = None
    fill_color: RGBA | None = None
    z: float = 0.0


@dataclass
class Points:
    x: np.ndarray
    y: np.ndarray
    colors: list
    size: np.ndarray
    marker: str = "o"
    edge: RGBA | None = None
    name: str = ""
    z: float = 0.0
    data_units: bool = False      # size = diameter in data units (pyqtgraph pxMode=False), not screen px


@dataclass
class Bars:
    x0: np.ndarray
    y0: np.ndarray
    w: np.ndarray
    h: np.ndarray
    colors: list                  # one RGBA per bar, or a single-item list
    edge: RGBA | None = None
    z: float = 0.0


@dataclass
class Span:
    vertical: bool                # True: a time range (x); False: a y range
    a: float
    b: float
    color: RGBA
    z: float = 0.0


@dataclass
class Band:
    """The area between two curves (mean ± SD / SEM): x with the lower and upper edge."""
    x: np.ndarray
    lo: np.ndarray
    hi: np.ndarray
    color: RGBA
    z: float = 0.0


@dataclass
class RefLine:
    horizontal: bool
    value: float
    color: RGBA
    width: float = 1.0
    style: str = "-"
    label: str = ""
    z: float = 0.0


@dataclass
class Image:
    data: np.ndarray              # rows = y, columns = x (or rows x cols x 3/4 RGB)
    extent: tuple                 # x0, x1, y0, y1
    levels: tuple | None
    lut: np.ndarray | None        # N x 4 in 0..1
    z: float = 0.0


@dataclass
class Text:
    x: float
    y: float
    text: str
    color: RGBA
    ha: str = "left"
    va: str = "top"
    z: float = 0.0


@dataclass
class ColorScale:
    """The colour bar a plot shows: its colour table, value range and label."""
    lut: np.ndarray               # N x 4 in 0..1, low → high
    levels: tuple                 # (low, high)
    label: str = ""


@dataclass
class Axis:
    label: str = ""
    units: str = ""
    visible: bool = True
    ticks: list | None = None     # [(value, text)] when the plot sets its own ticks
    log: bool = False
    grid: bool = False

    @property
    def text(self) -> str:
        return f"{self.label} ({self.units})" if self.units and self.units not in self.label else self.label


@dataclass
class PlotSpec:
    title: str = ""
    x: Axis = field(default_factory=Axis)
    y: Axis = field(default_factory=Axis)
    xrange: tuple = (0.0, 1.0)
    yrange: tuple = (0.0, 1.0)
    y_inverted: bool = False
    items: list = field(default_factory=list)
    legend: bool = False
    skipped: list = field(default_factory=list)
    aspect_locked: bool = False   # one data unit as long on x as on y
    colorscale: ColorScale | None = None

    def of(self, kind):
        return [i for i in self.items if isinstance(i, kind)]


# helpers ----------------------------------------------------------------------------------------------
def rgba(c) -> RGBA | None:
    if c is None:
        return None
    if not isinstance(c, (pg.QtGui.QColor,)):
        c = pg.mkColor(c)
    return tuple(c.getRgbF())


def _pen(spec):
    if spec is None:
        return None
    pen = spec if isinstance(spec, pg.QtGui.QPen) else pg.mkPen(spec)
    return None if pen.style() == Qt.NoPen else pen


def _brush_color(spec) -> RGBA | None:
    if spec is None:
        return None
    b = spec if isinstance(spec, pg.QtGui.QBrush) else pg.mkBrush(spec)
    return None if b.style() == Qt.NoBrush else rgba(b.color())


def _width(pen) -> float:
    w = pen.widthF()
    return w if w > 0 else 1.0


def _mapper(obj, vb):
    """Function mapping item coordinates (x, y arrays) to view coordinates."""
    tr, ok = obj.itemTransform(vb.childGroup)
    if not ok or tr.isIdentity():
        return lambda x, y: (np.asarray(x, float), np.asarray(y, float))
    m11, m12, m21, m22, dx, dy = tr.m11(), tr.m12(), tr.m21(), tr.m22(), tr.m31(), tr.m32()

    def f(x, y):
        x, y = np.asarray(x, float), np.asarray(y, float)
        return m11 * x + m21 * y + dx, m12 * x + m22 * y + dy
    return f


def _tick_name(dy: float, ticks) -> str:
    if not ticks:
        return ""
    for v, t in ticks:
        if abs(float(v) - dy) <= 1e-6 * max(1.0, abs(dy)):
            return str(t)
    return ""


def _axis(item: pg.PlotItem, side: str, log: bool) -> Axis:
    ax = item.getAxis(side)
    levels = getattr(ax, "_tickLevels", None)
    ticks = list(levels[0]) if levels else None
    return Axis(label=plain(ax.labelText), units=ax.labelUnits or "", visible=ax.isVisible(), ticks=ticks,
                log=log, grid=bool(ax.grid))


def _marker(symbol) -> str | None:
    if symbol is None:
        return None
    return {"o": "o", "s": "s", "t": "v", "t1": "^", "t2": ">", "t3": "<", "d": "D", "+": "+", "x": "x",
            "star": "*", "p": "p", "h": "h", "|": "|", "_": "_"}.get(str(symbol), "o")


# extraction -------------------------------------------------------------------------------------------
def extract(item: pg.PlotItem) -> PlotSpec:
    vb = item.getViewBox()
    if any(vb.state.get("autoRange", ())):
        vb.updateAutoRange()   # apply a pending auto-range (it is otherwise done on the next paint)
    log_x, log_y = (bool(v) for v in vb.state.get("logMode", (False, False)))
    (x0, x1), (y0, y1) = vb.viewRange()
    if vb.state.get("aspectLocked") and not (log_x or log_y):
        # a locked plot widens one range to the window's shape: the figure takes what is drawn (+ 4 %)
        bounds = vb.childrenBounds()
        if bounds[0] is not None and bounds[1] is not None:
            (bx0, bx1), (by0, by1) = bounds
            pad = 0.04 * max(bx1 - bx0, by1 - by0, 1e-12)
            x0, x1 = max(x0, bx0 - pad), min(x1, bx1 + pad)      # never wider than shown (a zoomed-in view stays)
            y0, y1 = max(y0, by0 - pad), min(y1, by1 + pad)
    spec = PlotSpec(title=plain(item.titleLabel.text) if item.titleLabel.isVisible() else "",
                    x=_axis(item, "bottom", log_x), y=_axis(item, "left", log_y),
                    xrange=(10 ** x0, 10 ** x1) if log_x else (x0, x1),
                    yrange=(10 ** y0, 10 ** y1) if log_y else (y0, y1),
                    y_inverted=bool(vb.state.get("yInverted")), legend=item.legend is not None,
                    aspect_locked=bool(vb.state.get("aspectLocked")), colorscale=_colorscale(item))
    # every item drawn in the view (addedItems misses those added with ignoreBounds=True)
    for obj in sorted(vb.childGroup.childItems(), key=lambda o: o.zValue()):
        if not obj.isVisible() or getattr(obj, "nims_overlay", False):   # hidden, or a screen aid (µV scale)
            continue
        try:
            got = _one(obj, vb, spec, log_x or log_y)
        except Exception as e:  # one odd item must not stop the figure
            spec.skipped.append(f"{type(obj).__name__} ({type(e).__name__})")
            continue
        if got is None:
            continue
        if got is False:
            spec.skipped.append(type(obj).__name__)
            continue
        got.z = float(obj.zValue())
        spec.items.append(got)
    return spec


def _colorscale(item: pg.PlotItem) -> ColorScale | None:
    """The colour bar shown in the plot's layout (pg.ColorBarItem, or an item with figure_scale())."""
    lay = item.layout
    for i in range(lay.count()):
        w = lay.itemAt(i)
        try:
            if isinstance(w, pg.ColorBarItem):
                cmap = w.colorMap()
                if cmap is None:
                    continue
                lut = np.asarray(cmap.getLookupTable(nPts=256, alpha=True), float) / 255.0
                lo, hi = w.levels()
                label = next((plain(w.getAxis(side).labelText) for side in ("right", "left", "top", "bottom")
                              if w.getAxis(side).isVisible() and plain(w.getAxis(side).labelText)), "")
                return ColorScale(lut, (float(lo), float(hi)), label)
            scale = getattr(w, "figure_scale", None)
            if callable(scale):
                lut, (lo, hi), label = scale()
                return ColorScale(np.asarray(lut, float), (float(lo), float(hi)), str(label or ""))
        except Exception:   # an odd colour bar must not stop the figure
            continue
    return None


def _band(obj, vb):
    """A FillBetweenItem as a Band on the x of its first curve (None: empty or invisible)."""
    curves = [c for c in getattr(obj, "curves", None) or [] if c is not None]
    if len(curves) != 2:
        return False
    xy = []
    for c in curves:
        x, y = c.getOriginalDataset() if isinstance(c, pg.PlotDataItem) else c.getData()
        if x is None or y is None or len(y) == 0:
            return None
        xy.append(_mapper(c, vb)(np.asarray(x, float), np.asarray(y, float)))
    (xa, ya), (xb, yb) = xy
    if len(xb) != len(xa) or not np.allclose(xb, xa, equal_nan=True):
        order = np.argsort(xb)
        yb = np.interp(xa, np.asarray(xb)[order], np.asarray(yb)[order])
    color = _brush_color(obj.brush())
    if color is None or color[3] <= 0:
        return None
    return Band(np.asarray(xa, float), np.minimum(ya, yb), np.maximum(ya, yb), color)


def _error_bars(obj, vb):
    """An ErrorBarItem as one NaN-separated line: per point the vertical bar and the beams at its ends."""
    o = obj.opts
    if o.get("x") is None or o.get("y") is None:
        return None
    x, y = np.atleast_1d(np.asarray(o["x"], float)), np.atleast_1d(np.asarray(o["y"], float))
    n = max(len(x), len(y))
    x, y = np.broadcast_to(x, (n,)), np.broadcast_to(y, (n,))

    def part(key):
        v = o.get(key)
        return np.zeros(n) if v is None else np.broadcast_to(np.asarray(v, float), (n,))
    top, bottom = part("top"), part("bottom")
    if o.get("height") is not None:
        top = bottom = part("height") / 2
    beam = float(o.get("beam") or 0.0) / 2
    xs, ys = [], []
    for k in range(n):
        lo, hi = y[k] - bottom[k], y[k] + top[k]
        xs += [x[k], x[k], np.nan]
        ys += [lo, hi, np.nan]
        if beam > 0:
            for yy in (lo, hi):
                xs += [x[k] - beam, x[k] + beam, np.nan]
                ys += [yy, yy, np.nan]
    pen = _pen(o.get("pen"))
    if pen is None:
        return None
    xs, ys = _mapper(obj, vb)(np.array(xs), np.array(ys))
    return Line(xs, ys, rgba(pen.color()), _width(pen), _STYLES.get(pen.style(), "-"), name="error bars")


def _one(obj, vb, spec: PlotSpec, log: bool):
    """The spec item for one graphics item; None = nothing to draw; False = unsupported."""
    if isinstance(obj, pg.PlotDataItem):
        x, y = obj.getOriginalDataset()
        if x is None or y is None or len(y) == 0:
            return None
        o = obj.opts
        dy = 0.0
        if not log:
            fx = _mapper(obj, vb)
            dy = float(fx(np.zeros(1), np.zeros(1))[1][0])
            x, y = fx(x, y)
        pen = _pen(o.get("pen"))
        sym = _marker(o.get("symbol"))
        name = str(o.get("name") or "") or _tick_name(dy, spec.y.ticks)
        if pen is None and sym is None:
            return None
        return Line(np.asarray(x, float), np.asarray(y, float), rgba(pen.color()) if pen else None,
                    _width(pen) if pen else 1.0, _STYLES.get(pen.style(), "-") if pen else "-", name, sym,
                    float(o.get("symbolSize") or 5), _brush_color(o.get("symbolBrush")) if sym else None,
                    o.get("fillLevel"), _brush_color(o.get("fillBrush")) if o.get("fillLevel") is not None else None)
    if isinstance(obj, pg.PlotCurveItem):
        x, y = obj.getData()
        if x is None or y is None or len(y) == 0:
            return None
        fx = _mapper(obj, vb)
        x, y = fx(x, y)
        pen = _pen(obj.opts.get("pen"))
        if pen is None:
            return None
        dy = float(fx(np.zeros(1), np.zeros(1))[1][0])
        fill = obj.opts.get("fillLevel")
        return Line(x, y, rgba(pen.color()), _width(pen), _STYLES.get(pen.style(), "-"),
                    str(obj.opts.get("name") or "") or _tick_name(dy, spec.y.ticks),
                    fill_level=fill, fill_color=_brush_color(obj.opts.get("brush")) if fill is not None else None)
    if isinstance(obj, pg.FillBetweenItem):
        return _band(obj, vb)
    if isinstance(obj, pg.ScatterPlotItem):
        d = obj.data
        if len(d) == 0:
            return None
        x, y = _mapper(obj, vb)(d["x"], d["y"])
        default = _brush_color(obj.opts.get("brush")) or (0.5, 0.5, 0.5, 1.0)
        colors = [(_brush_color(b) or default) if b is not None else default for b in d["brush"]]
        size = np.where(d["size"] < 0, obj.opts.get("size", 7), d["size"]).astype(float)
        data_units = not obj.opts.get("pxMode", True)
        if data_units:          # sizes in item units: scaled like the item (stacked / moved items)
            (ax_, bx_), _ = _mapper(obj, vb)([0.0, 1.0], [0.0, 0.0])
            size = size * abs(float(bx_ - ax_))
        pen = _pen(obj.opts.get("pen"))
        return Points(x, y, colors, size, _marker(d["symbol"][0] if len(d) else "o") or "o",
                      rgba(pen.color()) if pen else None, str(obj.opts.get("name") or ""), data_units=data_units)
    if isinstance(obj, pg.BarGraphItem):
        bx0, by0, bx1, by1 = (np.atleast_1d(np.asarray(a, float)) for a in obj._getNormalizedCoords())
        n = max(bx0.size, by0.size)
        if n == 0:
            return None
        bx0, by0, bx1, by1 = (np.broadcast_to(a, (n,)) for a in (bx0, by0, bx1, by1))
        fx = _mapper(obj, vb)
        ax0, ay0 = fx(bx0, by0)
        ax1, ay1 = fx(bx1, by1)
        if obj._brushes is not None:
            colors = [_brush_color(b) or (0, 0, 0, 0) for b in obj._brushes]
        else:
            colors = [_brush_color(obj._sharedBrush) or (0, 0, 0, 0)]
        pen = None if obj._pens is not None else _pen(obj._sharedPen)
        return Bars(np.minimum(ax0, ax1), np.minimum(ay0, ay1), np.abs(ax1 - ax0), np.abs(ay1 - ay0), colors,
                    rgba(pen.color()) if pen else None)
    if isinstance(obj, pg.ErrorBarItem):
        return _error_bars(obj, vb)
    if isinstance(obj, pg.LinearRegionItem):
        c = _brush_color(obj.brush)
        if c is None or c[3] < MIN_SPAN_ALPHA:
            return None
        a, b = obj.getRegion()
        vertical = getattr(obj, "orientation", "vertical") in ("vertical", pg.LinearRegionItem.Vertical)
        fx = _mapper(obj, vb)
        if vertical:
            (a, b), _ = fx([a, b], [0, 0])
        else:
            _, (a, b) = fx([0, 0], [a, b])
        return Span(vertical, float(min(a, b)), float(max(a, b)), c)
    if isinstance(obj, pg.InfiniteLine):
        pen = _pen(obj.pen)
        if pen is None:
            return None
        horizontal = abs(obj.angle % 180) < 1e-6
        if not horizontal and abs(obj.angle % 180 - 90) > 1e-6:
            return False   # slanted lines are not used for figures
        labels = [c for c in obj.childItems() if isinstance(c, pg.TextItem)]
        text = plain(labels[0].textItem.toPlainText()) if labels and labels[0].isVisible() else ""
        return RefLine(horizontal, float(obj.value()), rgba(pen.color()), _width(pen),
                       _STYLES.get(pen.style(), "-"), text)
    if isinstance(obj, pg.ImageItem):
        img = obj.image
        if img is None or img.size == 0:
            return None
        img = np.asarray(img)
        if obj.axisOrder == "col-major":
            img = np.swapaxes(img, 0, 1)
        h, w = img.shape[:2]
        fx = _mapper(obj, vb)
        (ex0, ex1), (ey0, ey1) = fx([0, w], [0, h])
        lut = None
        cmap = obj.getColorMap() if hasattr(obj, "getColorMap") else None
        if cmap is not None:
            lut = np.asarray(cmap.getLookupTable(nPts=256, alpha=True), float) / 255.0
        elif isinstance(obj.lut, np.ndarray) and obj.lut.ndim == 2:
            lut = np.asarray(obj.lut, float) / (255.0 if obj.lut.dtype == np.uint8 else 1.0)
            if lut.shape[1] == 3:
                lut = np.hstack([lut, np.ones((len(lut), 1))])
        lv = obj.levels
        levels = (float(lv[0]), float(lv[1])) if lv is not None and np.ndim(lv) == 1 else None
        return Image(img, (float(ex0), float(ex1), float(ey0), float(ey1)), levels, lut)
    if isinstance(obj, pg.TextItem):
        text = obj.textItem.toPlainText()
        if not text.strip():
            return None
        p = obj.pos()
        ax_, ay_ = obj.anchor.x(), obj.anchor.y()
        ha = "left" if ax_ < 0.25 else "right" if ax_ > 0.75 else "center"
        va = "top" if ay_ < 0.25 else "bottom" if ay_ > 0.75 else "center"
        return Text(float(p.x()), float(p.y()), text, rgba(obj.color), ha, va)
    if isinstance(obj, (pg.LegendItem, pg.GridItem)):
        return None
    return False
