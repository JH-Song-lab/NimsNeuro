"""Electrode map: one value per channel drawn on the channel map, coloured by a colour map (a "topomap").

    ElectrodeMap        the plot (a pyqtgraph PlotWidget, so "Export figure…" saves it with its colour bar)
    ElectrodeMapView    the plot with its display controls: channel map, draw as, colours, range, labels

Ways of drawing:
    Grid cells          one square per grid cell of the layout (row 0 at the top)
    Electrode positions one circle per contact at its µm position
    Smooth map          the values interpolated between the contacts (µm positions), contacts as dots
"Automatic" takes grid cells, or positions when the layout's µm positions were set by hand or imported.
Contacts of the layout that have no value (channel not in the data, or not a number) are grey.

Head maps (scalp EEG, rodent skull, a picture) are drawn as a topomap: the electrodes at their place seen from above
(nims.api.top_view) on the subject's outline (human / monkey head, rat / mouse head with bregma and lambda, or the
user's picture; nims.api.gui.head_outline_items). Only the electrodes the data has are drawn (a 32-channel recording
on a 10-05 montage shows its 32). Grid cells do not apply; the smooth map of a human or monkey head fills the head.
Hovering over an electrode shows its channel and value; clicking it selects the channel (channel link).
"""
from __future__ import annotations

import math

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QBrush, QCursor, QFont
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDoubleSpinBox, QGraphicsGridLayout, QHBoxLayout, QLabel,
                               QToolTip, QVBoxLayout, QWidget)

from nims.api import MAP_AXES, MAP_FLAT, MAP_HEAD, MAP_PROBE, ChannelMap, data_rows, top_view
from nims.api.gui import ChannelMapPicker, head_outline_items


MISSING = (200, 200, 200)                  # grey: contact without a value
EDGE = (255, 255, 255)                     # thin white line between cells
SELECT_PEN = pg.mkPen("#263238", width=3)

AUTOMATIC, GRID, POSITIONS, SMOOTH = "Automatic", "Grid cells", "Electrode positions", "Smooth map"
MODES = [AUTOMATIC, GRID, POSITIONS, SMOOTH]

# shown name -> pyqtgraph colour map
COLORMAPS = {"Viridis": "viridis", "Plasma": "plasma", "Inferno": "inferno", "Magma": "magma",
             "Cividis": "cividis", "Turbo (rainbow)": "turbo", "Blue – white – red (around 0)": "CET-D1",
             "Grey": "CET-L1"}

RANGE_AUTO, RANGE_SYM, RANGE_FIXED = "Auto (min – max)", "Auto, centred on 0", "Fixed"
LABELS_NONE, LABELS_CH, LABELS_VAL, LABELS_BOTH = "None", "Channel", "Value", "Channel + value"


def fmt(v) -> str:
    return "–" if v is None or not np.isfinite(v) else f"{v:.4g}"


def follows_grid(layout: ChannelMap) -> bool:
    """True when every contact sits where its grid cell puts it (positions never set by hand)."""
    return all(abs(c.x - gx) < 1e-6 and abs(c.y - gy) < 1e-6
               for c in layout.contacts for gx, gy in [layout.grid_position(c.row, c.col)])


def placed(layout: ChannelMap, channels: list, names: list | None = None) -> list[tuple]:
    """(contact, data index or -1) for every contact of the map (nims.api.data_rows)."""
    return list(zip(layout.contacts, data_rows(layout, channels, names)))


def channel_names(channels: list, names: list | None) -> list | None:
    """The names head maps are matched by: the given ones, else the channel ids that are text ("Fz" in a table)."""
    if names and any(names):
        return [str(n) for n in names]
    if any(isinstance(c, str) for c in channels):
        return [c if isinstance(c, str) else "" for c in channels]
    return None


def near_electrodes(xy: np.ndarray, rect: QRectF, shape: tuple, pad: float) -> np.ndarray:
    """Pixels of a smooth map over `rect` (shape [x, y]) within `pad` of the electrodes' convex hull: where a flat
    head map's smooth map is shown (not a rectangle over the skull or the picture)."""
    gx = np.linspace(rect.left(), rect.right(), shape[0])
    gy = np.linspace(rect.top(), rect.bottom(), shape[1])
    pts = np.column_stack([np.repeat(gx, len(gy)), np.tile(gy, len(gx))])
    near = np.zeros(len(pts), bool)
    edges = [(p, p) for p in xy]                     # electrodes on one line: the margin around them
    if len(xy) >= 3:
        try:
            from scipy.spatial import ConvexHull, Delaunay
            near |= Delaunay(xy).find_simplex(pts) >= 0
            v = xy[ConvexHull(xy).vertices]
            edges = list(zip(v, np.roll(v, -1, axis=0)))
        except Exception:
            pass
    elif len(xy) == 2:
        edges = [(xy[0], xy[1])]
    for a, b in edges:                               # distance to each hull edge (a segment)
        ab = b - a
        t = np.clip(((pts - a) @ ab) / (ab @ ab), 0, 1) if ab @ ab > 0 else np.zeros(len(pts))
        near |= np.hypot(*(pts - (a + t[:, None] * ab)).T) <= pad
    return near.reshape(shape)


def head_rect(xy: np.ndarray, radius: float, round_head: bool, pad: float) -> QRectF:
    """Area a head map's smooth map covers: the head circle (and any electrode outside it) for a human / monkey
    head, the electrodes plus a margin for the flat ones."""
    if round_head:
        r = max(radius, float(np.hypot(xy[:, 0], xy[:, 1]).max()) if len(xy) else radius)
        return QRectF(-r, -r, 2 * r, 2 * r)
    return QRectF(xy[:, 0].min() - pad, xy[:, 1].min() - pad, np.ptp(xy[:, 0]) + 2 * pad, np.ptp(xy[:, 1]) + 2 * pad)


def _spacing(xy: np.ndarray) -> float:
    """Smallest distance between two contacts (1 when there is a single contact)."""
    if len(xy) < 2:
        return 1.0
    d = np.sqrt(((xy[:, None, :] - xy[None, :, :]) ** 2).sum(-1))
    d[d == 0] = np.inf
    m = float(d.min())
    return m if np.isfinite(m) else 1.0


def smooth_image(xy: np.ndarray, values: np.ndarray, rect: QRectF, size: int = 160) -> np.ndarray:
    """Values interpolated on a size × size-ish grid over `rect` (thin-plate spline, kept within the measured
    range), indexed [x, y]. Contacts on one line: interpolated along that line."""
    nx = max(2, int(size * rect.width() / max(rect.width(), rect.height())))
    ny = max(2, int(size * rect.height() / max(rect.width(), rect.height())))
    gx = np.linspace(rect.left(), rect.right(), nx)
    gy = np.linspace(rect.top(), rect.bottom(), ny)
    X, Y = np.meshgrid(gx, gy, indexing="ij")
    if len(xy) >= 3 and np.ptp(xy[:, 0]) > 0 and np.ptp(xy[:, 1]) > 0:
        try:   # thin-plate spline: smooth between the contacts and into the margin around them
            from scipy.interpolate import RBFInterpolator
            scale = max(np.ptp(xy[:, 0]), np.ptp(xy[:, 1]))
            f = RBFInterpolator(xy / scale, values, kernel="thin_plate_spline",
                                neighbors=64 if len(xy) > 300 else None)   # big probes: local fits (fast)
            out = f(np.column_stack([X.ravel(), Y.ravel()]) / scale).reshape(X.shape)
            return np.clip(out, values.min(), values.max())               # no overshoot past the measured values
        except Exception:  # contacts on one line: fall through to 1-D
            pass
    axis = 0 if np.ptp(xy[:, 0]) >= np.ptp(xy[:, 1]) else 1
    order = np.argsort(xy[:, axis])
    line = np.interp(gx if axis == 0 else gy, xy[order, axis], values[order])
    return np.broadcast_to(line[:, None] if axis == 0 else line[None, :], (nx, ny)).astype(float)


class _Gradient(pg.GraphicsWidget):
    """The coloured strip of the colour bar (low values at the bottom)."""

    def __init__(self):
        super().__init__()
        self.cmap = pg.colormap.get("viridis")
        self.setFixedWidth(16)

    def paint(self, p, *args):
        r = self.boundingRect()
        p.setPen(pg.mkPen("#90a4ae"))
        p.setBrush(QBrush(self.cmap.getGradient(QPointF(0, r.bottom()), QPointF(0, r.top()))))
        p.drawRect(r)


class ColorBar(pg.GraphicsWidget):
    """Colour strip with a value axis, placed inside the plot so "Export figure…" saves it with the map.
    (pg.ColorBarItem is a PlotItem itself, so the export list would offer it as a separate graph.)"""

    def __init__(self):
        super().__init__()
        self.gradient = _Gradient()
        self.axis = pg.AxisItem("right")
        lay = QGraphicsGridLayout()
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setHorizontalSpacing(0)
        lay.addItem(self.gradient, 0, 0)
        lay.addItem(self.axis, 0, 1)
        self.setLayout(lay)
        self.set(pg.colormap.get("viridis"), (0.0, 1.0), "")

    def figure_scale(self):
        """(colour table N x 4 in 0..1, (low, high), label) for the Pro figure editor's colour bar."""
        lut = np.asarray(self.cmap.getLookupTable(nPts=256, alpha=True), float) / 255.0
        return lut, self.levels, self.label

    def set(self, cmap, levels, label: str = ""):
        self.cmap, self.levels, self.label = cmap, (float(levels[0]), float(levels[1])), label
        self.gradient.cmap = cmap
        self.gradient.update()
        self.axis.setRange(*self.levels)
        self.axis.setLabel(label or None)


class ElectrodeMap(pg.PlotWidget):
    """The map itself. `show_values(...)` draws; `channelClicked` / `hovered` report the electrode under the mouse."""

    channelClicked = Signal(object)        # channel id
    hovered = Signal(str)                  # "Channel 12: 3.4" ("" when not over an electrode)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.plotItem.setAspectLocked(True)
        self.plotItem.setMouseEnabled(x=False, y=False)
        self.plotItem.hideButtons()
        self.colorbar = ColorBar()
        self.plotItem.layout.addItem(self.colorbar, 2, 5)       # inside the plot: exported with it
        self.plotItem.layout.setColumnFixedWidth(4, 8)
        self.cells = pg.BarGraphItem(x0=[], y0=[], width=[], height=[])
        self.dots = pg.ScatterPlotItem(pxMode=False)
        self.image = pg.ImageItem()
        self.image.setZValue(-10)
        self.select_mark = pg.ScatterPlotItem(pxMode=False, brush=None, pen=SELECT_PEN)
        self.select_mark.setZValue(20)
        self.select_mark.nims_overlay = True                       # a screen aid, not data (figure editor)
        for it in (self.image, self.cells, self.dots, self.select_mark):
            self.addItem(it)
        self.texts: list[pg.TextItem] = []
        self.drawn: list[dict] = []       # what is drawn: channel, x, y, value, color (r, g, b), present
        self.mode = GRID
        self.selected = None
        self._radius = 0.5
        self.scene().sigMouseMoved.connect(self._moved)
        self.scene().sigMouseClicked.connect(self._clicked)

    # drawing ------------------------------------------------------------------------------------------
    def show_values(self, layout: ChannelMap | None, channels: list, values, mode: str = AUTOMATIC,
                    colormap: str = "viridis", levels: tuple | None = None, labels: str = LABELS_NONE,
                    title: str = "", unit: str = "", names: list | None = None):
        """Draw `values[i]` (NaN = no value) of `channels[i]` on `layout`. levels None = min – max of the values.
        `names`: the channels' names, for head maps matched by electrode name."""
        values = np.asarray(values, dtype=float)
        for t in self.texts + getattr(self, "_outline", []):
            self.removeItem(t)
        self.texts = []
        self._outline = []
        self.drawn = []
        self.image.clear()
        self.image.setVisible(False)
        self.cells.setOpts(x0=[], y0=[], width=[], height=[])
        self.dots.setData([])
        head = layout is not None and layout.kind == MAP_HEAD
        if head and mode in (AUTOMATIC, GRID):     # a head map has no grid cells
            mode = POSITIONS
        if mode == AUTOMATIC:
            mode = GRID if layout is None or follows_grid(layout) else POSITIONS
        self.mode = mode
        cmap = pg.colormap.get(colormap)
        finite = values[np.isfinite(values)]
        if levels is None:
            levels = (float(finite.min()), float(finite.max())) if finite.size else (0.0, 1.0)
        lo, hi = float(levels[0]), float(levels[1])
        if not hi > lo:
            hi = lo + (abs(lo) * 1e-3 or 1.0)
        self.levels = (lo, hi)
        self.colorbar.set(cmap, (lo, hi), unit)
        self.plotItem.setTitle(title or None)
        if layout is None or not layout.contacts:
            self.select_mark.setData([])
            return

        rows = []
        seen, radius = (top_view(layout) if head else (None, 0.0))
        for k, (contact, i) in enumerate(placed(layout, channels, names)):
            if head and i < 0:          # head maps: only the electrodes the data has
                continue
            v = float(values[i]) if 0 <= i < len(values) else float("nan")
            ch = channels[i] if i >= 0 else contact.channel
            if mode == GRID:
                x, y = float(contact.col), float(-contact.row)
            elif head:
                x, y = float(seen[k, 0]), float(seen[k, 1])
            else:
                x, y = float(contact.x), float(contact.y)
            rows.append(dict(channel=ch, x=x, y=y, value=v, present=i >= 0 and np.isfinite(v),
                             label=(contact.name or str(ch)) if head else str(ch)))
        if head:
            self._outline = head_outline_items(layout, radius)
            for it in self._outline:
                self.addItem(it)
        if not rows:
            self.select_mark.setData([])
            self.plotItem.autoRange(padding=0.04)
            return
        xy = np.array([[r["x"], r["y"]] for r in rows], float)
        vals = np.array([r["value"] for r in rows], float)
        ok = np.isfinite(vals)
        norm = np.clip((vals - lo) / (hi - lo), 0, 1)
        rgb = cmap.map(np.where(ok, norm, 0.0), mode=pg.ColorMap.BYTE)[:, :3]
        for r, c, good in zip(rows, rgb, ok):
            r["color"] = tuple(int(k) for k in c) if good else MISSING
        brushes = [pg.mkBrush(*r["color"]) for r in rows]

        if mode == GRID:
            side = 0.94
            self.cells.setOpts(x0=xy[:, 0] - side / 2, y0=xy[:, 1] - side / 2, width=side, height=side,
                               brushes=brushes, pen=pg.mkPen(EDGE, width=1))
            self._radius = side / 2
            self.select_mark.setSymbol("s")
            mark = side
            self.showAxes(False)
        else:
            gap = _spacing(xy)
            round_head = head and layout.subject not in MAP_FLAT
            if round_head:                          # the head drawing says where things are
                self.showAxes(False)
            else:
                self.showAxes(True)
                ax, unit_xy = (MAP_AXES[layout.subject][:2], "mm") if head else (("x", "y"), "µm")
                self.plotItem.setLabel("bottom", ax[0], units=unit_xy)
                self.plotItem.setLabel("left", ax[1], units=unit_xy)
            if mode == SMOOTH and ok.sum() >= 2:
                pad = gap * 0.6
                if head:
                    rect = head_rect(xy, radius, round_head, pad)
                else:
                    rect = QRectF(xy[:, 0].min() - pad, xy[:, 1].min() - pad,
                                  np.ptp(xy[:, 0]) + 2 * pad, np.ptp(xy[:, 1]) + 2 * pad)
                img = smooth_image(xy[ok], vals[ok], rect)
                if round_head:                      # the head only: outside the circle stays blank
                    r = rect.width() / 2
                    gx = np.linspace(rect.left(), rect.right(), img.shape[0])
                    gy = np.linspace(rect.top(), rect.bottom(), img.shape[1])
                    img = np.where(np.hypot(gx[:, None], gy[None, :]) <= r, img, np.nan)
                elif head:                          # rat / mouse / picture: around the electrodes only
                    img = np.where(near_electrodes(xy[ok], rect, img.shape, pad), img, np.nan)
                self.image.setImage(np.ascontiguousarray(img), autoLevels=False, levels=(lo, hi))
                self.image.setColorMap(cmap)
                self.image.setRect(rect)
                self.image.setVisible(True)
                size = gap * 0.3
            elif head and not round_head:           # small dots: the skull / picture stays visible
                size = max(layout.contact_size, gap * 0.25)
            else:
                size = gap * 0.85
            self.dots.setData(x=xy[:, 0], y=xy[:, 1], size=size, symbol="o", brush=brushes,
                              pen=pg.mkPen((90, 90, 90) if mode == SMOOTH else EDGE, width=1))
            self._radius = max(size / 2, gap * 0.45)
            self.select_mark.setSymbol("o")
            mark = max(size, gap * 0.85 if mode != SMOOTH else size * 1.6)
        self._mark_size = mark

        if labels != LABELS_NONE:
            font = QFont()
            font.setPointSize(8)
            for r in rows:
                parts = []
                if labels in (LABELS_CH, LABELS_BOTH):
                    parts.append(r["label"])
                if labels in (LABELS_VAL, LABELS_BOTH):
                    parts.append(fmt(r["value"]))
                light = (0.299 * r["color"][0] + 0.587 * r["color"][1] + 0.114 * r["color"][2]) > 140
                t = pg.TextItem("\n".join(parts), color="#212121" if (light or mode == SMOOTH) else "w",
                                anchor=(0.5, 0.5))
                t.setFont(font)
                t.setPos(r["x"], r["y"] - (self._radius * 1.2 if mode == SMOOTH else 0))
                self.addItem(t)
                self.texts.append(t)
        self.drawn = rows
        self.plotItem.autoRange(padding=0.04)
        self.select(self.selected)

    # electrode under the mouse ----------------------------------------------------------------------
    def electrode_at(self, x: float, y: float) -> dict | None:
        if not self.drawn:
            return None
        xy = np.array([[r["x"], r["y"]] for r in self.drawn])
        d = np.hypot(xy[:, 0] - x, xy[:, 1] - y)
        if self.mode == GRID:
            d = np.maximum(np.abs(xy[:, 0] - x), np.abs(xy[:, 1] - y))
        i = int(np.argmin(d))
        return self.drawn[i] if d[i] <= self._radius * 1.05 else None

    def text_of(self, r: dict) -> str:
        name = f" ({r['label']})" if r.get("label") and r["label"] != str(r["channel"]) else ""
        return f"Channel {r['channel']}{name}: {fmt(r['value']) if r['present'] else 'no value'}"

    def select(self, channel):
        """Outline this channel's electrode (None = no outline)."""
        self.selected = channel
        r = next((r for r in self.drawn if channel is not None and str(r["channel"]) == str(channel)), None)
        if r is None:
            self.select_mark.setData([])
        else:
            self.select_mark.setData(x=[r["x"]], y=[r["y"]], size=getattr(self, "_mark_size", 1.0),
                                     brush=None, pen=SELECT_PEN)

    def _moved(self, pos):
        vb = self.plotItem.vb
        if not vb.sceneBoundingRect().contains(pos):
            self.hovered.emit("")
            return
        p = vb.mapSceneToView(pos)
        r = self.electrode_at(p.x(), p.y())
        text = self.text_of(r) if r is not None else ""
        self.hovered.emit(text)
        if text:
            QToolTip.showText(QCursor.pos(), text, self)
        else:
            QToolTip.hideText()

    def _clicked(self, ev):
        if ev.button() != Qt.LeftButton:
            return
        p = self.plotItem.vb.mapSceneToView(ev.scenePos())
        r = self.electrode_at(p.x(), p.y())
        if r is not None:
            self.select(r["channel"])
            self.channelClicked.emit(r["channel"])


class ElectrodeMapView(QWidget):
    """ElectrodeMap with its display controls. The views call `set_values(channels, values, title, unit)`."""

    channelClicked = Signal(object)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.channels: list = []
        self.values = np.zeros(0)
        self.title = self.unit = ""
        self.map = ElectrodeMap()
        self.map.channelClicked.connect(self.channelClicked.emit)
        self.names: list | None = None
        self.picker = ChannelMapPicker(kinds=(MAP_PROBE, MAP_HEAD))
        self.picker.changed.connect(self.redraw)
        self.mode = QComboBox()
        self.mode.addItems(MODES)
        self.mode.setToolTip("Grid cells: one square per cell of a probe map. Electrode positions: circles at the "
                             "electrodes' places. Smooth map: values filled in between the electrodes (over the "
                             "whole head on a human or monkey head map).")
        self.cmap = QComboBox()
        self.cmap.addItems(list(COLORMAPS))
        self.range = QComboBox()
        self.range.addItems([RANGE_AUTO, RANGE_SYM, RANGE_FIXED])
        self.range.setToolTip("Which values get the two ends of the colour bar")
        self.lo, self.hi = QDoubleSpinBox(), QDoubleSpinBox()
        for w in (self.lo, self.hi):
            w.setRange(-1e12, 1e12)
            w.setDecimals(4)
            w.setKeyboardTracking(False)
            w.setEnabled(False)
            w.valueChanged.connect(self.redraw)
        self.log = QCheckBox("Log colour scale")
        self.log.setToolTip("Colour by log10 of the value (for powers and rates); values ≤ 0 are grey")
        self.labels = QComboBox()
        self.labels.addItems([LABELS_NONE, LABELS_CH, LABELS_VAL, LABELS_BOTH])
        self.labels.setToolTip("Text written on every electrode (hover over one to see it anyway)")
        for box in (self.mode, self.cmap, self.labels):
            box.currentIndexChanged.connect(self.redraw)
        self.range.currentIndexChanged.connect(self._range_changed)
        self.log.toggled.connect(self.redraw)
        self.info = QLabel(" ")
        self.info.setStyleSheet("color:#607d8b; padding:2px 4px;")
        self.map.hovered.connect(lambda t: self.info.setText(t or self._summary))
        self._summary = ""

        row1 = QHBoxLayout()
        row1.setContentsMargins(4, 2, 4, 2)
        row1.addWidget(self.picker)
        for text, w in (("Draw as", self.mode), ("Labels", self.labels)):
            row1.addWidget(QLabel(text))
            row1.addWidget(w)
        row1.addStretch()
        row2 = QHBoxLayout()
        row2.setContentsMargins(4, 2, 4, 2)
        for text, w in (("Colours", self.cmap), ("Range", self.range)):
            row2.addWidget(QLabel(text))
            row2.addWidget(w)
        row2.addWidget(self.lo)
        row2.addWidget(QLabel("to"))
        row2.addWidget(self.hi)
        row2.addWidget(self.log)
        row2.addStretch()
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addLayout(row1)
        lay.addLayout(row2)
        lay.addWidget(self.map, 1)
        lay.addWidget(self.info)

    def set_values(self, channels: list, values, title: str = "", unit: str = "", electrodes: dict | None = None,
                   names: list | None = None):
        """New values (one per channel, NaN = none); keeps every display choice. `electrodes`: what the recording's
        file says about the channels (offers its positions as a map). `names`: the channels' names (head maps
        matched by electrode name; text channel ids such as "Fz" count as names)."""
        names = channel_names(list(channels), names)
        new = (list(channels) != list(self.channels) or names != self.names
               or (electrodes or {}) != (getattr(self, "_electrodes", None) or {}))
        self.channels, self.values = list(channels), np.asarray(values, dtype=float)
        self.title, self.unit = title, unit
        self._electrodes = electrodes
        self.names = names
        if new or not self.picker.layouts:
            self.picker.set_channels(self.channels, electrodes=electrodes or {}, names=names or [])
        self.redraw()

    def shown_values(self) -> np.ndarray:
        v = self.values
        if self.log.isChecked():
            with np.errstate(divide="ignore", invalid="ignore"):
                v = np.where(v > 0, np.log10(np.where(v > 0, v, 1.0)), np.nan)
        return v

    def auto_levels(self) -> tuple[float, float]:
        v = self.shown_values()
        v = v[np.isfinite(v)]
        if not v.size:
            return 0.0, 1.0
        if self.range.currentText() == RANGE_SYM:
            m = float(np.abs(v).max()) or 1.0
            return -m, m
        return float(v.min()), float(v.max())

    def _range_changed(self):
        fixed = self.range.currentText() == RANGE_FIXED
        for w in (self.lo, self.hi):
            w.setEnabled(fixed)
        if fixed:                                   # start from what is shown now
            lo, hi = self.auto_levels()
            span = abs(hi - lo) or abs(hi) or 1.0
            dec = int(min(10, max(2, 3 - math.floor(math.log10(span)))))
            for w, v in ((self.lo, lo), (self.hi, hi)):
                w.blockSignals(True)
                w.setDecimals(dec)
                w.setSingleStep(10 ** -max(0, dec - 2))
                w.setValue(v)
                w.blockSignals(False)
        self.redraw()

    def redraw(self):
        if self.range.currentText() == RANGE_FIXED:
            levels = (self.lo.value(), self.hi.value())
        else:
            levels = self.auto_levels()
        unit = f"log10 {self.unit}".strip() if self.log.isChecked() else self.unit
        layout = self.picker.current()
        head = layout is not None and layout.kind == MAP_HEAD
        grid_item = self.mode.model().item(MODES.index(GRID))
        if grid_item is not None:
            grid_item.setEnabled(not head)
            grid_item.setToolTip("Head maps have no grid cells: their electrodes are drawn at their places" if head
                                 else "")
        self.map.show_values(layout, self.channels, self.shown_values(), self.mode.currentText(),
                             COLORMAPS[self.cmap.currentText()], levels, self.labels.currentText(),
                             self.title, unit, names=self.names)
        n = int(sum(r["present"] for r in self.map.drawn))
        missing = len(self.map.drawn) - n
        on = {i for _, i in placed(layout, self.channels, self.names)} if layout is not None else set()
        outside = sum(1 for i in range(len(self.channels)) if i not in on)
        parts = [f"{n} electrodes with a value"]
        if missing:
            parts.append(f"{missing} without (grey)")
        if outside > 0:
            parts.append(f"{outside} channels not on this map")
        self._summary = ", ".join(parts) + " — hover over an electrode for its value, click to select its channel."
        self.info.setText(self._summary)

    def select(self, channel):
        self.map.select(channel)
