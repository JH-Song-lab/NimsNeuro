"""The head seen from above, drawn behind a head map's electrodes (channel map editor, topomaps).

    outline_items(cmap, radius)   pyqtgraph items for the map's subject (radius: from top_view)
        human     the head circle (the equator of nims.framework.datatype.channel_map.top_view), nose and ears
        monkey    the head circle, a short muzzle in front and round ears at the sides
        rat/mouse the head from above in mm around bregma (0, 0): snout, eyes, ears, with bregma and lambda marked
                  (lambda: LAMBDA_AP). A schematic, not an atlas drawing: it shows where the electrodes sit.
        other     the user's picture (picture_item), or nothing when it cannot be read
Add the items to a plot, and remove them before drawing again.
"""
from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QRectF
from PySide6.QtGui import QImage

from nims.framework.datatype.channel_map import LAMBDA_AP, MONKEY, MOUSE, OTHER, RAT

OUTLINE = "#78909c"
MARK = "#c62828"

# right half of a rat's head from above, (ML, AP) mm from bregma: snout tip → back of the skull
_RAT_HALF = np.array([[0.0, 21.0], [1.6, 20.6], [2.8, 18.5], [3.8, 14.5], [5.0, 9.5], [7.2, 4.0], [9.6, -1.0],
                      [10.8, -4.5], [10.6, -8.0], [8.8, -11.0], [5.5, -13.0], [0.0, -13.8]])
_SCALE = {RAT: 1.0, MOUSE: 0.5}        # a mouse's head is about half a rat's (bregma–lambda 4.2 vs 9 mm)


def _curve(x, y, pen):
    it = pg.PlotCurveItem(np.asarray(x, float), np.asarray(y, float), pen=pen)
    it.setZValue(-5)
    return it


def _loop(cx, cy, rx, ry, pen, n=61):
    t = np.linspace(0, 2 * np.pi, n)
    return _curve(cx + rx * np.cos(t), cy + ry * np.sin(t), pen)


def head_outline(radius: float, color: str = OUTLINE, width: float = 1.5) -> list:
    """A human head: circle, nose, ears."""
    r = float(radius)
    pen = pg.mkPen(color, width=width)
    t = np.linspace(0, 2 * np.pi, 181)
    items = [_curve(r * np.cos(t), r * np.sin(t), pen),
             _curve(np.array([-0.09, 0.0, 0.09]) * r, np.array([0.995, 1.11, 0.995]) * r, pen)]
    # an ear: a narrow loop just outside the circle, from a bit above to a bit below the middle
    ey = np.array([0.09, 0.12, 0.10, 0.02, -0.08, -0.16, -0.19, -0.17]) * r
    ex = np.array([0.0, 0.035, 0.07, 0.085, 0.08, 0.06, 0.03, 0.0]) * r + r
    return items + [_curve(ex, ey, pen), _curve(-ex, ey, pen)]


def monkey_outline(radius: float, color: str = OUTLINE, width: float = 1.5) -> list:
    """A macaque's head: circle, a short muzzle in front, round ears at the sides."""
    r = float(radius)
    pen = pg.mkPen(color, width=width)
    t = np.linspace(0, 2 * np.pi, 181)
    a = np.linspace(np.radians(68), np.radians(112), 41)          # the muzzle: a rounded bump over the front
    bump = 1.0 + 0.16 * np.sin((a - a[0]) / (a[-1] - a[0]) * np.pi) ** 0.7
    return [_curve(r * np.cos(t), r * np.sin(t), pen), _curve(r * bump * np.cos(a), r * bump * np.sin(a), pen),
            _loop(1.08 * r, -0.05 * r, 0.11 * r, 0.16 * r, pen), _loop(-1.08 * r, -0.05 * r, 0.11 * r, 0.16 * r, pen)]


def rodent_outline(subject: str, color: str = OUTLINE, width: float = 1.5) -> list:
    """A rat's or a mouse's head from above in mm around bregma, with bregma and lambda marked."""
    s = _SCALE.get(subject, 1.0)
    pen = pg.mkPen(color, width=width)
    half = _RAT_HALF * s
    xy = np.vstack([half, half[::-1] * [-1, 1]])
    items = [_curve(xy[:, 0], xy[:, 1], pen),
             _loop(6.2 * s, 6.5 * s, 1.3 * s, 0.9 * s, pen), _loop(-6.2 * s, 6.5 * s, 1.3 * s, 0.9 * s, pen),   # eyes
             _loop(11.6 * s, -7.0 * s, 2.0 * s, 3.2 * s, pen), _loop(-11.6 * s, -7.0 * s, 2.0 * s, 3.2 * s, pen)]  # ears
    mark = pg.mkPen(MARK, width=1.2)
    k = 0.9 * s
    for ap, text in ((0.0, "bregma"), (LAMBDA_AP.get(subject, -9.0 * s), "lambda")):
        items += [_curve([-k, k], [ap, ap], mark), _curve([0, 0], [ap - k, ap + k], mark)]
        label = pg.TextItem(text, color=MARK, anchor=(0, 0.5))
        label.setPos(k * 1.3, ap)
        label.setZValue(-4)
        items.append(label)
    return items


def picture_item(cmap) -> pg.ImageItem | None:
    """The map's picture, spanning x 0 … image_width mm and y 0 … its height (None when it cannot be read)."""
    img = QImage(cmap.image or "")
    if img.isNull():
        return None
    img = img.convertToFormat(QImage.Format_RGBA8888)
    h, w = img.height(), img.width()
    arr = np.array(img.constBits(), dtype=np.uint8).reshape(h, img.bytesPerLine())[:, : w * 4].reshape(h, w, 4)
    item = pg.ImageItem(arr[::-1].copy(), axisOrder="row-major")      # row 0 of the picture at the top
    width = float(cmap.image_width) or 100.0
    item.setRect(QRectF(0.0, 0.0, width, width * h / w))
    item.setZValue(-20)          # under a smooth map (z -10) and the electrodes
    return item


def outline_items(cmap, radius: float) -> list:
    """What to draw behind the electrodes of this head map (see the module docstring)."""
    if cmap.subject == OTHER:
        pic = picture_item(cmap)
        return [pic] if pic is not None else []
    if cmap.subject in (RAT, MOUSE):
        return rodent_outline(cmap.subject)
    if cmap.subject == MONKEY:
        return monkey_outline(radius)
    return head_outline(radius)


__all__ = ["head_outline", "monkey_outline", "outline_items", "picture_item", "rodent_outline"]
