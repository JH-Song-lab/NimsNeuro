"""The head seen from above, drawn behind a head map's electrodes (channel map editor, topomaps).

head_outline(radius) gives pyqtgraph items: the head circle (the equator of nims.framework.datatype.channel_map.top_view),
the nose at the front (+y) and the ears at the sides. Add them to a plot, and remove them before drawing again.
"""
from __future__ import annotations

import numpy as np
import pyqtgraph as pg

OUTLINE = "#78909c"


def head_outline(radius: float, color: str = OUTLINE, width: float = 1.5) -> list:
    r = float(radius)
    pen = pg.mkPen(color, width=width)
    t = np.linspace(0, 2 * np.pi, 181)
    circle = pg.PlotCurveItem(r * np.cos(t), r * np.sin(t), pen=pen)
    nose = pg.PlotCurveItem(np.array([-0.09, 0.0, 0.09]) * r, np.array([0.995, 1.11, 0.995]) * r, pen=pen)
    # an ear: a narrow loop just outside the circle, from a bit above to a bit below the middle
    ey = np.array([0.09, 0.12, 0.10, 0.02, -0.08, -0.16, -0.19, -0.17]) * r
    ex = np.array([0.0, 0.035, 0.07, 0.085, 0.08, 0.06, 0.03, 0.0]) * r + r
    ears = [pg.PlotCurveItem(ex, ey, pen=pen), pg.PlotCurveItem(-ex, ey, pen=pen)]
    items = [circle, nose] + ears
    for it in items:
        it.setZValue(-5)
    return items


__all__ = ["head_outline"]
