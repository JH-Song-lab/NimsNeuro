"""Light theme of every plot (pyqtgraph) and the shared marking colours.

pyqtgraph draws on black by default; apply() switches every plot to a white background with dark axes
(called when nims.framework.gui is imported). The colours below are chosen to read well on white:
  * series colours (channel_color): up to 8 series (clusters, conditions, bands, small channel
    counts) take CATEGORICAL, a fixed order validated for a white surface (every colour >= 3:1
    contrast; neighbours stay apart for colour-blind readers too). More series (e.g. 32 stacked
    channels, which also carry axis labels) take an even hue sweep at one perceptual lightness
    (OKLCH), so no hue fades out the way pure yellow / cyan do on white
  * artifacts (bad intervals): a clear red band with darker red edges; upstream marks (from an
    earlier block, shown in the manual artifact editor) in orange
  * lines drawn over data (thresholds, means, selection outlines) in dark grey
"""
from __future__ import annotations

import math
from functools import lru_cache

import pyqtgraph as pg
from PySide6.QtCore import Qt
from PySide6.QtGui import QBrush, QColor

BACKGROUND = "w"
FOREGROUND = "#37474f"  # axes, ticks, labels
DARK = "#263238"        # lines drawn over the data
# blue, orange, teal, gold, magenta, green, violet, red: saturated, darkened for thin lines on white
CATEGORICAL = ["#2a78d6", "#d9531e", "#109c86", "#a87200", "#c8457c", "#008300", "#6250d6", "#d03535"]
SWEEP_LIGHTNESS = 0.55  # OKLCH lightness of the hue sweep (>= 3:1 on white for every hue)
SWEEP_CHROMA = 0.16     # saturation of the sweep (reduced per hue where sRGB cannot show it)
SWEEP_START_HUE = 25.0  # red first, then through the rainbow (the legacy order)

ARTIFACT_FILL = (229, 57, 53, 90)
ARTIFACT_EDGE = (198, 40, 40, 220)
UPSTREAM_FILL = (251, 140, 0, 90)
UPSTREAM_EDGE = (230, 81, 0, 220)
BAD_CHANNEL_HATCH = (110, 110, 110, 150)


def apply():
    pg.setConfigOptions(background=BACKGROUND, foreground=FOREGROUND)


def _oklch_to_rgb(lightness: float, chroma: float, hue_deg: float) -> tuple[int, int, int] | None:
    """sRGB 0..255 of an OKLCH colour, or None when it is outside the sRGB gamut."""
    h = math.radians(hue_deg)
    a, b = chroma * math.cos(h), chroma * math.sin(h)
    l_ = (lightness + 0.3963377774 * a + 0.2158037573 * b) ** 3
    m_ = (lightness - 0.1055613458 * a - 0.0638541728 * b) ** 3
    s_ = (lightness - 0.0894841775 * a - 1.2914855480 * b) ** 3
    lin = (4.0767416621 * l_ - 3.3077115913 * m_ + 0.2309699292 * s_,
           -1.2684380046 * l_ + 2.6097574011 * m_ - 0.3413193965 * s_,
           -0.0041960863 * l_ - 0.7034186147 * m_ + 1.7076147010 * s_)
    if any(c < -1e-4 or c > 1 + 1e-4 for c in lin):
        return None
    out = []
    for c in lin:
        c = min(max(c, 0.0), 1.0)
        c = 12.92 * c if c <= 0.0031308 else 1.055 * c ** (1 / 2.4) - 0.055
        out.append(round(255 * c))
    return tuple(out)


@lru_cache(maxsize=64)
def palette(n: int) -> tuple[tuple[int, int, int], ...]:
    """n series colours: the CATEGORICAL order up to 8, else an even OKLCH hue sweep."""
    n = max(int(n), 1)
    if n <= len(CATEGORICAL):
        return tuple(tuple(int(h[k:k + 2], 16) for k in (1, 3, 5)) for h in CATEGORICAL[:n])
    out = []
    for i in range(n):
        hue = SWEEP_START_HUE + 330.0 * i / (n - 1)  # stop short of the start so ends differ
        chroma = SWEEP_CHROMA
        rgb = _oklch_to_rgb(SWEEP_LIGHTNESS, chroma, hue)
        while rgb is None and chroma > 0:
            chroma -= 0.005
            rgb = _oklch_to_rgb(SWEEP_LIGHTNESS, chroma, hue)
        out.append(rgb or (90, 90, 90))
    return tuple(out)


def channel_color(i: int, n: int, alpha: int = 255) -> QColor:
    """Colour of channel / cluster / condition i of n (see `palette`), for a white background."""
    colors = palette(max(n, 1))
    r, g, b = colors[int(i) % len(colors)]
    return QColor(r, g, b, alpha)


def artifact_region(a: float, b: float, upstream: bool = False) -> pg.LinearRegionItem:
    """A fixed band marking a bad interval [a, b] (s)."""
    fill, edge = (UPSTREAM_FILL, UPSTREAM_EDGE) if upstream else (ARTIFACT_FILL, ARTIFACT_EDGE)
    return pg.LinearRegionItem(values=(a, b), orientation="vertical", movable=False, brush=pg.mkBrush(fill),
                               pen=pg.mkPen(edge, width=1))


def bad_channel_brush() -> QBrush:
    return QBrush(QColor(*BAD_CHANNEL_HATCH), Qt.BDiagPattern)
