"""Figure style for the Pro editor: size, resolution, fonts, colours, axes. "My default style" is kept
between sessions (QSettings); the figure-specific parts (name, title, ranges, colours of one plot) are not.
"""
from __future__ import annotations

import dataclasses
import json
from dataclasses import dataclass, field

from PySide6.QtCore import QSettings

# (name, width mm, height mm or None to keep the plot's shape)
SIZE_PRESETS = [
    ("Journal — 1 column (85 mm)", 85.0, None),
    ("Journal — 1.5 columns (114 mm)", 114.0, None),
    ("Journal — 2 columns (174 mm)", 174.0, None),
    ("Slide 16:9 (254 × 143 mm)", 254.0, 143.0),
    ("A4 width (190 mm)", 190.0, None),
    ("Custom", None, None),
]
FORMATS = [("png", "PNG image"), ("tiff", "TIFF image (journals)"), ("svg", "SVG (vector, editable)"),
           ("pdf", "PDF (vector)")]
DPIS = (150, 300, 600, 1200)
FONTS = ("Arial", "Helvetica", "Calibri", "Times New Roman", "DejaVu Sans")
COLORMAPS = ("as shown", "viridis", "magma", "inferno", "plasma", "cividis", "jet", "gray", "RdBu_r")
COLOR_MODES = (("shown", "As shown"), ("black", "All black"), ("custom", "Choose per line"))
AXES_MODES = (("axes", "Axes with ticks"), ("scalebar", "Scale bars (no x / y axes)"), ("none", "No axes"))

_KEY = "figure/style"
_PERSIST = ("preset", "width_mm", "height_mm", "keep_shape", "dpi", "format", "font", "font_size", "line_width",
            "color_mode", "box", "ticks_out", "grid", "axes_mode", "show_spans", "show_reflines", "show_bars",
            "show_text", "colorbar", "legend", "transparent")


@dataclass
class FigureStyle:
    # file
    name: str = "figure"
    category: str = ""
    format: str = "png"
    dpi: int = 300
    # size
    preset: str = SIZE_PRESETS[0][0]
    width_mm: float = 85.0
    height_mm: float = 60.0
    keep_shape: bool = True           # height follows the plot's shape on screen
    # text
    font: str = "Arial"
    font_size: float = 8.0
    title: str | None = None          # None = the plot's own
    x_label: str | None = None
    y_label: str | None = None
    # axes
    x_min: float | None = None        # None = as shown
    x_max: float | None = None
    y_min: float | None = None
    y_max: float | None = None
    axes_mode: str = "axes"
    box: bool = False                 # False: open axes (no top / right lines)
    ticks_out: bool = True
    grid: bool = False
    # content
    line_width: float = 0.75          # pt for a 1 px line on screen
    color_mode: str = "shown"
    colors: dict = field(default_factory=dict)    # line index (str) -> "#rrggbb" (color_mode "custom")
    hidden: list = field(default_factory=list)    # line indices not drawn
    show_spans: bool = True           # artifacts / shaded ranges
    show_reflines: bool = True        # thresholds / marker lines
    show_bars: bool = True            # spike boxes, bars
    show_text: bool = True
    colormap: str = "as shown"
    colorbar: bool = False
    legend: bool = False
    transparent: bool = False

    @property
    def size_in(self) -> tuple[float, float]:
        return self.width_mm / 25.4, self.height_mm / 25.4

    def copy(self, **changes) -> "FigureStyle":
        return dataclasses.replace(self, colors=dict(self.colors), hidden=list(self.hidden), **changes)


def load_default() -> FigureStyle:
    s = FigureStyle()
    try:
        saved = json.loads(QSettings("NIMS Neuro", "NIMS Neuro").value(_KEY, "{}", type=str) or "{}")
    except (ValueError, TypeError):
        saved = {}
    for k in _PERSIST:
        if k in saved:
            setattr(s, k, type(getattr(s, k))(saved[k]) if getattr(s, k) is not None else saved[k])
    return s


def save_default(s: FigureStyle):
    QSettings("NIMS Neuro", "NIMS Neuro").setValue(_KEY, json.dumps({k: getattr(s, k) for k in _PERSIST}))
