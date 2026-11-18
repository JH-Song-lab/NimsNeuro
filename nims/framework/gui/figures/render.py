"""Redraw a PlotSpec (nims/framework/gui/figures/extract.py) with matplotlib in a FigureStyle, and save it.

    fig = render(spec, style)          # matplotlib Figure of exactly style.width_mm x style.height_mm
    save(spec, style, path)            # PNG / TIFF / SVG / PDF at style.dpi
    preview_png(spec, style, max_px)   # small PNG bytes for the editor preview

Long curves are thinned to the output resolution keeping each pixel column's min and max (the same
peak downsampling the screen uses), so a 30-minute recording still gives a small SVG / PDF.
Text stays text in SVG (editable) and PDF uses TrueType fonts (journal requirement).
Points sized in data units (electrodes in µm) are drawn as circles / squares of that size; a plot with a locked
aspect ratio keeps it (squares stay square); "Colour bar" draws the image's colour bar, or else the plot's own
colour scale (spec.colorscale: coloured cells / points of a map), with its label.
"""
from __future__ import annotations

import io
import logging
import math
import re

import numpy as np

from .extract import Band, Bars, ColorScale, Image, Line, PlotSpec, Points, RefLine, Span, Text
from .style import FigureStyle

logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)   # missing fonts fall back quietly


def _mpl():
    import matplotlib
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    return matplotlib, Figure, FigureCanvasAgg


# helpers ----------------------------------------------------------------------------------------------
def thin(x: np.ndarray, y: np.ndarray, lo: float, hi: float, bins: int):
    """Clip a long increasing curve to [lo, hi] and keep min / max per bin."""
    n = len(x)
    if n < 4 * bins or not (np.isfinite(x[0]) and np.isfinite(x[-1])):
        return x, y
    step = max(1, n // 2000)
    if np.any(np.diff(x[::step]) < 0):
        return x, y                      # not a time series (e.g. overlaid snippets)
    i0 = max(0, int(np.searchsorted(x, lo)) - 1)
    i1 = min(n, int(np.searchsorted(x, hi)) + 1)
    x, y = x[i0:i1], y[i0:i1]
    if len(x) < 4 * bins:
        return x, y
    per = len(x) // bins
    m = per * bins
    xs, ys = x[:m].reshape(bins, per), y[:m].reshape(bins, per)
    filled = np.where(np.isnan(ys), np.nanmean(ys) if np.isfinite(np.nanmean(ys)) else 0.0, ys)
    imin, imax = filled.argmin(axis=1), filled.argmax(axis=1)
    first = np.minimum(imin, imax)
    second = np.maximum(imin, imax)
    r = np.arange(bins)
    ox = np.column_stack([xs[r, first], xs[r, second]]).ravel()
    oy = np.column_stack([ys[r, first], ys[r, second]]).ravel()
    return np.concatenate([ox, x[m:]]), np.concatenate([oy, y[m:]])


def nice_length(target: float) -> float:
    """1, 2 or 5 × 10^k, not above `target`."""
    if not (target > 0 and math.isfinite(target)):
        return 1.0
    k = math.floor(math.log10(target))
    for f in (5, 2, 1):
        if f * 10 ** k <= target:
            return f * 10 ** k
    return 10 ** k


def unit_of(axis) -> str:
    if axis.units:
        return axis.units
    m = re.search(r"\(([^()]+)\)\s*$", axis.label)
    return m.group(1) if m else ""


def bar_text(length: float, unit: str) -> str:
    if unit == "s" and length < 1:
        return f"{length * 1000:g} ms"
    return f"{length:g} {unit}".strip()


def line_color(i: int, line: Line, style: FigureStyle):
    if line.color is None:
        return None
    if style.color_mode == "black":
        return (0.0, 0.0, 0.0, line.color[3])
    if style.color_mode == "custom" and str(i) in style.colors:
        return style.colors[str(i)]
    return line.color


# drawing ----------------------------------------------------------------------------------------------
def render(spec: PlotSpec, style: FigureStyle):
    matplotlib, Figure, FigureCanvasAgg = _mpl()
    rc = {"font.family": [style.font, "DejaVu Sans"], "font.size": style.font_size,
          "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
          "xtick.direction": "out" if style.ticks_out else "in",
          "ytick.direction": "out" if style.ticks_out else "in",
          "svg.fonttype": "none", "pdf.fonttype": 42, "ps.fonttype": 42}
    with matplotlib.rc_context(rc):
        fig = Figure(figsize=style.size_in, dpi=style.dpi, layout="constrained")
        FigureCanvasAgg(fig)
        ax = fig.add_subplot()
        _draw(ax, fig, spec, style)
    return fig


def _draw(ax, fig, spec: PlotSpec, style: FigureStyle):
    from matplotlib.collections import PolyCollection
    from matplotlib.colors import ListedColormap
    from matplotlib.transforms import blended_transform_factory

    x0 = style.x_min if style.x_min is not None else spec.xrange[0]
    x1 = style.x_max if style.x_max is not None else spec.xrange[1]
    y0 = style.y_min if style.y_min is not None else spec.yrange[0]
    y1 = style.y_max if style.y_max is not None else spec.yrange[1]
    px = style.size_in[0] * style.dpi
    bins = max(1000, int(px * 1.5))
    lw_scale = style.line_width
    hidden = set(style.hidden)
    image = None
    line_i = -1
    for z, it in enumerate(spec.items):
        if isinstance(it, Line):
            line_i += 1
            if line_i in hidden:
                continue
            x, y = thin(it.x, it.y, min(x0, x1), max(x0, x1), bins)
            color = line_color(line_i, it, style)
            kw = dict(zorder=z, label=it.name or None)
            if it.marker:
                kw.update(marker=it.marker, markersize=it.marker_size * 0.6,
                          markerfacecolor=it.marker_color or color, markeredgewidth=0)
            ax.plot(x, y, color=color or "none", linewidth=lw_scale * it.width if color else 0,
                    linestyle=it.style if color else "none", **kw)
            if it.fill_level is not None and it.fill_color is not None:
                ax.fill_between(x, y, it.fill_level, color=it.fill_color, linewidth=0, zorder=z - 0.5)
        elif isinstance(it, Band):
            ok = np.isfinite(it.x) & np.isfinite(it.lo) & np.isfinite(it.hi)
            ax.fill_between(it.x, it.lo, it.hi, where=ok, color=it.color, linewidth=0, zorder=z)
        elif isinstance(it, Points) and it.data_units:
            ax.add_collection(_data_unit_markers(ax, it, z))
        elif isinstance(it, Points):
            ax.scatter(it.x, it.y, s=(it.size * 0.6) ** 2, c=it.colors, marker=it.marker,
                       edgecolors=it.edge or "none", linewidths=0.3, zorder=z, label=it.name or None)
        elif isinstance(it, Bars) and style.show_bars:
            verts = np.stack([np.column_stack([it.x0, it.y0]), np.column_stack([it.x0 + it.w, it.y0]),
                              np.column_stack([it.x0 + it.w, it.y0 + it.h]), np.column_stack([it.x0, it.y0 + it.h])],
                             axis=1)
            ax.add_collection(PolyCollection(verts, facecolors=it.colors, edgecolors=it.edge or "none",
                                             linewidths=0.4 if it.edge else 0, zorder=z))
        elif isinstance(it, Span) and style.show_spans:
            (ax.axvspan if it.vertical else ax.axhspan)(it.a, it.b, color=it.color, linewidth=0, zorder=z)
        elif isinstance(it, RefLine) and style.show_reflines:
            (ax.axhline if it.horizontal else ax.axvline)(it.value, color=it.color, linewidth=lw_scale * it.width,
                                                          linestyle=it.style, zorder=z)
            if it.label and it.horizontal:
                lab = ax.text(0.01, it.value, it.label, color=it.color, fontsize=style.font_size * 0.8,
                              va="bottom", transform=blended_transform_factory(ax.transAxes, ax.transData),
                              zorder=z, clip_on=True)
                lab.set_in_layout(False)
        elif isinstance(it, Image):
            data = it.data
            if data.ndim == 2:
                if style.colormap != "as shown":
                    cmap = style.colormap
                elif it.lut is not None:
                    cmap = ListedColormap(np.clip(it.lut, 0, 1))
                else:
                    cmap = "gray"            # pyqtgraph shows an image without a colour table in grey
                lv = it.levels or (float(np.nanmin(data)), float(np.nanmax(data)))
                image = ax.imshow(data, extent=it.extent, origin="lower", aspect="auto", cmap=cmap,
                                  vmin=lv[0], vmax=lv[1], interpolation="nearest", zorder=z)
            else:
                rgb = data if data.dtype == np.uint8 else np.clip(data / max(float(np.nanmax(data)), 1e-12), 0, 1)
                ax.imshow(rgb, extent=it.extent, origin="lower", aspect="auto", interpolation="nearest", zorder=z)
        elif isinstance(it, Text) and style.show_text:
            ax.text(it.x, it.y, it.text, color=it.color, ha=it.ha, va=it.va, fontsize=style.font_size * 0.9,
                    zorder=z)

    if spec.x.log:
        ax.set_xscale("log")
    if spec.y.log:
        ax.set_yscale("log")
    ax.set_xlim(x0, x1)
    ax.set_ylim((y1, y0) if spec.y_inverted else (y0, y1))
    if spec.aspect_locked:
        ax.set_aspect("equal", adjustable="box")    # keep the ranges; the axes box takes the data's shape
    title = spec.title if style.title is None else style.title
    if title:
        ax.set_title(title, fontsize=style.font_size * 1.1)
    xl = spec.x.text if style.x_label is None else style.x_label
    yl = spec.y.text if style.y_label is None else style.y_label
    lo, hi = min(y0, y1), max(y0, y1)
    if spec.y.ticks:
        ticks = [(v, t) for v, t in spec.y.ticks if lo <= v <= hi]
        ax.set_yticks([v for v, _ in ticks], [t for _, t in ticks])
    if spec.x.ticks:
        ticks = [(v, t) for v, t in spec.x.ticks if min(x0, x1) <= v <= max(x0, x1)]
        ax.set_xticks([v for v, _ in ticks], [t for _, t in ticks])
    for side in ("top", "right"):
        ax.spines[side].set_visible(style.box)
    if style.grid:
        ax.grid(True, linewidth=0.3, alpha=0.5)

    if style.axes_mode == "none":
        ax.set_axis_off()
    elif style.axes_mode == "scalebar":
        _scale_bars(ax, spec, style, (x0, x1), (lo, hi))
    else:
        if spec.x.visible:
            ax.set_xlabel(xl)
        else:
            ax.xaxis.set_visible(False)
            ax.spines["bottom"].set_visible(False)
        if spec.y.visible:
            ax.set_ylabel(yl)
        else:
            ax.yaxis.set_visible(False)
            ax.spines["left"].set_visible(False)
    scale = spec.colorscale
    if style.colorbar and (image is not None or scale is not None):
        mappable = image if image is not None else _scale_mappable(scale)
        cb = fig.colorbar(mappable, ax=ax, fraction=0.05, pad=0.02)
        cb.ax.tick_params(labelsize=style.font_size * 0.85)
        if scale is not None and scale.label:
            cb.set_label(scale.label, fontsize=style.font_size * 0.9)
    if style.legend and any(getattr(i, "name", "") for i in spec.items):
        ax.legend(frameon=False, fontsize=style.font_size * 0.85)


def _data_unit_markers(ax, it: Points, z: float):
    """Points whose size is a diameter in data units: circles (or squares) of exactly that size."""
    from matplotlib.collections import EllipseCollection, PolyCollection
    kw = dict(facecolors=it.colors, edgecolors=it.edge or "none", linewidths=0.4 if it.edge else 0, zorder=z)
    if it.marker == "s":
        h = it.size / 2
        verts = np.stack([np.column_stack([it.x - h, it.y - h]), np.column_stack([it.x + h, it.y - h]),
                          np.column_stack([it.x + h, it.y + h]), np.column_stack([it.x - h, it.y + h])], axis=1)
        return PolyCollection(verts, **kw)
    return EllipseCollection(it.size, it.size, np.zeros(len(it.x)), units="xy", offsets=np.column_stack([it.x, it.y]),
                             offset_transform=ax.transData, **kw)


def _scale_mappable(scale: ColorScale):
    """A colour-bar source for a plot's own colour scale (no image)."""
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import ListedColormap, Normalize
    return ScalarMappable(norm=Normalize(*scale.levels), cmap=ListedColormap(np.clip(scale.lut, 0, 1)))


def _scale_bars(ax, spec, style: FigureStyle, xr, yr):
    """Hide the x / y axes (keep channel names on the left) and draw a time bar and an amplitude bar."""
    keep_names = bool(spec.y.ticks)
    for side in ("top", "right", "bottom", "left"):
        ax.spines[side].set_visible(False)
    ax.tick_params(axis="x", bottom=False, labelbottom=False)
    ax.tick_params(axis="y", left=False, labelleft=keep_names)
    xs, ys = abs(xr[1] - xr[0]), yr[1] - yr[0]
    lx, ly = nice_length(0.2 * xs), nice_length(0.2 * ys)
    x_end = max(xr) - 0.02 * xs
    y_b = yr[0] + 0.04 * ys
    lw = max(1.0, style.line_width * 1.6)
    kw = dict(color="black", linewidth=lw, solid_capstyle="butt", clip_on=False, zorder=1000)
    ax.plot([x_end - lx, x_end], [y_b, y_b], **kw)
    ax.plot([x_end, x_end], [y_b, y_b + ly], **kw)
    fs = style.font_size * 0.9
    ax.text(x_end - lx / 2, y_b - 0.015 * ys, bar_text(lx, unit_of(spec.x)), ha="center", va="top", fontsize=fs,
            zorder=1000)
    ax.text(x_end + 0.008 * xs, y_b + ly / 2, bar_text(ly, unit_of(spec.y)), ha="left", va="center", fontsize=fs,
            zorder=1000)


# output -----------------------------------------------------------------------------------------------
def save(spec: PlotSpec, style: FigureStyle, path: str) -> str:
    fig = render(spec, style)
    kw = {}
    if style.format == "tiff":
        kw["pil_kwargs"] = {"compression": "tiff_lzw"}
    fig.savefig(path, dpi=style.dpi, format=style.format, transparent=style.transparent,
                facecolor="none" if style.transparent else "white", **kw)
    return path


def preview_png(spec: PlotSpec, style: FigureStyle, max_w: int, max_h: int) -> bytes:
    """The figure as a PNG that fits max_w x max_h pixels (same layout as the saved file)."""
    w_in, h_in = style.size_in
    dpi = max(20.0, min(max_w / w_in, max_h / h_in, 200.0))
    fig = render(spec, style.copy(dpi=int(dpi)))
    buf = io.BytesIO()
    fig.savefig(buf, dpi=dpi, format="png", transparent=style.transparent,
                facecolor="none" if style.transparent else "white")
    return buf.getvalue()
