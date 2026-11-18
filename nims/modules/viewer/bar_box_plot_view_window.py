"""Widget of the Bar / box plot view block: one number column of a table per group, as bars, boxes, violins,
points or a mean ± SEM line, with the individual values.

Pick the value column and the group column from the drop-downs (the choice is kept while the data update);
"Split by" divides every group by a second column (side by side, one colour per sub-group, legend) — e.g.
week × animal. Plot: bar ± SEM / SD / 95 % CI, box plot (median, quartiles, whiskers at 1.5 IQR), violin (the
values' density, median line), strip (points only), or mean ± SEM as a line (ordered groups: a time course).
Groups in table order, by name or by mean. "n" writes the count over each group. Below the plot: n / mean / SD /
SEM / median per group. "Export image…" saves the plot to the project's figures folder, as shown or with the
Pro editor (nims/framework/gui/figures; also: right-click the plot).
"""
from __future__ import annotations

import html

import numpy as np
import pandas as pd
import pyqtgraph as pg
from PySide6.QtWidgets import QCheckBox, QComboBox, QHBoxLayout, QLabel, QPushButton, QVBoxLayout, QWidget
from scipy import stats

from nims.framework.datatype import TableData
from nims.modules.viewer.bar_box_plot_view import BLOCK_NAME

from nims.framework.gui.views.registry import register_view
from nims.modlib.internal.plots.plot_helpers import channel_color

NONE = "(none)"
BAR_SEM, BAR_SD, BAR_CI, BOX, VIOLIN, STRIP, LINE = ("Bar: mean ± SEM", "Bar: mean ± SD", "Bar: mean ± 95% CI",
                                                     "Box plot", "Violin", "Strip (values only)", "Line: mean ± SEM")
KINDS = [BAR_SEM, BAR_SD, BAR_CI, BOX, VIOLIN, STRIP, LINE]
ORDERS = ["Table order", "By name", "By mean"]
MAX_GROUPS = 40
SLICES = 40


def _numeric(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c]) and not pd.api.types.is_bool_dtype(df[c])]


def box_stats(v: np.ndarray) -> dict:
    """Quartiles, whiskers (last values within 1.5 IQR of the box) and outliers."""
    q1, med, q3 = np.percentile(v, [25, 50, 75])
    iqr = q3 - q1
    inside = v[(v >= q1 - 1.5 * iqr) & (v <= q3 + 1.5 * iqr)]
    lo, hi = (float(inside.min()), float(inside.max())) if len(inside) else (q1, q3)
    return {"q1": float(q1), "median": float(med), "q3": float(q3), "low": lo, "high": hi,
            "outliers": v[(v < lo) | (v > hi)]}


def spread(v: np.ndarray, kind: str) -> float:
    """Half-length of the error bar: SEM, SD or the 95 % confidence interval of the mean."""
    if len(v) < 2:
        return 0.0
    sd = float(np.std(v, ddof=1))
    if kind == BAR_SD:
        return sd
    sem = sd / np.sqrt(len(v))
    return float(stats.t.ppf(0.975, len(v) - 1) * sem) if kind == BAR_CI else sem


class GroupPlotScope(QWidget):
    def __init__(self, data: TableData, parent=None):
        super().__init__(parent)
        self.value_combo, self.group_combo, self.kind_combo = QComboBox(), QComboBox(), QComboBox()
        self.split_combo, self.order_combo = QComboBox(), QComboBox()
        self.kind_combo.addItems(KINDS)
        self.order_combo.addItems(ORDERS)
        self.points_box = QCheckBox("Show values")
        self.points_box.setChecked(True)
        self.n_box = QCheckBox("n")
        self.n_box.setToolTip("Write the number of values over each group")
        export = QPushButton("Export image…")
        export.clicked.connect(self.export_dialog)
        bar = QHBoxLayout()
        for label, w in (("Value", self.value_combo), ("Group by", self.group_combo), ("Split by", self.split_combo),
                         ("Plot", self.kind_combo), ("Order", self.order_combo)):
            bar.addWidget(QLabel(label))
            bar.addWidget(w)
        bar.addWidget(self.points_box)
        bar.addWidget(self.n_box)
        bar.addStretch()
        bar.addWidget(export)
        self.plot = pg.PlotWidget(background="w")
        self.plot.showGrid(y=True, alpha=0.2)
        self.plot.setMouseEnabled(x=False, y=True)
        self.legend = self.plot.addLegend(offset=(-10, 10))
        self.info = QLabel()
        self.info.setStyleSheet("color:#455a64; padding:2px 4px;")
        self.info.setWordWrap(True)
        lay = QVBoxLayout(self)
        lay.addLayout(bar)
        lay.addWidget(self.plot, 1)
        lay.addWidget(self.info)
        for w in (self.value_combo, self.group_combo, self.kind_combo, self.split_combo, self.order_combo):
            w.currentIndexChanged.connect(lambda *_: self.draw())
        for c in (self.points_box, self.n_box):
            c.toggled.connect(lambda *_: self.draw())
        self.update_data(data)

    # data ---------------------------------------------------------------------------------
    def update_data(self, data: TableData):
        self.data = data
        df = data.df
        numeric = _numeric(df)
        groups = [c for c in df.columns if df[c].nunique(dropna=True) <= MAX_GROUPS]
        value = self.value_combo.currentText() or None
        group = self.group_combo.currentText() or None
        split = self.split_combo.currentText() or NONE
        if value not in numeric:
            value = numeric[0] if numeric else None
        if group not in groups + [NONE]:
            text_cols = [c for c in groups if c not in numeric]
            group = text_cols[0] if text_cols else NONE
        if split not in groups:
            split = NONE
        for combo, items, current in ((self.value_combo, numeric, value), (self.group_combo, [NONE] + groups, group),
                                      (self.split_combo, [NONE] + groups, split)):
            combo.blockSignals(True)
            combo.clear()
            combo.addItems(items)
            if current is not None:
                combo.setCurrentText(current)
            combo.blockSignals(False)
        self.draw()

    def set_columns(self, value: str, group: str | None = None, kind: str | None = None, split: str | None = None):
        """Choose what to plot (tests / scripts)."""
        self.value_combo.setCurrentText(value)
        self.group_combo.setCurrentText(group or NONE)
        self.split_combo.setCurrentText(split or NONE)
        if kind:
            self.kind_combo.setCurrentText(kind)
        self.draw()

    def _split(self, by: str, mask: np.ndarray | None = None) -> list[tuple[str, np.ndarray]]:
        """[(name, finite values)] of the value column for each value of column `by` (rows in `mask`)."""
        df = self.data.df
        value = self.value_combo.currentText()
        v = pd.to_numeric(df[value], errors="coerce").to_numpy(float)
        keep = np.ones(len(df), bool) if mask is None else mask
        if by in ("", NONE) or by not in df.columns:
            x = v[keep]
            return [(value, x[np.isfinite(x)])]
        labels = df[by].map(lambda x: None if pd.isna(x) else str(x))
        out = []
        for g in dict.fromkeys(labels.dropna()):
            x = v[(labels == g).to_numpy() & keep]
            out.append((g, x[np.isfinite(x)]))
        return out

    def groups(self) -> list[tuple[str, np.ndarray]]:
        """[(group name, finite values)] of the chosen columns, in the chosen order."""
        if self.value_combo.currentText() not in self.data.df.columns:
            return []
        out = self._split(self.group_combo.currentText())
        order = self.order_combo.currentText()
        if order == "By name":
            out = sorted(out, key=lambda g: str(g[0]))
        elif order == "By mean":
            out = sorted(out, key=lambda g: float(np.mean(g[1])) if len(g[1]) else np.inf)
        return out

    def split_groups(self) -> list[tuple[str, list[tuple[str, np.ndarray]]]]:
        """[(group, [(sub-group, values)])] when "Split by" is set, else each group as its only sub-group."""
        df = self.data.df
        group, split = self.group_combo.currentText(), self.split_combo.currentText()
        out = []
        for name, values in self.groups():
            if split in ("", NONE) or split not in df.columns:
                out.append((name, [(name, values)]))
                continue
            mask = (np.ones(len(df), bool) if group in ("", NONE) or group not in df.columns
                    else df[group].map(lambda x: None if pd.isna(x) else str(x)).eq(name).to_numpy())
            out.append((name, self._split(split, mask)))
        return out

    # drawing ----------------------------------------------------------------------------------
    def draw(self):
        self.plot.clear()
        self.legend.clear()
        nested = self.split_groups()
        if not nested:
            self.info.setText("This table has no number column to plot.")
            return
        kind = self.kind_combo.currentText()
        subs = list(dict.fromkeys(s for _, parts in nested for s, _ in parts))
        split = self.split_combo.currentText() not in ("", NONE)
        n_sub = len(subs) if split else 1
        width = 0.8 / n_sub
        lines, legend_done = [], set()
        line_pts: dict[str, list] = {}
        for i, (gname, parts) in enumerate(nested):
            for name, v in parts:
                j = subs.index(name) if split else 0
                x = i + (j - (n_sub - 1) / 2) * width
                color = channel_color(j if split else i, n_sub if split else len(nested))
                label = f"{gname} · {name}" if split else gname
                if len(v) == 0:
                    lines.append(f"{html.escape(label)}: no values")
                    continue
                self._draw_one(x, v, color, kind, width * 0.75)
                if split and name not in legend_done:
                    self.legend.addItem(pg.BarGraphItem(x=[0], height=[0], width=0, brush=pg.mkBrush(color)), str(name))
                    legend_done.add(name)
                if kind == LINE:
                    line_pts.setdefault(name, []).append((x, float(np.mean(v)), color))
                if self.n_box.isChecked():
                    t = pg.TextItem(f"n={len(v)}", color="#37474f", anchor=(0.5, 1))
                    t.setPos(x, float(np.max(v)))
                    self.plot.addItem(t)
                mean = float(np.mean(v))
                sd = float(np.std(v, ddof=1)) if len(v) > 1 else 0.0
                sem = sd / np.sqrt(len(v)) if len(v) > 1 else 0.0
                lines.append(f"<b>{html.escape(label)}</b>: n = {len(v)}, mean {mean:.4g}, SD {sd:.4g}, "
                             f"SEM {sem:.4g}, median {np.median(v):.4g}")
        for pts in line_pts.values():                  # the mean ± SEM line joins the groups in order
            xs, ys, color = [p[0] for p in pts], [p[1] for p in pts], pts[0][2]
            self.plot.plot(xs, ys, pen=pg.mkPen(color, width=2))
        self.plot.getAxis("bottom").setTicks([[(i, str(name)) for i, (name, _) in enumerate(nested)]])
        self.plot.setXRange(-0.6, len(nested) - 0.4, padding=0)
        self.plot.setLabel("left", self.value_combo.currentText())
        group = self.group_combo.currentText()
        self.plot.setLabel("bottom", "" if group == NONE else group)
        self.plot.enableAutoRange(axis="y")
        more = f"<br>… {len(lines) - 12} more groups" if len(lines) > 12 else ""
        self.info.setText("<br>".join(lines[:12]) + more)

    def _draw_one(self, x: float, v: np.ndarray, color, kind: str, width: float):
        mean = float(np.mean(v))
        fill = pg.mkColor(color)
        fill.setAlpha(110)
        if kind in (BAR_SEM, BAR_SD, BAR_CI):
            self.plot.addItem(pg.BarGraphItem(x=[x], height=[mean], width=width, brush=fill,
                                              pen=pg.mkPen(color, width=1.5)))
            self._error_bar(x, mean, spread(v, kind))
        elif kind == BOX:
            self._box(x, v, color, width / 2)
        elif kind == VIOLIN:
            self._violin(x, v, color, width / 2)
        elif kind == LINE:
            self.plot.addItem(pg.ScatterPlotItem(x=[x], y=[mean], size=9, brush=pg.mkBrush(color),
                                                 pen=pg.mkPen("#263238", width=0.8)))
            self._error_bar(x, mean, spread(v, BAR_SEM))
        if self.points_box.isChecked() or kind == STRIP:
            jitter = np.random.default_rng(int(abs(x) * 1000) % 2 ** 31).uniform(-width / 4, width / 4, len(v))
            self.plot.addItem(pg.ScatterPlotItem(x=x + jitter, y=v, size=6 if kind != STRIP else 8,
                                                 pen=pg.mkPen("#263238", width=0.5), brush=pg.mkBrush(color)))

    def _error_bar(self, x: float, y: float, err: float):
        if err > 0:
            self.plot.addItem(pg.ErrorBarItem(x=np.array([x]), y=np.array([y]), top=np.array([err]),
                                              bottom=np.array([err]), beam=0.12, pen=pg.mkPen("#263238", width=1.5)))

    def _box(self, i: float, v: np.ndarray, color, w: float = 0.25):
        b = box_stats(v)
        pen = pg.mkPen(color, width=2)
        fill = pg.mkColor(color)
        fill.setAlpha(60)
        self.plot.addItem(pg.BarGraphItem(x=[i], y0=[b["q1"]], height=[b["q3"] - b["q1"]], width=2 * w,
                                          brush=fill, pen=pen))
        x = [i - w, i + w, np.nan, i, i, np.nan, i, i, np.nan, i - w / 2, i + w / 2, np.nan, i - w / 2, i + w / 2]
        y = [b["median"], b["median"], np.nan, b["q3"], b["high"], np.nan, b["q1"], b["low"], np.nan,
             b["high"], b["high"], np.nan, b["low"], b["low"]]
        self.plot.plot(np.array(x, float), np.array(y, float), pen=pen, connect="finite")
        if not self.points_box.isChecked() and len(b["outliers"]):
            self.plot.addItem(pg.ScatterPlotItem(x=np.full(len(b["outliers"]), float(i)), y=b["outliers"], size=6,
                                                 symbol="o", pen=pen, brush=pg.mkBrush(None)))

    def _violin(self, i: float, v: np.ndarray, color, w: float):
        """The values' density (Gaussian kernel) as horizontal slices, widest = w; a line at the median."""
        fill = pg.mkColor(color)
        fill.setAlpha(110)
        if len(v) < 2 or np.ptp(v) == 0:
            self.plot.addItem(pg.BarGraphItem(x=[i], y0=[float(v[0]) - 1e-9], height=[2e-9], width=2 * w, brush=fill))
            return
        lo, hi = float(v.min()), float(v.max())
        pad = 0.1 * (hi - lo)
        edges = np.linspace(lo - pad, hi + pad, SLICES + 1)
        mid = (edges[:-1] + edges[1:]) / 2
        dens = stats.gaussian_kde(v)(mid)
        half = w * dens / dens.max()
        self.plot.addItem(pg.BarGraphItem(x0=i - half, width=2 * half, y0=edges[:-1], height=np.diff(edges),
                                          brush=fill, pen=pg.mkPen(None)))
        med = float(np.median(v))
        self.plot.plot([i - w * 0.6, i + w * 0.6], [med, med], pen=pg.mkPen("#263238", width=2))

    # export -------------------------------------------------------------------------------------
    def export_dialog(self):
        from nims.framework.gui.figures import export_figure_dialog
        export_figure_dialog(self.window(), self.plot.plotItem)


@register_view(BLOCK_NAME, order=20)
def open_group_plot(data: TableData, title: str, parent):
    return GroupPlotScope(data, parent)
