"""Scope: group plot of a table — bars (mean ± SEM or SD) or box plots, with the individual values.

Pick the value column and the group column from the drop-downs (the choice is kept while the data
updates). Below the plot, n / mean / SD / SEM / median per group. "Export image…" saves the plot as
PNG or SVG (also: right-click the plot → Export).
"""
from __future__ import annotations

import html

import numpy as np
import pandas as pd
import pyqtgraph as pg
from PySide6.QtWidgets import (QCheckBox, QComboBox, QFileDialog, QHBoxLayout, QLabel, QPushButton, QVBoxLayout,
                               QWidget)

from nims.data import TableData

from .plot_helpers import channel_color
from .registry import register_scope

NONE = "(none)"
KINDS = ["Bar: mean ± SEM", "Bar: mean ± SD", "Box plot"]
MAX_GROUPS = 40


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


class GroupPlotScope(QWidget):
    def __init__(self, data: TableData, parent=None):
        super().__init__(parent)
        self.value_combo, self.group_combo, self.kind_combo = QComboBox(), QComboBox(), QComboBox()
        self.kind_combo.addItems(KINDS)
        self.points_box = QCheckBox("Show values")
        self.points_box.setChecked(True)
        export = QPushButton("Export image…")
        export.clicked.connect(self.export_dialog)
        bar = QHBoxLayout()
        for label, w in (("Value", self.value_combo), ("Group by", self.group_combo), ("Plot", self.kind_combo)):
            bar.addWidget(QLabel(label))
            bar.addWidget(w)
        bar.addWidget(self.points_box)
        bar.addStretch()
        bar.addWidget(export)
        self.plot = pg.PlotWidget(background="w")
        self.plot.showGrid(y=True, alpha=0.2)
        self.plot.setMouseEnabled(x=False, y=True)
        self.info = QLabel()
        self.info.setStyleSheet("color:#455a64; padding:2px 4px;")
        self.info.setWordWrap(True)
        lay = QVBoxLayout(self)
        lay.addLayout(bar)
        lay.addWidget(self.plot, 1)
        lay.addWidget(self.info)
        for w in (self.value_combo, self.group_combo, self.kind_combo):
            w.currentIndexChanged.connect(lambda *_: self.draw())
        self.points_box.toggled.connect(lambda *_: self.draw())
        self.update_data(data)

    # data ---------------------------------------------------------------------------------
    def update_data(self, data: TableData):
        self.data = data
        df = data.df
        numeric = _numeric(df)
        groups = [c for c in df.columns if df[c].nunique(dropna=True) <= MAX_GROUPS]
        value = self.value_combo.currentText() or None
        group = self.group_combo.currentText() or None
        if value not in numeric:
            value = numeric[0] if numeric else None
        if group not in groups + [NONE]:
            text_cols = [c for c in groups if c not in numeric]
            group = text_cols[0] if text_cols else NONE
        for combo, items, current in ((self.value_combo, numeric, value), (self.group_combo, [NONE] + groups, group)):
            combo.blockSignals(True)
            combo.clear()
            combo.addItems(items)
            if current is not None:
                combo.setCurrentText(current)
            combo.blockSignals(False)
        self.draw()

    def set_columns(self, value: str, group: str | None = None, kind: str | None = None):
        """Choose what to plot (tests / scripts)."""
        self.value_combo.setCurrentText(value)
        self.group_combo.setCurrentText(group or NONE)
        if kind:
            self.kind_combo.setCurrentText(kind)
        self.draw()

    def groups(self) -> list[tuple[str, np.ndarray]]:
        """[(group name, finite values)] of the chosen columns."""
        df = self.data.df
        value, group = self.value_combo.currentText(), self.group_combo.currentText()
        if value not in df.columns:
            return []
        v = pd.to_numeric(df[value], errors="coerce").to_numpy(float)
        if group in ("", NONE) or group not in df.columns:
            return [(value, v[np.isfinite(v)])]
        labels = df[group].map(lambda x: None if pd.isna(x) else str(x))
        out = []
        for g in dict.fromkeys(labels.dropna()):
            x = v[(labels == g).to_numpy()]
            out.append((g, x[np.isfinite(x)]))
        return out

    # drawing ----------------------------------------------------------------------------------
    def draw(self):
        self.plot.clear()
        groups = self.groups()
        if not groups:
            self.info.setText("This table has no number column to plot.")
            return
        kind = self.kind_combo.currentText()
        n = len(groups)
        lines = []
        for i, (name, v) in enumerate(groups):
            color = channel_color(i, n)
            if len(v) == 0:
                lines.append(f"{html.escape(name)}: no values")
                continue
            mean = float(np.mean(v))
            sd = float(np.std(v, ddof=1)) if len(v) > 1 else 0.0
            sem = sd / np.sqrt(len(v)) if len(v) > 1 else 0.0
            if kind == "Box plot":
                self._box(i, v, color)
            else:
                err = sem if "SEM" in kind else sd
                fill = pg.mkColor(color)
                fill.setAlpha(110)
                self.plot.addItem(pg.BarGraphItem(x=[i], height=[mean], width=0.6, brush=fill,
                                                  pen=pg.mkPen(color, width=1.5)))
                if len(v) > 1:
                    self.plot.addItem(pg.ErrorBarItem(x=np.array([i]), y=np.array([mean]), top=np.array([err]),
                                                      bottom=np.array([err]), beam=0.25,
                                                      pen=pg.mkPen("#263238", width=1.5)))
            if self.points_box.isChecked():
                jitter = np.random.default_rng(i).uniform(-0.15, 0.15, len(v))
                self.plot.addItem(pg.ScatterPlotItem(x=i + jitter, y=v, size=6, pen=pg.mkPen("#263238", width=0.5),
                                                     brush=pg.mkBrush(color)))
            lines.append(f"<b>{html.escape(name)}</b>: n = {len(v)}, mean {mean:.4g}, SD {sd:.4g}, SEM {sem:.4g}, "
                         f"median {np.median(v):.4g}")
        self.plot.getAxis("bottom").setTicks([[(i, str(name)) for i, (name, _) in enumerate(groups)]])
        self.plot.setXRange(-0.6, n - 0.4, padding=0)
        self.plot.setLabel("left", self.value_combo.currentText())
        group = self.group_combo.currentText()
        self.plot.setLabel("bottom", "" if group == NONE else group)
        self.plot.enableAutoRange(axis="y")
        more = f"<br>… {len(lines) - 12} more groups" if len(lines) > 12 else ""
        self.info.setText("<br>".join(lines[:12]) + more)

    def _box(self, i: int, v: np.ndarray, color):
        b = box_stats(v)
        pen = pg.mkPen(color, width=2)
        w = 0.25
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

    # export -------------------------------------------------------------------------------------
    def export(self, path: str):
        from pyqtgraph import exporters
        if path.lower().endswith(".svg"):
            exporters.SVGExporter(self.plot.plotItem).export(path)
        else:
            ex = exporters.ImageExporter(self.plot.plotItem)
            ex.parameters()["width"] = max(1200, int(self.plot.width()))
            ex.export(path)

    def export_dialog(self):
        path, _ = QFileDialog.getSaveFileName(self, "Export plot", "plot.png", "PNG image (*.png);;SVG image (*.svg)")
        if path:
            self.export(path)


@register_scope("Group plot (bar / box)", TableData, order=20)
def open_group_plot(data: TableData, title: str, parent):
    return GroupPlotScope(data, parent)
