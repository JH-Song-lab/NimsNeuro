"""Result of a group-comparison block as graphs and a summary table (the editor window's Result area,
group_compare.py) instead of sentences.

Graphs
    One small plot per test (per split value, e.g. band, and per value column): every sample is a dot in its
    group's colour, its group's mean (or median) is a bar with the standard error, the pairs of a paired test are
    joined by grey lines, and a bracket over the groups says the significance (*** / ** / * / ns) and p.
    The numbers come from the block's "samples" output (the very values the test used).
Summary table
    One row per test: what it is about, n, centers, difference, p (corrected when there is a correction), effect
    size and the significance; significant rows are coloured. The sentence the block wrote is the row's tooltip.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pyqtgraph as pg
from PySide6.QtCore import Qt
from PySide6.QtGui import QBrush, QColor
from PySide6.QtWidgets import QLabel, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget

from nims.api import TableData, group_color
from nims.modlib.internal.statistics.common import P_CORRECTED, fmt

MAX_PLOTS = 24      # more tests than this: the first ones are drawn, all are in the table
PER_ROW = 6         # plots side by side
SIG_BG = QColor("#e8f5e9")


def stars(p, alpha: float) -> str:
    if p is None or not np.isfinite(p):
        return "n/a"
    if p >= alpha:
        return "ns"
    return "***" if p < 0.001 else "**" if p < 0.01 else "*"


def p_text(p) -> str:
    if p is None or not np.isfinite(p):
        return "p n/a"
    return "p < 0.001" if p < 0.001 else f"p = {p:.3f}"


def split_column(out: pd.DataFrame, name: str) -> str:
    """The result column of a split column (renamed "<name> (per)" when a result column has its name)."""
    return f"{name} (per)" if f"{name} (per)" in out.columns else name


def tests_of(out: pd.DataFrame, samples: TableData, split: list[str], values: list[str], paired: bool) -> list[dict]:
    """What every plot draws: one dict per result row with its title, p, groups ([(name, values, labels, keys)])."""
    sdf = samples.df
    group_col, input_col = samples.ids[0], samples.ids[1]
    pair_col = samples.info_columns[0] if samples.info_columns else None
    sample_col = samples.ids[2] if len(samples.ids) > 2 + len(split) else None
    order = list(dict.fromkeys(sdf[group_col]))           # groups in section order
    p_col = P_CORRECTED if P_CORRECTED in out.columns else "p"
    tests = []
    for _, row in out.iterrows():
        rows = sdf
        for c in split:
            rows = rows[rows[c].astype(str) == str(row[split_column(out, c)])]
        value = row["variable"]
        groups = []
        for g, name in enumerate(order, 1):
            part = rows[rows[group_col] == name]
            v = pd.to_numeric(part[value], errors="coerce").to_numpy(float)
            keys = list(zip(part[pair_col], part[sample_col])) if (pair_col and sample_col) else \
                list(part[pair_col]) if pair_col else [None] * len(part)
            groups.append((g, str(name), v, [str(x) for x in part[input_col]], keys))
        title = " · ".join([str(row[split_column(out, c)]) for c in split] + ([str(value)] if len(values) > 1 else []))
        tests.append({"title": title or str(value), "value": str(value), "p": float(row[p_col]),
                      "groups": groups, "paired": paired})
    return tests


class GroupResultView(QWidget):
    """Plots (one per test) and the summary table."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.plots = pg.GraphicsLayoutWidget()
        self.plots.setBackground("w")
        self.plots.setMinimumHeight(230)
        self.more = QLabel()
        self.more.setStyleSheet("color:#607d8b;")
        self.more.hide()
        self.summary = QTableWidget(0, 0)
        self.summary.verticalHeader().setVisible(False)
        self.summary.setEditTriggers(QTableWidget.NoEditTriggers)
        self.summary.setSelectionBehavior(QTableWidget.SelectRows)
        self.summary.setMinimumHeight(110)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(self.plots, 3)
        lay.addWidget(self.more)
        lay.addWidget(self.summary, 2)
        self.tests: list[dict] = []

    def clear(self):
        self.plots.clear()
        self.summary.setRowCount(0)
        self.more.hide()
        self.tests = []

    # everything --------------------------------------------------------------------------------------------
    def show_result(self, out: TableData, samples: TableData | None, split: list[str], values: list[str],
                    alpha: float, paired: bool, center: str = "mean"):
        self.clear()
        df = out.df
        self._fill_summary(df, split, values, alpha, paired, center)
        if samples is None or "variable" not in df.columns:
            return
        self.tests = tests_of(df, samples, split, values, paired)
        for i, test in enumerate(self.tests[:MAX_PLOTS]):
            if i and i % PER_ROW == 0:
                self.plots.nextRow()
            self._plot(self.plots.addPlot(), test, alpha, center)
        if len(self.tests) > MAX_PLOTS:
            self.more.setText(f"Graphs of the first {MAX_PLOTS} of {len(self.tests)} tests; all of them are in "
                              f"the table below.")
            self.more.show()

    # one plot ------------------------------------------------------------------------------------------------
    def _plot(self, plot: pg.PlotItem, test: dict, alpha: float, center: str):
        plot.setTitle(test["title"], size="10pt")
        plot.setMenuEnabled(False)
        plot.setMouseEnabled(False, False)
        plot.hideButtons()
        plot.setLabel("left", test["value"])
        groups = test["groups"]
        rng = np.random.default_rng(0)                    # the same jitter every time
        pos = {}
        for x, (g, name, v, labels, keys) in enumerate(groups):
            ok = np.isfinite(v)
            jitter = rng.uniform(-0.12, 0.12, len(v)) if len(v) > 1 else np.zeros(len(v))
            xs = x + jitter
            for k, xx, yy, good in zip(keys, xs, v, ok):
                if good:
                    pos[(g, k)] = (xx, yy)
            colour = QColor(group_color(g))
            fill = QColor(colour)
            fill.setAlpha(150)
            plot.addItem(pg.ScatterPlotItem(xs[ok], v[ok], size=8, pen=pg.mkPen(colour), brush=fill,
                                            data=[l for l, good in zip(labels, ok) if good], hoverable=True,
                                            tip=lambda x, y, data: f"{data}: {fmt(y)}"))
            vals = v[ok]
            if len(vals):
                c = float(np.median(vals) if center == "median" else np.mean(vals))
                plot.addItem(pg.PlotDataItem([x - 0.28, x + 0.28], [c, c], pen=pg.mkPen(colour, width=3)))
                if len(vals) > 1 and center == "mean":
                    sem = float(np.std(vals, ddof=1) / np.sqrt(len(vals)))
                    plot.addItem(pg.ErrorBarItem(x=np.array([x]), y=np.array([c]), height=np.array([2 * sem]),
                                                 beam=0.12, pen=pg.mkPen(colour, width=2)))
        if test["paired"] and len(groups) >= 2:           # the pairs: grey lines from group to group
            ga, gb = groups[0][0], groups[1][0]
            for (g, k), (xa, ya) in pos.items():
                if g == ga and (gb, k) in pos:
                    xb, yb = pos[(gb, k)]
                    line = pg.PlotDataItem([xa, xb], [ya, yb], pen=pg.mkPen("#9e9e9e", width=1))
                    line.setZValue(-1)
                    plot.addItem(line)
        allv = np.concatenate([g[2][np.isfinite(g[2])] for g in groups]) if groups else np.array([])
        if len(allv):
            lo, hi = float(allv.min()), float(allv.max())
            span = (hi - lo) or abs(hi) or 1.0
            top = hi + 0.12 * span
            n = len(groups)
            plot.addItem(pg.PlotDataItem([0, 0, n - 1, n - 1], [top - 0.04 * span, top, top, top - 0.04 * span],
                                         pen=pg.mkPen("#424242", width=1.5)))
            sig = stars(test["p"], alpha)
            colour = "#c62828" if sig not in ("ns", "n/a") else "#616161"
            label = pg.TextItem(html=f'<div style="text-align:center; color:{colour};"><b>{sig}</b><br>'
                                     f'{p_text(test["p"])}</div>', anchor=(0.5, 1.0))
            label.setTextWidth(90)   # centring needs a width
            label.setPos((n - 1) / 2, top + 0.02 * span)
            plot.addItem(label)
            plot.setYRange(lo - 0.08 * span, top + 0.32 * span, padding=0)
        plot.setXRange(-0.6, len(groups) - 0.4, padding=0)
        ax = plot.getAxis("bottom")
        ax.setTicks([[(x, g[1]) for x, g in enumerate(groups)]])

    # the table -------------------------------------------------------------------------------------------------
    def _fill_summary(self, df: pd.DataFrame, split: list[str], values: list[str], alpha: float, paired: bool,
                      center: str = "mean"):
        p_col = P_CORRECTED if P_CORRECTED in df.columns else "p"
        names = list(df.columns)   # the effect size is the column before its words (two_group_results)
        effect = names[names.index("effect size") - 1] if "effect size" in names[1:] else None
        cols = [(c, split_column(df, c)) for c in split]
        if len(values) > 1 or not split:
            cols.append(("value", "variable"))
        if paired:
            cols += [("n pairs", "n pairs")]
        else:
            cols += [(f"n {df['group A'].iloc[0]}" if len(df) else "n A", "n A"),
                     (f"n {df['group B'].iloc[0]}" if len(df) else "n B", "n B")]
        a, b = (df["group A"].iloc[0], df["group B"].iloc[0]) if len(df) else ("A", "B")
        cols += [(f"{center} {a}", f"{center} A"), (f"{center} {b}", f"{center} B")]
        cols += [(f"{b} − {a}", "mean difference (B − A)"), (f"{b} − {a}", "difference (B − A)"),   # what there is
                 (f"median of ({b} − {a})", "median of differences (B − A)"),
                 (f"{b} − {a}", "difference of medians (B − A)")]
        if effect:
            cols.append((effect, effect))
        cols.append(("p (corrected)" if p_col == P_CORRECTED else "p", p_col))
        cols.append(("", "_stars"))
        cols = [(h, c) for h, c in cols if c == "_stars" or c in df.columns]
        self.summary.setColumnCount(len(cols))
        self.summary.setHorizontalHeaderLabels([h for h, _ in cols])
        self.summary.setRowCount(len(df))
        for r, (_, row) in enumerate(df.iterrows()):
            p = float(row[p_col]) if np.isfinite(pd.to_numeric(row[p_col], errors="coerce")) else float("nan")
            sig = stars(p, alpha)
            good = sig not in ("ns", "n/a")
            for c, (_, col) in enumerate(cols):
                v = sig if col == "_stars" else row[col]
                if col == p_col:
                    text = p_text(p)[4:] if p >= 0.001 else "< 0.001"
                    text = "n/a" if not np.isfinite(p) else text
                elif isinstance(v, (float, np.floating)):
                    text = fmt(float(v), 2 if col == effect else 3)
                else:
                    text = str(v)
                item = QTableWidgetItem(text)
                item.setToolTip(str(row.get("conclusion", "")))
                if isinstance(v, (int, float, np.integer, np.floating)) or col in (p_col, "_stars"):
                    item.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
                if col == "_stars" and good:
                    item.setForeground(QBrush(QColor("#c62828")))
                if good:
                    item.setBackground(QBrush(SIG_BG))
                self.summary.setItem(r, c, item)
        self.summary.resizeColumnsToContents()

    def summary_rows(self) -> list[list[str]]:
        """The summary table's text (tests / scripts)."""
        return [[self.summary.item(r, c).text() for c in range(self.summary.columnCount())]
                for r in range(self.summary.rowCount())]


__all__ = ["GroupResultView", "MAX_PLOTS", "p_text", "stars", "tests_of"]
