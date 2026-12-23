"""Result of a group-comparison block as graphs and a summary table (the editor window's Result area,
group_compare.py) instead of sentences.

Graphs
    One small plot per test (per split value, e.g. band, and per value column): every sample is a dot in its
    group's colour, its group's mean (or median) is a bar with the standard error, the pairs of a paired test are
    joined by grey lines, and a bracket over the groups says the significance (*** / ** / * / ns) and p.
    Three or more groups: the overall p is in the title and only the pairs that differ (post-hoc) have a bracket; none
    has one when the overall test is not significant.
    The numbers come from the block's "samples" output (the very values the test used).
Summary table
    One row per test: what it is about, n, centers, difference, p (corrected when there is a correction), effect
    size and the significance; significant rows are coloured. The sentence the block wrote is the row's tooltip.
    Three or more groups: a second table has one row per pair of groups.
"""
from __future__ import annotations

import html

import numpy as np
import pandas as pd
import pyqtgraph as pg
from PySide6.QtCore import Qt
from PySide6.QtGui import QBrush, QColor
from PySide6.QtWidgets import QHBoxLayout, QLabel, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget

from nims.api import TableData, group_color
from nims.modlib.internal.statistics.common import P_CORRECTED, fmt

MAX_PLOTS = 24      # more tests than this: the first ones are drawn, all are in the table
PER_ROW = 6         # plots side by side (fewer with many groups)
SIG_BG = QColor("#e8f5e9")
SIG, NS = "#c62828", "#616161"   # colours of a significant / not significant p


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


def tests_of(out: pd.DataFrame, samples: TableData, split: list[str], values: list[str], paired: bool,
             posthoc: pd.DataFrame | None = None, numbers: dict | None = None) -> list[dict]:
    """What every plot draws: one dict per result row with its title, p, groups ([(number, name, values, labels,
    keys)]) and pairs ([(place of A, place of B, p)] of the post-hoc test; None: two groups, p is the pair's).
    numbers: {group name: number of its section} (its colour)."""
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
        for place, name in enumerate(order, 1):
            g = (numbers or {}).get(str(name), place)
            part = rows[rows[group_col] == name]
            v = pd.to_numeric(part[value], errors="coerce").to_numpy(float)
            keys = list(zip(part[pair_col], part[sample_col])) if (pair_col and sample_col) else \
                list(part[pair_col]) if pair_col else [None] * len(part)
            groups.append((g, str(name), v, [str(x) for x in part[input_col]], keys))
        title = " · ".join([str(row[split_column(out, c)]) for c in split] + ([str(value)] if len(values) > 1 else []))
        pairs = None
        if posthoc is not None:
            of_test = posthoc[posthoc["variable"] == value]
            for c in split:
                of_test = of_test[of_test[split_column(out, c)].astype(str) == str(row[split_column(out, c)])]
            place = {str(name): k for k, name in enumerate(order)}
            pairs = [(place[str(a)], place[str(b)], float(p)) for a, b, p in
                     zip(of_test["group A"], of_test["group B"], of_test["p (adjusted)"])]
        tests.append({"title": title or str(value), "value": str(value), "p": float(row[p_col]),
                      "groups": groups, "paired": paired, "pairs": pairs})
    return tests


def about(df: pd.DataFrame, split: list[str], values: list[str]) -> list[tuple[str, str]]:
    """The columns that say what a row is about: the split columns, and the value when it is not clear."""
    cols = [(c, split_column(df, c)) for c in split]
    return cols + ([("value", "variable")] if len(values) > 1 or not split else [])


def fill_table(table: QTableWidget, df: pd.DataFrame, cols: list[tuple[str, str]], p_col: str, alpha: float, effect):
    """One row per row of df: [(header, column)] and the stars of p; significant rows are coloured. p_col "": no
    test, no stars."""
    cols = [(h, c) for h, c in cols if c in df.columns]
    if p_col:
        cols.insert(len(cols) - (cols[-1][1] == "note"), ("", "_stars"))   # a note stays the last column
    table.setColumnCount(len(cols))
    table.setHorizontalHeaderLabels([h for h, _ in cols])
    table.setRowCount(len(df))
    for r, (_, row) in enumerate(df.iterrows()):
        p = float(row[p_col]) if p_col and np.isfinite(pd.to_numeric(row[p_col], errors="coerce")) else float("nan")
        sig = stars(p, alpha)
        good = sig not in ("ns", "n/a") and not row.get("note", "")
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
            table.setItem(r, c, item)
    table.resizeColumnsToContents()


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
        self.summary, self.pairs = QTableWidget(0, 0), QTableWidget(0, 0)
        tables = QHBoxLayout()
        for table, share in ((self.summary, 2), (self.pairs, 3)):
            table.verticalHeader().setVisible(False)
            table.setEditTriggers(QTableWidget.NoEditTriggers)
            table.setSelectionBehavior(QTableWidget.SelectRows)
            table.setMinimumHeight(110)
            tables.addWidget(table, share)
        self.pairs.hide()   # three or more groups only
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(self.plots, 3)
        lay.addWidget(self.more)
        lay.addLayout(tables, 2)
        self.tests: list[dict] = []

    def clear(self):
        self.plots.clear()
        self.summary.setRowCount(0)
        self.pairs.setRowCount(0)
        self.more.hide()
        self.tests = []

    # everything --------------------------------------------------------------------------------------------
    def show_result(self, out: TableData, samples: TableData | None, split: list[str], values: list[str],
                    alpha: float, paired: bool, center: str = "mean", posthoc: TableData | None = None,
                    numbers: dict | None = None):
        self.clear()
        df = out.df
        self._fill_summary(df, split, values, alpha, paired, center)
        self.pairs.setVisible(posthoc is not None)
        if posthoc is not None:
            self._fill_pairs(posthoc.df, split, values, alpha, center)
        if samples is None or "variable" not in df.columns:
            return
        self.tests = tests_of(df, samples, split, values, paired, posthoc.df if posthoc is not None else None, numbers)
        n_groups = max((len(t["groups"]) for t in self.tests), default=2)
        per_row = max(1, 2 * PER_ROW // max(n_groups, 2))
        for i, test in enumerate(self.tests[:MAX_PLOTS]):
            if i and i % per_row == 0:
                self.plots.nextRow()
            self._plot(self.plots.addPlot(), test, alpha, center)
        if len(self.tests) > MAX_PLOTS:
            self.more.setText(f"Graphs of the first {MAX_PLOTS} of {len(self.tests)} tests; all of them are in "
                              f"the table below.")
            self.more.show()

    # one plot ------------------------------------------------------------------------------------------------
    def _plot(self, plot: pg.PlotItem, test: dict, alpha: float, center: str):
        overall = stars(test["p"], alpha) if test["p"] is not None else ""   # "": nothing was tested (Describe)
        title = html.escape(test["title"])
        if test["pairs"] is not None and overall:
            title += (f'<br><span style="color:{SIG if overall not in ("ns", "n/a") else NS};"><b>{overall}</b> '
                      f'{html.escape(p_text(test["p"]))}</span>')
        plot.setTitle(title, size="10pt")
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
        for left, right in zip(groups, groups[1:]) if test["paired"] else ():   # grey lines from group to group
            for (g, k), (xa, ya) in pos.items():
                if g == left[0] and (right[0], k) in pos:
                    xb, yb = pos[(right[0], k)]
                    line = pg.PlotDataItem([xa, xb], [ya, yb], pen=pg.mkPen("#9e9e9e", width=1))
                    line.setZValue(-1)
                    plot.addItem(line)
        allv = np.concatenate([g[2][np.isfinite(g[2])] for g in groups]) if groups else np.array([])
        if len(allv):
            lo, hi = float(allv.min()), float(allv.max())
            span = (hi - lo) or abs(hi) or 1.0
            if test["pairs"] is None:                     # two groups: one bracket with p
                brackets, room = [(0, len(groups) - 1, test["p"], f"<br>{html.escape(p_text(test['p']))}")], 0.32
            else:                                         # the pairs that differ, short ones lowest
                shown = overall not in ("ns", "n/a", "")
                brackets = [(a, b, p, "") for a, b, p in sorted(test["pairs"], key=lambda t: (t[1] - t[0], t[0]))
                            if shown and stars(p, alpha) not in ("ns", "n/a")]
                room = 0.14
            step = 0.13 * span
            top = hi + 0.12 * span
            for a, b, p, more in brackets:
                plot.addItem(pg.PlotDataItem([a, a, b, b], [top - 0.04 * span, top, top, top - 0.04 * span],
                                             pen=pg.mkPen("#424242", width=1.5)))
                sig = stars(p, alpha)
                label = pg.TextItem(html=f'<div style="text-align:center; color:'
                                         f'{SIG if sig not in ("ns", "n/a") else NS};"><b>{sig}</b>{more}</div>',
                                    anchor=(0.5, 1.0) if more else (0.5, 0.75))
                label.setTextWidth(90)   # centring needs a width
                label.setPos((a + b) / 2, top + (0.02 * span if more else 0))
                plot.addItem(label)
                top += step
            top -= step if brackets else 0
            plot.setYRange(lo - 0.08 * span, top + room * span, padding=0)
        plot.setXRange(-0.6, len(groups) - 0.4, padding=0)
        ax = plot.getAxis("bottom")
        ax.setTicks([[(x, g[1]) for x, g in enumerate(groups)]])

    # the tables ------------------------------------------------------------------------------------------------
    def _fill_summary(self, df: pd.DataFrame, split: list[str], values: list[str], alpha: float, paired: bool,
                      center: str = "mean"):
        p_col = P_CORRECTED if P_CORRECTED in df.columns else "p"
        names = list(df.columns)   # the effect size is the column before its words (two_group_results)
        effect = names[names.index("effect size") - 1] if "effect size" in names[1:] else None
        cols = about(df, split, values)
        if "group A" in names:     # two groups
            a, b = (df["group A"].iloc[0], df["group B"].iloc[0]) if len(df) else ("A", "B")
            cols += [("n pairs", "n pairs")] if paired else [(f"n {a}", "n A"), (f"n {b}", "n B")]
            cols += [(f"{center} {a}", f"{center} A"), (f"{center} {b}", f"{center} B")]
            cols += [(f"{b} − {a}", "mean difference (B − A)"), (f"{b} − {a}", "difference (B − A)"),   # what there is
                     (f"median of ({b} − {a})", "median of differences (B − A)"),
                     (f"{b} − {a}", "difference of medians (B − A)")]
        else:                      # three or more: the pairs have their own table
            cols += [("n", "n")] + [(c, c) for c in ("F", "H", "Q")]
        if effect:
            cols.append((effect, effect))
        cols.append(("p (corrected)" if p_col == P_CORRECTED else "p", p_col))
        fill_table(self.summary, df, cols, p_col, alpha, effect)

    def _fill_pairs(self, df: pd.DataFrame, split: list[str], values: list[str], alpha: float, center: str):
        """Every pair of groups of every test (post-hoc); pairs of a test that is not significant are not coloured."""
        df = df.assign(pair=[f"{a} – {b}" for a, b in zip(df["group A"], df["group B"])])
        diff = next(c for c in df.columns if c.endswith("(B − A)"))
        cols = about(df, split, values) + [
            ("groups A – B", "pair"), (f"{center} A", f"{center} A"), (f"{center} B", f"{center} B"),
            ("median of (B − A)" if diff.startswith("median of") else "B − A", diff), ("p (adjusted)", "p (adjusted)")]
        if (df["note"] != "").any():
            cols.append(("note", "note"))
        fill_table(self.pairs, df, cols, "p (adjusted)", alpha, None)

    def summary_rows(self) -> list[list[str]]:
        """The summary table's text (tests / scripts)."""
        return self._rows(self.summary)

    def pair_rows(self) -> list[list[str]]:
        """The text of the table of pairs (tests / scripts)."""
        return self._rows(self.pairs)

    @staticmethod
    def _rows(table: QTableWidget) -> list[list[str]]:
        return [[table.item(r, c).text() for c in range(table.columnCount())] for r in range(table.rowCount())]


__all__ = ["GroupResultView", "MAX_PLOTS", "about", "fill_table", "p_text", "split_column", "stars", "tests_of"]
