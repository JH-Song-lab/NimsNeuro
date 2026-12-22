"""Editor windows of the statistics blocks without groups: Relation (Pearson / Spearman correlation: one scatter plot per
test) and Describe (one graph per value). Both list the inputs with where they come from; the rest is sample_form.py.
"""
from __future__ import annotations

import html

import numpy as np
import pandas as pd
import pyqtgraph as pg
from PySide6.QtGui import QColor
from PySide6.QtWidgets import QGroupBox, QTableWidget, QTableWidgetItem, QVBoxLayout

from nims.api import TableData
from nims.modlib.internal.statistics.common import P_CORRECTED, fmt, load_list
from nims.modlib.internal.statistics.groups import EACH_ROW, id_columns

from nims.modlib.internal.windows.group_result import (MAX_PLOTS, NS, SIG, GroupResultView, about, fill_table, p_text,
                                                       split_column, stars)
from nims.modlib.internal.windows.sample_form import (MEASURE_EXAMPLES, WARN_STYLE, SampleFormWindow, comes_from,
                                                      differences, differences_note, note_label)

POINT = "#1e88e5"
MAX_STRATA = 12     # values of the split columns drawn side by side in one Describe graph

GUIDE_RELATION = """<h3>What to plug in</h3>
<p>This block asks whether <b>two numbers go together</b>: when one is higher, is the other higher (or lower) too? It takes
<b>result tables</b>, not signals: put a block that measures something before it.</p>""" + MEASURE_EXAMPLES + """
<p><b>Both numbers from one block</b> (e.g. Firing Rate: the mean rate and its variability): plug every recording's
table into <b>x</b> and leave y empty.<br>
<b>Numbers from two blocks</b> (e.g. band power and firing rate): plug the first block's tables into <b>x</b> and the second
block's into <b>y</b>, the recordings in the same order.</p>
<p>One wire = one point; at least 3 are needed, more make the result more reliable. With a single table choose what one point
is in "One sample (n) is", e.g. unit.</p>"""
GUIDE_DESCRIBE = """<h3>What to plug in</h3>
<p>This block sums up numbers (n, mean, SD, median …). It takes <b>result tables</b>, not signals: put a block that measures
something before it.</p>""" + MEASURE_EXAMPLES + """
<p>One wire = one sample: plug in the table of every recording. With a single table choose what one sample is in "One sample
(n) is", e.g. unit.</p>"""


class RelationResultView(GroupResultView):
    """One scatter plot per test and the summary table."""

    def show_relation(self, out: TableData, samples: TableData | None, split: list[str], alpha: float):
        self.clear()
        df = out.df
        p_col = P_CORRECTED if P_CORRECTED in df.columns else "p"
        cols = about(df, split, [""]) if split else []
        cols += [("x", "x"), ("y", "y"), ("n", "n"), ("r", "r"), ("rho", "rho"), ("95% CI from", "95% CI low"),
                 ("to", "95% CI high"), ("strength", "strength"),
                 ("p (corrected)" if p_col == P_CORRECTED else "p", p_col)]
        fill_table(self.summary, df, cols, p_col, alpha, None)
        if samples is None:
            return
        sdf = samples.df
        point_ids = [c for c in samples.ids if c not in split]
        for _, row in df.iterrows():
            part = sdf
            for c in split:
                part = part[part[c].astype(str) == str(row[split_column(df, c)])]
            v = part[[row["x"], row["y"]]].to_numpy(float)
            names = [" ".join(str(n) for n in r) for r in part[point_ids].itertuples(index=False)]
            line = (float(row["slope"]), float(row["intercept"])) if "slope" in df.columns else None
            coefficient = "r" if "r" in df.columns else "rho"
            self.tests.append({"title": " · ".join(str(row[split_column(df, c)]) for c in split), "x": str(row["x"]),
                               "y": str(row["y"]), "p": float(row[p_col]), "points": v, "names": names, "line": line,
                               "r": f"{coefficient} = {fmt(float(row.get(coefficient, np.nan)), 2)}"})
        per_row = min(4, max(1, int(np.ceil(np.sqrt(len(self.tests[:MAX_PLOTS]))))))
        for i, test in enumerate(self.tests[:MAX_PLOTS]):
            if i and i % per_row == 0:
                self.plots.nextRow()
            self._scatter(self.plots.addPlot(), test, alpha)
        if len(self.tests) > MAX_PLOTS:
            self.more.setText(f"Graphs of the first {MAX_PLOTS} of {len(self.tests)} tests; all of them are in the table "
                              f"below.")
            self.more.show()

    @staticmethod
    def _scatter(plot: pg.PlotItem, test: dict, alpha: float):
        sig = stars(test["p"], alpha)
        title = f"{html.escape(test['title'])}<br>" if test["title"] else ""
        plot.setTitle(f'{title}<span style="color:{SIG if sig not in ("ns", "n/a") else NS};"><b>{sig}</b> '
                      f'{html.escape(test["r"])}, {html.escape(p_text(test["p"]))}</span>', size="10pt")
        plot.setMenuEnabled(False)
        plot.setMouseEnabled(False, False)
        plot.hideButtons()
        plot.setLabel("bottom", test["x"])
        plot.setLabel("left", test["y"])
        for side in ("bottom", "left"):
            plot.getAxis(side).enableAutoSIPrefix(False)   # 0.7, not 700 (x0.001)
        ok = np.isfinite(test["points"]).all(axis=1)
        x, y = test["points"][ok].T
        fill = QColor(POINT)
        fill.setAlpha(150)
        plot.addItem(pg.ScatterPlotItem(x, y, size=9, pen=pg.mkPen(POINT), brush=fill, hoverable=True,
                                        data=[n for n, good in zip(test["names"], ok) if good],
                                        tip=lambda x, y, data: f"{data}: {fmt(x)}, {fmt(y)}"))
        if test["line"] is not None and np.isfinite(test["line"]).all() and len(x):
            ends = np.array([x.min(), x.max()])
            slope, intercept = test["line"]
            plot.addItem(pg.PlotDataItem(ends, slope * ends + intercept, pen=pg.mkPen("#616161", width=2)))


class DescribeResultView(GroupResultView):
    """One graph per value (dots, mean ± SEM, side by side for the split values) and the table."""

    def show_description(self, out: TableData, samples: TableData | None, split: list[str]):
        self.clear()
        df = out.df
        values = list(dict.fromkeys(df["variable"]))
        cols = about(df, split, ["", ""]) + [(c, c) for c in ("n", "mean", "SD", "SEM", "median", "min", "max")]
        fill_table(self.summary, df, cols, "", 0.0, None)
        if samples is None:
            return
        sdf = samples.df
        labels = sdf[split].astype(str).agg(" · ".join, axis=1) if split else pd.Series("", index=sdf.index)
        strata = list(dict.fromkeys(labels))
        for v in values:
            groups = []
            for k, s in enumerate(strata[:MAX_STRATA], 1):
                part = sdf[labels == s]
                groups.append((k, s, part[v].to_numpy(float), [str(n) for n in part[samples.ids[1]]], [None] * len(part)))
            self.tests.append({"title": str(v), "value": str(v), "p": None, "groups": groups, "paired": False,
                               "pairs": []})
        per_row = 1 if len(strata) > 6 else 2 if len(strata) > 3 else 4
        for i, test in enumerate(self.tests[:MAX_PLOTS]):
            if i and i % per_row == 0:
                self.plots.nextRow()
            self._plot(self.plots.addPlot(), test, 0.05, "mean")
        if len(strata) > MAX_STRATA or len(self.tests) > MAX_PLOTS:
            self.more.setText("The graphs show the first ones only; all of them are in the table below.")
            self.more.show()


class InputsWindow(SampleFormWindow):
    """Statistics form + a list of the inputs. BASES: the block's growing inputs ("x*" → "x")."""
    BASES: tuple = ("in",)

    def build(self, body):
        self._inputs: dict[str, dict[str, TableData]] = {b: {} for b in self.BASES}
        super().build(body)

    def build_inputs(self, left):
        box = QGroupBox("Inputs")
        lay = QVBoxLayout(box)
        self.inputs = QTableWidget(0, len(self.BASES))
        self.inputs.setHorizontalHeaderLabels(list(self.BASES) if len(self.BASES) > 1 else ["Comes from"])
        self.inputs.horizontalHeader().setStretchLastSection(True)
        self.inputs.setEditTriggers(QTableWidget.NoEditTriggers)
        self.inputs.setMinimumHeight(120)
        lay.addWidget(self.inputs)
        self.diff_note = note_label(WARN_STYLE)
        self.diff_note.hide()
        lay.addWidget(self.diff_note)
        left.insertWidget(1, box)

    def first(self, base: str) -> TableData | None:
        return next(iter(self._inputs.get(base, {}).values()), None)

    def enough(self) -> bool:
        return self.first(self.BASES[0]) is not None

    def on_inputs(self, inputs: dict):
        found = {b: {} for b in self.BASES}
        for port, value in inputs.items():
            base = port.rstrip("0123456789")
            if base in found and isinstance(value, TableData):
                found[base][port] = value
        self._inputs = {b: dict(sorted(ports.items(), key=lambda kv: int(kv[0][len(b):]))) for b, ports in found.items()}
        self.table = self.first(self.BASES[0])
        self.df = self.table.df if self.table is not None else None
        said = []
        for b, ports in self._inputs.items():
            t = self.first(b)
            if t is not None:
                said.append((f"{b}: " if len(self.BASES) > 1 else "")
                            + f"{len(ports)} table(s) of {t.n_rows} rows ({' × '.join(t.ids) or 'rows'})")
        self.input_info.setText("; ".join(said) or "No inputs yet: plug result tables into the block.")
        graph, diffs = self.node.graph, []
        self.inputs.setRowCount(max((len(p) for p in self._inputs.values()), default=0))
        for c, (base, ports) in enumerate(self._inputs.items()):
            for r in range(self.inputs.rowCount()):
                port = list(ports)[r] if r < len(ports) else ""
                self.inputs.setItem(r, c, QTableWidgetItem(comes_from(graph, self.node, port) if port else "—"))
            diffs += differences(graph, self.node, list(ports), {})
        self.inputs.resizeColumnsToContents()
        self.diff_note.setVisible(bool(diffs))
        self.diff_note.setText(differences_note(diffs))
        self._sync_values()

    def _columns(self, f) -> list[str]:
        if self.table is None:
            return []
        tables = [t for t in (self.first(b) for b in self.BASES) if t is not None]
        ids = [id_columns(t) for t in tables]
        if f.role == "id":
            return list(dict.fromkeys(c for i in ids for c in i))
        if f.role == "sample":     # a column all tables have; every row only when there is one kind of table
            return [c for c in ids[0] if all(c in i for i in ids)] + ([EACH_ROW] if len(tables) == 1 else [])
        return list((tables[-1] if f.role == "y" else tables[0]).value_columns)


class RelationWindow(InputsWindow):
    BASES = ("x", "y")

    def guide_html(self) -> str:
        return GUIDE_RELATION

    def make_view(self):
        return RelationResultView()

    def averaged_tables(self):
        both = self.first("y") is not None
        return [(b if both else "", t) for b in self.BASES for t in [self.first(b)] if t is not None]

    def show_outputs(self, outputs: dict):
        self.result.show_relation(outputs["out"], outputs.get("samples"), load_list(self.params.split),
                                  float(self.params.alpha))


class DescribeWindow(InputsWindow):
    def guide_html(self) -> str:
        return GUIDE_DESCRIBE

    def make_view(self):
        return DescribeResultView()

    def averaged_tables(self):
        return [("", self.table)] if self.table is not None else []

    def show_outputs(self, outputs: dict):
        self.result.show_description(outputs["out"], outputs.get("samples"), load_list(self.params.split))


__all__ = ["DescribeResultView", "DescribeWindow", "InputsWindow", "RelationResultView", "RelationWindow"]
