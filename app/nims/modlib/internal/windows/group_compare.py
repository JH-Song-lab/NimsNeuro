"""Editor window of the group-comparison blocks (Statistics ▸ Two groups, 3+ groups): the Statistics form
(sample_form.py) plus the groups — their names, the inputs plugged into each section (where they come from),
the pairs of a paired test — and a warning when the inputs were not made the same way (settings of the blocks
above them differ).

The block's module says PAIRED = True for a paired test (pairs are shown and can be changed).
"""
from __future__ import annotations

import sys

from PySide6.QtGui import QColor
from PySide6.QtWidgets import (QComboBox, QFormLayout, QGroupBox, QLabel, QLineEdit, QTableWidget, QTableWidgetItem,
                               QVBoxLayout)

from nims.api import TableData, group_color, group_letter, parse_group_port
from nims.modlib.internal.statistics.common import load_list
from nims.modlib.internal.statistics.groups import (dump_map, group_names_of, input_label, load_map, name_of,
                                                    pair_names)

from nims.modlib.internal.windows.group_result import GroupResultView
from nims.modlib.internal.windows.sample_form import (MEASURE_EXAMPLES, WARN_STYLE, SampleFormWindow, comes_from,
                                                      differences, differences_note, note_label)

BASE = "in"
GUIDE = """<h3>What to plug in</h3>
<p>This block compares <b>one number</b> between groups. It takes <b>result tables</b>, not signals: put a block that
measures something before it.</p>
""" + MEASURE_EXAMPLES + """
<p>%s</p>
<p>One wire = one sample: the channels and units of a recording are averaged unless you choose otherwise. Every group
needs at least 2 wires; more make the result more reliable.</p>"""
GUIDE_INDEPENDENT = ("<b>Example:</b> recordings of 4 control animals into group A, of 4 treated animals into group B.<br>"
                     "The <i>same</i> animals in both groups (before / after)? Use a paired block instead.")
GUIDE_MANY = ("<b>Example:</b> recordings of 4 control animals into group A, of 4 low-dose animals into group B, of 4 "
              "high-dose animals into group C.<br>The <i>same</i> animals in every group? Use a repeated-measures block "
              "(Repeated-measures ANOVA, Friedman) instead. Only two groups? Use a block of Statistics ▸ Two groups.")
GUIDE_MANY_PAIRED = ("<b>Example:</b> 4 animals before the stimulus into group A, the same 4 animals just after it into group "
                     "B and 1 h after it into group C, always in the same order.<br><i>Different</i> animals in the "
                     "groups? Use One-way ANOVA or Kruskal-Wallis instead. Only two conditions? Use a paired block of "
                     "Statistics ▸ Two groups.")
GUIDE_PAIRED = ("<b>Example:</b> 4 animals before the stimulus into group A, the same 4 animals after it into group B, "
                "in the same order.<br><i>Different</i> animals in the groups? Use a block that is not paired instead.")


def _module(spec):
    return sys.modules.get(getattr(spec.func, "__module__", ""), None)


class GroupCompareWindow(SampleFormWindow):
    """Statistics form + groups / inputs / pairs."""

    def build(self, body):
        self.paired = bool(getattr(_module(self.node.spec), "PAIRED", False))
        self.fewest = self.node.spec.groups[0]   # groups the block needs
        self.name_edits: dict[int, QLineEdit] = {}
        self._grouped: dict[int, dict[str, object]] = {}
        super().build(body)

    def build_inputs(self, left):
        self.groups_box = QGroupBox("Groups")
        gl = QVBoxLayout(self.groups_box)
        self.names_form = QFormLayout()
        gl.addLayout(self.names_form)
        self.inputs = QTableWidget(0, 4 if self.paired else 3)
        self.inputs.setHorizontalHeaderLabels(["Group", "Input", "Comes from"] + (["Pair"] if self.paired else []))
        self.inputs.verticalHeader().setVisible(False)
        self.inputs.horizontalHeader().setStretchLastSection(not self.paired)
        self.inputs.setEditTriggers(QTableWidget.NoEditTriggers)
        self.inputs.setMinimumHeight(140)
        gl.addWidget(self.inputs)
        self.pairs_note = QLabel()
        self.pairs_note.setWordWrap(True)
        self.pairs_note.setStyleSheet("color:#607d8b;")
        gl.addWidget(self.pairs_note)
        self.diff_note = note_label(WARN_STYLE)
        self.diff_note.hide()
        gl.addWidget(self.diff_note)
        left.insertWidget(1, self.groups_box)

    def guide_html(self) -> str:
        if self.fewest > 2:
            return GUIDE % (GUIDE_MANY_PAIRED if self.paired else GUIDE_MANY)
        return GUIDE % (GUIDE_PAIRED if self.paired else GUIDE_INDEPENDENT)

    def enough(self) -> bool:
        return len(self._grouped) >= self.fewest

    def averaged_tables(self):
        return [("", self.table)] if self.table is not None else []

    def make_view(self):
        return GroupResultView()

    def show_outputs(self, outputs: dict):
        out, samples, posthoc = outputs["out"], outputs.get("samples"), outputs.get("posthoc")
        names = group_names_of(self.params.group_names)
        self.result.show_result(out, samples if isinstance(samples, TableData) else None,
                                load_list(self.params.split), load_list(self.params.values), float(self.params.alpha),
                                self.paired, getattr(_module(self.node.spec), "CENTER", "mean"),
                                posthoc if isinstance(posthoc, TableData) else None,
                                {name_of(g, names): g for g in self._grouped})

    # inputs ------------------------------------------------------------------------------------------------
    def on_inputs(self, inputs: dict):
        grouped: dict[int, dict[str, object]] = {}
        for port, value in inputs.items():
            g = parse_group_port(BASE, port)
            if g is not None and value is not None:
                grouped.setdefault(g[0], {})[port] = value
        self._grouped = {g: dict(sorted(ports.items(), key=lambda kv: parse_group_port(BASE, kv[0])[1]))
                         for g, ports in sorted(grouped.items())}
        tables = [t for ports in self._grouped.values() for t in ports.values() if isinstance(t, TableData)]
        self.table = tables[0] if tables else None
        self.df = self.table.df if self.table is not None else None
        names = group_names_of(self.params.group_names)
        if not tables:
            self.input_info.setText("No inputs yet: plug result tables into the group sections on the left of the "
                                    "block.")
        else:
            per = ", ".join(f"{names.get(g) or group_letter(g)}: {len(p)}" for g, p in self._grouped.items())
            self.input_info.setText(f"Inputs — {per}. Tables of {self.table.n_rows} rows "
                                    f"({' × '.join(self.table.ids) or 'rows'}).")
        self._fill_groups()
        self._sync_values()

    def _sections(self) -> list[int]:
        return self.node.group_sections(BASE) if hasattr(self.node, "group_sections") else [1, 2]

    def _fill_groups(self):
        names = group_names_of(self.params.group_names)
        for g in self._sections():
            if g not in self.name_edits:
                edit = QLineEdit()
                edit.setPlaceholderText(group_letter(g))
                edit.setStyleSheet(f"color:{group_color(g)}; font-weight:bold;")
                edit.editingFinished.connect(lambda g=g: self._rename(g))
                label = QLabel(f"Group {group_letter(g)}")
                self.names_form.addRow(label, edit)
                self.name_edits[g] = edit
            edit = self.name_edits[g]
            if not edit.hasFocus() and edit.text() != names.get(g, ""):
                edit.setText(names.get(g, ""))
        pairs = load_map(self.params.pairs)
        pair_of = pair_names(self._grouped, pairs) if self.paired else {}
        rows = [(g, port) for g, ports in self._grouped.items() for port in ports]
        self.inputs.setRowCount(len(rows))
        graph = self.node.graph
        options = sorted({v for v in pair_of.values()}, key=lambda v: (not v.isdigit(), int(v) if v.isdigit() else 0, v))
        for r, (g, port) in enumerate(rows):
            cells = [names.get(g) or group_letter(g), input_label(port, names), comes_from(graph, self.node, port)]
            for c, text in enumerate(cells):
                item = QTableWidgetItem(text)
                if c < 2:
                    item.setForeground(QColor(group_color(g)))
                self.inputs.setItem(r, c, item)
            if self.paired:
                box = self.inputs.cellWidget(r, 3)
                if not isinstance(box, QComboBox):
                    box = QComboBox()
                    box.setEditable(True)
                    box.setToolTip("Inputs with the same pair in every group are compared with each other "
                                   "(e.g. the same animal before and after).")
                    # the row's input is read when the text changes: rows move when wires are added or removed
                    box.currentTextChanged.connect(lambda text, box=box: self._set_pair(box.property("port"), text))
                    self.inputs.setCellWidget(r, 3, box)
                box.setProperty("port", port)
                box.blockSignals(True)
                box.clear()
                box.addItems(options)
                box.setEditText(pair_of.get(port, ""))
                box.blockSignals(False)
        self.inputs.resizeColumnsToContents()
        self._show_pairs(pair_of, names)
        diffs = differences(graph, self.node, [p for _, p in rows], names)
        self.diff_note.setVisible(bool(diffs))
        self.diff_note.setText(differences_note(diffs))

    def _show_pairs(self, pair_of: dict, names: dict):
        if not self.paired:
            self.pairs_note.setText("")
            return
        by_pair: dict[str, dict[int, str]] = {}
        for g, ports in self._grouped.items():
            for port in ports:
                by_pair.setdefault(pair_of.get(port, ""), {})[g] = input_label(port, names)
        lines = []
        groups = sorted(set(self._grouped) | ({1, 2} if self.fewest == 2 else set()))
        for pair, sides in by_pair.items():
            lines.append(f"pair {pair}: " + " ↔ ".join(sides.get(g, "—") for g in groups)
                         + ("" if len(sides) == len(groups) else "  (no partner: left out)"))
        self.pairs_note.setText("Pairs (by order unless changed in the table): " + "; ".join(lines) if lines else "")

    # changes -----------------------------------------------------------------------------------------------
    def _rename(self, g: int):
        names = {str(k): v for k, v in group_names_of(self.params.group_names).items()}
        names[str(g)] = self.name_edits[g].text().strip()
        value = dump_map(names)
        if value != self.params.group_names:
            self.set_params(group_names=value)
            self._fill_groups()

    def _set_pair(self, port: str, text: str):
        pairs = load_map(self.params.pairs)
        default = pair_names(self._grouped, {}).get(port, "")
        text = text.strip()
        if text and text != default:
            pairs[port] = text
        else:
            pairs.pop(port, None)
        value = dump_map(pairs)
        if value != self.params.pairs:
            self.set_params(pairs=value)
            self._show_pairs(pair_names(self._grouped, load_map(value)), group_names_of(self.params.group_names))

    def set_group_name(self, g: int, name: str):
        """Name a group as if typed in the window (tests / scripts)."""
        self._fill_groups()
        self.name_edits[g].setText(name)
        self._rename(g)

    def set_pair(self, port: str, pair: str):
        """Pair an input as if chosen in the window (tests / scripts)."""
        self._set_pair(port, pair)
