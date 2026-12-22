"""Editor window of the statistics blocks that turn result tables into samples (group comparisons, Relation, Describe):
the Statistics form (statistics_form.py) with, above the result, a guide that says what to plug in (until there is
enough input), what is averaged into one sample (a warning when different things, e.g. bands, are mixed) and the
block's own warnings; then graphs and a summary (a GroupResultView) above the full tables.

A window gives: guide_html(), enough() -> bool, averaged_tables() -> [(name, table)], make_view() and
show_outputs(outputs). The functions here say where an input comes from and whether inputs were made the same way.
"""
from __future__ import annotations

import html

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QLabel, QSplitter

from nims.api import TableData, to_dict
from nims.modlib.internal.statistics.common import load_list, short_list
from nims.modlib.internal.statistics.groups import REPEATS, averaged_over, input_label

from nims.modlib.internal.windows.statistics_form import TableFormWindow

NOTE_STYLE = "background:#eceff1; border-radius:4px; padding:5px; color:#37474f;"
WARN_STYLE = "background:#fff3e0; border:1px solid #ffb74d; border-radius:4px; padding:5px;"
MEASURE_EXAMPLES = """<table cellpadding="4">
<tr><td><b>Question about</b></td><td><b>Block before this one</b></td><td><b>Value</b></td></tr>
<tr><td>the strength of a frequency band</td><td>Spectral analysis (output "bands")</td><td>power or relative</td></tr>
<tr><td>how much neurons fire</td><td>Firing Rate</td><td>mean_rate_hz</td></tr>
<tr><td>the size of the response to a stimulus</td><td>Measure</td><td>peak</td></tr>
</table>"""


# where an input comes from (Qt-free: reads the graph the block is in) ---------------------------------------
def upstream(graph, node, port: str) -> list:
    """The blocks above one input, nearest first (each once)."""
    out, seen = [], set()
    link = graph.input_link(node, port) if graph is not None else None
    todo = [graph.nodes.get(link.src)] if link is not None else []
    while todo:
        n = todo.pop(0)
        if n is None or n.id in seen:
            continue
        seen.add(n.id)
        out.append(n)
        for l in graph.links.values():
            if l.dst == n.id:
                todo.append(graph.nodes.get(l.src))
    return out


def comes_from(graph, node, port: str) -> str:
    """ "rec1.rhs → Frequency filter → Spectral analysis" (the first chain up; long chains shortened)."""
    chain = list(reversed(upstream(graph, node, port)))
    names = []
    for n in chain:
        path = getattr(n, "path", "")
        names.append(path.replace("\\", "/").rsplit("/", 1)[-1] if path else n.title)
    if len(names) > 4:
        names = names[:1] + ["…"] + names[-2:]
    return " → ".join(names)


def _settings(n) -> dict:
    params = getattr(n, "params", None)
    try:
        return to_dict(params) if params is not None else {}
    except Exception:
        return {}


def _short(value, n: int = 24) -> str:
    text = str(value)
    return text if len(text) <= n else text[:n - 1] + "…"


def differences(graph, node, ports: list[str], names: dict) -> list[str]:
    """Settings of the blocks above the inputs that differ from those above the first input: "ctrl 2 —
    Frequency filter: low 1 → 4". Blocks are matched by their place in the chain and their kind; data files are
    expected to differ and are not compared."""
    def processing(n) -> bool:   # a block that processes its input (sources such as a generator are the data)
        return bool(getattr(n, "processor", None)) and any(l.dst == n.id for l in graph.links.values())

    chains = {p: [n for n in upstream(graph, node, p) if processing(n)] for p in ports}
    if len(chains) < 2:
        return []
    first_port = ports[0]
    ref = chains[first_port]
    out = []
    for port in ports[1:]:
        chain = chains[port]
        kinds = [n.processor for n in chain]
        if kinds != [n.processor for n in ref]:
            out.append(f"{input_label(port, names)}: other blocks above it than above "
                       f"{input_label(first_port, names)} ({' → '.join(reversed(kinds)) or 'none'})")
            continue
        for a, b in zip(ref, chain):
            sa, sb = _settings(a), _settings(b)
            changed = [k for k in sorted(set(sa) | set(sb)) if sa.get(k) != sb.get(k)]
            if changed:
                what = ", ".join(f"{k} {_short(sa.get(k))} → {_short(sb.get(k))}" for k in changed[:3])
                out.append(f"{input_label(port, names)} — {b.title}: {what}" + (" …" if len(changed) > 3 else ""))
    return out


def averaging_note(table: TableData, sample: str, split: list[str]) -> tuple[str, bool]:
    """(what is averaged into one sample, as rich text — "" when nothing is; different things are mixed)."""
    columns = averaged_over(table, sample, split)
    if not columns:
        return "", False
    esc = html.escape
    what = " and ".join(f"{len(values)} values of <b>{esc(c)}</b>" for c, values in columns)
    text = f"One sample = one {esc(sample or 'input')}: the average over {what}."
    mixed = [(c, values) for c, values in columns if c not in REPEATS]
    for c, values in mixed:
        text += (f"<br><b>{esc(c)} is mixed:</b> {esc(short_list(values))} are averaged into one number. To see "
                 f"each one, tick <b>{esc(c)}</b> in the list \"… separately per\".")
    return text, bool(mixed)


def differences_note(diffs: list[str]) -> str:
    """The warning about inputs that were not made the same way ("" when they were)."""
    if not diffs:
        return ""
    return ("<b>The inputs were not made the same way</b> — the blocks above them have other settings, so a difference "
            "may come from the processing:<br>" + "<br>".join(diffs[:8]) + ("<br>…" if len(diffs) > 8 else ""))


def note_label(style: str = NOTE_STYLE) -> QLabel:
    label = QLabel()
    label.setTextFormat(Qt.RichText)
    label.setWordWrap(True)
    label.setStyleSheet(style)
    return label


class SampleFormWindow(TableFormWindow):
    """Statistics form + guide, notes and graphs."""

    # to give ---------------------------------------------------------------------------------------------------
    def guide_html(self) -> str:
        return ""

    def enough(self) -> bool:
        """Are there enough inputs to compute anything?"""
        return True

    def averaged_tables(self) -> list[tuple[str, TableData]]:
        """[(what the table is, one table)] whose rows are averaged into samples."""
        return []

    def make_view(self):
        raise NotImplementedError

    def show_outputs(self, outputs: dict):
        raise NotImplementedError

    # -----------------------------------------------------------------------------------------------------------
    def build(self, body):
        self.table: TableData | None = None   # before the form is built: its lists read it
        super().build(body)
        self.result = self.make_view()
        right = self.tabs.parentWidget().layout()
        split = QSplitter(Qt.Vertical)
        right.replaceWidget(self.tabs, split)
        split.addWidget(self.result)
        split.addWidget(self.tabs)
        split.setStretchFactor(0, 3)
        split.setStretchFactor(1, 2)
        right.setStretchFactor(split, 1)
        self.conclusion.hide()   # shown for errors only
        self.build_inputs(self.input_info.parentWidget().layout())
        self.guide, self.notes = note_label(), note_label()
        self.guide.setText(self.guide_html())
        right.insertWidget(1, self.guide)
        right.insertWidget(2, self.notes)
        self._update_notes()

    def build_inputs(self, left):
        """Add the window's own boxes to the settings column (a layout)."""

    def _update_notes(self):
        """The guide until there are enough inputs; then what is averaged and the warnings of the last run."""
        guide = not self.enough()
        self.guide.setVisible(guide)
        self.result.setVisible(not guide)
        if guide:
            self.conclusion.hide()   # the guide says it better than "connect inputs to at least …"
        lines, warned = [], False
        for name, table in self.averaged_tables() if not guide else ():
            text, mixed = averaging_note(table, self.params.sample, load_list(self.params.split))
            if text:
                lines.append((f"<b>{html.escape(name)}:</b> " if name else "") + text)
                warned = warned or mixed
        if not guide and self.last_outputs:
            lines += ["⚠ " + html.escape(message) for message in self.node.warnings]
            warned = warned or bool(self.node.warnings)
        self.notes.setText("<br>".join(lines))
        self.notes.setStyleSheet(WARN_STYLE if warned else NOTE_STYLE)
        self.notes.setVisible(bool(lines))

    def _sync_values(self):
        super()._sync_values()
        if hasattr(self, "notes"):   # not yet while the form is being built
            self._update_notes()

    def on_outputs(self, outputs: dict):
        super().on_outputs(outputs)
        self._update_notes()
        if not isinstance(outputs.get("out"), TableData):
            self.result.clear()
            return
        self.conclusion.hide()
        self.show_outputs(outputs)

    def on_error(self, message: str):
        super().on_error(message)
        self.result.clear()
        self.conclusion.show()
        self._update_notes()


__all__ = ["MEASURE_EXAMPLES", "NOTE_STYLE", "SampleFormWindow", "WARN_STYLE", "averaging_note", "comes_from",
           "differences", "differences_note", "note_label", "upstream"]
