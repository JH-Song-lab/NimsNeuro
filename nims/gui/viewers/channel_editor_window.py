"""Editor window of the "Channel editor" block (double-click the block, or "Edit…" on it).

Three columns, no syntax to learn:
  * Input channels: select some (Ctrl/Shift-click) and press "Add to output →" (or double-click).
    Virtual channel: pick A, an operation (A − B, A + B) and B, then "Add"; "Mean of selected"
    adds the per-sample average of the selected input channels.
  * Outputs: one entry per output port (out1, out2, …). "+ New output" makes one from the selected
    input channels (all channels when none is selected); ▲ / ▼ change the port order.
  * Channels of the chosen output: their order — drag a row by its ≡ handle (several selected rows
    move together), or ▲ / ▼ (Alt+↑ / Alt+↓); the selection stays on the moved channels — and their
    name (double-click the Name cell or F2; empty = keep the original name).

Everything is stored in the block's `groups` text (see nims/processing/editor/channel_editor.py)
as soon as it changes, so Live mode recomputes downstream right away.
"""
from __future__ import annotations

import numbers
import re
from dataclasses import dataclass

from PySide6.QtCore import Qt
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (QAbstractItemView, QCheckBox, QComboBox, QGridLayout, QGroupBox, QHBoxLayout,
                               QLabel, QListWidget, QListWidgetItem, QPushButton, QSplitter, QVBoxLayout, QWidget)

from nims.core.channel_expr import NAME_FORBIDDEN, parse_item, split_top
from nims.processing.editor.channel_editor import BLOCK_NAME, group_texts, ids_text, plan

from ..widgets.reorder_list import ReorderList
from .base import ViewerWindow
from .registry import register_window

OPS = [("A − B", "-"), ("A + B", "+")]
BAD_COLOR = QColor("#9e9e9e")
ERR_COLOR = QColor("#e53935")


def _is_int(c) -> bool:
    return isinstance(c, numbers.Integral) and not isinstance(c, bool)


def ref(c) -> str:
    """Channel reference inside an expression: ch5, or {A-001} for text ids."""
    return f"ch{c}" if _is_int(c) else f"{{{c}}}"


def pretty(expr: str, label=str) -> str:
    """ "ch2-ch1" -> "2 (CA1a) − 1 (Ref)": channel references shown with their labels."""
    text = re.sub(r"\bch(\d+)\s*:\s*(?:ch)?(\d+)", lambda m: f"{label(m.group(1))} … {label(m.group(2))}", expr)
    text = re.sub(r"\{([^{}]*)\}", lambda m: label(m.group(1).strip()), text)
    text = re.sub(r"\bch(\d+)\b", lambda m: label(m.group(1)), text)
    text = re.sub(r"\s*-\s*", " − ", text)
    text = re.sub(r"\s*\+\s*", " + ", text)
    return text.replace("mean(", "mean of (")


@dataclass
class Entry:
    """One channel of an output: `src` is an input channel id (as text), "all", or an expression."""
    src: str
    name: str = ""
    virtual: bool = False


def parse_outputs(text: str, all_ids: list | None) -> list[list[Entry]]:
    """The block's groups text -> entries per output ("all" is expanded when the channels are known)."""
    out = []
    for group in group_texts(text):
        entries = []
        for piece in split_top(group, ","):
            if not piece:
                continue
            try:
                item = parse_item(piece)
            except ValueError:
                entries.append(Entry(piece))  # kept as typed; shown as an error
                continue
            if item.virtual:
                entries.append(Entry(item.source, item.name, virtual=True))
            elif item.ids is None:
                if all_ids is None:
                    entries.append(Entry("all"))
                else:
                    entries += [Entry(str(c)) for c in all_ids]
            else:
                entries += [Entry(str(c), item.name if len(item.ids) == 1 else "") for c in item.ids]
        out.append(entries)
    return out


def format_outputs(outputs: list[list[Entry]]) -> str:
    """Entries per output -> groups text; runs of unnamed channel ids are written as ranges."""
    groups = []
    for entries in outputs:
        pieces, run = [], []

        def flush():
            if run:
                pieces.append(ids_text([int(s) if s.lstrip("-").isdigit() else s for s in run]))
                run.clear()
        for e in entries:
            if not e.virtual and not e.name and e.src != "all":
                run.append(e.src)
                continue
            flush()
            pieces.append(f"{e.name}={e.src}" if e.name else e.src)
        flush()
        groups.append(", ".join(pieces))
    return "; ".join(groups)


def clean_name(name: str) -> str:
    return "".join(c for c in name if c not in NAME_FORBIDDEN).strip()


@register_window(BLOCK_NAME)
class ChannelEditorWindow(ViewerWindow):
    wants_inputs = True
    wants_outputs = False  # previews are computed here from the channel list

    # UI ---------------------------------------------------------------------------------
    def build(self, body: QWidget):
        self.input = None
        self.outputs: list[list[Entry]] = parse_outputs(self.params.groups, None)
        self.current = 0
        self.link_box.setVisible(False)
        self.resize(1100, 640)

        # input channels
        self.chan_list = QListWidget()
        self.chan_list.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.chan_list.itemDoubleClicked.connect(lambda *_: self.add_selected())
        add_btn = QPushButton("Add to output →")
        add_btn.setToolTip("Add the selected input channels to the output on the right")
        add_btn.clicked.connect(self.add_selected)
        virt = QGroupBox("Virtual channel")
        self.a_combo, self.op_combo, self.b_combo = QComboBox(), QComboBox(), QComboBox()
        for label, op in OPS:
            self.op_combo.addItem(label, op)
        vadd = QPushButton("Add")
        vadd.clicked.connect(self.add_virtual)
        mean_btn = QPushButton("Mean of selected channels")
        mean_btn.setToolTip("Add one channel: the average of the selected input channels")
        mean_btn.clicked.connect(self.add_mean)
        vg = QGridLayout(virt)
        vg.addWidget(QLabel("A"), 0, 0)
        vg.addWidget(self.a_combo, 0, 1)
        vg.addWidget(self.op_combo, 1, 1)
        vg.addWidget(QLabel("B"), 2, 0)
        vg.addWidget(self.b_combo, 2, 1)
        vg.addWidget(vadd, 3, 1)
        vg.addWidget(mean_btn, 4, 0, 1, 2)
        left = self._column("Input channels", self.chan_list, [add_btn], virt)

        # outputs
        self.out_list = QListWidget()
        self.out_list.currentRowChanged.connect(self._output_chosen)
        new_btn = QPushButton("+ New output")
        new_btn.setToolTip("New output port with the selected input channels (all channels when none is selected)")
        new_btn.clicked.connect(self.new_output)
        del_btn = QPushButton("Remove")
        del_btn.clicked.connect(self.remove_output)
        up, down = QPushButton("▲"), QPushButton("▼")
        up.setToolTip("Move this output up (changes its port number)")
        down.setToolTip("Move this output down (changes its port number)")
        up.clicked.connect(lambda: self.move_output(-1))
        down.clicked.connect(lambda: self.move_output(1))
        self.rest_box = QCheckBox("Extra output with the\nchannels not used above")
        self.rest_box.toggled.connect(lambda on: self._option(rest=on))
        self.renumber_box = QCheckBox("Number channels 1, 2, 3 …\nin each output")
        self.renumber_box.toggled.connect(lambda on: self._option(renumber=on))
        opts = QWidget()
        ol = QVBoxLayout(opts)
        ol.setContentsMargins(0, 4, 0, 0)
        ol.addWidget(self.rest_box)
        ol.addWidget(self.renumber_box)
        middle = self._column("Outputs", self.out_list, [new_btn, del_btn, up, down], opts)

        # channels of the current output
        self.table = ReorderList(["", "#", "Channel", "Name (double-click to edit)"], editable_column=3)
        self.table.setColumnWidth(1, 34)
        self.table.setColumnWidth(2, 220)
        self.table.reordered.connect(self.reorder_channels)
        self.table.edited.connect(self.set_name)
        self.table.moveRequested.connect(self.move_channels)
        c_up, c_down, c_del = QPushButton("▲ Up"), QPushButton("▼ Down"), QPushButton("Remove")
        c_up.setToolTip("Move the selected channels up (Alt+↑) — or drag them by the ≡ handle")
        c_down.setToolTip("Move the selected channels down (Alt+↓) — or drag them by the ≡ handle")
        c_up.clicked.connect(lambda: self.move_channels(-1))
        c_down.clicked.connect(lambda: self.move_channels(1))
        c_del.clicked.connect(self.remove_channels)
        self.message = QLabel()
        self.message.setWordWrap(True)
        self.table_title = QLabel()
        right = self._column("", self.table, [c_up, c_down, c_del], self.message, title_label=self.table_title)

        split = QSplitter(Qt.Horizontal)
        for w in (left, middle, right):
            split.addWidget(w)
        split.setStretchFactor(2, 1)
        split.setSizes([280, 230, 590])
        lay = QVBoxLayout(body)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(split)
        self._refresh_all()

    @staticmethod
    def _column(title, main, buttons, extra=None, title_label=None) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setContentsMargins(6, 0, 6, 6)
        head = title_label or QLabel()
        if title:
            head.setText(f"<b>{title}</b>")
        lay.addWidget(head)
        lay.addWidget(main, 1)
        row = QHBoxLayout()
        for b in buttons:
            row.addWidget(b)
        row.addStretch()
        lay.addLayout(row)
        if extra is not None:
            lay.addWidget(extra)
        return w

    # data -------------------------------------------------------------------------------
    def on_data(self, result: dict):
        x = (result.get("inputs") or {}).get("in")
        if x is not self.input:
            self.input = x
            self._fill_inputs()
        self.sync_from_params()

    def sync_from_params(self):
        """Show the block's current parameters (unless they are what this window wrote)."""
        ids = list(self.input.channels) if self.input is not None else None
        fresh = parse_outputs(self.params.groups, ids)
        if format_outputs(fresh) != format_outputs(self.outputs) or (
                ids is not None and any(e.src == "all" for o in self.outputs for e in o)):
            self.outputs = fresh
        self._refresh_all()

    def _input_ids(self) -> list:
        return list(self.input.channels) if self.input is not None else []

    def _label(self, src: str) -> str:
        x = self.input
        if x is not None:
            for i, c in enumerate(x.channels):
                if str(c) == src:
                    return x.channel_label(i)
        return "all channels" if src == "all" else src

    def _fill_inputs(self):
        keep = set(self.selected_input_ids())
        self.chan_list.clear()
        a, b = self.a_combo.currentData(), self.b_combo.currentData()
        self.a_combo.clear()
        self.b_combo.clear()
        x = self.input
        if x is None:
            self.status("connect a signal to the input to choose channels")
            return
        bad = set(x.bad_channels)
        for i, c in enumerate(x.channels):
            label = x.channel_label(i)
            item = QListWidgetItem(label + ("   (bad)" if c in bad else ""))
            item.setData(Qt.UserRole, c)
            if c in bad:
                item.setForeground(BAD_COLOR)
            self.chan_list.addItem(item)
            item.setSelected(c in keep)
            self.a_combo.addItem(label, c)
            self.b_combo.addItem(label, c)
        self.a_combo.setCurrentIndex(max(self.a_combo.findData(a), 0))
        self.b_combo.setCurrentIndex(max(self.b_combo.findData(b), min(1, self.b_combo.count() - 1)))
        self.status(f"input: {x.n_channels} channels")

    # display ----------------------------------------------------------------------------
    def _refresh_all(self):
        self._sync_options()
        self._fill_outputs()
        self._fill_table()

    def _sync_options(self):
        for box, value in ((self.rest_box, self.params.rest), (self.renumber_box, self.params.renumber)):
            box.blockSignals(True)
            box.setChecked(bool(value))
            box.blockSignals(False)

    def _fill_outputs(self):
        self.current = min(max(self.current, 0), len(self.outputs) - 1)
        self.out_list.blockSignals(True)
        self.out_list.clear()
        for i, entries in enumerate(self.outputs):
            n = "all" if any(e.src == "all" for e in entries) else len(entries)
            self.out_list.addItem(f"out{i + 1}  ·  {n} channel{'s' if n != 1 else ''}")
        if self.params.rest:
            item = QListWidgetItem(f"out{len(self.outputs) + 1}  ·  the rest")
            item.setFlags(Qt.NoItemFlags)
            self.out_list.addItem(item)
        self.out_list.setCurrentRow(self.current)
        self.out_list.blockSignals(False)

    def _fill_table(self, select: list[int] | None = None):
        """Show the channels of the current output. Without `select`, the channels that were selected
        stay selected (refreshes after every change must not drop what the user is working on)."""
        entries = self.outputs[self.current]
        if select is None:
            shown = getattr(self, "_shown", [])
            kept = [shown[r] for r in self.table.selected_rows() if r < len(shown)]
            select = [r for r, e in enumerate(entries) if any(e is k for k in kept)]
        self._shown = list(entries)
        self.table_title.setText(f"<b>Channels of out{self.current + 1}</b> — drag ≡ to change the order")
        errors = self._errors()
        rows = [[str(r + 1), ("ƒ  " + pretty(e.src, self._label)) if e.virtual else self._label(e.src), e.name]
                for r, e in enumerate(entries)]

        def tips(r):
            e = entries[r]
            return {2: "Virtual channel computed from other channels" if e.virtual else "",
                    3: "Name in this output (empty = keep the original name)"}
        self.table.set_rows(rows, select=select, tooltips=tips)
        self.message.setStyleSheet(f"color:{'#e53935' if errors else '#607d8b'};")
        self.message.setText(errors or "Tip: Ctrl / Shift-click selects several channels; drag them together by ≡.")

    def _errors(self) -> str:
        x = self.input
        if x is None:
            return ""
        ids = list(x.channels)
        names = [str(x.channel_names[i]) if i < len(x.channel_names) else "" for i in range(len(ids))]
        try:
            plan(self.params, ids, names)
        except ValueError as e:
            return str(e)
        return ""

    # writing ----------------------------------------------------------------------------
    def write(self, **other):
        changes = dict(other)
        text = format_outputs(self.outputs)
        if text != self.params.groups:
            changes["groups"] = text
        if changes:
            self.set_params(**changes)

    def _option(self, **changes):
        if any(getattr(self.params, k) != v for k, v in changes.items()):
            self.write(**changes)
            self._fill_outputs()
            self._fill_table()

    # inputs -> output ---------------------------------------------------------------------
    def selected_input_ids(self) -> list:
        if not hasattr(self, "chan_list"):
            return []
        rows = sorted(self.chan_list.row(i) for i in self.chan_list.selectedItems())
        return [self.chan_list.item(r).data(Qt.UserRole) for r in rows]

    def select_inputs(self, ids):
        """Select input channels by id (tests / scripts)."""
        wanted = set(ids)
        for r in range(self.chan_list.count()):
            item = self.chan_list.item(r)
            item.setSelected(item.data(Qt.UserRole) in wanted)

    def _expand_all(self, entries: list[Entry]) -> list[Entry]:
        if self.input is None or not any(e.src == "all" for e in entries):
            return entries
        out = []
        for e in entries:
            out += [Entry(str(c)) for c in self.input.channels] if e.src == "all" else [e]
        return out

    def _append(self, new: list[Entry]):
        entries = self._expand_all(self.outputs[self.current])
        have = {e.src for e in entries if not e.virtual}
        skipped = [e.src for e in new if not e.virtual and e.src in have]
        added = [e for e in new if e.virtual or e.src not in have]
        self.outputs[self.current] = entries + added
        self.write()
        self._fill_outputs()
        n = len(entries)
        self._fill_table(select=list(range(n, n + len(added))))
        if skipped:
            self.message.setStyleSheet("color:#607d8b;")
            self.message.setText(f"Already in out{self.current + 1}: {', '.join(skipped)}")

    def add_selected(self):
        ids = self.selected_input_ids()
        if not ids:
            self._hint("Select input channels on the left first.")
            return
        self._append([Entry(str(c)) for c in ids])

    def add_virtual(self):
        if self.a_combo.count() == 0:
            self._hint("Connect a signal to the input first.")
            return
        a, b, op = self.a_combo.currentData(), self.b_combo.currentData(), self.op_combo.currentData()
        self._append([Entry(f"{ref(a)}{op}{ref(b)}", virtual=True)])

    def add_mean(self):
        ids = self.selected_input_ids()
        if len(ids) < 2:
            self._hint("Select at least 2 input channels on the left first.")
            return
        if all(_is_int(c) for c in ids) and ids == list(range(ids[0], ids[0] + len(ids))):
            args = f"ch{ids[0]}:ch{ids[-1]}"
        else:
            args = ", ".join(ref(c) for c in ids)
        self._append([Entry(f"mean({args})", virtual=True)])

    def _hint(self, text: str):
        self.message.setStyleSheet("color:#e65100;")
        self.message.setText(text)

    # outputs ------------------------------------------------------------------------------
    def _output_chosen(self, row: int):
        if 0 <= row < len(self.outputs):
            self.current = row
            self._fill_table()

    def choose_output(self, i: int):
        self.out_list.setCurrentRow(i)

    def new_output(self):
        ids = self.selected_input_ids()
        self.outputs.append([Entry(str(c)) for c in ids] if ids else [Entry("all")])
        self.current = len(self.outputs) - 1
        self.write()
        self._refresh_all()

    def remove_output(self):
        if len(self.outputs) <= 1:
            self._hint("The block needs at least one output.")
            return
        del self.outputs[self.current]
        self.current = min(self.current, len(self.outputs) - 1)
        self.write()
        self._refresh_all()

    def move_output(self, delta: int):
        i, j = self.current, self.current + delta
        if not 0 <= j < len(self.outputs):
            return
        self.outputs[i], self.outputs[j] = self.outputs[j], self.outputs[i]
        self.current = j
        self.write()
        self._refresh_all()

    # channels of the output -------------------------------------------------------------------
    def selected_rows(self) -> list[int]:
        return self.table.selected_rows()

    def select_rows(self, rows):
        self.table.select_rows(list(rows))

    def reorder_channels(self, order: list[int]):
        """New order of the current output's channels (order[i] = previous row now at i), e.g. a drag."""
        entries = self._expand_all(self.outputs[self.current])
        if sorted(order) != list(range(len(entries))):
            return
        moved = [entries[r] for r in self.table.moved if r < len(entries)]
        self.outputs[self.current] = [entries[i] for i in order]
        self.write()
        new = self.outputs[self.current]
        self._fill_table(select=[r for r, e in enumerate(new) if moved and any(e is m for m in moved)])
        self.table.setFocus()

    def move_channels(self, delta: int):
        rows = self.selected_rows()
        entries = self._expand_all(self.outputs[self.current])
        if not rows or (delta < 0 and rows[0] == 0) or (delta > 0 and rows[-1] == len(entries) - 1):
            self.table.setFocus()  # nothing to move, but keep the selection active
            return
        order = list(range(len(entries)))
        for r in (rows if delta < 0 else reversed(rows)):
            order[r], order[r + delta] = order[r + delta], order[r]
        self.outputs[self.current] = [entries[i] for i in order]
        self.write()
        self._fill_table(select=[r + delta for r in rows])
        self.table.setFocus()

    def remove_channels(self):
        rows = self.selected_rows()
        entries = self._expand_all(self.outputs[self.current])
        if not rows:
            return
        keep = [e for r, e in enumerate(entries) if r not in rows]
        if not keep:
            self._hint("An output needs at least one channel (remove the whole output instead).")
            return
        self.outputs[self.current] = keep
        self.write()
        self._fill_outputs()
        self._fill_table(select=[min(rows[0], len(keep) - 1)])
        self.table.setFocus()

    def set_name(self, row: int, name: str):
        entries = self._expand_all(self.outputs[self.current])
        if not 0 <= row < len(entries):
            return
        clean = clean_name(name)
        e = entries[row]
        if not e.virtual and self.input is not None and clean:
            i = next((k for k, c in enumerate(self.input.channels) if str(c) == e.src), None)
            if i is not None and i < len(self.input.channel_names) and str(self.input.channel_names[i]) == clean:
                clean = ""  # same as the original name: nothing to store
        e.name = clean
        self.outputs[self.current] = entries
        self.write()
        self._fill_table(select=[row])
        if clean_name(name) != name.strip():
            self._hint(f"Names cannot contain {' '.join(NAME_FORBIDDEN)} — removed.")
