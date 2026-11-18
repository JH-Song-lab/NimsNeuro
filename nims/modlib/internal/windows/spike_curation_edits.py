"""Spike Curation part: the list of edits — what was changed by hand, removable one by one.

Each entry of the block's edit list (nims/modlib/internal/spike/curation.py) is one line, newest last. Removing a
line takes that edit out (the ones after it stay); "Undo last" removes the newest. Unit labels are listed
below as a summary (they are changed with the label buttons).
"""
from __future__ import annotations

from PySide6.QtCore import Signal
from PySide6.QtWidgets import QHBoxLayout, QLabel, QListWidget, QPushButton, QVBoxLayout, QWidget


def describe(e: dict) -> str:
    ch, op = e.get("ch"), e.get("op")
    if op == "delete":
        n = len(e.get("peaks", []))
        return f"Ch {ch}: deleted {n} spike{'s' if n != 1 else ''}"
    if op == "move":
        n = len(e.get("peaks", []))
        return f"Ch {ch}: moved {n} spike{'s' if n != 1 else ''} → unit {e.get('to')}"
    if op == "realign":
        n = len(e.get("peaks", []))
        return (f"Ch {ch}: re-detected {n} spike{'s' if n != 1 else ''} → unit {e.get('to')} "
                f"(± {e.get('within_ms', 1.0):g} ms)")
    if op == "add":
        n = len(e.get("peaks", []))
        return f"Ch {ch}: added {n} missed spike{'s' if n != 1 else ''} → unit {e.get('to')}"
    if op == "merge":
        return f"Ch {ch}: merged units {' + '.join(map(str, e.get('clusters', [])))}"
    if op == "split":
        return f"Ch {ch}: split unit {e.get('cluster')} into {e.get('n')}"
    if op == "renumber":
        return f"Ch {ch}: unit {e.get('cluster')} renumbered → {e.get('to')} (a unit {e.get('to')} gets {e.get('cluster')})"
    return f"Ch {ch}: {op}"


class EditLog(QWidget):
    removeRequested = Signal(int)     # index into the edit list
    undoRequested = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.list = QListWidget()
        self.remove = QPushButton("Remove selected edit")
        self.remove.clicked.connect(self._remove)
        self.undo = QPushButton("Undo last (Ctrl+Z)")
        self.undo.clicked.connect(self.undoRequested)
        self.labels = QLabel("")
        self.labels.setWordWrap(True)
        self.labels.setStyleSheet("color:#607d8b;")
        row = QHBoxLayout()
        row.addWidget(self.undo)
        row.addWidget(self.remove)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(2, 2, 2, 2)
        lay.addWidget(self.list, 1)
        lay.addLayout(row)
        lay.addWidget(self.labels)

    def show_edits(self, edits: list, groups: dict, record: dict | None = None):
        self.list.clear()
        for e in edits:
            self.list.addItem(describe(e))
        self.list.scrollToBottom()
        n = sum(len(v) for v in (groups or {}).values())
        text = f"{n} unit label{'s' if n != 1 else ''} set" if n else "No unit labels yet"
        if record and record.get("doubles"):
            d = record["doubles"]
            text += f"  ·  {d} double detection{'s' if d != 1 else ''} removed by re-detect"
        if record and record.get("skipped_channels"):
            text += ("  ·  input changed on channel(s) " + ", ".join(record["skipped_channels"])
                     + ": their edits other than deletions are not applied")
        self.labels.setText(text)
        self.remove.setEnabled(bool(edits))
        self.undo.setEnabled(bool(edits) or bool(n))

    def _remove(self):
        r = self.list.currentRow()
        if r >= 0:
            self.removeRequested.emit(r)
