"""Header bar of a For-each frame (a widget inside the frame item): files, sweep, preview file, cores, Run / Stop.

    [⟳ For each file]  [D:/rec/*.rhs ▾]  40 files  [+ Sweep]   preview [rec01 ▾]   cores [6]   [▶ Run]
    with a parameter sweep:              3 files × 4 = 12 runs  [Sweep: Low cut (Hz) ×4]

The Sweep button opens the sweep form (a frame action, like the file menu).

The file button opens a menu (choose a folder, pick files, use the files loaded on the canvas, edit the
pattern); those need dialogs, so they are sent to the main window as frame actions (`on_action(name)`). Preview file and core count
are set on the block directly (both are undoable edits). `sync()` pulls the block's state back in
without emitting change signals.
"""
from __future__ import annotations

import os

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QComboBox, QHBoxLayout, QLabel, QMenu, QPushButton, QSpinBox, QToolButton,
                               QWidget)

from nims.framework.graph import model as M
from nims.framework.graph.nodes.foreach_node import display_names, format_value

STYLE = """
QWidget#FrameHeader { background: transparent; }
QLabel { color: white; font-size: 8pt; background: transparent; }
QLabel#Title { font-weight: bold; font-size: 9pt; }
QToolButton#Source, QToolButton#Sweep { color: #004d40; background: rgba(255,255,255,230); border: 1px solid #b2dfdb;
    border-radius: 3px; padding: 1px 6px; font-size: 8pt; }
QToolButton#Sweep[on="true"] { color: white; background: #00897b; border: 1px solid #00695c; }
QComboBox, QSpinBox { font-size: 8pt; padding: 0px 2px; min-height: 17px; max-height: 19px; background: white;
    color: #263238; border: 1px solid #b2dfdb; border-radius: 2px; }
QComboBox QAbstractItemView { font-size: 8pt; background: white; color: #263238; selection-background-color: #00897b;
    selection-color: white; }
QPushButton#Run { font-size: 8pt; font-weight: bold; color: #004d40; background: #e0f2f1; border: 1px solid #b2dfdb;
    border-radius: 3px; padding: 1px 10px; }
QPushButton#Run[stop="true"] { color: white; background: #e53935; border: 1px solid #c62828; }
QPushButton#Run:disabled { color: #90a4ae; background: #eceff1; }
"""
SOURCE_W = 230


class FrameHeader(QWidget):
    def __init__(self, node: M.ForEachNode, on_action, can_edit=lambda: True, is_busy=lambda: False):
        super().__init__()
        self.setObjectName("FrameHeader")
        self.setAttribute(Qt.WA_TranslucentBackground)
        self.setStyleSheet(STYLE)
        self.node = node
        self.on_action = on_action
        self.can_edit = can_edit
        self.is_busy = is_busy
        self._files: list[str] = []
        self._source_text = ""
        self._source_w = SOURCE_W
        self._sweep_text = ""
        lay = QHBoxLayout(self)
        lay.setContentsMargins(4, 2, 4, 2)
        lay.setSpacing(6)
        self.title = QLabel()
        self.title.setObjectName("Title")
        lay.addWidget(self.title)
        self.source = QToolButton()
        self.source.setObjectName("Source")
        self.source.setPopupMode(QToolButton.InstantPopup)
        self.source.setToolButtonStyle(Qt.ToolButtonTextOnly)
        menu = QMenu(self.source)
        menu.addAction("Choose folder…", lambda: self._action("folder"))
        menu.addAction("Pick files…", lambda: self._action("files"))
        menu.addAction("Use loaded files…", lambda: self._action("loaded"))
        menu.addAction("Edit pattern…", lambda: self._action("pattern"))
        menu.addSeparator()
        none = menu.addAction("No files (the sweep's runs only)", lambda: self._action("no files"))
        none.setToolTip("Run the frame once per combination of the swept values, without recordings: a block such "
                        "as Signal generator inside makes the data")
        self.source.setMenu(menu)
        lay.addWidget(self.source)
        self.count = QLabel()
        lay.addWidget(self.count)
        self.sweep = QToolButton()
        self.sweep.setObjectName("Sweep")
        self.sweep.clicked.connect(lambda: self._action("sweep"))
        lay.addWidget(self.sweep)
        lay.addSpacing(4)
        lay.addWidget(QLabel("preview"))
        self.preview = QComboBox()
        self.preview.setMinimumContentsLength(10)
        self.preview.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.preview.setToolTip("File used while you edit: block windows, views and Live mode inside the frame show it")
        self.preview.currentIndexChanged.connect(self._preview_changed)
        lay.addWidget(self.preview)
        lay.addSpacing(4)
        lay.addWidget(QLabel("cores"))
        self.cores = QSpinBox()
        self.cores.setRange(0, max(1, os.cpu_count() or 1))
        self.cores.setSpecialValueText("auto")
        self.cores.setKeyboardTracking(False)
        self.cores.setToolTip("Files processed at the same time (worker processes). "
                              "auto = number of CPU cores − 1. Each one holds one recording in memory.")
        self.cores.valueChanged.connect(self._cores_changed)
        lay.addWidget(self.cores)
        lay.addStretch(1)
        self.run = QPushButton("▶ Run")
        self.run.setObjectName("Run")
        self.run.setToolTip("Run the blocks inside the frame once per file (in parallel)")
        self.run.clicked.connect(self._run_clicked)
        lay.addWidget(self.run)
        self.sync()

    # model -> widgets ------------------------------------------------------------------------
    def sync(self):
        n = self.node
        self.title.setText("⟳ " + (n.title or "For each file"))
        text = n.source_text()
        self._source_text = text
        self._elide_source(self._source_w)
        files = n.listed_files()
        self.source.setToolTip(f"{text}\n{len(files)} file(s). Click to choose a folder / files, use the files "
                               "loaded on the canvas, or edit the pattern (** searches sub-folders). You can also "
                               "drop files onto the frame.")
        runs = n.runs_text(len(files))
        self.count.setText(runs if n.sweep or n.mode == n.NONE
                           else f"{len(files)} file{'s' if len(files) != 1 else ''}")
        self.count.setToolTip(runs)
        if n.sweep:
            targets = n.sweep_targets()
            sizes = [len(a["values"]) for a in n.sweep]
            if len(sizes) == 1:
                t = targets[0]
                self._sweep_text = f"Sweep: {t[1].label if t else '(block gone)'} ×{sizes[0]}"
            else:
                self._sweep_text = f"Sweep: {len(sizes)} parameters ({' × '.join(map(str, sizes))})"
            lines = [f"{col or '(its block is gone)'} = " + ", ".join(format_value(v) for v in a["values"][:20])
                     + ("…" if len(a["values"]) > 20 else "") for col, a in zip(n.sweep_columns(), n.sweep)]
            self.sweep.setToolTip("Parameter sweep:\n" + "\n".join(lines)
                                  + "\nThe blocks run again for each combination. Click to change or remove it.")
        else:
            self._sweep_text = "+ Sweep"
            self.sweep.setToolTip("Parameter sweep: run the frame again for each value of parameters of blocks inside "
                                  "it (e.g. a cut-off of 100, 200, 300 Hz; with two parameters, every combination); "
                                  "the tables get a column for each")
        self.sweep.setText(self._sweep_text)
        self.sweep.setProperty("on", "true" if n.sweep else "false")
        self.sweep.style().unpolish(self.sweep)
        self.sweep.style().polish(self.sweep)
        self.preview.blockSignals(True)
        if files != self._files or self.preview.count() != len(files):  # rebuild only when the list changed
            self._files = files
            self.preview.clear()
            names = display_names(files) if files else []
            for name, path in zip(names, files):
                self.preview.addItem(name, path)
        keys = [os.path.normcase(p) for p in self._files]
        pv = os.path.normcase(os.path.normpath(n.preview)) if n.preview else ""
        self.preview.setCurrentIndex(keys.index(pv) if pv in keys else (0 if keys else -1))
        self.preview.blockSignals(False)
        self.cores.blockSignals(True)
        self.cores.setValue(min(self.cores.maximum(), max(0, n.workers)))
        self.cores.blockSignals(False)
        busy = self.is_busy()
        running = busy and (n.running or n.state == M.RUNNING)
        self.run.setText("■ Stop" if running else "▶ Run")
        self.run.setProperty("stop", "true" if running else "false")
        self.run.style().unpolish(self.run)
        self.run.style().polish(self.run)
        self.run.setEnabled(running or not busy)
        for w in (self.source, self.sweep, self.preview, self.cores):
            w.setEnabled(not busy)
        self.adjustSize()

    def _elide_source(self, width: int):
        fm = self.source.fontMetrics()
        self.source.setText(fm.elidedText(self._source_text, Qt.ElideMiddle, max(40, int(width))) + "  ▾")

    def fit_width(self, available: float):
        """Shorten the file text (then the sweep text) so the header fits `available` pixels; returns the size hint."""
        self._source_w = SOURCE_W
        self._elide_source(SOURCE_W)
        self.sweep.setText(self._sweep_text)
        self.adjustSize()
        extra = self.sizeHint().width() - available
        if extra > 0:
            self._source_w = max(40, SOURCE_W - extra)
            self._elide_source(self._source_w)
            self.adjustSize()
            extra = self.sizeHint().width() - available
        if extra > 0 and self._sweep_text:
            fm = self.sweep.fontMetrics()
            width = max(50, fm.horizontalAdvance(self._sweep_text) - extra)
            self.sweep.setText(fm.elidedText(self._sweep_text, Qt.ElideMiddle, int(width)))
            self.adjustSize()
        return self.sizeHint()

    def commit(self):
        """Called by the canvas when the user clicks elsewhere: apply a typed core count."""
        self.cores.interpretText()
        self._cores_changed(self.cores.value())

    # widgets -> model ---------------------------------------------------------------------------
    def _action(self, name: str):
        self.on_action(name)

    def _run_clicked(self):
        self.on_action("stop" if self.run.property("stop") == "true" else "run")

    def _preview_changed(self, i: int):
        path = self.preview.itemData(i)
        if path and self.can_edit():
            self.node.set_preview(path)
        else:
            self.sync()

    def _cores_changed(self, v: int):
        if v != self.node.workers:
            if self.can_edit():
                self.node.set_workers(v)
            else:
                self.sync()
