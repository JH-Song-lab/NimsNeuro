"""Channel map editor: make or change a map, save it to the project or the library.

Kind (top left) chooses what the map is; choosing the other kind starts a new map of that kind.
  Probe (µm grid)
    Grid tab          rows × columns of cells. Drag a channel from the list onto a cell, drag a cell onto
                      another to swap them, double-click a cell to type its channel, Delete empties
                      the selected cells. "Number the cells" fills every cell in one go.
    Coordinates tab   µm table (X / Y editable) and a picture of the contacts; drag a contact to move
                      it. While "Positions follow the grid" is on, positions are column × pitch / row × pitch.
  Head / body (mm, 3D)
    Subject           human / monkey: X / Y / Z from the head's centre, drawn as seen from above
                      (nims.framework.datatype.channel_map.top_view); rat / mouse: ML / AP / DV from bregma, drawn
                      flat on the head; other: X / Y on your picture (Picture…, its width in mm), drawn on it.
                      On the flat ones a dragged electrode moves.
    Electrodes        table of channel, name and the three positions in mm (all editable), and the picture with
                      the electrodes on it. Add electrode /
                      Remove selected; double-click a channel in the list to add an electrode for it.
                      "Match channels by" chooses how the views find each electrode's data: its channel number,
                      or its name against the recording's channel names (standard montages, montage files).
    Electrodes the recording does not have are orange.

Save writes probeinterface JSON (nims/framework/io/channel_map_files.py) to <project>/channel_maps, or to "my library" for every
project. A name already used there is not asked about: the field turns red and says the number it gets.
Save keeps one file per layout (renaming moves it); "Save as new" never touches the opened file.
Import reads probeinterface .json, a Kilosort channel map .mat or an EEG montage file (.elc, .sfp, .locs, .bvef …);
Export writes .json, or .mat for a probe map. The Open list has the standard EEG montages too (built-in head maps):
changing one and saving it makes a project / library copy.
Ctrl+Z / Ctrl+Y undo and redo edits in this window.
"""
from __future__ import annotations

import os

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QAction, QBrush, QColor, QFont, QKeySequence
from PySide6.QtWidgets import (QAbstractItemView, QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog, QFormLayout,
                               QGroupBox, QHBoxLayout, QHeaderView, QLabel, QLineEdit, QListWidget, QListWidgetItem,
                               QMessageBox, QPushButton, QRadioButton, QSpinBox, QSplitter, QStackedWidget,
                               QTableWidget, QTableWidgetItem, QTabWidget, QVBoxLayout, QWidget)

from nims.framework.datatype.channel_map import (AUTO, AXES, BUILT_IN, BY_CHANNEL, BY_NAME, FLAT, HEAD, KIND_TEXT,
                                                 LIBRARY, OTHER, PROBE, PROJECT, SUBJECT_TEXT, SUBJECTS, ChannelMap,
                                                 Contact, data_rows, electrode_key, top_view)
from nims.framework.graph.project import name_error, numbered
from nims.framework.io import channel_map_files, channel_map_library, montages

from .. import project_context
from ..dialogs.project_dialog import ERROR_STYLE
from .head_outline import outline_items
from .library import all_maps, label, map_bus

MATCH_TEXT = {BY_CHANNEL: "Channel number", BY_NAME: "Electrode name"}
HEAD_NOTES = {
    "human": "Positions in mm from the head's centre: X to the right ear, Y to the nose, Z up. The picture shows "
             "the head from above; electrodes below the ears lie outside the circle.",
    "monkey": "Positions in mm from the head's centre: X to the right ear, Y to the nose, Z up. The picture shows "
              "the head from above; electrodes below the ears lie outside the circle.",
    "rat": "Stereotaxic positions in mm from bregma: ML (right +), AP (front +), DV (up +). Lambda is 9.0 mm "
           "behind bregma. The head outline is a sketch.",
    "mouse": "Stereotaxic positions in mm from bregma: ML (right +), AP (front +), DV (up +). Lambda is 4.2 mm "
             "behind bregma. The head outline is a sketch.",
    "other": "Positions in mm on your picture: X from its left edge, Y from its bottom edge. Set the picture's "
             "real width so the millimetres are right.",
}
IMPORT_FILTER = ("Channel map files (*.json *.mat " + " ".join("*" + e for e in montages.FILE_EXTENSIONS) + ");;"
                 "probeinterface (*.json);;Kilosort channel map (*.mat);;"
                 "EEG montage (" + " ".join("*" + e for e in montages.FILE_EXTENSIONS) + ")")

MIME = "nims-channel:"
CELL_PX = 46
C_PLACED = QColor("#e3f2fd")
C_FOREIGN = QColor("#ffe0b2")    # placed, but the recording has no such channel
C_EMPTY = QColor("#eceff1")


def _num(text: str) -> int | None:
    t = text.strip().lower().removeprefix("ch").strip()
    return int(t) if t.isdigit() and int(t) > 0 else None


# grid ---------------------------------------------------------------------------------------------------
class GridTable(QTableWidget):
    cellSet = Signal(int, int, object)       # row, col, channel (None = empty)
    cellsSwapped = Signal(tuple, tuple)
    cellsCleared = Signal(list)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setDragEnabled(True)
        self.setAcceptDrops(True)
        self.viewport().setAcceptDrops(True)
        self.setDragDropMode(QAbstractItemView.DragDrop)
        self.setDefaultDropAction(Qt.CopyAction)     # never let Qt clear the dragged cell
        self.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.setEditTriggers(QAbstractItemView.DoubleClicked | QAbstractItemView.EditKeyPressed
                             | QAbstractItemView.AnyKeyPressed)
        for h in (self.horizontalHeader(), self.verticalHeader()):
            h.setSectionResizeMode(QHeaderView.Fixed)
            h.setDefaultSectionSize(CELL_PX)
        self.horizontalHeader().setMinimumSectionSize(20)
        self._filling = False
        self.itemChanged.connect(self._typed)

    def show_layout(self, layout: ChannelMap, recording: set | None):
        self._filling = True
        self.setRowCount(layout.rows)
        self.setColumnCount(layout.cols)
        self.setHorizontalHeaderLabels([f"c{c + 1}" for c in range(layout.cols)])
        self.setVerticalHeaderLabels([f"r{r + 1}" for r in range(layout.rows)])
        font = QFont()
        font.setBold(True)
        font.setPointSize(11)
        cells = {(c.row, c.col): c for c in layout.contacts}
        for r in range(layout.rows):
            for k in range(layout.cols):
                c = cells.get((r, k))
                it = QTableWidgetItem("" if c is None else str(c.channel))
                it.setTextAlignment(Qt.AlignCenter)
                it.setFont(font)
                if c is None:
                    it.setBackground(QBrush(C_EMPTY))
                    it.setToolTip("Empty — drag a channel here or double-click to type one")
                elif recording is not None and c.channel not in recording:
                    it.setBackground(QBrush(C_FOREIGN))
                    it.setToolTip(f"Channel {c.channel} is not in the recording")
                else:
                    it.setBackground(QBrush(C_PLACED))
                    it.setToolTip(f"Channel {c.channel}: row {r + 1}, column {k + 1}, x {c.x:g} µm, y {c.y:g} µm")
                self.setItem(r, k, it)
        self._filling = False

    def _typed(self, it: QTableWidgetItem):
        if self._filling:
            return
        text = it.text().strip()
        ch = _num(text)
        if text and ch is None:
            self.cellSet.emit(it.row(), it.column(), "invalid")
        else:
            self.cellSet.emit(it.row(), it.column(), ch)

    # drag and drop: a channel from the list, or another cell (swap)
    def dragEnterEvent(self, e):
        e.acceptProposedAction()

    def dragMoveEvent(self, e):
        e.setDropAction(Qt.CopyAction)
        e.accept()

    def dropEvent(self, e):
        idx = self.indexAt(e.position().toPoint())
        e.setDropAction(Qt.CopyAction)
        e.accept()
        if not idx.isValid():
            return
        text = e.mimeData().text() if e.mimeData().hasText() else ""
        if text.startswith(MIME):
            self.cellSet.emit(idx.row(), idx.column(), int(text[len(MIME):]))
        elif e.source() is self and self.currentIndex().isValid():
            src = self.currentIndex()
            if (src.row(), src.column()) != (idx.row(), idx.column()):
                self.cellsSwapped.emit((src.row(), src.column()), (idx.row(), idx.column()))

    def keyPressEvent(self, e):
        if e.key() in (Qt.Key_Delete, Qt.Key_Backspace) and self.state() != QAbstractItemView.EditingState:
            cells = sorted({(i.row(), i.column()) for i in self.selectedIndexes()})
            if cells:
                self.cellsCleared.emit(cells)
            return
        super().keyPressEvent(e)


class ChannelList(QListWidget):
    """Channels to place; drag one onto a cell, or double-click to put it in the selected cell."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setDragEnabled(True)
        self.setDragDropMode(QAbstractItemView.DragOnly)

    def mimeData(self, items):
        md = super().mimeData(items)
        if items:
            md.setText(f"{MIME}{items[0].data(Qt.UserRole)}")
        return md

    def show_channels(self, channels: list[int], layout: ChannelMap, recording: set | None):
        self.clear()
        for ch in channels:
            c = layout.contact_of(ch)
            text = f"Ch {ch}" + (f"    ✓ r{c.row + 1} c{c.col + 1}" if c else "    — not placed")
            if recording is not None and ch not in recording:
                text += "   (not in the recording)"
            it = QListWidgetItem(text)
            it.setData(Qt.UserRole, ch)
            if c is None:
                it.setForeground(QBrush(QColor("#c62828")))
            self.addItem(it)

    def show_head(self, items: list[tuple]):
        """Head maps: (text, data, placed) per row; data is a channel id or a channel name to add on double-click."""
        self.clear()
        for text, data, placed in items:
            it = QListWidgetItem(text)
            it.setData(Qt.UserRole, data)
            if not placed:
                it.setForeground(QBrush(QColor("#c62828")))
            self.addItem(it)


# coordinates ----------------------------------------------------------------------------------------------
class ContactDots(pg.ScatterPlotItem):
    """Contacts in µm; drag one to move it (moved(i, x, y) while dragging, done() on release)."""

    def __init__(self, moved, done):
        super().__init__(pxMode=False, pen=pg.mkPen("#1565c0", width=1.5), brush=pg.mkBrush(227, 242, 253, 230))
        self._moved, self._done = moved, done
        self._drag = None

    def mouseDragEvent(self, ev):
        if ev.button() != Qt.LeftButton:
            ev.ignore()
            return
        if ev.isStart():
            pts = self.pointsAt(ev.buttonDownPos())
            if len(pts) == 0:
                ev.ignore()
                return
            self._drag = int(pts[0].index())
        if self._drag is None:
            ev.ignore()
            return
        p = ev.pos()
        self._moved(self._drag, float(p.x()), float(p.y()))
        if ev.isFinish():
            self._drag = None
            self._done()
        ev.accept()


# editor window -----------------------------------------------------------------------------------------------
class ChannelMapEditor(QWidget):
    saved = Signal(str)

    def __init__(self, layout: ChannelMap | None = None, channels: list | None = None, parent=None,
                 names: list | None = None):
        super().__init__(parent, Qt.Window)
        self.setAttribute(Qt.WA_DeleteOnClose, True)
        self.setWindowTitle("Channel map editor")
        ints = [int(c) for c in (channels or []) if isinstance(c, (int, np.integer))]
        self.recording: set | None = set(ints) if ints else None
        # the recording's channel names (head maps matched by name), and the name of each channel id
        self.names: list[str] | None = [str(n) for n in names] if names and any(names) else None
        self.name_of = {int(c): str(n) for c, n in zip(channels or [], self.names or [])
                        if isinstance(c, (int, np.integer)) and n}
        self._head_labels: list = []
        self.layout = ChannelMap("New probe", rows=8, cols=4) if layout is None else layout.copy()
        self.follow = True
        self.dirty = False
        self._undo: list[ChannelMap] = []
        self._redo: list[ChannelMap] = []
        self._loading = False
        self._labels: list[pg.TextItem] = []
        self._drag_start: ChannelMap | None = None   # layout before a contact drag (one undo step)
        if self.layout.origin == AUTO:   # start from the automatic grid of the recording: give it a real name
            self.layout.name = f"Probe {len(self.layout.contacts)}ch {self.layout.rows}x{self.layout.cols}"
            self.layout.origin, self.layout.path = PROJECT, None

        # top: open / new / import / export
        self.open_box = QComboBox()
        self.open_box.setMinimumContentsLength(28)
        self.open_box.activated.connect(self._open_index)
        new = QPushButton("New")
        new.clicked.connect(self.new_layout)
        imp = QPushButton("Import…")
        imp.setToolTip("probeinterface .json (SpikeInterface / Kilosort 4), Kilosort channel map .mat, "
                       "or an EEG montage file (.elc, .sfp, .locs, .bvef …)")
        imp.clicked.connect(self.import_file)
        from_rec = QPushButton("From recording…")
        from_rec.setToolTip("Take the electrode positions a loaded recording's file gives (NWB, Kilosort / Phy "
                            "folder …) as a new layout, to change and save")
        from_rec.clicked.connect(lambda: self._from_recording_menu(from_rec))
        exp = QPushButton("Export…")
        exp.setToolTip("Write this map as probeinterface .json, or a probe map as a Kilosort channel map .mat")
        exp.clicked.connect(self.export_file)
        top = QHBoxLayout()
        top.addWidget(QLabel("Open"))
        top.addWidget(self.open_box, 1)
        top.addWidget(new)
        top.addWidget(imp)
        top.addWidget(from_rec)
        top.addWidget(exp)

        # left: properties and numbering
        self.name = QLineEdit()
        self.name_note = QLabel()
        self.name_note.setWordWrap(True)
        self.rows = QSpinBox()
        self.rows.setRange(1, 1024)
        self.cols = QSpinBox()
        self.cols.setRange(1, 64)
        self.pitch_x = self._um(1, 10000)
        self.pitch_y = self._um(1, 10000)
        self.size = self._um(1, 1000)
        self.shape = QComboBox()
        self.shape.addItem("Circle", "circle")
        self.shape.addItem("Square", "square")
        self.follow_box = QCheckBox("Positions follow the grid")
        self.follow_box.setToolTip("On: x = column × pitch, y = row × pitch (top row highest).\n"
                                   "Turns off when you move a contact or import real positions.")
        self.kind = QComboBox()
        for k in (PROBE, HEAD):
            self.kind.addItem(KIND_TEXT[k], k)
        self.kind.setToolTip("Probe: channels on a probe, as a grid and in µm (spike and grid views).\n"
                             "Head / body: electrodes on the head or body in mm, 3D (scalp EEG; topomaps).\n"
                             "Choosing the other kind starts a new map of that kind.")
        self.kind.activated.connect(self._kind_chosen)
        mapbox = QGroupBox("Map")
        m = QFormLayout(mapbox)
        m.addRow("Name", self.name)
        m.addRow("", self.name_note)
        m.addRow("Kind", self.kind)
        props = QGroupBox("Probe")
        f = QFormLayout(props)
        f.addRow("Rows", self.rows)
        f.addRow("Columns", self.cols)
        f.addRow("Column pitch", self.pitch_x)
        f.addRow("Row pitch", self.pitch_y)
        f.addRow("Contact size", self.size)
        f.addRow("Contact shape", self.shape)
        f.addRow("", self.follow_box)

        self.order = QComboBox()
        self.order.addItem("Row by row (left → right)", "rows")
        self.order.addItem("Column by column (top → bottom)", "columns")
        self.start = QComboBox()
        self.start.addItem("Top row first", False)
        self.start.addItem("Bottom row first", True)
        self.snake = QCheckBox("Snake (every other line reversed)")
        self.first = QSpinBox()
        self.first.setRange(1, 100000)
        fill_btn = QPushButton("Number every cell")
        fill_btn.clicked.connect(self.fill)
        numbering = QGroupBox("Number the cells")
        g = QFormLayout(numbering)
        g.addRow("Order", self.order)
        g.addRow("Start", self.start)
        g.addRow("", self.snake)
        g.addRow("First channel", self.first)
        g.addRow("", fill_btn)

        self.match = QComboBox()
        for k in (BY_CHANNEL, BY_NAME):
            self.match.addItem(MATCH_TEXT[k], k)
        self.match.setToolTip("How the views find each electrode's data:\n"
                              "Channel number: the electrode's channel in the recording.\n"
                              "Electrode name: the electrode's name against the recording's channel names "
                              "(case, an \"EEG \" prefix and -REF / -LE / -AR / -AVG do not matter).")
        self.match.activated.connect(self._match_chosen)
        self.head_size = QDoubleSpinBox()
        self.head_size.setRange(0.5, 100)
        self.head_size.setDecimals(1)
        self.head_size.setSuffix(" mm")
        self.head_size.setKeyboardTracking(False)
        self.head_size.valueChanged.connect(self._head_size_changed)
        self.subject = QComboBox()
        for k in SUBJECTS:
            self.subject.addItem(SUBJECT_TEXT[k], k)
        self.subject.setToolTip("Whose head: how the positions are meant and what is drawn behind the electrodes")
        self.subject.activated.connect(self._subject_chosen)
        self.picture_btn = QPushButton("Picture…")
        self.picture_btn.setToolTip("A picture of the head / body from above (PNG, JPG …) to place the electrodes on")
        self.picture_btn.clicked.connect(self.choose_picture)
        self.picture_width = QDoubleSpinBox()
        self.picture_width.setRange(1, 5000)
        self.picture_width.setDecimals(1)
        self.picture_width.setSuffix(" mm")
        self.picture_width.setKeyboardTracking(False)
        self.picture_width.setToolTip("How wide the picture is in reality: it spans X 0 … this, Y from 0 up")
        self.picture_width.valueChanged.connect(self._picture_width_changed)
        self.picture_row = QWidget()
        pr = QHBoxLayout(self.picture_row)
        pr.setContentsMargins(0, 0, 0, 0)
        pr.addWidget(self.picture_btn)
        pr.addWidget(QLabel("width"))
        pr.addWidget(self.picture_width, 1)
        headbox = QGroupBox("Head / body")
        h = QFormLayout(headbox)
        h.addRow("Subject", self.subject)
        h.addRow(self.picture_row)
        h.addRow("Match channels by", self.match)
        h.addRow("Electrode size", self.head_size)
        self.head_note = QLabel()
        self.head_note.setWordWrap(True)
        self.head_note.setStyleSheet("color:#607d8b;")
        h.addRow(self.head_note)
        self.probe_boxes, self.head_boxes = (props, numbering), (headbox,)

        left = QWidget()
        lv = QVBoxLayout(left)
        lv.setContentsMargins(0, 0, 0, 0)
        lv.addWidget(mapbox)
        lv.addWidget(props)
        lv.addWidget(numbering)
        lv.addWidget(headbox)
        lv.addStretch()
        left.setMinimumWidth(300)

        # centre: grid / coordinates
        self.grid = GridTable()
        self.grid.cellSet.connect(self._cell_set)
        self.grid.cellsSwapped.connect(self._swap)
        self.grid.cellsCleared.connect(self._clear_cells)
        grid_tab = QWidget()
        gv = QVBoxLayout(grid_tab)
        gv.addWidget(QLabel("Drag a channel from the list onto a cell · drag a cell onto another to swap · "
                            "double-click to type · Delete empties"))
        gv.addWidget(self.grid, 1)
        self.coords = QTableWidget(0, 5)
        self.coords.setHorizontalHeaderLabels(["Channel", "Row", "Column", "X (µm)", "Y (µm)"])
        self.coords.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.coords.itemChanged.connect(self._coord_typed)
        self.plot = pg.PlotWidget(background="w")
        self.plot.setAspectLocked(True)
        self.plot.setLabel("bottom", "x", units="µm")
        self.plot.setLabel("left", "y", units="µm")
        self.plot.getAxis("bottom").enableAutoSIPrefix(False)
        self.plot.getAxis("left").enableAutoSIPrefix(False)
        self.dots = ContactDots(self._dot_moved, self._dot_done)
        self.plot.addItem(self.dots)
        from_grid = QPushButton("Positions from the grid")
        from_grid.clicked.connect(self.positions_from_grid)
        self.snap = self._um(0, 1000)
        self.snap.setValue(1.0)
        self.snap.setToolTip("Dragged contacts land on multiples of this (0 = free)")
        coord_tab = QWidget()
        cv = QVBoxLayout(coord_tab)
        crow = QHBoxLayout()
        crow.addWidget(from_grid)
        crow.addWidget(QLabel("Snap"))
        crow.addWidget(self.snap)
        crow.addWidget(QLabel("drag a contact to move it"))
        crow.addStretch()
        cv.addLayout(crow)
        csplit = QSplitter(Qt.Horizontal)
        csplit.addWidget(self.coords)
        csplit.addWidget(self.plot)
        csplit.setSizes([330, 420])
        cv.addWidget(csplit, 1)
        self.tabs = QTabWidget()
        self.tabs.addTab(grid_tab, "Grid")
        self.tabs.addTab(coord_tab, "Coordinates (µm)")

        # centre, head maps: electrodes table and the head from above
        self.head_table = QTableWidget(0, 5)
        self.head_table.setHorizontalHeaderLabels(["Channel", "Name", "X (mm)", "Y (mm)", "Z (mm)"])
        self.head_table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.head_table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.head_table.itemChanged.connect(self._head_typed)
        self.head_plot = pg.PlotWidget(background="w")
        self.head_plot.setAspectLocked(True)
        self.head_plot.hideAxis("bottom")
        self.head_plot.hideAxis("left")
        self.head_dots = ContactDots(self._head_dot_moved, self._head_dot_done)
        self.head_plot.addItem(self.head_dots)
        self._outline: list = []
        add = QPushButton("Add electrode")
        add.setToolTip("A new electrode at the top of the head; type its channel, name and position in the table")
        add.clicked.connect(lambda: self.add_electrode())
        remove = QPushButton("Remove selected")
        remove.clicked.connect(self.remove_electrodes)
        head_tab = QWidget()
        hv = QVBoxLayout(head_tab)
        hrow = QHBoxLayout()
        hrow.addWidget(add)
        hrow.addWidget(remove)
        self.head_hint = QLabel()
        hrow.addWidget(self.head_hint)
        hrow.addStretch()
        hv.addLayout(hrow)
        hsplit = QSplitter(Qt.Horizontal)
        hsplit.addWidget(self.head_table)
        hsplit.addWidget(self.head_plot)
        hsplit.setSizes([360, 420])
        hv.addWidget(hsplit, 1)
        self.centre = QStackedWidget()
        self.centre.addWidget(self.tabs)
        self.centre.addWidget(head_tab)

        # right: channels
        self.channel_list = ChannelList()
        self.channel_list.itemDoubleClicked.connect(self._place_from_list)
        self.n_channels = QSpinBox()
        self.n_channels.setRange(1, 4096)
        self.n_channels.setToolTip("Channels listed when no recording is connected")
        self.channel_info = QLabel()
        self.channel_info.setWordWrap(True)
        self.channel_info.setStyleSheet("color:#607d8b;")
        right = QWidget()
        rv = QVBoxLayout(right)
        rv.setContentsMargins(0, 0, 0, 0)
        rv.addWidget(QLabel("Channels"))
        if self.recording is None:
            nrow = QHBoxLayout()
            nrow.addWidget(QLabel("Number of channels"))
            nrow.addWidget(self.n_channels)
            rv.addLayout(nrow)
        rv.addWidget(self.channel_list, 1)
        rv.addWidget(self.channel_info)
        right.setMinimumWidth(200)

        split = QSplitter(Qt.Horizontal)
        split.addWidget(left)
        split.addWidget(self.centre)
        split.addWidget(right)
        split.setSizes([310, 620, 230])

        # bottom: save
        self.to_project = QRadioButton("This project (channel_maps folder)")
        self.to_library = QRadioButton("My library (every project)")
        self.to_project.setChecked(self.layout.origin != LIBRARY)
        self.to_library.setChecked(self.layout.origin == LIBRARY)
        self.status = QLabel()
        self.status.setWordWrap(True)
        self.save_btn = QPushButton("Save")
        self.save_btn.setDefault(True)
        self.save_btn.clicked.connect(lambda: self.save())
        save_new = QPushButton("Save as new")
        save_new.setToolTip("Save under the name above without changing the file this layout was opened from")
        save_new.clicked.connect(lambda: self.save(as_new=True))
        close = QPushButton("Close")
        close.clicked.connect(self.close)
        bottom = QHBoxLayout()
        bottom.addWidget(QLabel("Save to"))
        bottom.addWidget(self.to_project)
        bottom.addWidget(self.to_library)
        bottom.addWidget(self.status, 1)
        bottom.addWidget(save_new)
        bottom.addWidget(self.save_btn)
        bottom.addWidget(close)

        lay = QVBoxLayout(self)
        lay.addLayout(top)
        lay.addWidget(split, 1)
        lay.addLayout(bottom)
        self.resize(1250, 720)

        for keys, slot in ((QKeySequence.Undo, self.undo), (QKeySequence.Redo, self.redo)):
            a = QAction(self)
            a.setShortcut(keys)
            a.triggered.connect(slot)
            self.addAction(a)
        self.name.textChanged.connect(self._name_changed)
        for w in (self.rows, self.cols):
            w.valueChanged.connect(self._size_changed)
        for w in (self.pitch_x, self.pitch_y, self.size):
            w.valueChanged.connect(self._props_changed)
        self.shape.currentIndexChanged.connect(self._props_changed)
        self.follow_box.toggled.connect(self._follow_toggled)
        self.n_channels.valueChanged.connect(lambda *_: self._show_channels())
        self.to_project.toggled.connect(lambda *_: self._update_name_note())
        self._fill_open_box()
        self.follow = self._positions_match_grid()
        self._show_all()

    @staticmethod
    def _um(lo, hi):
        s = QDoubleSpinBox()
        s.setRange(lo, hi)
        s.setDecimals(1)
        s.setSuffix(" µm")
        s.setKeyboardTracking(False)
        return s

    # showing ----------------------------------------------------------------------------------------------
    def _show_all(self):
        self._loading = True
        L = self.layout
        self.name.setText(L.name)
        self.rows.setValue(L.rows)
        self.cols.setValue(L.cols)
        self.pitch_x.setValue(L.pitch_x)
        self.pitch_y.setValue(L.pitch_y)
        self.size.setValue(L.contact_size)
        self.shape.setCurrentIndex(max(0, self.shape.findData(L.contact_shape)))
        self.follow_box.setChecked(self.follow)
        head = L.kind == HEAD
        self.kind.setCurrentIndex(max(0, self.kind.findData(L.kind)))
        self.match.setCurrentIndex(max(0, self.match.findData(L.match)))
        self.head_size.setValue(L.contact_size)
        self.subject.setCurrentIndex(max(0, self.subject.findData(L.subject)))
        self.picture_width.setValue(L.image_width)
        self.picture_row.setVisible(L.subject == OTHER)
        self.head_note.setText(HEAD_NOTES.get(L.subject, ""))
        self.head_hint.setText("type in the table · double-click a channel on the right to add it"
                               + (" · drag an electrode to move it" if L.subject in FLAT else ""))
        for box in self.probe_boxes:
            box.setVisible(not head)
        for box in self.head_boxes:
            box.setVisible(head)
        self.centre.setCurrentIndex(1 if head else 0)
        if self.recording is None:
            self.n_channels.setValue(max([1 if head else L.rows * L.cols] + L.channels))
        self._loading = False
        self._show_layout()
        self._update_name_note()

    def _show_layout(self):
        if self.layout.kind == HEAD:
            self._show_head()
            self._show_channels()
            return
        self.grid.show_layout(self.layout, self.recording)
        self._show_coords()
        self._show_channels()

    def _channel_ids(self) -> list[int]:
        if self.recording is not None:
            return sorted(self.recording | set(self.layout.channels))
        return sorted(set(range(1, self.n_channels.value() + 1)) | set(self.layout.channels))

    def _show_channels(self):
        if self.layout.kind == HEAD:
            self._show_head_channels()
            return
        chans = self._channel_ids()
        self.channel_list.show_channels(chans, self.layout, self.recording)
        placed = set(self.layout.channels)
        missing = [c for c in chans if c not in placed]
        text = f"{len(placed)} placed"
        if missing:
            shown = ", ".join(map(str, missing[:12])) + (" …" if len(missing) > 12 else "")
            text += f" · not placed: {shown}"
        if self.recording is not None:
            text = f"Recording: {len(self.recording)} channels · " + text
        self.channel_info.setText(text)

    def _show_coords(self):
        L = self.layout
        cs = sorted(L.contacts, key=lambda c: c.channel)
        self._loading = True
        self.coords.setRowCount(len(cs))
        for i, c in enumerate(cs):
            for k, v in enumerate((c.channel, c.row + 1, c.col + 1, round(c.x, 3), round(c.y, 3))):
                it = QTableWidgetItem(f"{v:g}" if isinstance(v, float) else str(v))
                if k < 3:
                    it.setFlags(it.flags() & ~Qt.ItemIsEditable)
                it.setData(Qt.UserRole, c.channel)
                self.coords.setItem(i, k, it)
        self._loading = False
        self._draw_dots()

    def _draw_dots(self):
        L = self.layout
        cs = L.contacts
        self.dots.setData(x=[c.x for c in cs], y=[c.y for c in cs], size=L.contact_size,
                          symbol="s" if L.contact_shape == "square" else "o")
        for t in self._labels:
            self.plot.removeItem(t)
        self._labels = []
        if len(cs) <= 512:
            for c in cs:
                t = pg.TextItem(str(c.channel), color="#0d47a1", anchor=(0.5, 0.5))
                t.setPos(c.x, c.y)
                self.plot.addItem(t)
                self._labels.append(t)

    # head maps ------------------------------------------------------------------------------------------------
    def _present(self) -> list[bool]:
        """Per contact: does the recording have it (True when there is no recording, or no names to match by)."""
        L = self.layout
        if L.match == BY_NAME:
            if self.names is None:
                return [True] * len(L.contacts)
            return [i >= 0 for i in data_rows(L, [], self.names)]
        return [self.recording is None or c.channel in self.recording for c in L.contacts]

    def _show_head(self):
        L = self.layout
        by_name = L.match == BY_NAME
        self._loading = True
        self.head_table.setHorizontalHeaderLabels(["Channel", "Name"] + [f"{a} (mm)" for a in AXES[L.subject]])
        self.head_table.setRowCount(len(L.contacts))
        for i, (c, here) in enumerate(zip(L.contacts, self._present())):
            for k, v in enumerate((c.channel, c.name, round(c.x, 3), round(c.y, 3), round(c.z, 3))):
                it = QTableWidgetItem(f"{v:g}" if isinstance(v, float) else str(v))
                it.setData(Qt.UserRole, i)
                if k == 0 and by_name:
                    it.setForeground(QBrush(QColor("#90a4ae")))
                    it.setToolTip("Matched by electrode name: the channel number is not used")
                if not here:
                    it.setBackground(QBrush(C_FOREIGN))
                self.head_table.setItem(i, k, it)
        self._loading = False
        self._draw_head()

    def _draw_head(self):
        L = self.layout
        for it in self._outline + self._head_labels:
            self.head_plot.removeItem(it)
        xy, radius = top_view(L)
        self._outline = outline_items(L, radius)
        for it in self._outline:
            self.head_plot.addItem(it)
        brushes = [pg.mkBrush(C_PLACED if here else C_FOREIGN) for here in self._present()]
        size = L.contact_size if L.subject in FLAT else max(L.contact_size, radius * 0.07)
        self.head_dots.setData(x=xy[:, 0], y=xy[:, 1], size=size, symbol="o", brush=brushes)
        self._head_labels = []
        if len(L.contacts) <= 400:
            for c, (x, y) in zip(L.contacts, xy):
                t = pg.TextItem(c.name or str(c.channel), color="#0d47a1", anchor=(0.5, 0.5))
                t.setPos(float(x), float(y))
                self.head_plot.addItem(t)
                self._head_labels.append(t)
        self.head_plot.autoRange(padding=0.06)

    def _show_head_channels(self):
        L = self.layout
        if L.match == BY_NAME:
            if self.names is None:
                self.channel_list.show_head([])
                self.channel_info.setText(f"{len(L.contacts)} electrodes, matched by name. Open the editor from a "
                                          "view to see which channels of its recording they find.")
                return
            have = {electrode_key(c.name) for c in L.contacts if c.name}
            items = [(f"{n}    ✓" if electrode_key(n) in have else f"{n}    — no electrode", n,
                      electrode_key(n) in have) for n in self.names]
            found = sum(1 for _, _, ok in items if ok)
            self.channel_list.show_head(items)
            self.channel_info.setText(f"Recording: {len(self.names)} channels · {found} found by name · "
                                      f"{len(L.contacts)} electrodes in the map")
            return
        on = {c.channel: c for c in L.contacts}
        chans = self._channel_ids()
        items = []
        for ch in chans:
            c = on.get(ch)
            name = self.name_of.get(ch, "")
            text = f"Ch {ch}" + (f" {name}" if name else "")
            text += (f"    ✓ {c.name}" if c is not None and c.name and c.name != name else
                     "    ✓" if c is not None else "    — not placed")
            if self.recording is not None and ch not in self.recording:
                text += "   (not in the recording)"
            items.append((text, ch, c is not None))
        self.channel_list.show_head(items)
        placed = len(on)
        text = f"{placed} placed"
        if self.recording is not None:
            text = f"Recording: {len(self.recording)} channels · " + text
        self.channel_info.setText(text)

    def _head_typed(self, it: QTableWidgetItem):
        if self._loading:
            return
        i, k = int(it.data(Qt.UserRole)), it.column()
        c = self.layout.contacts[i]
        text = it.text().strip()
        if k == 0:
            ch = _num(text)
            if ch is None or ch == c.channel:
                self._show_head()
                return
            self._before()
            c.channel = ch
        elif k == 1:
            if text == c.name:
                return
            self._before()
            c.name = text
        else:
            try:
                v = float(text.replace(",", "."))
            except ValueError:
                self._show_head()
                return
            self._before()
            setattr(c, "xyz"[k - 2], v)
        self._show_layout()

    def add_electrode(self, channel: int | None = None, name: str = ""):
        """A new electrode (channel: the next free one) at the top of the head, at bregma (rat / mouse), or in
        the middle of the picture (other)."""
        L = self.layout
        used = set(L.channels)
        if channel is None:
            free = [ch for ch in self._channel_ids() if ch not in used]
            channel = free[0] if free else max(used, default=0) + 1
        if not name and L.match == BY_CHANNEL:
            name = self.name_of.get(channel, "")
        x = y = z = 0.0
        if L.subject == OTHER:
            x = y = L.image_width / 2
        elif L.subject not in FLAT and L.contacts:
            z = top_view(L)[1]
        self._before()
        L.contacts.append(Contact(int(channel), 0, 0, x, y, z, name))
        self._show_layout()
        self.head_table.setCurrentCell(len(L.contacts) - 1, 1 if L.match == BY_NAME else 2)

    def remove_electrodes(self):
        rows = sorted({i.row() for i in self.head_table.selectedIndexes()})
        if not rows:
            self.status.setText("Select electrodes in the table first.")
            return
        self._before()
        self.layout.contacts = [c for i, c in enumerate(self.layout.contacts) if i not in rows]
        self._show_layout()

    def _kind_chosen(self, i):
        kind = self.kind.itemData(i)
        if kind == self.layout.kind:
            return
        if kind == HEAD:
            new = ChannelMap("New head map", contact_size=6.0, origin=PROJECT, kind=HEAD)
        else:
            new = ChannelMap("New probe", rows=8, cols=4, origin=PROJECT)
        if not self._replace(new, follow=kind == PROBE):
            self.kind.setCurrentIndex(max(0, self.kind.findData(self.layout.kind)))

    def _match_chosen(self, i):
        match = self.match.itemData(i)
        if match == self.layout.match:
            return
        self._before()
        self.layout.match = match
        self._show_layout()

    def _head_size_changed(self, v):
        if self._loading or self.layout.kind != HEAD or v == self.layout.contact_size:
            return
        self._before()
        self.layout.contact_size = float(v)
        self._draw_head()

    def _subject_chosen(self, i):
        """Another subject: the positions stay, their meaning and the drawing change."""
        subject = self.subject.itemData(i)
        if subject == self.layout.subject:
            return
        self._before()
        self.layout.subject = subject
        self._show_all()
        if subject == OTHER and not self.layout.image:
            self.choose_picture()

    def choose_picture(self):
        from PySide6.QtGui import QImage
        path, _ = QFileDialog.getOpenFileName(self, "Picture to place the electrodes on", self._start_dir(),
                                              "Pictures (*.png *.jpg *.jpeg *.bmp *.tif *.tiff)")
        if not path:
            return
        if QImage(path).isNull():
            QMessageBox.warning(self, "Picture", "Could not read this picture.")
            return
        self._before()
        self.layout.image = path
        self._draw_head()
        self.status.setText("Set the picture's width in mm, then place the electrodes on it.")

    def _picture_width_changed(self, v):
        if self._loading or self.layout.kind != HEAD or v == self.layout.image_width:
            return
        self._before()
        self.layout.image_width = float(v)
        self._draw_head()

    def _head_dot_moved(self, i, x, y):
        """Dragging an electrode: only where positions are drawn as they are (rat, mouse, other)."""
        if self.layout.subject not in FLAT:
            return
        if self._drag_start is None:
            self._drag_start = self.layout.copy()
        c = self.layout.contacts[i]
        c.x, c.y = round(x, 2), round(y, 2)
        self._draw_head()

    def _head_dot_done(self):
        if self._drag_start is not None:
            self._undo.append(self._drag_start)
            self._redo.clear()
            self._drag_start = None
            self.dirty = True
            self._show_head()

    def _fill_open_box(self):
        self.open_box.blockSignals(True)
        self.open_box.clear()
        self._choices = all_maps()
        self.open_box.addItem("— choose a layout to open —", None)
        for lay in self._choices:
            self.open_box.addItem(label(lay), lay)
        self.open_box.blockSignals(False)

    def _positions_match_grid(self) -> bool:
        L = self.layout
        return L.kind == PROBE and all(abs(c.x - L.grid_position(c.row, c.col)[0]) < 1e-6 and
                   abs(c.y - L.grid_position(c.row, c.col)[1]) < 1e-6 for c in L.contacts)

    # editing (each change: undo point → change → show) -----------------------------------------------------
    def _before(self):
        self._undo.append(self.layout.copy())
        del self._undo[:-100]
        self._redo.clear()
        self.dirty = True

    def _after(self, coords_only: bool = False):
        if self.follow and self.layout.kind == PROBE:
            self.layout.positions_from_grid()
        if coords_only:
            self._show_coords()
        else:
            self._show_layout()
        self.status.setText("")

    def _cell_set(self, r, c, ch):
        if ch == "invalid":
            self.status.setText("<span style='color:#c62828'>Type a channel number (1, 2, 3 …).</span>")
            self.grid.show_layout(self.layout, self.recording)
            return
        cur = self.layout.contact_at(r, c)
        if (cur.channel if cur else None) == ch:
            return
        self._before()
        self.layout.set_cell(r, c, ch)
        self._after()

    def _swap(self, a, b):
        self._before()
        self.layout.swap_cells(a, b)
        self._after()
        self.grid.setCurrentCell(*b)

    def _clear_cells(self, cells):
        self._before()
        for r, c in cells:
            self.layout.set_cell(r, c, None)
        self._after()

    def _place_from_list(self, item):
        if self.layout.kind == HEAD:     # head maps: add an electrode for this channel / channel name
            data = item.data(Qt.UserRole)
            if self.layout.match == BY_NAME:
                if electrode_key(data) not in {electrode_key(c.name) for c in self.layout.contacts}:
                    self.add_electrode(name=str(data))
            elif int(data) not in self.layout.channels:
                self.add_electrode(int(data))
            return
        r, c = self.grid.currentRow(), self.grid.currentColumn()
        if r < 0 or c < 0:
            self.status.setText("Select a cell in the grid first, then double-click a channel.")
            return
        self._cell_set(r, c, int(item.data(Qt.UserRole)))
        # move on to the next cell, so channels can be placed one after another
        k = r * self.layout.cols + c + 1
        if k < self.layout.rows * self.layout.cols:
            self.grid.setCurrentCell(k // self.layout.cols, k % self.layout.cols)

    def fill(self):
        self._before()
        self.layout.fill(self.order.currentData(), self.first.value(), self.start.currentData(),
                         self.snake.isChecked())
        self.follow = True
        self.follow_box.setChecked(True)
        self._after()

    def _size_changed(self, *_):
        if self._loading:
            return
        self._before()
        self.layout.resize(self.rows.value(), self.cols.value())
        self._after()

    def _props_changed(self, *_):
        if self._loading:
            return
        self._before()
        L = self.layout
        L.pitch_x, L.pitch_y = self.pitch_x.value(), self.pitch_y.value()
        L.contact_size = self.size.value()
        L.contact_shape = self.shape.currentData()
        self._after(coords_only=True)

    def _follow_toggled(self, on):
        if self._loading:
            return
        self.follow = on
        if on:
            self._before()
            self._after(coords_only=True)

    def positions_from_grid(self):
        self._before()
        self.layout.positions_from_grid()
        self._after(coords_only=True)

    def _coord_typed(self, it: QTableWidgetItem):
        if self._loading or it.column() < 3:
            return
        c = self.layout.contact_of(int(it.data(Qt.UserRole)))
        try:
            v = float(it.text().replace(",", "."))
        except ValueError:
            self._show_coords()
            return
        self._before()
        if it.column() == 3:
            c.x = v
        else:
            c.y = v
        self._manual_positions()

    def _dot_moved(self, i, x, y):
        if self._drag_start is None:
            self._drag_start = self.layout.copy()
        step = self.snap.value()
        if step > 0:
            x, y = round(x / step) * step, round(y / step) * step
        c = self.layout.contacts[i]
        c.x, c.y = x, y
        self._draw_dots()

    def _dot_done(self):
        if self._drag_start is not None:
            self._undo.append(self._drag_start)
            self._redo.clear()
            self._drag_start = None
            self.dirty = True
        self._manual_positions()

    def _manual_positions(self):
        """Positions set by hand: they no longer follow the grid."""
        self.follow = False
        self.follow_box.blockSignals(True)
        self.follow_box.setChecked(False)
        self.follow_box.blockSignals(False)
        self._show_coords()
        self.grid.show_layout(self.layout, self.recording)

    def undo(self):
        if self._undo:
            self._redo.append(self.layout.copy())
            self.layout = self._undo.pop()
            self.dirty = True
            self._show_all()

    def redo(self):
        if self._redo:
            self._undo.append(self.layout.copy())
            self.layout = self._redo.pop()
            self.dirty = True
            self._show_all()

    # opening ----------------------------------------------------------------------------------------------
    def _replace(self, layout: ChannelMap, follow: bool | None = None):
        if not self._discard_ok():
            return False
        self.layout = layout
        self.follow = self._positions_match_grid() if follow is None else follow
        self._undo.clear()
        self._redo.clear()
        self.dirty = False
        self.to_project.setChecked(layout.origin != LIBRARY)
        self.to_library.setChecked(layout.origin == LIBRARY)
        self._show_all()
        return True

    def _open_index(self, i):
        lay = self.open_box.itemData(i)
        self.open_box.setCurrentIndex(0)
        if lay is not None:
            self._replace(lay.copy())

    def new_layout(self):
        if self.layout.kind == HEAD:
            self._replace(ChannelMap("New head map", contact_size=self.head_size.value(), origin=PROJECT, kind=HEAD,
                                     match=self.layout.match, subject=self.layout.subject), follow=False)
            return
        self._replace(ChannelMap("New probe", rows=self.rows.value(), cols=self.cols.value(),
                                  pitch_x=self.pitch_x.value(), pitch_y=self.pitch_y.value(),
                                  contact_size=self.size.value(), origin=PROJECT), follow=True)

    def import_file(self):
        path, _ = QFileDialog.getOpenFileName(self, "Import a channel map", self._start_dir(), IMPORT_FILTER)
        if not path:
            return
        try:
            lays = channel_map_files.read(path)
        except Exception as e:
            QMessageBox.warning(self, "Import", f"Could not read this file:\n{type(e).__name__}: {e}")
            return
        if not lays:
            self.status.setText("<span style='color:#c62828'>No channel map in this file.</span>")
            return
        lay = lays[0]
        lay.origin, lay.path = PROJECT, None   # not saved in NIMS yet
        if self._replace(lay):
            self.dirty = True
            more = f" (the file has {len(lays)} probes; the first is shown)" if len(lays) > 1 else ""
            self.status.setText(f"Imported {os.path.basename(path)}{more} — press Save to keep it.")

    def _from_recording_menu(self, button):
        from PySide6.QtWidgets import QMenu
        from .. import project_context
        found = project_context.recordings()
        if not found:
            self.status.setText("<span style='color:#c62828'>No recording in the workspace: load one first.</span>")
            return
        menu = QMenu(self)
        for title, load in found:
            menu.addAction(title, lambda load=load, title=title: self.from_recording(title, load))
        menu.exec(button.mapToGlobal(button.rect().bottomLeft()))

    def from_recording(self, title: str, load):
        """A new map from the electrode positions a recording's file gives (press Save to keep it): of the kind
        shown, else of the other kind."""
        from PySide6.QtCore import Qt
        from PySide6.QtWidgets import QApplication
        from nims.framework.datatype.channel_map import from_recording
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            got = load()
        except Exception as e:
            QApplication.restoreOverrideCursor()
            QMessageBox.warning(self, "From recording", f"Could not read {title}:\n{type(e).__name__}: {e}")
            return
        QApplication.restoreOverrideCursor()
        channels, electrodes = got[0], got[1]
        names = got[2] if len(got) > 2 else None
        lay = None
        for kind in (self.layout.kind, HEAD if self.layout.kind == PROBE else PROBE):
            lay = from_recording(channels, electrodes, name=f"{title} {'head' if kind == HEAD else 'probe'}",
                                 kind=kind, names=names)
            if lay is not None:
                break
        if lay is None:
            self.status.setText(f"<span style='color:#c62828'>{title}: its file gives no electrode positions "
                                f"(on a probe or on the head).</span>")
            return
        lay.origin, lay.path = PROJECT, None
        if self._replace(lay, follow=False):
            self.dirty = True
            self.status.setText(f"Positions of {len(lay.contacts)} channels from {title} — press Save to keep them.")

    def export_file(self):
        base = os.path.join(self._start_dir(), channel_map_library.project_safe(self.layout.name))
        filters = "probeinterface JSON (*.json)" + (";;Kilosort channel map (*.mat)" if self.layout.kind == PROBE else "")
        path, filt = QFileDialog.getSaveFileName(self, "Export the channel map", base + ".json", filters)
        if not path:
            return
        if not os.path.splitext(path)[1]:
            path += ".mat" if "mat" in filt else ".json"
        try:
            channel_map_files.write(self.layout, path)
        except Exception as e:
            QMessageBox.warning(self, "Export", f"Could not write the file:\n{type(e).__name__}: {e}")
            return
        self.status.setText(f"Exported {path}")

    def _start_dir(self) -> str:
        from nims.framework.graph.project import project_dir
        return project_dir(project_context.ws_path()) or os.path.expanduser("~")

    # saving -------------------------------------------------------------------------------------------------
    def _folder(self, make: bool = False) -> str | None:
        if self.to_library.isChecked():
            return channel_map_library.library_dir(make=make)
        ws = project_context.ensure() if make else project_context.ws_path()
        return channel_map_library.project_dir(ws, make=make) if ws else None

    def _own_file(self, folder: str | None, as_new: bool) -> str | None:
        """The file this layout was opened from, when it is in `folder` (Save writes over it)."""
        p = self.layout.path
        if as_new or not p or not folder or self.layout.origin == BUILT_IN:
            return None
        same = os.path.normcase(os.path.dirname(os.path.abspath(p))) == os.path.normcase(os.path.abspath(folder))
        return p if same else None

    def final_name(self, folder: str | None, as_new: bool = False) -> str:
        name = self.name.text().strip()
        if not folder:
            return name
        own = self._own_file(folder, as_new)
        taken = {l.name for l in channel_map_library.read_folder(folder, PROJECT)
                 if not (own and os.path.normcase(l.path or "") == os.path.normcase(own))}

        def used(n):
            f = channel_map_library.file_for(folder, n)
            return n in taken or (os.path.exists(f) and not (own and os.path.normcase(f) == os.path.normcase(own)))
        return numbered(name, used)

    def _name_changed(self, text):
        if self._loading:
            return
        if text.strip() != self.layout.name:
            self.layout.name = text.strip()
            self.dirty = True
        self._update_name_note()

    def _update_name_note(self):
        name = self.name.text().strip()
        err = name_error(name)
        folder = self._folder()
        msg = err
        if not err and folder:
            final = self.final_name(folder)
            if final != name:
                where = "my library" if self.to_library.isChecked() else "this project"
                msg = f"A layout named “{name}” is already in {where} — it will be saved as “{final}”."
        elif not err and folder is None:
            self.status.setText("The workspace is not saved yet: Save first creates its project folder.")
        self.name_note.setText(f"<span style='color:#c62828'>{msg}</span>" if msg else "")
        self.name_note.setVisible(bool(msg))
        self.name.setStyleSheet(ERROR_STYLE if msg else "")
        self.save_btn.setEnabled(not err)

    def save(self, as_new: bool = False) -> str | None:
        name = self.name.text().strip()
        if name_error(name):
            return None
        if not self.layout.contacts:
            self.status.setText("<span style='color:#c62828'>Place at least one channel first.</span>")
            return None
        folder = self._folder(make=True)
        if not folder:
            return None
        own = self._own_file(folder, as_new)
        final = self.final_name(folder, as_new)
        path = channel_map_library.file_for(folder, final)
        self.layout.name = final
        try:
            channel_map_files.write(self.layout, path)
        except Exception as e:
            QMessageBox.warning(self, "Save", f"Could not save the layout:\n{type(e).__name__}: {e}")
            return None
        if own and os.path.normcase(own) != os.path.normcase(path) and os.path.exists(own):
            os.remove(own)   # renamed: one file per layout (and its picture)
            old_pic = channel_map_files.picture_for(own, self.layout.image) if self.layout.image else None
            if old_pic and os.path.normcase(old_pic) != os.path.normcase(
                    channel_map_files.picture_for(path, self.layout.image)) and os.path.exists(old_pic):
                os.remove(old_pic)
        if self.layout.image and self.layout.subject == OTHER:
            self.layout.image = channel_map_files.picture_for(path, self.layout.image)
        self.layout.path = path
        self.layout.origin = LIBRARY if self.to_library.isChecked() else PROJECT
        self.dirty = False
        self._loading = True
        self.name.setText(final)
        self._loading = False
        self._fill_open_box()
        self._update_name_note()
        where = "my library" if self.to_library.isChecked() else "the project"
        self.status.setText(f"Saved “{final}” to {where} ({os.path.basename(path)}).")
        self.saved.emit(final)
        map_bus.saved.emit(final)
        return path

    def _discard_ok(self) -> bool:
        if not self.dirty:
            return True
        r = QMessageBox.question(self, "Channel map", f"Save the changes to “{self.layout.name}” first?",
                                 QMessageBox.Save | QMessageBox.Discard | QMessageBox.Cancel)
        if r == QMessageBox.Save:
            return self.save() is not None
        return r == QMessageBox.Discard

    def closeEvent(self, e):
        if self._discard_ok():
            e.accept()
        else:
            e.ignore()
