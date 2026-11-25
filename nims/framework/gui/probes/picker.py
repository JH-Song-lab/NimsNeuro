"""The "Probe layout: [list] [Edit…]" row used by every probe-shaped view (Geometric Spikes, Spike geometry,
Spatial 3D). The list holds the layouts that fit the recording's channels; it refreshes when a layout is
saved anywhere, keeping the chosen one. Edit… opens the probe editor on the chosen layout and selects
what is saved there.

When the recording's file gives its electrodes' positions (SignalData.electrodes), "From the recording" is first in
the list and chosen until the user picks another; Edit… on it opens the editor with those positions, to change them
and save them as a layout of the project / library.
"""
from __future__ import annotations

import weakref

from PySide6.QtCore import Signal
from PySide6.QtWidgets import QComboBox, QHBoxLayout, QLabel, QPushButton, QWidget

from nims.framework.datatype.probe import ProbeLayout, from_recording

from .library import label, layouts_for_channels, probe_bus


class LayoutPicker(QWidget):
    changed = Signal()           # another layout is chosen, or the chosen one was edited

    def __init__(self, parent=None, text: str = "Probe layout"):
        super().__init__(parent)
        self.channels: list = []
        self.layouts: list[ProbeLayout] = []
        self._editing = None         # weakref to the editor opened with Edit…
        self.combo = QComboBox()
        self.combo.setMinimumContentsLength(18)
        self.combo.currentIndexChanged.connect(lambda _: self.changed.emit())
        self.edit = QPushButton("Edit…")
        self.edit.setToolTip("Make or change a probe layout (grid and µm positions) and save it to the project")
        self.edit.clicked.connect(self.open_editor)
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        if text:
            lay.addWidget(QLabel(text))
        lay.addWidget(self.combo)
        lay.addWidget(self.edit)
        probe_bus.saved.connect(self._saved)

    def set_channels(self, channels: list, keep: str | None = None, electrodes: dict | None = None) -> bool:
        """Fill the list for these channels (+ "From the recording" when `electrodes` give probe positions).
        Returns True when the list changed (no signal is emitted)."""
        keep = keep if keep is not None else self.current_name()
        self.channels = list(channels)
        if electrodes is not None:
            self.electrodes = electrodes
        recorded = from_recording(self.channels, getattr(self, "electrodes", None))
        new = ([recorded] if recorded is not None else []) + layouts_for_channels(self.channels)
        changed = [(l.name, l.origin, l.grid.tolist()) for l in new] != \
                  [(l.name, l.origin, l.grid.tolist()) for l in self.layouts]
        self.layouts = new
        self.combo.blockSignals(True)
        self.combo.clear()
        self.combo.addItems([label(l) for l in new])
        names = [l.name for l in new]
        self.combo.setCurrentIndex(names.index(keep) if keep in names else 0)
        self.combo.blockSignals(False)
        return changed

    def current(self) -> ProbeLayout | None:
        i = self.combo.currentIndex()
        return self.layouts[i] if 0 <= i < len(self.layouts) else None

    def current_name(self) -> str | None:
        cur = self.current()
        return cur.name if cur is not None else None

    def select(self, name: str):
        names = [l.name for l in self.layouts]
        if name in names:
            self.combo.setCurrentIndex(names.index(name))

    def _saved(self, name: str):
        keep = self.current_name()
        mine = self._editing is not None and self._editing() is not None   # saved from our Edit…
        self.set_channels(self.channels, keep)
        if mine and name in [l.name for l in self.layouts]:
            self.select(name)
        self.changed.emit()

    def open_editor(self):
        from .editor import ProbeEditor
        from nims.framework.datatype.probe import PROJECT, RECORDING
        cur = self.current()
        lay = cur.copy() if cur is not None else None
        if lay is not None and lay.origin == RECORDING:   # the file's positions: saved as a project layout
            lay.name, lay.origin = "Recording probe", PROJECT
        ed = ProbeEditor(lay, self.channels, self.window())
        self._editing = weakref.ref(ed)
        ed.show()
        return ed

