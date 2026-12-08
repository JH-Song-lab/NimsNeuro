"""The "Channel map: [list] [Edit…]" row used by every probe-shaped view (Geometric Spikes, Spike geometry,
Spatial 3D). The list holds the layouts that fit the recording's channels; it refreshes when a layout is
saved anywhere, keeping the chosen one. Edit… opens the channel map editor on the chosen map and selects
what is saved there.

When the recording's file gives its electrodes' positions (SignalData.electrodes), "From the recording" is first in
the list and chosen until the user picks another; Edit… on it opens the editor with those positions, to change them
and save them as a layout of the project / library.

`kinds` chooses which maps the list offers: probe maps only (the default: grid views), or head maps too (views that
draw positions, e.g. topomaps). Head maps matched by electrode name need the recording's channel names (`names`).
"""
from __future__ import annotations

import weakref

from PySide6.QtCore import Signal
from PySide6.QtWidgets import QComboBox, QHBoxLayout, QLabel, QPushButton, QWidget

from nims.framework.datatype.channel_map import AUTO, FROM_RECORDING, HEAD, PROBE, ChannelMap, from_recording

from .library import label, maps_for_channels, map_bus


class ChannelMapPicker(QWidget):
    changed = Signal()           # another layout is chosen, or the chosen one was edited
    edited = Signal(str)         # a map was saved from this picker's Edit… (its name; it is then chosen)

    def __init__(self, parent=None, text: str = "Channel map", kinds: tuple = (PROBE,), automatic: bool = True,
                 none: str | None = None):
        """automatic: offer the automatic map (channels in a grid in id order: no real positions). none: when the
        recording gives no positions, first entry "none" (this text) for no map: current() is then None.
        `extra`: maps listed after the recording's (e.g. the one a block keeps, no longer in the library)."""
        super().__init__(parent)
        self.kinds = tuple(kinds)
        self.automatic = automatic
        self.none = none
        self.extra: list[ChannelMap] = []
        self._offset = 0             # 1 while the "none" entry is first in the list
        self.channels: list = []
        self.names: list | None = None
        self.layouts: list[ChannelMap] = []
        self._editing = None         # weakref to the editor opened with Edit…
        self._mine = None            # name our editor has just saved (before map_bus.saved reaches us)
        self.combo = QComboBox()
        self.combo.setMinimumContentsLength(18)
        self.combo.currentIndexChanged.connect(lambda _: self.changed.emit())
        self.edit = QPushButton("Edit…")
        self.edit.setToolTip("Make or change a channel map (grid and µm positions) and save it to the project")
        self.edit.clicked.connect(self.open_editor)
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        if text:
            lay.addWidget(QLabel(text))
        lay.addWidget(self.combo)
        lay.addWidget(self.edit)
        map_bus.saved.connect(self._saved)

    def set_channels(self, channels: list, keep: str | None = None, electrodes: dict | None = None,
                     names: list | None = None) -> bool:
        """Fill the list for these channels (+ "From the recording" when `electrodes` give positions of a kind the
        list offers). `names`: the channels' names (head maps matched by name). Returns True when the list changed
        (no signal is emitted)."""
        keep = keep if keep is not None else self.current_name()
        self.channels = list(channels)
        if electrodes is not None:
            self.electrodes = electrodes
        if names is not None:
            self.names = list(names) or None
        recorded = []
        for kind in self.kinds:
            title = FROM_RECORDING if not recorded else f"{FROM_RECORDING} ({kind})"
            m = from_recording(self.channels, getattr(self, "electrodes", None), name=title, kind=kind,
                               names=self.names)
            if m is not None:
                recorded.append(m)
        new = recorded + list(self.extra) + [m for m in maps_for_channels(self.channels, self.names, self.kinds)
                                             if self.automatic or m.origin != AUTO]
        offset = 1 if self.none is not None and not recorded else 0
        changed = [(l.name, l.origin, l.grid.tolist()) for l in new] != \
                  [(l.name, l.origin, l.grid.tolist()) for l in self.layouts] or offset != self._offset
        self.layouts = new
        self._offset = offset
        self.combo.blockSignals(True)
        self.combo.clear()
        self.combo.addItems([self.none] * offset + [label(l) for l in new])
        names = [self.none] * offset + [l.name for l in new]
        self.combo.setCurrentIndex(names.index(keep) if keep in names else 0)
        self.combo.blockSignals(False)
        return changed

    def current(self) -> ChannelMap | None:
        i = self.combo.currentIndex() - self._offset
        return self.layouts[i] if 0 <= i < len(self.layouts) else None

    def current_name(self) -> str | None:
        if self._offset and self.combo.currentIndex() == 0:
            return self.none
        cur = self.current()
        return cur.name if cur is not None else None

    def select(self, name: str):
        names = [self.none] * self._offset + [l.name for l in self.layouts]
        if name in names:
            self.combo.setCurrentIndex(names.index(name))

    def _saved(self, name: str):
        keep = self.current_name()
        mine = self._mine == name                  # saved from our Edit… (its editor said so just before)
        self._mine = None
        self.set_channels(self.channels, keep)
        mine = mine and name in [l.name for l in self.layouts]
        if mine:
            self.select(name)
        self.changed.emit()
        if mine:
            self.edited.emit(name)

    def _mine_saved(self, name: str):
        """Our editor saved `name`: map_bus.saved follows at once (another editor's saves do not count)."""
        self._mine = name

    def open_editor(self):
        from .editor import ChannelMapEditor
        from nims.framework.datatype.channel_map import PROJECT, RECORDING
        cur = self.current()
        lay = cur.copy() if cur is not None else None
        if lay is not None and lay.origin == RECORDING:   # the file's positions: saved as a project map
            lay.name, lay.origin = "Recording head map" if lay.kind == HEAD else "Recording probe", PROJECT
        ed = ChannelMapEditor(lay, self.channels, self.window(), names=self.names)
        ed.saved.connect(self._mine_saved)
        self._editing = weakref.ref(ed)
        ed.show()
        return ed

