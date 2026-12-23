"""Window of Bad channel interpolation: its settings next to the electrodes it used.

    ┌ settings ─────────────┐┌ Channel map: [From the recording ▾] [Edit…] ──────────────┐
    │ Neighbours, diagonals, ││  ●  ●  ●  ●        bad channels red, their neighbours      │
    │ keep bad mark          ││  ●──●──●  ●        joined to them by lines, others grey    │
    └────────────────────────┘└───────────────────────────────────────────────────────────┘

The block keeps the map (params.channel_map, positions included); the list only shows it and changes it:
  * nothing kept: "From the recording" (the file's positions) when the file gives them, else
    "None (adjacent channel ids)";
  * a map kept: that map — or, when the library no longer has it as kept (deleted, renamed, changed, or it does not
    fit the channels any more), "<name> (kept in this block)", so the list always shows what the block computes with.
The map changes only when the user picks one, or saves one with Edit… here. The automatic map (channels in a grid
in id order) is not offered: it says nothing about where the electrodes are.
"""
from __future__ import annotations

import json

import pyqtgraph as pg
from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QLabel, QVBoxLayout, QWidget

from nims.api import MAP_HEAD, MAP_PROBE, plot_of
from nims.api.gui import ChannelMapPicker, SettingsFormWindow, SettingsPlotWindow, plot_theme, register_window
from nims.modules.processor.preprocess.bad_channel_interp import AUTO, BLOCK_NAME, map_from_text, map_to_text

NO_MAP = "None (adjacent channel ids)"
KEPT = " (kept in this block)"
KEPT_ORIGIN = "kept"              # ChannelMap.origin of that list entry
BAD = plot_theme.CATEGORICAL[7]
USED = plot_theme.CATEGORICAL[0]
GOOD = "#90a4ae"


def _same(a, b) -> bool:
    """Same electrodes at the same places, in any order (the name and where the map is stored aside)."""
    pick = lambda m: (m.kind, m.match, m.subject,                                             # noqa: E731
                      sorted([c.channel, c.x, c.y, c.z, c.name] for c in m.contacts))
    return json.loads(json.dumps(pick(a))) == json.loads(json.dumps(pick(b)))


class _Picker(ChannelMapPicker):
    """Edit… on the "(kept in this block)" entry opens the kept map under its own name (saved to the project)."""

    def __init__(self, kept_text, **kw):
        super().__init__(**kw)
        self.kept_text = kept_text           # () -> the block's params.channel_map

    def open_editor(self):
        cur = self.current()
        if cur is None or cur.origin != KEPT_ORIGIN:
            return super().open_editor()
        i = next(i for i, m in enumerate(self.layouts) if m is cur)
        own = map_from_text(self.kept_text())
        own.origin = "project"
        self.layouts[i] = own
        try:
            return super().open_editor()
        finally:
            self.layouts[i] = cur


@register_window(BLOCK_NAME)
class BadChannelInterpWindow(SettingsPlotWindow):
    size = (1100, 640)

    def build_plot(self, panel: QWidget):
        self._x = None                 # the input signal (channels, electrodes, names)
        self._kept_copy = None         # the "(kept in this block)" entry, when listed
        lay = QVBoxLayout(panel)
        self.picker = _Picker(lambda: self.params.channel_map, kinds=(MAP_PROBE, MAP_HEAD), automatic=False,
                              none=NO_MAP)
        self.picker.combo.activated.connect(lambda _: self._map_chosen())   # the user picked one
        self.picker.edited.connect(lambda _: self._map_chosen())             # saved with Edit… here
        # a map saved anywhere: list again — after the pick handlers above (a pick first changes the index)
        self.picker.changed.connect(lambda: QTimer.singleShot(0, self, self._show_kept))
        lay.addWidget(self.picker)
        self.plot = pg.PlotWidget()
        self.plot.setAspectLocked(True)
        self.plot.hideAxis("left")
        self.plot.hideAxis("bottom")
        lay.addWidget(self.plot, 1)
        self.legend = QLabel("")
        self.legend.setStyleSheet("color:#607d8b;")
        self.legend.setWordWrap(True)
        lay.addWidget(self.legend)
        lay.addWidget(self.info)
        self.sync()                    # hides the channel_map text row at once

    # the channel map ------------------------------------------------------------------------------------------
    def on_inputs(self, inputs: dict):
        x = (inputs or {}).get("in")
        self._x = x
        if x is not None:
            self._fill()
        super().on_inputs(inputs)

    def _wanted(self) -> str:
        """The list entry that shows what the block uses."""
        kept = map_from_text(self.params.channel_map)
        if kept is not None:
            listed = next((m for m in self.picker.layouts if m.name == kept.name and m is not self._kept_copy), None)
            return kept.name if listed is not None and _same(listed, kept) else kept.name + KEPT
        return self.picker.layouts[0].name if self.picker._offset == 0 and self.picker.layouts else NO_MAP

    def _fill(self):
        x = self._x
        self.picker.extra = []
        self._kept_copy = None
        self.picker.set_channels(list(x.channels), electrodes=x.electrodes or {}, names=list(x.channel_names or []))
        self._show_kept()

    def _show_kept(self):
        """Select what the block uses; list the kept map itself when the library's differs or is gone."""
        if self._x is None or not hasattr(self, "picker"):
            return
        want = self._wanted()
        kept = map_from_text(self.params.channel_map)
        if want.endswith(KEPT) and (self._kept_copy is None or self._kept_copy.name != want
                                    or not _same(self._kept_copy, kept)):     # e.g. undo: same name, other places
            copy = kept
            copy.name, copy.origin = want, KEPT_ORIGIN
            self._kept_copy = copy
            self.picker.extra = [copy]
            self.picker.set_channels(self.picker.channels, keep=want)
        elif not want.endswith(KEPT) and self._kept_copy is not None:
            self._kept_copy = None
            self.picker.extra = []
            self.picker.set_channels(self.picker.channels, keep=want)
        elif self.picker.current_name() != want:
            self.picker.select(want)

    def _map_chosen(self):
        cur = self.picker.current()
        if cur is self._kept_copy and cur is not None:
            return                                      # what the block has already
        recorded_default = (cur is not None and self.picker._offset == 0 and self.picker.layouts
                            and cur is self.picker.layouts[0] and cur.origin == "recording")
        text = "" if cur is None or recorded_default else map_to_text(cur)
        if text != self.params.channel_map:
            self.set_params(channel_map=text)

    def sync_extra(self):
        """The block's settings changed (here, on the block, undo): the list follows them."""
        if not hasattr(self, "picker"):
            return
        self.form.setRowVisible(self.controls["channel_map"], False)   # chosen in the list, not typed
        self.picker.setEnabled(self.params.neighbours == AUTO)
        self._show_kept()

    # results --------------------------------------------------------------------------------------------------
    def on_outputs(self, outputs: dict):
        SettingsFormWindow.on_outputs(self, outputs)        # the result text, under the block's own port name
        self.view = plot_of(outputs.get("out"))             # the view is attached to the signal output
        self.redraw()

    def draw(self, view):
        self.plot.clear()
        if view is None:
            self.legend.setText("")
            self.info.setText("")
            return
        done = f"{len(view.used)} of {len(view.bad)} bad channel(s) interpolated" if view.bad else \
            "No bad channels marked: nothing to interpolate"
        self.info.setText(done)
        if not view.positions:
            self.legend.setText("No electrode positions: the neighbours are the adjacent channel ids "
                                "(choose a channel map above to use positions).")
            return
        pos = view.positions
        for b, nbs in view.used.items():
            for k in nbs:
                if b in pos and k in pos:
                    self.plot.plot([pos[b][0], pos[k][0]], [pos[b][1], pos[k][1]], pen=pg.mkPen(USED, width=2))
        used = {k for nbs in view.used.values() for k in nbs}
        for rows, color, size in ((set(pos) - set(view.bad) - used, GOOD, 10), (used - set(view.bad), USED, 12),
                                  (set(view.bad), BAD, 14)):
            rows = sorted(r for r in rows if r in pos)
            if rows:
                self.plot.plot([pos[r][0] for r in rows], [pos[r][1] for r in rows], pen=None, symbol="o",
                               symbolBrush=color, symbolPen=None, symbolSize=size)
        for r, (px, py) in pos.items():
            t = pg.TextItem(str(view.labels.get(r, r)), color="#455a64", anchor=(0.5, 1.4))
            t.setPos(px, py)
            self.plot.addItem(t)
        off = [view.labels.get(r, r) for r in view.bad if r not in pos]
        self.legend.setText(f"{view.map_name} · red: bad · blue: neighbours used (lines) · grey: others"
                            + (f" · not on the map: {', '.join(map(str, off))} (adjacent ids)" if off else ""))
