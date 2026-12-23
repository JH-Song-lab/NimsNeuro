"""Live window of the "Spike Curation" block (spike sorting step 3: the human check).

    ┌ the current channel's continuous trace, spikes in their unit's colour, picked spikes dark (◀ scroll ▶) ┐
    └──────────────────────────────────────────────────────────────────────────────────────────────────────────┘
    ┌ ☑ units of every channel ┐┌ waveforms of the picked units ──────────┐┌ PCA of the same spikes ───────┐
    │ label · rate · ISI ·     ││ click / ✂ cut line picks spikes         ││ click / ⬠ polygon picks spikes │
    │ SNR · quality            ││ [n picked] Pick all · Clear · Delete    │├ Correlograms │ Edits ────────┤
    │                          ││ Move to ▾ · Move · Re-detect & move ± ms│                                │
    └ Good MUA Noise · Merge Split · Colour Renumber ┘└──────────────────┘└───────────────────────────────┘

The strip on top (spike_curation_strip.py) follows the picks: one picked spike moves it there, several show
the time from the first to the last (needs the block's "signal" input). It colours the units shown (picked in
the table; all when none is). Spikes can be picked there too (click, Ctrl+drag a stretch; Shift adds); the view
stays. A click on nothing (strip, waveforms, PCA) clears the picked spikes.
Checking spike by spike: ← / → (or ◀ Spike / Spike ▶ over the strip) pick the previous / next spike of the shown
units, from the picked one (or from where the last one was, e.g. after deleting it; with none: from the strip's
view); the strip follows and the waveform / PCA views show it, so Delete / Move / labels act on it directly.
Pick units with the check boxes of the table (units of one channel; a click elsewhere on a row picks only that
unit). Units get their own colour (Colour ▾: the same number on every channel; view settings of the block) or
another number (Renumber; a number already taken: the two swap). Pick spikes in the waveform or PCA view,
then delete them (wrong detections), move them to another or a new unit, or re-detect them (marked at the
wrong point: found again where they match the target unit's shape, cut there and put in it — needs the signal
Spike Detection got at the block's "signal" input). Missed spikes: "+ Add spike" over the strip, then click one
(it joins the "Move to" unit). Keys: Delete, G / U / N (label), M (merge), R (re-detect), Ctrl+A (pick all),
Esc (clear the picked spikes), ← / → (previous / next spike), Ctrl+Z (undo the last change made here).
The Lines row over the waveforms sets the opacity / width / number of the waveform lines while looking, the
Correlograms tab its window (Auto fits slowly firing units) — view settings of the block.
Every change goes into the block's edit list (shown under "Edits", removable one by one) and the curated
output is recomputed live. A channel whose input changed after it was curated (e.g. clustered again) keeps
only its deletions (curation.py); the status line says so, and the next change on that channel starts its
curation again: its old labels / moves / merges are dropped (Ctrl+Z brings them back).
"""
from __future__ import annotations

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtGui import QAction, QKeySequence
from PySide6.QtWidgets import (QComboBox, QDoubleSpinBox, QHBoxLayout, QLabel, QPushButton, QSplitter, QTabWidget,
                               QVBoxLayout, QWidget)

from nims.api import ClusterData
from nims.api.gui import ViewerWindow, register_window
from nims.modlib.internal.plots.silhouette_jobs import SilhouetteJobs
from nims.modlib.internal.spike.curation import UNSORTED, channel_index, channel_signature, incoming_groups
from nims.modlib.internal.spike.realign import source_row
from nims.modlib.internal.windows.spike_curation_checks import Correlograms
from nims.modlib.internal.windows.spike_curation_edits import EditLog
from nims.modlib.internal.windows.spike_curation_strip import ChannelStrip
from nims.modlib.internal.windows.spike_curation_units import UnitTable
from nims.modlib.internal.windows.spike_curation_views import FeatureView, WaveformView
from nims.modules.processor.spike.spike_curation import BLOCK_NAME

NEW_UNIT = "New unit"
UNDO_DEPTH = 100
REDETECT_MS = 1.0
ADD_MS = 0.5
REDETECT_TIP = ("For spikes marked at the wrong point (e.g. on their other phase): each picked spike is found again\n"
                "nearby where the recording matches the 'Move to' unit's average best, its waveform is cut there\n"
                "and it joins that unit. One that lands on another spike was detected twice and is removed.")
RESTARTED = ("Channel {names}: the clusters changed since it was curated — its earlier labels / moves / merges "
             "referred to the old clusters and were dropped (deletions kept; Ctrl+Z brings them back).")
OUTDATED = ("Channel {names}: the clusters changed since it was curated — its labels / moves / merges are not "
            "applied (deletions are). Your next change there starts its curation again; Edits tab lists them.")
NEEDS_SIGNAL = ("Re-detect cuts the waveforms again from the recording: connect the signal Spike Detection got "
                "(e.g. after the filter) to the block's 'signal' input.")
NO_WAVEFORMS = "These spikes have no waveforms (spike times only, e.g. units read from a file): nothing to re-cut."


@register_window(BLOCK_NAME)
class SpikeCurationWindow(ViewerWindow):
    shows_plot = True
    wants_inputs = True
    wants_outputs = True

    def build(self, body: QWidget):
        self.input = None          # clusters before curation
        self.signal = None         # optional recording
        self.out = None            # curated clusters
        self.units: list = []      # picked units [(channel, label)]
        self.picked = np.zeros(0, np.int64)   # picked spikes (indices into self.out)
        self._shown_views = None   # what the views last drew (see _draw_views)
        self.channel = None
        self._undo: list = []
        self._sil: dict = {}
        self._notice = ""          # shown again once the change is computed (the header says "up to date")

        self.table = UnitTable()
        self.table.unitsSelected.connect(self.pick_units)
        self.table.labelRequested.connect(self.label_units)
        self.table.mergeRequested.connect(self.merge_units)
        self.table.splitRequested.connect(self.split_unit)
        self.table.colorRequested.connect(self.set_unit_color)
        self.table.renumberRequested.connect(self.renumber_unit)
        self.table.setMinimumWidth(430)

        self.head = QLabel("")
        self.head.setStyleSheet("color:#37474f; font-weight:bold;")
        self.waves = WaveformView()
        self.waves.spikesPicked.connect(self.pick_spikes)
        self.waves.lines.committed.connect(self._lines_changed)
        self._load_lines()
        self.n_picked = QLabel("No spikes picked")
        self.delete_btn = QPushButton("Delete picked (Del)")
        self.delete_btn.setToolTip("Remove the picked spikes from the output (wrong detections)")
        self.delete_btn.clicked.connect(self.delete_picked)
        self.move_to = QComboBox()
        self.move_to.setSizeAdjustPolicy(QComboBox.AdjustToContents)
        self.move_btn = QPushButton("Move")
        self.move_btn.setToolTip("Put the picked spikes into this unit (or a new one)")
        self.move_btn.clicked.connect(self.move_picked)
        self.redetect_btn = QPushButton("Re-detect && move (R)")
        self.redetect_btn.clicked.connect(self.redetect_picked)
        self.within = QDoubleSpinBox()
        self.within.setRange(0.1, 5.0)
        self.within.setSingleStep(0.1)
        self.within.setValue(REDETECT_MS)
        self.within.setPrefix("± ")
        self.within.setSuffix(" ms")
        self.within.setToolTip("How far from where it was marked a spike may be found again")
        pick_all = QPushButton("Pick all (Ctrl+A)")
        pick_all.setToolTip("Pick every spike of the units shown")
        pick_all.clicked.connect(self.pick_all)
        clear = QPushButton("Clear (Esc)")
        clear.clicked.connect(self.clear_picked)
        bar = QHBoxLayout()
        bar.addWidget(self.n_picked, 1)
        bar.addWidget(pick_all)
        bar.addWidget(clear)
        bar.addWidget(self.delete_btn)
        move = QHBoxLayout()
        move.addStretch()
        move.addWidget(QLabel("Move to"))
        move.addWidget(self.move_to)
        move.addWidget(self.move_btn)
        move.addWidget(self.redetect_btn)
        move.addWidget(self.within)
        centre = QWidget()
        cl = QVBoxLayout(centre)
        cl.setContentsMargins(0, 0, 0, 0)
        cl.addWidget(self.head)
        cl.addWidget(self.waves, 1)
        cl.addLayout(bar)
        cl.addLayout(move)

        self.features = FeatureView()
        self.features.spikesPicked.connect(self.pick_spikes)
        self.checks = Correlograms()
        self.checks.set_window(self.params.correlogram_ms)
        self.checks.windowChanged.connect(self._correlogram_window)
        self.edits = EditLog()
        self.edits.removeRequested.connect(self.remove_edit)
        self.edits.undoRequested.connect(self.undo)
        self.tabs = QTabWidget()
        self.tabs.addTab(self.checks, "Correlograms")
        self.tabs.addTab(self.edits, "Edits")
        right = QSplitter(Qt.Vertical)
        right.addWidget(self.features)
        right.addWidget(self.tabs)
        right.setSizes([330, 470])

        split = QSplitter(Qt.Horizontal)
        split.addWidget(self.table)
        split.addWidget(centre)
        split.addWidget(right)
        split.setSizes([460, 620, 420])
        lay = QVBoxLayout(body)
        lay.setContentsMargins(4, 4, 4, 4)
        self.strip = ChannelStrip()
        self.strip.spikesPicked.connect(lambda idx, additive: self.pick_spikes(idx, additive, focus=False))
        self.strip.stepRequested.connect(self.step_spike)
        self.strip.addRequested.connect(self.add_spike)
        self._cursor = None        # (channel, peak sample) of the last picked spike: where stepping goes on
        outer = QSplitter(Qt.Vertical)
        outer.addWidget(self.strip)
        outer.addWidget(split)
        outer.setStretchFactor(1, 1)
        outer.setSizes([200, 760])
        lay.addWidget(outer)
        self.resize(1550, 980)

        self.silhouettes = SilhouetteJobs(self)
        self.silhouettes.ready.connect(self._silhouette_ready)
        for keys, slot in ((QKeySequence.Delete, self.delete_picked), ("G", lambda: self.label_units("good")),
                           ("U", lambda: self.label_units("mua")), ("N", lambda: self.label_units("noise")),
                           ("M", self.merge_units), ("Esc", self.clear_picked), (QKeySequence.Undo, self.undo),
                           ("R", self.redetect_picked), (QKeySequence.SelectAll, self.pick_all),
                           ("Left", lambda: self.step_spike(-1)), ("Right", lambda: self.step_spike(1))):
            a = QAction(self)
            a.setShortcut(QKeySequence(keys))
            a.triggered.connect(slot)
            self.addAction(a)
        self._enable()

    def show_params(self):
        self._load_lines()
        self.checks.set_window(self.params.correlogram_ms)
        super().show_params()            # limits, colours

    # data --------------------------------------------------------------------------------------------
    def on_data(self, result: dict):
        ins, outs = result.get("inputs", {}), result.get("outputs", {})
        self.input, self.signal = ins.get("clusters"), ins.get("signal")
        self._load_lines()
        out = outs.get("clusters")
        if out is not self.out:
            self.picked = np.zeros(0, np.int64)    # spike indices of the previous output no longer apply
            self._sil = {}                         # unit numbers may mean other spikes now
        self.out = out if isinstance(out, ClusterData) else None
        if self.out is None:
            self.head.setText("Connect clusters (Spike Clustering) to the block's input.")
            return
        shapes = self.out.has_waveforms                 # split / re-detect / add work on the spike shapes
        self.table.set_shapes(shapes)
        if not shapes and self.strip.add_mode.isChecked():
            self.strip.add_mode.setChecked(False)
        self.strip.add_mode.setEnabled(shapes)
        outdated = ((self.out.clustering or {}).get("curation") or {}).get("skipped_channels") or []
        if outdated:
            self.status(OUTDATED.format(names=", ".join(outdated)), error=True)
        elif self._notice:
            self.status(self._notice, error=True)
            self._notice = ""
        keys = {(r["channel"], int(r["label"])) for r in self.out.metrics}
        self.units = [u for u in self.units if u in keys]
        if self.channel is None or self.channel not in self.out.channels:
            p_ch = self.params.channel
            self.channel = next((c for c in self.out.channels if str(c) == p_ch), None)
            if self.channel is None and self.out.metrics:
                self.channel = self.out.metrics[0]["channel"]
        self.redraw()

    def on_channel(self, channel_id):
        if self.out is not None and channel_id in self.out.channels and channel_id != self.channel:
            units = [(r["channel"], int(r["label"])) for r in self.out.metrics if r["channel"] == channel_id]
            self.table.select_units(units)
            self.pick_units(units, broadcast=False)

    def limits(self) -> dict:
        p = self.params
        return {"isi_viol": p.max_isi_viol, "snr": p.min_snr, "iso": p.min_isolation, "lratio": p.max_lratio}

    def names(self) -> dict:
        o = self.out
        return {c: o.channel_label(i) for i, c in enumerate(o.channels)} if o is not None else {}

    # picking ------------------------------------------------------------------------------------------
    def pick_units(self, units: list, broadcast: bool = True):
        self.units = list(units)
        if units:
            ch = units[0][0]
            if ch != self.channel:
                self.channel = ch
                self.picked = np.zeros(0, np.int64)
                self.set_params(channel=str(ch))
                if broadcast:
                    self.select_channel(ch)
        self.set_params(units=[[str(c), k] for c, k in self.units])
        self._draw_views()

    def pick_spikes(self, idx: np.ndarray, additive: bool, focus: bool = True):
        """focus: move the strip on top to the picked spikes."""
        idx = np.asarray(idx, np.int64)
        self.picked = np.union1d(self.picked, idx) if additive else idx
        if len(self.picked) and self.out is not None:
            last = self.picked[np.argmax(self.out.peak_index[self.picked])]
            self._cursor = (self.out.spike_channel[last], int(self.out.peak_index[last]))
        self.strip.set_step("")
        self._draw_views(keep_checks=True)
        if len(self.picked) and focus:
            self.strip.focus(self.picked)

    def step_spike(self, direction: int):
        """Pick the previous (-1) / next (+1) spike of the shown units, in time: from the picked spikes, else from
        the last picked one (it may have been deleted), else from the strip's view."""
        o, ch = self.out, self.channel
        pool = self.waves.pool
        if o is None or not len(pool):
            self.status("Pick a unit with spikes in the table first.", error=True)
            return
        order = pool[np.argsort(o.peak_index[pool], kind="stable")]
        peaks = o.peak_index[order]
        cur = self.picked[o.spike_channel[self.picked] == ch] if len(self.picked) else self.picked
        if len(cur):
            base = int(o.peak_index[cur].max() if direction > 0 else o.peak_index[cur].min())
        elif self._cursor is not None and self._cursor[0] == ch:
            base = self._cursor[1]
        else:
            a, b = self.strip.view_samples()
            base = a - 1 if direction > 0 else b + 1
        j = int(np.searchsorted(peaks, base, side="right")) if direction > 0 else \
            int(np.searchsorted(peaks, base, side="left")) - 1
        if not 0 <= j < len(order):
            self.status(f"No {'later' if direction > 0 else 'earlier'} spike in the shown units.")
            return
        self.pick_spikes(order[[j]], False)
        self.strip.set_step(f"{j + 1} / {len(order)}")

    def clear_picked(self):
        self.features.plot.cancel_polygon()     # Esc also drops a polygon being drawn
        self.picked = np.zeros(0, np.int64)
        self._draw_views(keep_checks=True)

    def pick_all(self):
        """Every spike of the units shown in the waveform view."""
        if len(self.waves.pool):
            self.pick_spikes(self.waves.pool, False)

    # changes (each one: an undo point, then the block parameters) ----------------------------------------
    def _snapshot(self):
        p = self.params
        self._undo.append((list(p.edits), {k: dict(v) for k, v in p.groups.items()}, dict(p.based_on)))
        del self._undo[:-UNDO_DEPTH]

    def _rebased(self, channels) -> tuple[list, dict, dict]:
        """(edits, groups, based_on) for a change on `channels`: the input of channels edited for the first time
        is remembered (see curation.py). A channel whose input changed since it was curated starts again: its
        labels and edits other than deletions refer to the old clusters (they are not applied any more), so
        they are dropped and the channel is based on the current input; otherwise the new change would not
        be applied either."""
        p = self.params
        edits, groups, b = list(p.edits), {k: dict(v) for k, v in p.groups.items()}, dict(p.based_on)
        if self.input is None:
            return edits, groups, b
        restarted = []
        for ch in channels:
            name = str(ch)
            sig = channel_signature(self.input, ch)
            if name in b and b[name] != sig:
                edits = [e for e in edits if str(e.get("ch")) != name or e.get("op") == "delete"]
                groups.pop(name, None)
                restarted.append(name)
            b[name] = sig
        if restarted:
            self._notice = RESTARTED.format(names=", ".join(sorted(restarted)))
            self.status(self._notice, error=True)
        return edits, groups, b

    def _add_edits(self, new: list, channels):
        self._snapshot()
        edits, groups, based_on = self._rebased(channels)
        self.set_params(edits=edits + new, groups=groups, based_on=based_on)

    def label_units(self, group: str):
        if not self.units:
            self.status("Pick units in the table first.", error=True)
            return
        self._snapshot()
        edits, groups, based_on = self._rebased({ch for ch, _ in self.units})
        # a channel labelled upstream (an earlier Spike Curation) needs "unsorted" written down to clear a label
        upstream = incoming_groups(self.input) if self.input is not None else {}
        for ch, k in self.units:
            g = groups.setdefault(str(ch), {})
            if group == UNSORTED and str(ch) not in upstream:
                g.pop(str(k), None)
            else:
                g[str(k)] = group
        groups = {k: v for k, v in groups.items() if v}
        self.set_params(edits=edits, groups=groups, based_on=based_on)

    def merge_units(self):
        units = self.units
        if len(units) < 2 or len({u[0] for u in units}) != 1:
            self.status("Pick two or more units of one channel to merge.", error=True)
            return
        ch = units[0][0]
        ks = sorted(k for _, k in units)
        self._add_edits([{"op": "merge", "ch": str(ch), "clusters": ks}], [ch])
        self.units = [(ch, ks[0])]
        self.table.select_units(self.units)

    def split_unit(self, n: int):
        if len(self.units) != 1:
            self.status("Pick one unit to split.", error=True)
            return
        ch, k = self.units[0]
        self._add_edits([{"op": "split", "ch": str(ch), "cluster": int(k), "n": int(n)}], [ch])

    def renumber_unit(self, to: int):
        """The picked unit gets number `to` (taken: the two units swap numbers); its label goes with it."""
        if len(self.units) != 1 or self.out is None:
            self.status("Pick one unit to renumber.", error=True)
            return
        ch, k = self.units[0]
        to = int(to)
        if to == k:
            return
        taken = any(r["channel"] == ch and int(r["label"]) == to for r in self.out.metrics)
        self._snapshot()
        edits, groups, based_on = self._rebased([ch])
        g = groups.get(str(ch), {})
        mine, theirs = g.pop(str(k), None), g.pop(str(to), None)
        if mine:
            g[str(to)] = mine
        if theirs:
            g[str(k)] = theirs
        groups = {c: v for c, v in dict(groups, **{str(ch): g}).items() if v}
        edits.append({"op": "renumber", "ch": str(ch), "cluster": int(k), "to": to})
        self.set_params(edits=edits, groups=groups, based_on=based_on)
        self.units = [(ch, to)]
        self.table.select_units(self.units)
        self.status(f"Unit {k} is unit {to} now" + (f"; the unit {to} before is unit {k}" if taken else ""))

    def set_unit_color(self, color: str):
        """The picked units' colour ("#rrggbb"; "" = the palette's): by unit number, on every channel."""
        if not self.units:
            self.status("Pick units in the table first.", error=True)
            return
        colors = dict(self.params.colors)
        for _, k in self.units:
            if color:
                colors[str(k)] = color
            else:
                colors.pop(str(k), None)
        self.set_params(colors=colors)
        if self.out is not None:
            self.redraw()

    def _correlogram_window(self, ms: int):
        self.set_params(correlogram_ms=int(ms))
        if self.out is not None:
            self._draw_views()

    def _picked_by_channel(self) -> dict:
        out = {}
        for i in self.picked.tolist():
            out.setdefault(self.out.spike_channel[i], []).append(int(self.out.peak_index[i]))
        return out

    def delete_picked(self):
        if not len(self.picked) or self.out is None:
            return
        groups = self._picked_by_channel()
        n = len(self.picked)
        self._add_edits([{"op": "delete", "ch": str(ch), "peaks": pk} for ch, pk in groups.items()], groups)
        self.picked = np.zeros(0, np.int64)
        self.status(f"Deleted {n} spike{'s' if n != 1 else ''} (Edits tab lists every change)")

    def move_picked(self):
        if not len(self.picked) or self.out is None:
            return
        groups = self._picked_by_channel()
        target = self.move_to.currentData()
        edits = []
        for ch, pk in groups.items():
            labels = self.out.labels[self.out.spike_channel == ch]
            to = int(labels.max()) + 1 if target is None else int(target)
            edits.append({"op": "move", "ch": str(ch), "peaks": pk, "to": to})
        self._add_edits(edits, groups)
        if len(groups) == 1:          # show where they went
            ch = next(iter(groups))
            self.units = [(ch, edits[0]["to"])]
        self.picked = np.zeros(0, np.int64)

    def redetect_picked(self):
        """Find the picked spikes again where they match the "Move to" unit's average (± within), cut them there
        and put them in that unit (spikes marked at the wrong point; nims/modlib/internal/spike/realign.py)."""
        if not len(self.picked) or self.out is None:
            return
        if not self.out.has_waveforms:
            self.status(NO_WAVEFORMS, error=True)
            return
        groups = self._picked_by_channel()
        missing = [ch for ch in groups if source_row(self.signal, self.out, ch, channel_index(self.out, ch)) is None]
        if missing:
            self.status(NEEDS_SIGNAL, error=True)
            return
        target = self.move_to.currentData()
        edits = []
        for ch, pk in groups.items():
            labels = self.out.labels[self.out.spike_channel == ch]
            to = int(labels.max()) + 1 if target is None else int(target)
            edits.append({"op": "realign", "ch": str(ch), "peaks": pk, "to": to,
                          "within_ms": round(float(self.within.value()), 2)})
        self._add_edits(edits, groups)
        n = len(self.picked)
        if len(groups) == 1:
            ch = next(iter(groups))
            self.units = [(ch, edits[0]["to"])]
        self.picked = np.zeros(0, np.int64)
        self.status(f"Re-detected {n} spike{'s' if n != 1 else ''} into unit {edits[0]['to']} — one that lands on "
                    f"another spike is a double detection and is removed (Edits tab)")

    def add_spike(self, ch, sample: int):
        """Add a missed spike near `sample` of channel `ch` (clicked in the strip) to the "Move to" unit."""
        if self.out is None:
            return
        if source_row(self.signal, self.out, ch, channel_index(self.out, ch)) is None:
            self.status(NEEDS_SIGNAL, error=True)
            return
        target = self.move_to.currentData() if ch == self.channel else None
        labels = self.out.labels[self.out.spike_channel == ch]
        to = (int(labels.max()) + 1 if len(labels) else 0) if target is None else int(target)
        self._add_edits([{"op": "add", "ch": str(ch), "peaks": [int(sample)], "to": to, "within_ms": ADD_MS}], [ch])
        t = float(getattr(self.signal, "t0", 0.0)) + sample / self.signal.fs
        self.status(f"Added a spike at {t:.4f} s to unit {to} (not added when one is already detected there)")

    def remove_edit(self, i: int):
        edits = list(self.params.edits)
        if 0 <= i < len(edits):
            self._snapshot()
            del edits[i]
            self.set_params(edits=edits)

    def undo(self):
        if self._undo:
            edits, groups, based_on = self._undo.pop()
            self.set_params(edits=edits, groups=groups, based_on=based_on)
        elif self.params.edits:
            self.set_params(edits=list(self.params.edits)[:-1])

    # drawing ------------------------------------------------------------------------------------------
    def redraw(self):
        o = self.out
        self.table.set_current_channel(self.channel)
        self.table.update_units(o.metrics, self.names(), self._sil, self.limits(), self.params.colors)
        if self.units:
            self.table.select_units(self.units)
        self._draw_views()
        rec = (o.clustering or {}).get("curation")
        self.edits.show_edits(self.params.edits, self.params.groups, rec)
        self.tabs.setTabText(self.tabs.indexOf(self.edits), f"Edits ({len(self.params.edits)})")

    def _draw_views(self, keep_checks: bool = False):
        o, ch = self.out, self.channel
        if o is None:
            return
        units = [k for c, k in self.units if c == ch]
        # the same picture as last time (e.g. the result delivered again after picking units): nothing to draw
        shown = (id(o), id(self.signal), ch, tuple(self.units), hash(self.picked.tobytes()), keep_checks,
                 tuple(sorted(self.params.colors.items())), self.params.refractory_ms, self.params.correlogram_ms)
        if shown == self._shown_views:
            return
        self._shown_views = shown
        for view in (self.strip, self.waves, self.features, self.checks):
            view.colors = dict(self.params.colors)
        self.strip.show_channel(self.signal, o, ch, self.picked, units)
        self.waves.show_units(o, ch, units, self.picked)
        self.features.show_units(o, ch, units, self.picked)
        name = self.names().get(ch, str(ch))
        shown = ", ".join(map(str, units)) if units else "all units"
        self.head.setText(f"Channel {name} — {shown}")
        if not keep_checks:
            self.checks.show_units(o, [u for u in self.units if u[0] == ch] or self.units, self.params.refractory_ms)
            if ch is not None:
                values = self.silhouettes.request(o, ch)
                if values is not None:
                    self._set_sil(ch, values)
        self._fill_move_to()
        n = len(self.picked)
        self.n_picked.setText(f"{n} spike{'s' if n != 1 else ''} picked" if n else "No spikes picked")
        self._enable()

    def _fill_move_to(self):
        o, ch = self.out, self.channel
        cur = self.move_to.currentData()
        self.move_to.blockSignals(True)
        self.move_to.clear()
        ks = sorted(set(o.labels[(o.spike_channel == ch) & (o.labels >= 0)].tolist())) if ch is not None else []
        for k in ks:
            self.move_to.addItem(f"Unit {k}", int(k))
        self.move_to.addItem(NEW_UNIT, None)
        i = self.move_to.findData(cur)
        self.move_to.setCurrentIndex(i if i >= 0 else self.move_to.count() - 1)
        self.move_to.blockSignals(False)

    def _enable(self):
        on = len(self.picked) > 0
        self.delete_btn.setEnabled(on)
        self.move_btn.setEnabled(on)
        shapes = self.out is None or self.out.has_waveforms
        self.redetect_btn.setEnabled(on and self.signal is not None and shapes)
        self.redetect_btn.setToolTip(NO_WAVEFORMS if not shapes else REDETECT_TIP if self.signal is not None
                                     else NEEDS_SIGNAL)

    def _set_sil(self, ch, values: dict):
        new = {(ch, int(k)): v for k, v in values.items()}
        self._sil.update(new)
        self.table.update_silhouettes(new)          # only those cells (the table is not rebuilt)

    def _silhouette_ready(self, clusters, ch, values: dict):
        if clusters is self.out:
            self._set_sil(ch, values)

    # waveform lines (view settings: the Lines row redraws while a slider moves, then they are stored) -------
    def _load_lines(self):
        p = self.params
        self.waves.lines.set_values(p.wave_opacity, p.wave_width, p.max_drawn)

    def _lines_changed(self, v: dict):
        self.set_params(wave_opacity=int(v["opacity"]), wave_width=float(v["width"]), max_drawn=int(v["drawn"]))

    def closeEvent(self, e):
        self.waves.lines.flush()
        super().closeEvent(e)
