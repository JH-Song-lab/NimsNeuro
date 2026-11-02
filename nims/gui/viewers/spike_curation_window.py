"""Live window of the "Spike Curation" block (spike sorting step 3: the human check).

    ┌ units of every channel ┐┌ waveforms of the picked units ───────────┐┌ PCA of the same spikes ───────┐
    │ label · rate · ISI ·   ││ click / ✂ cut line picks spikes          ││ click / ⬠ polygon picks spikes │
    │ SNR · quality          ││ [n picked] Pick all · Clear · Delete     │├ Correlograms │ Raw trace │ Edits ┤
    │                        ││ Move to ▾ · Move · Re-detect & move ± ms │                                │
    └ Good MUA Noise Merge Split ┘└─────────────────────────────────────────┘└───────────────────────────────┘

Pick units in the table (several with Ctrl / Shift; they must share a channel for the waveform / PCA views,
which show the first picked unit's channel). Pick spikes in the waveform or PCA view, then delete them (wrong
detections), move them to another or a new unit, or re-detect them (marked at the wrong point: found again
where they match the target unit's shape, cut there and put in it — needs the signal Spike Detection got at
the block's "signal" input). Missed spikes: Raw trace tab, ◀ ▶ to look, "+ Add spike" and click one (it joins
the "Move to" unit). Keys: Delete, G / U / N (label), M (merge), R (re-detect), Ctrl+A (pick all),
Esc (clear the picked spikes), Ctrl+Z (undo the last change made here). The Lines row over the waveforms sets the opacity /
width / number of the waveform lines while looking (view settings of the block).
Every change goes into the block's edit list (shown under "Edits", removable one by one) and the curated
output is recomputed live.
"""
from __future__ import annotations

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtGui import QAction, QKeySequence
from PySide6.QtWidgets import (QComboBox, QDoubleSpinBox, QHBoxLayout, QLabel, QPushButton, QSplitter, QTabWidget,
                               QVBoxLayout, QWidget)

from nims.analysis.spike.curation import UNSORTED, channel_index, channel_signature
from nims.analysis.spike.realign import source_row
from nims.data import ClusterData
from nims.viewers.spike_curation import BLOCK_NAME

from ..scopes.silhouette_jobs import SilhouetteJobs
from .base import ViewerWindow
from .registry import register_window
from .spike_curation_checks import Correlograms, RawTrace
from .spike_curation_edits import EditLog
from .spike_curation_units import UnitTable
from .spike_curation_views import FeatureView, WaveformView

NEW_UNIT = "New unit"
UNDO_DEPTH = 100
REDETECT_MS = 1.0
ADD_MS = 0.5
REDETECT_TIP = ("For spikes marked at the wrong point (e.g. on their other phase): each picked spike is found again\n"
                "nearby where the recording matches the 'Move to' unit's average best, its waveform is cut there\n"
                "and it joins that unit. One that lands on another spike was detected twice and is removed.")
NEEDS_SIGNAL = ("Re-detect cuts the waveforms again from the recording: connect the signal Spike Detection got "
                "(e.g. after the filter) to the block's 'signal' input.")


@register_window(BLOCK_NAME)
class SpikeCurationWindow(ViewerWindow):
    wants_inputs = True
    wants_outputs = True

    def build(self, body: QWidget):
        self.input = None          # clusters before curation
        self.signal = None         # optional recording
        self.out = None            # curated clusters
        self.units: list = []      # picked units [(channel, label)]
        self.picked = np.zeros(0, np.int64)   # picked spikes (indices into self.out)
        self.channel = None
        self._undo: list = []
        self._sil: dict = {}

        self.table = UnitTable()
        self.table.unitsSelected.connect(self.pick_units)
        self.table.labelRequested.connect(self.label_units)
        self.table.mergeRequested.connect(self.merge_units)
        self.table.splitRequested.connect(self.split_unit)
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
        self.trace = RawTrace()
        self.trace.addRequested.connect(self.add_spike)
        self.edits = EditLog()
        self.edits.removeRequested.connect(self.remove_edit)
        self.edits.undoRequested.connect(self.undo)
        self.tabs = QTabWidget()
        self.tabs.addTab(self.checks, "Correlograms")
        self.tabs.addTab(self.trace, "Raw trace")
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
        lay.addWidget(split)
        self.resize(1550, 900)

        self.silhouettes = SilhouetteJobs(self)
        self.silhouettes.ready.connect(self._silhouette_ready)
        for keys, slot in ((QKeySequence.Delete, self.delete_picked), ("G", lambda: self.label_units("good")),
                           ("U", lambda: self.label_units("mua")), ("N", lambda: self.label_units("noise")),
                           ("M", self.merge_units), ("Esc", self.clear_picked), (QKeySequence.Undo, self.undo),
                           ("R", self.redetect_picked), (QKeySequence.SelectAll, self.pick_all)):
            a = QAction(self)
            a.setShortcut(QKeySequence(keys))
            a.triggered.connect(slot)
            self.addAction(a)
        self._enable()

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

    def pick_spikes(self, idx: np.ndarray, additive: bool):
        idx = np.asarray(idx, np.int64)
        self.picked = np.union1d(self.picked, idx) if additive else idx
        self._draw_views(keep_checks=True)
        if len(self.picked):
            self.trace.show_spike(self.signal, self.out, int(idx[-1]) if len(idx) else int(self.picked[-1]))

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

    def _based_on(self, channels) -> dict:
        """Remember the input of channels edited for the first time (see curation.py)."""
        b = dict(self.params.based_on)
        for ch in channels:
            if str(ch) not in b and self.input is not None:
                b[str(ch)] = channel_signature(self.input, ch)
        return b

    def _add_edits(self, new: list, channels):
        self._snapshot()
        self.set_params(edits=list(self.params.edits) + new, based_on=self._based_on(channels))

    def label_units(self, group: str):
        if not self.units:
            self.status("Pick units in the table first.", error=True)
            return
        self._snapshot()
        groups = {k: dict(v) for k, v in self.params.groups.items()}
        for ch, k in self.units:
            g = groups.setdefault(str(ch), {})
            if group == UNSORTED:
                g.pop(str(k), None)
            else:
                g[str(k)] = group
        groups = {k: v for k, v in groups.items() if v}
        self.set_params(groups=groups, based_on=self._based_on({ch for ch, _ in self.units}))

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
        and put them in that unit (spikes marked at the wrong point; nims/analysis/spike/realign.py)."""
        if not len(self.picked) or self.out is None:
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
        """Add a missed spike near `sample` of channel `ch` (clicked in the raw trace) to the "Move to" unit."""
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
        self.table.update_units(o.metrics, self.names(), self._sil, self.limits())
        if self.units:
            self.table.select_units(self.units)
        self._draw_views()
        rec = (o.clustering or {}).get("curation")
        self.edits.show_edits(self.params.edits, self.params.groups, rec)
        self.tabs.setTabText(2, f"Edits ({len(self.params.edits)})")

    def _draw_views(self, keep_checks: bool = False):
        o, ch = self.out, self.channel
        if o is None:
            return
        units = [k for c, k in self.units if c == ch]
        if self.trace.c is not o or self.trace.ch != ch:
            self.trace.show_channel(self.signal, o, ch)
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
        self.redetect_btn.setEnabled(on and self.signal is not None)
        self.redetect_btn.setToolTip(REDETECT_TIP if self.signal is not None else NEEDS_SIGNAL)

    def _set_sil(self, ch, values: dict):
        for k, v in values.items():
            self._sil[(ch, int(k))] = v
        self.table.update_units(self.out.metrics, self.names(), self._sil, self.limits())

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
