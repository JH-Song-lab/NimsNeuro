"""Live window of the "Spike Detection" block (spike sorting step 1).

    [threshold panel] | [All channels / Chosen channels  Channels ▾]                 | Waveforms | Channels
                      | stacked traces, each with its own threshold lines + spikes  | (tabs)

Centre: all channels stacked, or only the chosen ones (one chosen channel = a single large trace). Which
channels are shown is a view setting: it never changes the result.
Threshold lines belong to their channel: dragging one gives that channel its own threshold (the panel's
"Use for all channels" copies it to every channel). The panel edits the current channel (its own
threshold) or the threshold for all channels, as the "Own threshold" box says.
Right: the current channel's waveforms (overlay, mean, count, rate) and the per-channel table.
Clicking a row (trace, table) makes it the current channel; double-clicking a row shows that channel alone
(large, µV axis) and double-clicking again goes back; ↑ / ↓ on a single trace step channels.
"""
from __future__ import annotations

import math

from PySide6.QtCore import Qt
from PySide6.QtGui import QAction
from PySide6.QtWidgets import (QButtonGroup, QHBoxLayout, QLabel, QMenu, QMessageBox, QRadioButton, QSplitter,
                               QStackedWidget, QTabWidget, QToolButton, QVBoxLayout, QWidget)

from nims.api.gui import ViewerWindow, register_window
from nims.modlib.internal.plots.spike_plot import SpikePlot
from nims.modlib.internal.spike.spike_settings import (ALL, FROM_FILE, MAD, SAVED, UV, channel_detection,
                                                       default_detection, editable, resolve_channel, saved_entry,
                                                       sorting_signature, thresholds_uv)
from nims.modlib.internal.windows.spike_detection_channels import ChannelTable
from nims.modlib.internal.windows.spike_detection_panel import DetectionPanel
from nims.modlib.internal.windows.spike_detection_traces import DetectionTraces
from nims.modules.processor.spike.spike_detection import ALL_VIEW, BLOCK_NAME, SELECTED_VIEW, from_sorting


@register_window(BLOCK_NAME)
class SpikeDetectionWindow(ViewerWindow):
    shows_plot = True
    wants_inputs = True
    accepts_lazy = True    # a recording still in its file: the traces read what is around the view
    wants_outputs = True

    def build(self, body: QWidget):
        self.signal = None
        self.sorting = None
        self.ref = None
        self.spikes = None
        self.channel = None

        self.panel = DetectionPanel()
        self.panel.setFixedWidth(290)
        self.panel.changed.connect(lambda changes: self.set_params(**changes))
        self.panel.detectionEdited.connect(self.edit_detection)
        self.panel.ownToggled.connect(self.toggle_own_threshold)
        self.panel.applyAllRequested.connect(self.apply_threshold_to_all)
        self.panel.revertRequested.connect(self.revert_channel)
        self.panel.channelPicked.connect(self.pick_channel)
        self.panel.runPressed.connect(self.refresh)

        # view bar: all channels / chosen ones
        self.rb_all = QRadioButton("All channels")
        self.rb_some = QRadioButton("Chosen channels")
        group = QButtonGroup(self)
        group.addButton(self.rb_all)
        group.addButton(self.rb_some)
        self.rb_all.toggled.connect(lambda on: on and self.set_view(ALL_VIEW))
        self.rb_some.toggled.connect(lambda on: on and self.set_view(SELECTED_VIEW))
        self.choose = QToolButton()
        self.choose.setText("Channels ▾")
        self.choose.setPopupMode(QToolButton.InstantPopup)
        self.choose_menu = QMenu(self)
        self.choose_menu.aboutToShow.connect(self._fill_choose_menu)
        self.choose.setMenu(self.choose_menu)
        self.choose.setToolTip("Which channels to show in 'Chosen channels' (the current one is used when none is ticked)")
        self.info = QLabel("")
        self.info.setStyleSheet("color:#37474f; padding:2px 4px;")
        bar = QHBoxLayout()
        bar.setContentsMargins(4, 0, 4, 0)
        for w in (QLabel("Show"), self.rb_all, self.rb_some, self.choose):
            bar.addWidget(w)
        bar.addWidget(self.info, 1)

        self.traces = DetectionTraces()
        self.traces.rowClicked.connect(self.pick_channel)
        self.traces.rowDoubleClicked.connect(self.toggle_single)
        self._before_single = None    # (view, view_channels) to go back to after a double-click
        self.traces.thresholdMoved.connect(self._line_moving)
        self.traces.thresholdFinished.connect(self.on_threshold_drag_finished)
        self.traces.nav.on_channel = None
        self.no_signal = QLabel("Connect the recording to the block's 'in' port to see the traces and edit "
                                "thresholds.\nThe saved spikes are shown on the right.")
        self.no_signal.setAlignment(Qt.AlignCenter)
        self.no_signal.setStyleSheet("color:#78909c;")
        self.centre_stack = QStackedWidget()
        self.centre_stack.addWidget(self.traces)
        self.centre_stack.addWidget(self.no_signal)
        centre = QWidget()
        cl = QVBoxLayout(centre)
        cl.setContentsMargins(0, 0, 0, 0)
        cl.addLayout(bar)
        cl.addWidget(self.centre_stack, 1)

        self.scope = SpikePlot()
        self.scope_info = QLabel("")
        self.scope_info.setWordWrap(True)
        self.scope_info.setStyleSheet("color:#37474f;")
        wave = QWidget()
        wl = QVBoxLayout(wave)
        wl.setContentsMargins(2, 2, 2, 2)
        wl.addWidget(self.scope_info)
        wl.addWidget(self.scope, 1)
        self.channel_table = ChannelTable()
        self.channel_table.channelPicked.connect(self.pick_channel)
        self.channel_table.copyRequested.connect(self.copy_threshold_to)
        self.channel_table.resetRequested.connect(self.reset_thresholds)
        self.tabs = QTabWidget()
        self.tabs.addTab(wave, "Waveforms")
        self.tabs.addTab(self.channel_table, "Channels")

        split = QSplitter(Qt.Horizontal)
        split.addWidget(centre)
        split.addWidget(self.tabs)
        split.setSizes([820, 380])
        lay = QHBoxLayout(body)
        lay.setContentsMargins(4, 4, 4, 4)
        lay.addWidget(self.panel)
        lay.addWidget(split, 1)
        self.resize(1500, 820)
        self.panel.load(self.params)
        self._show_view_buttons()

    def show_params(self):
        self.panel.load(self.params)
        self._show_view_buttons()
        super().show_params()            # the shown channel's own threshold, the lines

    # data from the block -----------------------------------------------------------------------
    def on_data(self, result: dict):
        p = self.params
        ins, outs = result.get("inputs", {}), result.get("outputs", {})
        x, s = ins.get("in"), ins.get("sorting")
        self.signal, self.sorting = x, s
        self.ref = x if x is not None else s
        self.spikes = outs.get("spikes")
        if s is not None and p.sorting_id != sorting_signature(s):
            self.set_params(**from_sorting(p, s))   # one undo step; the result shown is already as saved
            self.status("Loaded the saved spikes: thresholds and spikes as saved")
        if self.ref is None or not self.ref.channels:
            self.info.setText("Connect a continuous signal (or saved spikes) to the block's input.")
            return
        self.channel = resolve_channel(self.ref, self.params.channel)
        self.panel.set_channels(list(self.ref.channels), self._labels(), self.channel)
        self.redraw()

    def on_channel(self, channel_id):
        if self.ref is not None and channel_id in self.ref.channels:
            self.pick_channel(channel_id, broadcast=False)

    def _labels(self) -> list[str]:
        ref = self.ref
        return [ref.channel_label(i) for i in range(ref.n_channels)]

    # view -----------------------------------------------------------------------------------------
    def shown_channels(self) -> list:
        ref, p = self.ref, self.params
        if ref is None:
            return []
        if p.view != SELECTED_VIEW:
            return list(ref.channels)
        chosen = {str(c) for c in p.view_channels}
        shown = [c for c in ref.channels if str(c) in chosen]
        return shown or ([self.channel] if self.channel is not None else [])

    def set_view(self, view: str):
        if view != self.params.view:
            self.set_params(view=view)
            self.redraw()
        self._show_view_buttons()

    def _show_view_buttons(self):
        some = self.params.view == SELECTED_VIEW
        for rb, on in ((self.rb_all, not some), (self.rb_some, some)):
            rb.blockSignals(True)
            rb.setChecked(on)
            rb.blockSignals(False)
        self.choose.setEnabled(some)
        if some:
            self.tabs.setCurrentIndex(0)

    def _fill_choose_menu(self):
        m = self.choose_menu
        m.clear()
        if self.ref is None:
            return
        chosen = {str(c) for c in self.params.view_channels}
        a = m.addAction("Only the current channel")
        a.triggered.connect(lambda: self._set_chosen([]))
        a = m.addAction("All channels")
        a.triggered.connect(lambda: self._set_chosen([str(c) for c in self.ref.channels]))
        m.addSeparator()
        for i, c in enumerate(self.ref.channels):
            act = QAction(self.ref.channel_label(i), m)
            act.setCheckable(True)
            act.setChecked(str(c) in chosen)
            act.toggled.connect(lambda on, c=c: self._toggle_chosen(c, on))
            m.addAction(act)

    def _toggle_chosen(self, ch, on: bool):
        chosen = [str(c) for c in self.params.view_channels if str(c) != str(ch)]
        if on:
            chosen.append(str(ch))
        order = {str(c): i for i, c in enumerate(self.ref.channels)}
        self._set_chosen(sorted(chosen, key=lambda c: order.get(c, 1 << 30)))

    def _set_chosen(self, chosen: list):
        self.set_params(view=SELECTED_VIEW, view_channels=list(chosen))
        self._show_view_buttons()
        self.redraw()

    def toggle_single(self, ch):
        """Double-click: this channel alone (large) ↔ the view shown before."""
        p = self.params
        single = p.view == SELECTED_VIEW and len(self.traces.shown) == 1
        if single:
            view, chosen = self._before_single or (ALL_VIEW, [])
            self._before_single = None
            self.set_params(view=view, view_channels=list(chosen))
        else:
            self._before_single = (p.view, list(p.view_channels))
            self.channel = ch
            self.set_params(view=SELECTED_VIEW, view_channels=[], channel=str(ch))
            self.panel.show_channel(ch)
        self._show_view_buttons()
        self.redraw()

    # user actions ----------------------------------------------------------------------------------
    def pick_channel(self, channel_id, broadcast: bool = True):
        if self.ref is None or channel_id not in self.ref.channels:
            return
        changed = channel_id != self.channel
        self.channel = channel_id
        self.panel.show_channel(channel_id)
        if changed:
            single = len(self.traces.shown) == 1 and self.params.view == SELECTED_VIEW and not self.params.view_channels
            self.set_params(channel=str(channel_id))
            if single:
                self.redraw()          # the single trace follows the current channel
            else:
                self.traces.set_current(channel_id)
                self._draw_side()
        if broadcast:
            self.select_channel(channel_id)

    def step_channel(self, step: int):
        chans = list(self.ref.channels) if self.ref is not None else []
        if chans:
            i = chans.index(self.channel) if self.channel in chans else 0
            self.pick_channel(chans[min(max(i + step, 0), len(chans) - 1)])

    def sigma(self, ch) -> float:
        """Noise σ (µV) of a channel from the last result (NaN while unknown)."""
        info = ((getattr(self.spikes, "detection", None) or {}).get("per_channel") or {}).get(str(ch)) or {}
        v = info.get("sigma")
        if v is None:
            v = channel_detection(self.params, ch).get("sigma")
        try:
            return float(v)
        except (TypeError, ValueError):
            return math.nan

    def edit_detection(self, changes: dict):
        """Panel edits (values in the units shown): the current channel when it has its own threshold,
        else the threshold for all channels."""
        p, ch = self.params, self.channel
        if ch is None:
            return
        d = channel_detection(p, ch)
        e = editable(d)
        upd = {}
        for k, v in changes.items():
            if k in ("high", "low"):
                k = k if e["method"] == UV else f"{k}_sd"
            upd[k] = v
        if d["source"] == ALL:
            self.set_params(**upd)
            return
        e.update(upd)
        self.set_params(thresholds=dict(p.thresholds, **{str(ch): e}))

    def _line_moving(self, ch, which, value):
        if ch == self.channel:
            self.panel.show_threshold(which, value)

    def on_threshold_drag_finished(self, ch, which: str, value: float):
        """A channel's threshold line was released: that channel gets its own threshold."""
        p = self.params
        d = channel_detection(p, ch)
        e = editable(d)
        if e["method"] == MAD:
            s = self.sigma(ch)
            if not (math.isfinite(s) and s > 0):
                self.status("Noise σ of this channel is not known yet — try again in a moment.", error=True)
                return
            e[f"{which}_sd"] = round(float(value) / s, 2)
        else:
            e[which] = round(float(value), 1)
        if d["source"] == ALL:
            self.status(f"Channel {ch} now has its own threshold ('Use for all channels' gives it to every channel)")
        if ch != self.channel:
            self.pick_channel(ch)
        self.set_params(thresholds=dict(p.thresholds, **{str(ch): e}))

    def toggle_own_threshold(self, on: bool):
        p, ch = self.params, str(self.channel)
        th = dict(p.thresholds)
        if on:
            th[ch] = editable(dict(default_detection(p), source=ALL))
        else:
            th.pop(ch, None)
        self.set_params(thresholds=th)

    def apply_threshold_to_all(self):
        p = self.params
        e = editable(channel_detection(p, self.channel))
        others = [c for c in p.thresholds if c != str(self.channel)]
        if others:
            ask = QMessageBox.question(
                self, "Use for all channels",
                f"{len(others)} other channel(s) have their own threshold. Use this channel's threshold for "
                f"every channel?\n\n(Edit ▸ Undo brings them back.)")
            if ask != QMessageBox.Yes:
                return
        self.set_params(thresholds={}, **e)

    def copy_threshold_to(self, channels: list):
        p = self.params
        e = editable(channel_detection(p, self.channel))
        self.set_params(thresholds=dict(p.thresholds, **{str(ch): dict(e) for ch in channels}))

    def reset_thresholds(self, channels: list):
        p = self.params
        drop = {str(c) for c in channels}
        self.set_params(thresholds={k: v for k, v in p.thresholds.items() if k not in drop})

    def revert_channel(self):
        p, s, ch = self.params, self.sorting, self.channel
        if s is not None and ch in s.channels:
            self.set_params(thresholds=dict(p.thresholds, **{str(ch): saved_entry(s, ch)}))

    # drawing ------------------------------------------------------------------------------------------
    def levels(self, chans) -> dict:
        p = self.params
        out = {}
        for ch in chans:
            d = channel_detection(p, ch)
            e = editable(d)
            out[ch] = (e["mode"],) + tuple(thresholds_uv(d if d["method"] == SAVED else e, self.sigma(ch)))
        return out

    def redraw(self):
        ref, ch = self.ref, self.channel
        if ref is None or ch is None:
            return
        x = self.signal
        if x is not None:
            self.centre_stack.setCurrentIndex(0)
            shown = self.shown_channels()
            self.traces.set_data(x, shown, self.levels(shown), self.spikes, ch)
            self.traces.set_current(ch)
            single = len(shown) == 1
            self.traces.nav.on_channel = self.step_channel if single else None
        else:
            self.centre_stack.setCurrentIndex(1)
        self._draw_side()
        self._show_view_buttons()

    def _draw_side(self):
        p, ch, ref = self.params, self.channel, self.ref
        d = channel_detection(p, ch)
        can_edit = self.signal is not None
        can_revert = self.sorting is not None and ch in self.sorting.channels and d["source"] != FROM_FILE and can_edit
        self.panel.load(p, d, self.sigma(ch), can_revert=can_revert, can_edit=can_edit)
        s = self.spikes
        label = ref.channel_label(ref.row_of(ch))
        if s is None:
            self.scope.plotItem.clear()
            self.scope_info.setText(f"Channel {label}: detecting…")
        else:
            self.scope.show_channel(s, ch, title=f"Channel {label}")
            n = int(s.mask(ch).sum())
            dur = (self.signal.n_samples / self.signal.fs) if self.signal is not None else None
            rate = f", {n / dur:.2f} Hz" if dur else ""
            sig = self.sigma(ch)
            noise = f" · noise σ {sig:.2f} µV" if math.isfinite(sig) else ""
            bad = " · marked bad (no detection)" if ch in ref.bad_channels else ""
            self.scope_info.setText(f"<b>Channel {label}</b>: {n} spike{'s' if n != 1 else ''}{rate}{noise}{bad}")
        self.channel_table.update_table(list(ref.channels), self._labels(), p, s, ch)
        total = f"{s.n_spikes} spikes on {len(s.counts())} channels" if s is not None else "detecting…"
        own = len(p.thresholds or {})
        self.info.setText(total + (f" · {own} channel{'s' if own != 1 else ''} with own threshold" if own else ""))
