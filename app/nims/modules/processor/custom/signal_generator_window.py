"""Editor window of the "Signal generator" block (double-click the block, or "Edit…" on it).

Set up like a function generator:
  * Recording (top): channels, sampling rate, duration and random seed (also on the block).
  * Signals (left): the list of signals; the check box switches one on / off. "+ Add signal" adds a
    waveform (Sine, Square, Ramp / Triangle, Pulse, DC) or noise, line noise, spikes, events, artifacts,
    or a realistic one (neurons around the probe, LFP background with brain states, electrodes, nerve /
    muscle units, body artifacts, amplifier / ADC) — "Realistic recording ▸" adds a whole preset (cortex +
    hippocampus waking ↔ sleep, cortex, hippocampus, peripheral nerve) and sets the recording for it;
    "Duplicate" copies the chosen signal (it draws its own random numbers), "Remove" deletes it.
  * The chosen signal (right): the channels it is added to ("All channels", or tick them; ticking one of
    several selected channels ticks them all) and its settings. Only the settings that apply are shown
    (e.g. duty cycle for a square wave, deviation for FM).
  * Preview (bottom): the chosen signal alone on one of its channels, over a few cycles / one sweep /
    two bursts. Right-click the block → View ▸ Signal view to see the whole recording.

Every change is stored in the block at once (Live mode recomputes downstream); undo works as usual.
"""
from __future__ import annotations

import dataclasses
import html

import pyqtgraph as pg
from PySide6.QtCore import Qt, QTimer, Signal as QtSignal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (QAbstractItemView, QCheckBox, QComboBox, QFormLayout, QGroupBox, QHBoxLayout, QLabel,
                               QListView, QListWidget, QListWidgetItem, QMenu, QPushButton, QScrollArea, QSplitter,
                               QToolButton, QVBoxLayout, QWidget)

from nims.api import describe_params
from nims.api.gui import (ResultEditorWindow, editor_value_equals, make_editor, on_editor_change, read_editor,
                          register_window, set_editor)
from nims.modlib.internal.plots.plot_helpers import fast_plot
from nims.modules.processor.custom.signal_generator import (AMPLIFIER, ARTIFACTS, BLOCK_NAME, BODY, ELECTRODES,
                                                            EVENTS, LFP_BG, LINE, NEURONS, NOISE, PERIPHERAL,
                                                            PRESETS, SHAPES, SPIKES, Signal,
                                                            SignalGeneratorParams, WAVEFORM, channels_text,
                                                            format_signals, new_signal, parse_signals,
                                                            preset_signals, preview, preview_span, summary, title)

DEBOUNCE_MS = 350
ON_TIME = "On time"
# section headings inside a signal's settings: {kind: {first field of the section: heading}}
PER_CHANNEL = "Per channel"
SECTIONS = {WAVEFORM: {"shape": "Waveform", "mode": "Mode", "start_s": ON_TIME, "freq_spread_pct": PER_CHANNEL},
            NOISE: {"start_s": ON_TIME, "amp_spread_pct": PER_CHANNEL},
            LINE: {"start_s": ON_TIME, "amp_spread_pct": PER_CHANNEL}, SPIKES: {"start_s": ON_TIME},
            EVENTS: {"label": "Labels", "interval_s": "Timing", "evoked_uv": "Response after the first label"},
            ARTIFACTS: {"amp_spread_pct": PER_CHANNEL},
            NEURONS: {"neurons": "Population", "rate_hz": "Firing", "fluctuation_pct": "Over time",
                      "respond_pct": "Stimulus events", "follow_lfp": "Brain rhythms", "start_s": ON_TIME},
            LFP_BG: {"region": "Where", "active_pct": "Brain states (share of the time)",
                     "rms_uv": "Broadband (1/f)", "theta_uv": "Active waking: theta and gamma",
                     "ripple_rate_hz": "Quiet rest: sharp-wave ripples", "slow_uv": "Sleep: slow waves and spindles",
                     "amp_spread_pct": PER_CHANNEL},
            ELECTRODES: {"impedance_kohm": "Impedance", "amp_noise_uv": "Noise and hum", "attenuate": "Signal"},
            PERIPHERAL: {"source": "Units", "activity": "Movement", "jitter_pct": "Spikes", "start_s": ON_TIME},
            BODY: {"heart_uv": "Heart and breathing", "emg_uv": "Movement", "amp_spread_pct": PER_CHANNEL},
            AMPLIFIER: {"crosstalk_pct": "Before the amplifier", "highpass_hz": "Filters and gain",
                        "range_mv": "ADC"}}
OTHER_KINDS = [NOISE, LINE, SPIKES, EVENTS, ARTIFACTS]
REALISTIC_KINDS = {NEURONS: "Neurons (around the probe)", LFP_BG: "LFP background (brain states)",
                   PERIPHERAL: "Nerve / muscle units", ELECTRODES: "Electrodes (impedance, noise, hum)",
                   BODY: "Body artifacts (heart, breathing, EMG, motion)",
                   AMPLIFIER: "Amplifier / ADC (filters, offset, clipping, bits)"}
OFF_COLOR = QColor("#9e9e9e")


class _SettingsForm(QWidget):
    """Editors for one signal's settings dataclass; rows that do not apply are hidden."""

    def __init__(self, kind: str, settings, typing, finished, parent=None):
        super().__init__(parent)
        self.fields = describe_params(type(settings))
        self.by_name = {f.name: f for f in self.fields}
        self.controls: dict[str, QWidget] = {}
        self.headers: list[tuple[QLabel, list[str]]] = []
        self.form = QFormLayout(self)
        self.form.setContentsMargins(0, 0, 0, 0)
        self.form.setFieldGrowthPolicy(QFormLayout.ExpandingFieldsGrow)
        sections = SECTIONS.get(kind, {})
        for f in self.fields:
            if f.name in sections:
                head = QLabel(f"<b>{html.escape(sections[f.name])}</b>")
                head.setStyleSheet("color:#37474f; padding-top:6px;")
                self.form.addRow(head)
                self.headers.append((head, []))
            if self.headers:
                self.headers[-1][1].append(f.name)
            w = make_editor(f, getattr(settings, f.name))
            label = QLabel(f.label)
            if f.help:
                label.setToolTip(f.help)
            on_editor_change(w, typing, finished)
            self.form.addRow(label, w)
            self.controls[f.name] = w
        self.show_values(settings)

    def read(self, settings):
        changes = {}
        for f in self.fields:
            try:
                changes[f.name] = read_editor(f, self.controls[f.name])
            except (TypeError, ValueError):
                pass
        return dataclasses.replace(settings, **changes)

    def show_values(self, settings, keep_typed: bool = False):
        for f in self.fields:
            w = self.controls[f.name]
            value = getattr(settings, f.name)
            if not keep_typed and not editor_value_equals(f, w, value):
                set_editor(w, value)
            self.form.setRowVisible(w, f.shown(settings))
        for head, names in self.headers:
            self.form.setRowVisible(head, any(self.by_name[n].shown(settings) for n in names))


class _ChannelTicks(QWidget):
    """'All channels' or a set of ticked channels 1..n."""

    changed = QtSignal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self._filling = False
        self.all_box = QCheckBox("All channels")
        self.all_box.toggled.connect(self._all_toggled)
        self.none_button = QPushButton("Untick all")
        self.none_button.clicked.connect(lambda: self._tick_all(False))
        self.list = QListWidget()
        self.list.setFlow(QListView.LeftToRight)
        self.list.setWrapping(True)
        self.list.setResizeMode(QListView.Adjust)
        self.list.setUniformItemSizes(True)
        self.list.setSpacing(2)
        self.list.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.list.setMaximumHeight(64)
        self.list.setToolTip("Tick the channels this signal is added to. Select several (Shift / Ctrl-click) "
                             "and tick one of them to tick them all.")
        self.list.itemChanged.connect(self._item_changed)
        self.hint = QLabel()
        self.hint.setStyleSheet("color:#e53935;")
        head = QHBoxLayout()
        head.setContentsMargins(0, 0, 0, 0)
        head.addWidget(self.all_box)
        head.addWidget(self.none_button)
        head.addStretch()
        head.addWidget(self.hint)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addLayout(head)
        lay.addWidget(self.list)

    def set_state(self, n: int, channels: list[int] | None):
        self._filling = True
        try:
            if self.list.count() != n:
                self.list.clear()
                for c in range(1, n + 1):
                    item = QListWidgetItem(str(c))
                    item.setFlags(Qt.ItemIsEnabled | Qt.ItemIsSelectable | Qt.ItemIsUserCheckable)
                    item.setData(Qt.UserRole, c)
                    self.list.addItem(item)
            ticked = set(range(1, n + 1)) if channels is None else set(channels)
            for i in range(self.list.count()):
                item = self.list.item(i)
                item.setCheckState(Qt.Checked if item.data(Qt.UserRole) in ticked else Qt.Unchecked)
            self.all_box.setChecked(channels is None)
            self._enable(channels is None)
            self.hint.setText("" if channels is None or any(1 <= c <= n for c in channels)
                              else "no channel ticked: this signal is not added anywhere")
        finally:
            self._filling = False

    def value(self) -> list[int] | None:
        if self.all_box.isChecked():
            return None
        return [self.list.item(i).data(Qt.UserRole) for i in range(self.list.count())
                if self.list.item(i).checkState() == Qt.Checked]

    def _enable(self, all_on: bool):
        self.list.setEnabled(not all_on)
        self.none_button.setEnabled(not all_on)

    def _all_toggled(self, on: bool):
        if self._filling:
            return
        self._enable(on)
        if not on:                                   # start from every channel ticked
            self._tick_all(True, emit=False)
        self.changed.emit()

    def _tick_all(self, on: bool, emit: bool = True):
        self._filling = True
        try:
            for i in range(self.list.count()):
                self.list.item(i).setCheckState(Qt.Checked if on else Qt.Unchecked)
        finally:
            self._filling = False
        if emit:
            self.changed.emit()

    def _item_changed(self, item):
        if self._filling:
            return
        selected = self.list.selectedItems()
        if item.isSelected() and len(selected) > 1:  # the same for the whole selection
            self._filling = True
            try:
                for other in selected:
                    other.setCheckState(item.checkState())
            finally:
                self._filling = False
        self.changed.emit()


@register_window(BLOCK_NAME)
class SignalGeneratorWindow(ResultEditorWindow):
    shows_plot = True

    # UI ---------------------------------------------------------------------------------
    def build(self, body: QWidget):
        self.export_button.setVisible(False)
        self.resize(1100, 800)
        self.signals: list[Signal] = parse_signals(self.params.signals)
        self._written = self.params.signals
        self.current_id = self.signals[0].id if self.signals else None
        self.form: _SettingsForm | None = None
        self._form_key = None
        self._syncing = False
        self._dirty: set[str] = set()       # recording fields being typed
        self._form_dirty = False
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.timeout.connect(self._commit)

        # recording
        rec = QGroupBox("Recording")
        rl = QHBoxLayout(rec)
        self.rec_fields = [f for f in describe_params(SignalGeneratorParams) if not f.hidden]
        self.rec_controls: dict[str, QWidget] = {}
        self.rec_labels: dict[str, QLabel] = {}
        for f in self.rec_fields:
            w = make_editor(f, getattr(self.params, f.name))
            on_editor_change(w, lambda n=f.name: self._rec_typing(n), lambda n=f.name: self._rec_finished(n))
            label = QLabel(f.label)
            label.setToolTip(f.help)
            rl.addWidget(label)
            rl.addWidget(w)
            rl.addSpacing(10)
            self.rec_controls[f.name] = w
            self.rec_labels[f.name] = label
        rl.addStretch()
        self._show_rec_rows()

        # list of signals
        self.list = QListWidget()
        self.list.currentRowChanged.connect(self._chosen)
        self.list.itemChanged.connect(self._switched)
        self.add_button = QToolButton()
        self.add_button.setText("+ Add signal")
        self.add_button.setPopupMode(QToolButton.InstantPopup)
        self.add_button.setToolButtonStyle(Qt.ToolButtonTextOnly)
        menu = QMenu(self.add_button)
        head = menu.addAction("Waveform (function generator)")
        head.setEnabled(False)
        for shape in SHAPES:
            menu.addAction(f"   {shape}", lambda s=shape: self.add_signal(WAVEFORM, shape=s))
        menu.addSeparator()
        for kind in OTHER_KINDS:
            menu.addAction(kind, lambda k=kind: self.add_signal(k))
        menu.addSeparator()
        head = menu.addAction("Realistic (use the probe layout)")
        head.setEnabled(False)
        for kind, text in REALISTIC_KINDS.items():
            menu.addAction(f"   {text}", lambda k=kind: self.add_signal(k))
        real = menu.addMenu("   Realistic recording")
        real.setToolTipsVisible(True)
        for name in PRESETS:
            act = real.addAction(name, lambda n=name: self.add_realistic(n))
            act.setToolTip("Adds the signals of this recording and sets channels, sampling rate and probe for it")
        self.add_button.setMenu(menu)
        dup = QPushButton("Duplicate")
        dup.setToolTip("Copy the chosen signal (the copy draws its own random numbers)")
        dup.clicked.connect(self.duplicate)
        rem = QPushButton("Remove")
        rem.clicked.connect(self.remove)
        buttons = QHBoxLayout()
        buttons.addWidget(self.add_button)
        buttons.addWidget(dup)
        buttons.addWidget(rem)
        buttons.addStretch()
        left = QWidget()
        ll = QVBoxLayout(left)
        ll.setContentsMargins(6, 0, 6, 0)
        intro = QLabel("<b>Signals</b> — tick = on; each channel is the sum of its signals")
        intro.setWordWrap(True)
        ll.addWidget(intro)
        ll.addWidget(self.list, 1)
        ll.addLayout(buttons)

        # the chosen signal
        self.sig_title = QLabel()
        self.ticks = _ChannelTicks()
        self.ticks.changed.connect(self._channels_changed)
        chan_box = QGroupBox("Added to")
        QVBoxLayout(chan_box).addWidget(self.ticks)
        self.settings_box = QGroupBox("Settings")
        self.form_lay = QVBoxLayout(self.settings_box)
        self.empty = QLabel("No signal yet: add one with “+ Add signal”.")
        self.empty.setStyleSheet("color:#607d8b;")
        inner = QWidget()
        il = QVBoxLayout(inner)
        il.setContentsMargins(6, 0, 6, 6)
        il.addWidget(self.sig_title)
        il.addWidget(self.empty)
        il.addWidget(chan_box)
        il.addWidget(self.settings_box)
        il.addStretch()
        self.chosen_parts = [chan_box, self.settings_box]
        right = QScrollArea()
        right.setWidgetResizable(True)
        right.setFrameShape(QScrollArea.NoFrame)
        right.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        right.setWidget(inner)

        split = QSplitter(Qt.Horizontal)
        split.addWidget(left)
        split.addWidget(right)
        split.setStretchFactor(1, 1)
        split.setSizes([440, 660])

        # preview
        self.preview_channel = QComboBox()
        self.preview_channel.currentIndexChanged.connect(lambda *_: self.draw_preview())
        self.preview_info = QLabel()
        self.preview_info.setWordWrap(True)
        self.plot = pg.PlotWidget()
        self.plot.setMenuEnabled(False)
        self.plot.setLabel("bottom", "Time", units="s")
        self.plot.setLabel("left", "µV")
        fast_plot(self.plot)
        self.curve = self.plot.plot(pen=pg.mkPen((30, 136, 229), width=1.5))
        ph = QHBoxLayout()
        ph.addWidget(QLabel("<b>Preview</b>"))
        ph.addWidget(self.preview_info, 1)
        ph.addWidget(QLabel("Channel:"))
        ph.addWidget(self.preview_channel)

        self.result = QLabel()
        self.result.setWordWrap(True)
        self.result.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self._result_style()

        lay = QVBoxLayout(body)
        lay.setContentsMargins(8, 0, 8, 8)
        lay.addWidget(rec)
        self.plot.setMinimumHeight(170)
        lay.addWidget(split, 3)
        lay.addLayout(ph)
        lay.addWidget(self.plot, 1)
        lay.addWidget(self.result)

        # parameters changed elsewhere (block face, undo) → the window follows
        self._graph = self.node.graph
        if self._graph is not None:
            self._graph.listeners.append(self._graph_event)
        self._refresh_list()
        self._show_current()
        self.draw_preview()

    # model helpers --------------------------------------------------------------------------
    @property
    def current(self) -> Signal | None:
        return next((s for s in self.signals if s.id == self.current_id), None)

    def _store(self):
        """Write the signal list into the block and show it."""
        text = format_signals(self.signals)
        self._written = text
        self._syncing = True
        try:
            self.set_params(signals=text)
        finally:
            self._syncing = False
        self._refresh_list()
        self.draw_preview()

    # list -------------------------------------------------------------------------------------
    def _refresh_list(self):
        """Show the signals (rows are updated in place while the same signals are listed)."""
        self.list.blockSignals(True)
        try:
            ids = [self.list.item(i).data(Qt.UserRole) for i in range(self.list.count())]
            if ids != [s.id for s in self.signals]:
                self.list.clear()
                for s in self.signals:
                    item = QListWidgetItem()
                    item.setFlags(Qt.ItemIsEnabled | Qt.ItemIsSelectable | Qt.ItemIsUserCheckable)
                    item.setData(Qt.UserRole, s.id)
                    item.setToolTip("Tick to switch this signal on / off")
                    self.list.addItem(item)
            row = -1
            for k, s in enumerate(self.signals, start=1):
                item = self.list.item(k - 1)
                item.setText(f"{k}.  {title(s)} — {summary(s)}  ·  {channels_text(s)}")
                item.setCheckState(Qt.Checked if s.on else Qt.Unchecked)
                item.setForeground(self.list.palette().text() if s.on else OFF_COLOR)
                if s.id == self.current_id:
                    row = k - 1
            if self.list.currentRow() != row:
                self.list.setCurrentRow(row)
        finally:
            self.list.blockSignals(False)

    def _chosen(self, row: int):
        item = self.list.item(row)
        if item is None:
            return
        self._commit()
        self.current_id = item.data(Qt.UserRole)
        self._show_current()
        self.draw_preview()

    def _switched(self, item):
        s = next((s for s in self.signals if s.id == item.data(Qt.UserRole)), None)
        if s is not None and s.on != (item.checkState() == Qt.Checked):
            s.on = not s.on
            self._store()
            if s is self.current:
                self._show_title(s)

    def select_signal(self, sid: int):
        self.current_id = sid
        self._refresh_list()
        self._show_current()
        self.draw_preview()

    def add_signal(self, kind: str, **settings) -> Signal:
        self._commit()
        s = new_signal(kind, self.signals, **settings)
        self.signals.append(s)
        self.current_id = s.id
        self._store()
        self._show_current()
        return s

    def add_realistic(self, name: str = PRESETS[0]) -> list[Signal]:
        """Add a realistic preset's signals and set the recording for it (one undo step); choose its first
        brain / unit signal."""
        self._commit()
        rec, new = preset_signals(name, self.signals)
        self.signals.extend(new)
        main = next((s for s in new if s.kind in (LFP_BG, PERIPHERAL)), new[-1])
        self.current_id = main.id
        text = format_signals(self.signals)
        self._written = text
        self._syncing = True
        try:
            self.set_params(signals=text, **rec)
        finally:
            self._syncing = False
        for f in self.rec_fields:
            set_editor(self.rec_controls[f.name], getattr(self.params, f.name))
        self._show_rec_rows()
        self._refresh_list()
        self._show_current()
        self.draw_preview()
        return new

    def duplicate(self):
        self._commit()
        s = self.current
        if s is None:
            return
        copy = new_signal(s.kind, self.signals)
        copy.settings = dataclasses.replace(s.settings)
        copy.channels = None if s.channels is None else list(s.channels)
        copy.on = s.on
        self.signals.insert(self.signals.index(s) + 1, copy)
        self.current_id = copy.id
        self._store()
        self._show_current()

    def remove(self):
        s = self.current
        if s is None:
            return
        i = self.signals.index(s)
        self.signals.remove(s)
        rest = self.signals[min(i, len(self.signals) - 1)] if self.signals else None
        self.current_id = rest.id if rest else None
        self._form_dirty = False
        self._store()
        self._show_current()

    # the chosen signal -------------------------------------------------------------------------
    def _show_current(self):
        s = self.current
        self.empty.setVisible(s is None)
        for w in self.chosen_parts:
            w.setVisible(s is not None)
        if s is None:
            self.sig_title.setText("")
            return
        self._show_title(s)
        self.ticks.set_state(int(self.params.n_channels), s.channels)
        if self._form_key != (s.id, s.kind) or self.form is None:
            if self.form is not None:
                self.form.setParent(None)
                self.form.deleteLater()
            self.form = _SettingsForm(s.kind, s.settings, self._form_typing, self._form_finished)
            self.form_lay.addWidget(self.form)
            self._form_key = (s.id, s.kind)
        else:
            self.form.show_values(s.settings)

    def _show_title(self, s: Signal):
        k = self.signals.index(s) + 1
        self.sig_title.setText(f"<b style='font-size:11pt'>Signal {k}: {html.escape(title(s))}</b>"
                               + ("" if s.on else "  <span style='color:#9e9e9e'>(switched off)</span>"))

    def _form_typing(self):
        if not self._syncing:
            self._form_dirty = True
            self._timer.start(DEBOUNCE_MS)

    def _form_finished(self):
        if not self._syncing:
            self._form_dirty = True
            self._commit()

    def _commit_form(self):
        s = self.current
        if not self._form_dirty or s is None or self.form is None:
            return
        self._form_dirty = False
        new = self.form.read(s.settings)
        if new != s.settings:
            s.settings = new
            self._store()
            self._show_title(s)
        self.form.show_values(s.settings, keep_typed=True)

    def set_setting(self, **changes):
        """Change settings of the chosen signal as if typed in the form (tests / scripts)."""
        s = self.current
        s.settings = dataclasses.replace(s.settings, **changes)
        self._store()
        self.form.show_values(s.settings)

    def _channels_changed(self):
        s = self.current
        if s is not None:
            s.channels = self.ticks.value()
            self.ticks.set_state(int(self.params.n_channels), s.channels)
            self._store()

    def set_channels(self, channels: list[int] | None):
        """Choose the channels of the chosen signal (tests / scripts)."""
        self.ticks.set_state(int(self.params.n_channels), channels)
        self._channels_changed()

    # recording ---------------------------------------------------------------------------------
    def _rec_typing(self, name: str):
        if not self._syncing:
            self._dirty.add(name)
            self._timer.start(DEBOUNCE_MS)

    def _rec_finished(self, name: str):
        if not self._syncing:
            self._dirty.add(name)
            self._commit()

    def _commit_rec(self):
        if not self._dirty:
            return
        changes = {}
        for f in self.rec_fields:
            if f.name in self._dirty:
                try:
                    changes[f.name] = read_editor(f, self.rec_controls[f.name])
                except (TypeError, ValueError):
                    pass
        self._dirty.clear()
        changes = {k: v for k, v in changes.items() if v != getattr(self.params, k)}
        if changes:
            self._syncing = True
            try:
                self.set_params(**changes)
            finally:
                self._syncing = False
            self._show_rec_rows()
            self._refresh_list()
            self._show_current()
            self.draw_preview()

    def _show_rec_rows(self):
        """Hide recording settings that do not apply (e.g. the spacing of a built-in probe layout)."""
        for f in self.rec_fields:
            on = f.shown(self.params)
            self.rec_controls[f.name].setVisible(on)
            self.rec_labels[f.name].setVisible(on)

    def _commit(self):
        self._timer.stop()
        self._commit_rec()
        self._commit_form()

    # model -> window -----------------------------------------------------------------------------
    def _graph_event(self, event: str, **kw):
        if event == "node_changed" and kw.get("node") is self.node and not self._closed:
            try:
                self.sync()
            except RuntimeError:  # widgets already deleted
                pass

    def typed_params(self):
        self._commit()
        return self.params

    def show_params(self):
        self.sync()

    def sync(self):
        """Show the block's parameters (changed on the block face, by undo, …)."""
        if self._syncing or self.params is None:
            return
        p = self.params
        self._syncing = True
        try:
            for f in self.rec_fields:
                w = self.rec_controls[f.name]
                if f.name not in self._dirty and not editor_value_equals(f, w, getattr(p, f.name)):
                    set_editor(w, getattr(p, f.name))
            self._show_rec_rows()
            if p.signals != self._written:
                self.signals = parse_signals(p.signals)
                self._written = p.signals
                if self.current is None:
                    self.current_id = self.signals[0].id if self.signals else None
                self._form_key = None              # rebuilt with the new values
                self._form_dirty = False
            self._refresh_list()
            self._show_current()
        finally:
            self._syncing = False
        self.draw_preview()

    # preview ---------------------------------------------------------------------------------------
    def draw_preview(self):
        s = self.current
        n = int(self.params.n_channels)
        chans = [] if s is None else [c for c in (range(1, n + 1) if s.channels is None else s.channels)
                                      if 1 <= c <= n]
        keep = self.preview_channel.currentData()
        self.preview_channel.blockSignals(True)
        self.preview_channel.clear()
        for c in chans:
            self.preview_channel.addItem(str(c), c)
        if chans:
            self.preview_channel.setCurrentIndex(max(0, self.preview_channel.findData(keep)))
        self.preview_channel.blockSignals(False)
        if s is None or not chans:
            self.curve.setData([], [])
            self.preview_info.setText("" if s is None else "tick a channel to see this signal")
            return
        ch = self.preview_channel.currentData()
        try:
            t, y = preview(self.params, self.signals, s.id, ch)
        except ValueError as e:
            self.curve.setData([], [])
            self.preview_info.setText(f"<span style='color:#e53935'>{html.escape(str(e))}</span>")
            return
        self.curve.setData(t, y)
        self.plot.enableAutoRange()
        t0, t1 = preview_span(self.params, s)
        off = "" if s.on else " — switched off, not in the output"
        self.preview_info.setText(f"{html.escape(title(s))} alone on channel {ch}, {t0:g}–{t1:g} s{off}. "
                                  "Right-click the block → View ▸ Signal view for the whole recording.")

    def preview_data(self):
        """(times, values) shown in the preview (tests)."""
        return self.curve.getData()

    # result ------------------------------------------------------------------------------------------
    def on_outputs(self, outputs: dict):
        self._result_style()
        x = outputs.get("out")
        if x is None:
            self.result.setText("–")
            return
        gen = (x.header or {}).get("generated", {})
        parts = [f"{x.n_channels} channels × {x.duration:g} s at {x.fs:g} Hz",
                 f"{gen.get('signals', 0)} signal(s) on"]
        if gen.get("events"):
            parts.append(f"{gen['events']} events")
        if "spikes" in gen:
            parts.append(f"{gen['spikes']} spikes")
        if "neuron spikes" in gen:
            parts.append(f"{len(gen.get('neurons', []))} neurons, {gen['neuron spikes']} neuron spikes "
                         "(ground truth in the output header)")
        self.result.setText("Output: " + " · ".join(parts))

    def on_error(self, message: str):
        self._result_style(error=True)
        self.result.setText(message)

    def _result_style(self, error: bool = False):
        self.result.setStyleSheet("padding:6px; border-radius:4px; " +
                                  ("background:#ffebee; color:#c62828;" if error else "background:#f5f7f8;"))

    def result_text(self) -> str:
        return self.result.text()

    def closeEvent(self, e):
        try:
            if self._graph is not None and self._graph_event in self._graph.listeners:
                self._graph.listeners.remove(self._graph_event)
        except (AttributeError, ValueError):
            pass
        self._commit()
        super().closeEvent(e)
