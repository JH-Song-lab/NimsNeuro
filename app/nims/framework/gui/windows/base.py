"""Base class for live viewer windows bound to one block.

Subclass contract
-----------------
    @register_window("Spike Detection")       # same name as the @viewer block (spec.window)
    class SpikeViewerWindow(ViewerWindow):
        wants_inputs = True                   # receive the block's input values
        wants_outputs = True                  # receive the block's output values
        accepts_lazy = False                  # True: also signals still in their file (FileArray), read by
                                              # the window itself as it shows them; else they are read first
        def build(self, body: QWidget): ...   # create widgets inside `body` (called once)
        def on_data(self, result: dict): ...  # {"inputs": {port: value}, "outputs": {port: value}}
        def on_channel(self, channel_id): ... # optional: another linked window selected a channel

Time link: mark each plot whose x axis is time with link_time_axis(plot, TIME_RECORDING or TIME_EVENT)
(nims/framework/gui/windows/time_link.py). The window then shows a "Link time" box (off at first); while it is
ticked, zooming / panning / scrolling such a plot moves every other ticked window to the same time range.

Helpers
    self.node / self.params                   # the block and its current params
    self.set_params(threshold=-60)            # edit params (e.g. after dragging a threshold line);
                                              # triggers recompute of everything downstream (Live mode)
    self.select_channel(ch)                   # broadcast to linked windows
    self.status(text)                         # small status text in the header
    typed_params() / show_params()            # to override: see the "Default" button of the header
    self.export_figure()                      # "Export figure…" (header button): a graph of this window (nims/framework/gui/figures)

Windows never compute pipeline values themselves: values arrive in on_data() from the live
controller (worker thread + cache). Heavy per-view work (e.g. drawing) stays in the window.

Temporary views (right-click a block → View ▸): a view block's window can also follow one output of
another block without a block of its own on the canvas. It is then made with
`source=(block, output port)` and a detached node of the view block (not in any graph, never saved);
on_data() gets that output as its "in" input, exactly as if the view block were connected there.
Only windows with `temporary_ok = True` (view blocks: display only, nothing to edit) are offered.
`followed_node` is the block whose values the window shows (the source, or the window's own block).
"""
from __future__ import annotations

import dataclasses

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QApplication, QCheckBox, QHBoxLayout, QLabel, QProgressBar, QPushButton, QToolButton,
                               QVBoxLayout, QWidget)

from nims.framework.core import block_defaults
from nims.framework.gui import icons
from nims.framework.gui.widgets.default_button import DefaultButton
from nims.framework.gui.figures import export_figure_dialog, hook_plot_menus
from nims.framework.gui.windows.channel_link import channel_bus
from nims.framework.gui.windows.time_link import plot_time_range, show_time_range, time_bus, time_plots


class NothingToShow(Exception):
    """Raised by a window (on_data) or a view widget (factory / update_data) when the data it got holds nothing it
    can draw, e.g. spikes without waveforms in a waveform view. The message says why; it is shown as a note in the
    window, not as an error."""


class ViewerWindow(QWidget):
    wants_inputs = True
    wants_outputs = True
    temporary_ok = False      # True: can be opened as a temporary View on another block's output
    view_order = 100          # place in the View ▸ menu (view blocks without a registered widget)
    shows_plot = False        # True: the window draws the data (the block gets a small chart mark on the canvas)
    accepts_lazy = False      # True: gets signals still in their file as they are (it reads only what it shows)

    def __init__(self, node, controller, parent=None, source: tuple | None = None):
        super().__init__(parent, Qt.Window)
        self.setAttribute(Qt.WA_DeleteOnClose, True)
        self.node = node
        self.controller = controller
        self.view_source = source  # (block, output port) of a temporary View, else None
        self._sub = None
        self._last = None
        self._closed = False
        self.deliveries = 0       # values received from the live controller (tests / status)

        self._status = QLabel("waiting for data…")
        self._status.setStyleSheet("color:#607d8b;")
        self._refresh = QPushButton("Refresh")
        self._refresh.clicked.connect(self.refresh)
        self._refresh.setVisible(False)
        self.link_box = QCheckBox("Link channel")
        self.link_box.setChecked(True)
        self.link_box.setToolTip("Follow / broadcast the selected channel with other linked windows")
        self.time_box = QCheckBox("Link time")
        self.time_box.setChecked(False)
        self.time_box.setVisible(False)            # shown once the window has a plot over time
        self.time_box.setToolTip("Show the same time range as the other windows where this is ticked\n"
                                 "(time in the recording; epoch windows: time from the event onset)")
        self.time_box.toggled.connect(self._time_toggled)
        self._time_applying = False
        self._time_sent = None                     # (kind, start, end) last sent or followed
        self.export_button = QToolButton()
        self.export_button.setText("Export figure…")
        self.export_button.setIcon(icons.export_figure())
        self.export_button.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
        self.export_button.setAutoRaise(True)
        self.export_button.setToolTip("Save a graph of this window to the project's figures folder (as shown, or with the Pro editor)")
        self.export_button.clicked.connect(lambda: self.export_figure())
        head = QHBoxLayout()
        head.setContentsMargins(6, 6, 6, 2)
        head.addWidget(self._status, 1)
        head.addWidget(self.link_box)
        head.addWidget(self.time_box)
        self.default_button = None                 # keep / load the block's default settings
        if source is None and block_defaults.has_settings(node.params):
            self.default_button = DefaultButton(node.processor, self.typed_params, self._take_params, self.status)
            head.addWidget(self.default_button)
        head.addWidget(self.export_button)
        head.addWidget(self._refresh)

        # a thin bar while this window's values are being computed (Live mode, Refresh): moving, or filling up
        # when the block being computed reports its progress
        self.busy_bar = QProgressBar()
        self.busy_bar.setRange(0, 0)
        self.busy_bar.setTextVisible(False)
        self.busy_bar.setFixedHeight(4)
        self.busy_bar.setStyleSheet("QProgressBar { border: none; background: #eceff1; }"
                                    "QProgressBar::chunk { background: #1e88e5; }")
        self.busy_bar.setVisible(False)
        if hasattr(controller, "subBusy"):
            controller.subBusy.connect(self._sub_busy)
        if hasattr(controller, "subProgress"):
            controller.subProgress.connect(self._sub_progress)

        self.body = QWidget()
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addLayout(head)
        lay.addWidget(self.busy_bar)
        lay.addWidget(self.body, 1)

        self.setWindowTitle(self.window_title())
        self.resize(1100, 720)
        self.build(self.body)
        hook_plot_menus(self)
        channel_bus.channelSelected.connect(self._channel_from_bus)
        time_bus.rangeChanged.connect(self._time_from_bus)
        self._update_time_box()
        self._subscribe()

    def _subscribe(self):
        if self.view_source is not None:   # temporary View: the source block's outputs become our input
            self._sub = self.controller.subscribe(self.view_source[0], self._got_source, self._err, self._stale,
                                                  inputs=False, outputs=True, keep_lazy=self.accepts_lazy)
        else:
            self._sub = self.controller.subscribe(self.node, self._got, self._err, self._stale,
                                                  inputs=self.wants_inputs, outputs=self.wants_outputs,
                                                  keep_lazy=self.accepts_lazy)
        if self._last is None:
            self.busy_bar.setVisible(True)   # the first computation was requested while subscribing

    def resubscribe(self) -> bool:
        """Follow the block again after its subscription was dropped (e.g. undo of a delete)."""
        if self._closed:
            return False
        session = getattr(self.controller, "session", None)
        if self._sub is not None and session is not None and self._sub.id in session.subs:
            return False
        self.status("computing…")
        self._subscribe()
        return True

    @property
    def is_temporary(self) -> bool:
        return self.view_source is not None

    @property
    def followed_node(self):
        """The block whose values this window shows (undo revives the window when it comes back)."""
        return self.view_source[0] if self.view_source is not None else self.node

    def window_title(self) -> str:
        if self.view_source is None:
            return self.node.title
        src, port = self.view_source
        multi = src.graph is not None and len(src.outputs()) > 1
        return f"{src.title}{f' [{port}]' if multi else ''} — {self.node.title}"

    # to override ----------------------------------------------------------------
    def build(self, body: QWidget):
        pass

    def on_data(self, result: dict):
        pass

    def on_channel(self, channel_id):
        pass

    def typed_params(self):
        """The parameters as the window shows them. Override when something typed or chosen in the window is not in
        self.params yet (write it first, or return parameters that have it)."""
        return self.params

    def show_params(self):
        """The parameters were changed from outside the window's own controls (a default was loaded): show them.
        Override when the controls do not follow in on_data(), or to follow before there is any data."""
        if self._last is not None:
            try:
                self.on_data(self._last)
            except NothingToShow as e:
                self.status(str(e))

    # helpers ------------------------------------------------------------------
    @property
    def params(self):
        return self.node.params

    def set_params(self, **changes):
        """Change some parameters of the block (GUI thread). No-op if nothing changes."""
        new = dataclasses.replace(self.node.params, **changes)
        if new != self.node.params:
            self.node.set_params(new)

    def _take_params(self, params):
        if params != self.node.params:
            self.node.set_params(params)
        self.show_params()

    def select_channel(self, channel_id):
        if self.link_box.isChecked():
            channel_bus.channelSelected.emit(channel_id, self)

    def status(self, text: str, error: bool = False):
        self._status.setText(text)
        self._status.setStyleSheet(f"color:{'#e53935' if error else '#607d8b'};")

    def refresh(self):
        self._refresh.setVisible(False)
        self.status("computing…")
        self.controller.request([self._sub], now=True)

    @property
    def last_result(self):
        return self._last

    def export_figure(self, preselect=None):
        """Ask which graph to save and its name, then save it (or open the Pro editor)."""
        hook_plot_menus(self)
        return export_figure_dialog(self, preselect)

    # plumbing -------------------------------------------------------------------
    def _got(self, result: dict):
        self._last = result
        self.deliveries += 1
        self._refresh.setVisible(False)
        self.status("up to date")
        self.setWindowTitle(self.window_title())
        self._time_applying = True   # a redraw (e.g. back to the whole recording) is not sent to linked windows
        try:
            self.on_data(result)
        except NothingToShow as e:   # the data is fine, this window just has nothing to draw from it
            self.status(str(e))
        except Exception as e:  # a drawing bug must not kill the app
            self.status(f"display error: {type(e).__name__}: {e}", error=True)
        finally:
            self._time_applying = False
        hook_plot_menus(self)  # plots created while drawing get the same right-click export
        self._update_time_box()
        if self.time_box.isChecked() and self._time_sent is not None:
            try:
                self.show_time_range(*self._time_sent)   # linked: stay on the shared time range
            except Exception:
                pass

    def _got_source(self, result: dict):
        """Temporary View: hand the followed output to on_data() as the "in" input."""
        src, port = self.view_source
        outputs = result.get("outputs") or {}
        if port not in outputs:
            self._last = result
            self.status(f"'{src.title}' did not produce output '{port}'", error=True)
            return
        self._got({"inputs": {"in": outputs[port]}, "outputs": {}, "fingerprint": result.get("fingerprint")})

    def _sub_busy(self, sub_id: int, busy: bool):
        if self._sub is not None and sub_id == self._sub.id and not self._closed:
            self.busy_bar.setVisible(busy)
            self.busy_bar.setRange(0, 0)   # moving until a block reports its progress
            if busy:
                self.status("computing…")

    def _sub_progress(self, sub_id: int, title: str, frac: float):
        """The block `title` this window waits for is `frac` done."""
        if self._sub is not None and sub_id == self._sub.id and not self._closed and self.busy_bar.isVisible():
            self.busy_bar.setRange(0, 100)
            self.busy_bar.setValue(round(frac * 100))
            self.status(f"computing {title}… {round(frac * 100)}%")

    def _err(self, message: str):
        self.status(message, error=True)
        self._refresh.setVisible(True)

    def _stale(self):
        self.status("out of date — pipeline changed (Live mode is off)")
        self._refresh.setVisible(True)

    def _channel_from_bus(self, channel_id, sender):
        if sender is not self and self.link_box.isChecked():
            try:
                self.on_channel(channel_id)
            except Exception:
                pass

    # time link ----------------------------------------------------------------------
    def _update_time_box(self):
        self.time_box.setVisible(bool(time_plots(self)))

    def showEvent(self, e):
        super().showEvent(e)
        self._update_time_box()

    def show_time_range(self, kind: str, t0: float, t1: float):
        """Show t0…t1 (s) on every plot of this window marked with `kind` (without sending it on)."""
        self._time_sent = (kind, t0, t1)
        self._time_applying = True
        try:
            for item in time_plots(self):
                if item._nims_time[0] == kind:
                    show_time_range(item, t0, t1)
        finally:
            self._time_applying = False

    def _time_from_plot(self, kind: str, t0: float, t1: float):
        if self._time_applying or self._closed or not self.time_box.isChecked():
            return
        last = self._time_sent
        if last is not None and last[0] == kind and abs(last[1] - t0) <= 1e-9 and abs(last[2] - t1) <= 1e-9:
            return                                  # the same range again (plots linked inside this window)
        self._time_sent = (kind, t0, t1)
        time_bus.rangeChanged.emit(kind, t0, t1, self)

    def _time_from_bus(self, kind: str, t0: float, t1: float, sender):
        if sender is not self and not self._closed and self.time_box.isChecked():
            try:
                self.show_time_range(kind, t0, t1)
            except Exception:
                pass

    def _linked_range(self, kind: str):
        """The time range another open window with "Link time" ticked shows on a plot of `kind`, else None."""
        for w in QApplication.topLevelWidgets():
            if w is self or not isinstance(w, ViewerWindow) or w._closed or not w.time_box.isChecked():
                continue
            for item in time_plots(w):
                if item._nims_time[0] == kind:
                    return plot_time_range(item)
        return None

    def _time_toggled(self, on: bool):
        """Ticked: take the range the linked windows show; with none yet, the others take this window's."""
        if not on:
            return
        for item in time_plots(self):
            kind = item._nims_time[0]
            other = self._linked_range(kind)
            if other is not None:
                self.show_time_range(kind, *other)
            else:
                self._time_from_plot(kind, *plot_time_range(item))

    def closeEvent(self, e):
        self._closed = True
        if self._sub is not None:
            self.controller.unsubscribe(self._sub)
            self._sub = None
        for sig, slot in ((channel_bus.channelSelected, self._channel_from_bus),
                          (time_bus.rangeChanged, self._time_from_bus),
                          (getattr(self.controller, "subBusy", None), self._sub_busy),
                          (getattr(self.controller, "subProgress", None), self._sub_progress)):
            try:
                if sig is not None:
                    sig.disconnect(slot)
            except (RuntimeError, TypeError):
                pass
        super().closeEvent(e)
