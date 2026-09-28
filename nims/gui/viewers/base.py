"""Base class for live viewer windows bound to one block.

Subclass contract
-----------------
    @register_window("Spike Viewer")          # same name as the @viewer block (spec.window)
    class SpikeViewerWindow(ViewerWindow):
        wants_inputs = True                   # receive the block's input values
        wants_outputs = True                  # receive the block's output values
        def build(self, body: QWidget): ...   # create widgets inside `body` (called once)
        def on_data(self, result: dict): ...  # {"inputs": {port: value}, "outputs": {port: value}}
        def on_channel(self, channel_id): ... # optional: another linked window selected a channel

Helpers
    self.node / self.params                   # the block and its current params
    self.set_params(threshold=-60)            # edit params (e.g. after dragging a threshold line);
                                              # triggers recompute of everything downstream (Live mode)
    self.select_channel(ch)                   # broadcast to linked windows
    self.status(text)                         # small status text in the header

Windows never compute pipeline values themselves: values arrive in on_data() from the live
controller (worker thread + cache). Heavy per-view work (e.g. drawing) stays in the window.
"""
from __future__ import annotations

import dataclasses

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QCheckBox, QHBoxLayout, QLabel, QPushButton, QVBoxLayout, QWidget

from .channel_link import channel_bus


class ViewerWindow(QWidget):
    wants_inputs = True
    wants_outputs = True

    def __init__(self, node, controller, parent=None):
        super().__init__(parent, Qt.Window)
        self.setAttribute(Qt.WA_DeleteOnClose, True)
        self.node = node
        self.controller = controller
        self._sub = None
        self._last = None

        self._status = QLabel("waiting for data…")
        self._status.setStyleSheet("color:#607d8b;")
        self._refresh = QPushButton("Refresh")
        self._refresh.clicked.connect(self.refresh)
        self._refresh.setVisible(False)
        self.link_box = QCheckBox("Link channel")
        self.link_box.setChecked(True)
        self.link_box.setToolTip("Follow / broadcast the selected channel with other linked windows")
        head = QHBoxLayout()
        head.setContentsMargins(6, 4, 6, 0)
        head.addWidget(self._status, 1)
        head.addWidget(self.link_box)
        head.addWidget(self._refresh)

        self.body = QWidget()
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addLayout(head)
        lay.addWidget(self.body, 1)

        self.setWindowTitle(node.title)
        self.resize(1100, 720)
        self.build(self.body)
        channel_bus.channelSelected.connect(self._channel_from_bus)
        self._sub = controller.subscribe(node, self._got, self._err, self._stale,
                                         inputs=self.wants_inputs, outputs=self.wants_outputs)

    # to override ----------------------------------------------------------------
    def build(self, body: QWidget):
        pass

    def on_data(self, result: dict):
        pass

    def on_channel(self, channel_id):
        pass

    # helpers ------------------------------------------------------------------
    @property
    def params(self):
        return self.node.params

    def set_params(self, **changes):
        """Change some parameters of the block (GUI thread). No-op if nothing changes."""
        new = dataclasses.replace(self.node.params, **changes)
        if new != self.node.params:
            self.node.set_params(new)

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

    # plumbing -------------------------------------------------------------------
    def _got(self, result: dict):
        self._last = result
        self._refresh.setVisible(False)
        self.status("up to date")
        self.setWindowTitle(self.node.title)
        try:
            self.on_data(result)
        except Exception as e:  # a drawing bug must not kill the app
            self.status(f"display error: {type(e).__name__}: {e}", error=True)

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

    def closeEvent(self, e):
        if self._sub is not None:
            self.controller.unsubscribe(self._sub)
            self._sub = None
        try:
            channel_bus.channelSelected.disconnect(self._channel_from_bus)
        except (RuntimeError, TypeError):
            pass
        super().closeEvent(e)
