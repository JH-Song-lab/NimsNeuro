"""Live scope window: shows one output of any block with a registered scope, and follows it.

The window subscribes to the block through the live controller (like a viewer window), so it
refreshes whenever something upstream changes (Live mode) and several scopes can be open at once.
New data is pushed into the scope with `scope.update_data(data)` when the scope supports it (keeps the
selected channel, zoom, …); otherwise the scope widget is rebuilt.
"""
from __future__ import annotations

from PySide6.QtWidgets import QLabel, QVBoxLayout, QWidget

from ..viewers.base import ViewerWindow
from .registry import ScopeSpec


class ScopeWindow(ViewerWindow):
    wants_inputs = False
    wants_outputs = True

    def __init__(self, node, controller, spec: ScopeSpec, port: str = "out", parent=None):
        self.spec = spec
        self.port = port
        self.scope: QWidget | None = None
        self.updates = 0          # number of data deliveries shown (tests / status)
        self.rebuilds = 0
        super().__init__(node, controller, parent)
        self.resize(1100, 700)
        self._set_title()

    # ViewerWindow hooks -----------------------------------------------------------
    def build(self, body: QWidget):
        self.link_box.setVisible(False)
        self._lay = QVBoxLayout(body)
        self._lay.setContentsMargins(0, 0, 0, 0)
        self._placeholder = QLabel("computing…")
        self._placeholder.setStyleSheet("color:#90a4ae; padding:20px;")
        self._lay.addWidget(self._placeholder)

    def on_data(self, result: dict):
        self._set_title()
        outputs = result.get("outputs") or {}
        if self.port not in outputs:
            self.status(f"'{self.node.title}' did not produce output '{self.port}'", error=True)
            return
        data = outputs[self.port]
        if not isinstance(data, self.spec.data_type):
            self.status(f"{self.spec.name} cannot show {type(data).__name__}", error=True)
            return
        if self.scope is not None and hasattr(self.scope, "update_data"):
            try:
                self.scope.update_data(data)
                self.updates += 1
                return
            except Exception as e:  # fall back to rebuilding the scope
                self.status(f"rebuilt view ({type(e).__name__}: {e})")
        self._rebuild(data)
        self.updates += 1

    # helpers ----------------------------------------------------------------------
    def _rebuild(self, data):
        w = self.spec.factory(data, self.windowTitle(), self.body)
        if self.scope is not None:
            self._lay.removeWidget(self.scope)
            self.scope.setParent(None)
            self.scope.deleteLater()
        elif self._placeholder is not None:
            self._placeholder.setParent(None)
            self._placeholder.deleteLater()
            self._placeholder = None
        self.scope = w
        if w is not None:
            self._lay.addWidget(w)
        self.rebuilds += 1

    def _set_title(self):
        multi = len(self.node.outputs()) > 1 if self.node.graph is not None else False
        port = f" [{self.port}]" if multi else ""
        self.setWindowTitle(f"{self.node.title}{port} — {self.spec.name}")
