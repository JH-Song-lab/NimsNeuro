"""Window of a view block: hosts the block's view widget (registry.py) and keeps it up to date.

On the canvas the window shows the block's "in" input. As a temporary View (right-click a block →
View ▸) the same window shows one output of that block instead (ViewerWindow `source`); nothing is
added to the canvas or saved then. Either way it follows the data live: new data goes into the widget
with `update_data(data)` when the widget has it (selected channel, zoom, ... are kept); otherwise the
widget is rebuilt. View blocks only show data, so there is nothing to edit here.
"""
from __future__ import annotations

from PySide6.QtWidgets import QLabel, QVBoxLayout, QWidget

from nims.framework.core.view_blocks import VIEW_INPUT, view_input_type

from nims.framework.gui.windows.base import NothingToShow, ViewerWindow
from .registry import VIEWS


def _type_label(t: type) -> str:
    return getattr(t, "label", None) or t.__name__


class ViewBlockWindow(ViewerWindow):
    wants_inputs = True
    wants_outputs = False   # the output is the input itself
    temporary_ok = True     # can follow another block's output (View ▸)

    def build(self, body: QWidget):
        self.widget: QWidget | None = None
        self.data = None
        self.updates = 0          # data deliveries shown (tests / status)
        self.rebuilds = 0
        self.link_box.setVisible(False)
        self._lay = QVBoxLayout(body)
        self._lay.setContentsMargins(0, 0, 0, 0)
        self._placeholder = QLabel("waiting for data…")
        self._placeholder.setStyleSheet("color:#90a4ae; padding:20px;")
        self._lay.addWidget(self._placeholder)

    @property
    def view_name(self) -> str:
        return self.node.processor

    def on_data(self, result: dict):
        data = (result.get("inputs") or {}).get(VIEW_INPUT)
        wanted = view_input_type(self.node.spec)
        if data is None:
            what = _type_label(wanted) if wanted else "data"
            self.status(f"connect {what} to the '{VIEW_INPUT}' port", error=True)
            return
        if wanted is not None and not isinstance(data, wanted):
            self.status(f"{self.view_name} cannot show {_type_label(type(data))}", error=True)
            return
        self.data = data
        try:
            if self.widget is not None and hasattr(self.widget, "update_data"):
                try:
                    self.widget.update_data(data)
                    self.updates += 1
                    return
                except NothingToShow:
                    raise
                except Exception as e:  # fall back to rebuilding the widget
                    self.status(f"rebuilt view ({type(e).__name__}: {e})")
            self._rebuild(data)
        except NothingToShow as e:     # nothing this view can draw from the data: say why in place of the view
            self._note(str(e))
        self.updates += 1

    def _note(self, text: str):
        """Show `text` instead of the view widget."""
        if self.widget is not None:
            self._lay.removeWidget(self.widget)
            self.widget.setParent(None)
            self.widget.deleteLater()
            self.widget = None
        if self._placeholder is None:
            self._placeholder = QLabel()
            self._placeholder.setStyleSheet("color:#90a4ae; padding:20px;")
            self._placeholder.setWordWrap(True)
            self._lay.addWidget(self._placeholder)
        self._placeholder.setText(text)
        self.status(text)

    def _rebuild(self, data):
        w = VIEWS[self.view_name].factory(data, self.windowTitle(), self.body)
        if self.widget is not None:
            self._lay.removeWidget(self.widget)
            self.widget.setParent(None)
            self.widget.deleteLater()
        elif self._placeholder is not None:
            self._placeholder.setParent(None)
            self._placeholder.deleteLater()
            self._placeholder = None
        self.widget = w
        if w is not None:
            self._lay.addWidget(w)
        self.rebuilds += 1
