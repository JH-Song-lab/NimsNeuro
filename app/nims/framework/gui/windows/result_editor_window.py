"""Base of editor windows that need the block's inputs *and* its result (Statistics forms, Expression,
Python block).

A plain ViewerWindow gets inputs and outputs in one delivery, so a block that cannot compute yet (no
column chosen, a typo in a formula) would leave its editor without the inputs it needs to be fixed.
This window subscribes twice: once for the inputs (always delivered while upstream works) and once for
the outputs (result or error message).

    class MyWindow(ResultEditorWindow):
        def build(self, body): ...
        def on_inputs(self, inputs: dict): ...        # {port: value} of connected inputs
        def on_outputs(self, outputs: dict): ...      # {port: value} — the block computed fine
        def on_error(self, message: str): ...         # the block (or something upstream) failed
"""
from __future__ import annotations

from nims.framework.gui.windows.base import ViewerWindow


class ResultEditorWindow(ViewerWindow):
    wants_inputs = True
    wants_outputs = False

    def __init__(self, node, controller, parent=None):
        self._out_sub = None
        self.last_outputs: dict | None = None
        self.last_error = ""
        super().__init__(node, controller, parent)
        self.link_box.setVisible(False)
        self._out_sub = controller.subscribe(node, self._got_outputs, self._out_error, self._stale,
                                             inputs=False, outputs=True)

    # to override ------------------------------------------------------------------
    def on_inputs(self, inputs: dict):
        pass

    def on_outputs(self, outputs: dict):
        pass

    def on_error(self, message: str):
        pass

    # plumbing -----------------------------------------------------------------------
    def on_data(self, result: dict):
        self.on_inputs(result.get("inputs") or {})

    def refresh(self):
        super().refresh()
        if self._out_sub is not None:
            self.controller.request([self._out_sub], now=True)

    def resubscribe(self) -> bool:
        """Follow the block again after undo of a delete: both subscriptions come back."""
        if not super().resubscribe():
            return False
        session = getattr(self.controller, "session", None)
        if self._out_sub is None or session is None or self._out_sub.id not in session.subs:
            self._out_sub = self.controller.subscribe(self.node, self._got_outputs, self._out_error, self._stale,
                                                      inputs=False, outputs=True)
        return True

    def _got_outputs(self, result: dict):
        self.last_outputs = result.get("outputs") or {}
        self.last_error = ""
        self.status("up to date")
        try:
            self.on_outputs(self.last_outputs)
        except Exception as e:  # a display bug must not kill the app
            self.status(f"display error: {type(e).__name__}: {e}", error=True)

    def _out_error(self, message: str):
        self.last_outputs = None
        self.last_error = message
        self.status(message, error=True)
        try:
            self.on_error(message)
        except Exception:
            pass

    def closeEvent(self, e):
        if self._out_sub is not None:
            self.controller.unsubscribe(self._out_sub)
            self._out_sub = None
        super().closeEvent(e)
