"""Visualize section: viewer windows of viewer blocks, and live scopes on any block output.

A scope window subscribes to the block through the live controller: it shows the block's current
output and refreshes whenever something upstream changes (Live mode), so any number of scopes can
be open at once — on data blocks, processors, RAM / Save blocks or groups.
"""
from __future__ import annotations

from PySide6.QtWidgets import QMenu, QMessageBox

from nims.data import DataObject
from nims.graph import model as M

from .. import icons
from ..scopes import scopes_for
from .common import APP_NAME


def _type_label(t: type) -> str:
    return getattr(t, "label", None) or t.__name__


class VisualizeActions:
    def open_probe_editor(self):
        """Probe layout editor; with a loaded data block selected, its channels are listed."""
        from ..probes import open_probe_editor
        node = self._single_selected()
        data = getattr(node, "data", None) if node is not None else None
        channels = list(getattr(data, "channels", []) or []) or None
        self._probe_editor = open_probe_editor(None, channels, self)

    def open_viewer(self, node: M.ProcessorNode):
        """Open (or raise) the live window of a viewer block."""
        from ..viewers import window_for
        open_windows = getattr(self, "_viewer_windows", {})
        self._viewer_windows = open_windows
        w = open_windows.get(node.id)
        if w is not None:
            try:
                w.show()
                w.raise_()
                w.activateWindow()
                return w
            except RuntimeError:  # already deleted
                pass
        cls = window_for(node.spec)
        if cls is None:
            QMessageBox.information(self, APP_NAME, f"No window registered for viewer '{node.spec.window}'.")
            return None
        w = cls(node, self.live, self)
        w.destroyed.connect(lambda *_, nid=node.id: open_windows.pop(nid, None))
        open_windows[node.id] = w
        w.show()
        return w

    def _block_data(self, node: M.Node):
        """Data held by a data/result block (None when it is not in memory)."""
        if isinstance(node, M.DataNode):
            return node.data
        if isinstance(node, M.SinkNode):
            return node.result
        return None

    # scope targets ------------------------------------------------------------------
    def scope_targets(self, node: M.Node) -> list[tuple[str, type, list]]:
        """[(output port, data type, scope specs)] for every output of a block."""
        if node is None or isinstance(node, (M.GroupInputNode, M.GroupOutputNode)):
            return []
        held = self._block_data(node)
        out = []
        for port, t in node.outputs().items():
            if (t is None or t is DataObject or not scopes_for(t)) and held is not None and port == "out":
                t = type(held)  # static type unknown: use the value the block holds
            out.append((port, t, scopes_for(t) if t is not None else []))
        return out

    def _fill_scope_menu(self):
        self.scope_menu.clear()
        node = self._single_selected()
        if node is None:
            self.scope_menu.addAction("Select one block first").setEnabled(False)
        else:
            self._scope_menu(self.scope_menu, node, nested=False)

    def _scope_menu(self, menu: QMenu, node: M.Node, nested: bool = True):
        targets = self.scope_targets(node)
        if not targets:
            return
        if not any(specs for _, _, specs in targets):
            kinds = ", ".join(sorted({_type_label(t) for _, t, _ in targets if t is not None})) or "?"
            menu.addAction(f"Scope (no scope for {kinds})").setEnabled(False)
            return
        target = menu.addMenu(icons.scope(), "Scope") if nested else menu
        if len(targets) == 1:
            port, _, specs = targets[0]
            for s in specs:
                target.addAction(s.name, lambda _=False, s=s, p=port: self.open_scope(node, s, p))
            return
        for port, t, specs in targets:  # one sub-menu per output port
            sub = target.addMenu(f"{port}  ({_type_label(t) if t else '?'})")
            if not specs:
                sub.addAction("(no scope for this type)").setEnabled(False)
            for s in specs:
                sub.addAction(s.name, lambda _=False, s=s, p=port: self.open_scope(node, s, p))

    # open ---------------------------------------------------------------------------
    def open_scope(self, node: M.Node, spec, port: str = "out"):
        """Open a live scope window on one output of a block (several may be open at once)."""
        from ..scopes.scope_window import ScopeWindow
        try:
            w = ScopeWindow(node, self.live, spec, port, self)
        except Exception as e:
            QMessageBox.warning(self, APP_NAME, f"Could not open {spec.name}:\n{type(e).__name__}: {e}")
            return None
        windows = getattr(self, "_scope_windows", None)
        if windows is None:
            windows = self._scope_windows = []
        windows.append(w)
        w.destroyed.connect(lambda *_, w=w: windows.remove(w) if w in windows else None)
        w.show()
        return w

    def scope_windows(self) -> list:
        return list(getattr(self, "_scope_windows", []))
