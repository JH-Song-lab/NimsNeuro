"""Visualize section: open scopes (viewers) on a block's data."""
from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication, QMenu, QMessageBox

from nims.graph import model as M

from .. import icons
from ..scopes import scopes_for
from .common import APP_NAME


class VisualizeActions:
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
        """Data held by a data/result block; a Save block that is only on disk is read from its file."""
        if isinstance(node, M.DataNode):
            return node.data
        if isinstance(node, M.SinkNode):
            if node.result is None and node.state == M.DONE and node.has_file:
                try:
                    node.load_saved()
                except Exception as e:
                    self.log(f"could not read {node.path}: {e}")
            return node.result
        return None

    def _fill_scope_menu(self):
        self.scope_menu.clear()
        node = self._single_selected()
        data = self._block_data(node)
        if node is None:
            self.scope_menu.addAction("Select one data or result block first").setEnabled(False)
        elif data is None:
            self.scope_menu.addAction("Block holds no data yet — load or run it").setEnabled(False)
        else:
            self._scope_menu(self.scope_menu, node, data, nested=False)

    def _scope_menu(self, menu: QMenu, node: M.Node, data, nested: bool = True):
        specs = scopes_for(type(data) if data is not None else None)
        if not specs:
            if data is None:
                text = "Scope (load or run this block first)"
            else:
                text = f"Scope (no viewer registered for {type(data).__name__} yet)"
            menu.addAction(text).setEnabled(False)
            return
        target = menu.addMenu(icons.scope(), "Scope") if nested else menu
        for s in specs:
            target.addAction(s.name, lambda _=False, s=s: self._open_scope(s, node, data))

    def _open_scope(self, spec, node, data):
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            w = spec.factory(data, f"{node.title} — {spec.name}", self)
        except Exception as e:
            QMessageBox.warning(self, APP_NAME, f"Could not open {spec.name}:\n{type(e).__name__}: {e}")
            return
        finally:
            QApplication.restoreOverrideCursor()
        if w is not None:
            w.setParent(self, Qt.Window)
            w.setAttribute(Qt.WA_DeleteOnClose, True)
            w.setWindowTitle(f"{node.title} — {spec.name}")
            w.resize(1100, 700)
            w.show()
