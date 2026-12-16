"""Visualize section: windows of blocks, and temporary views on any block output.

  open_viewer(block)        the window of a block that has one (view blocks, Spike Detection, editors …)
  View ▸ (right-click a block, or the toolbar's View button for the selected block)
                            the view blocks (Viewer palette) whose input accepts that block's output:
                            picking one opens its window on the output WITHOUT adding a block. The
                            window follows the data live like a placed view block, is not saved with
                            the workspace, and only shows data (editing needs a block on the canvas).
  Channel map               the channel map editor.

A temporary view subscribes to the block through the live controller (ViewerWindow `source`), so it
refreshes whenever something upstream changes (Live mode); any number can be open at once — on data
blocks, processors, RAM / Save blocks, groups or For-each frames.
"""
from __future__ import annotations

from PySide6.QtWidgets import QMenu, QMessageBox

from nims.framework.core.registry import PROCESSORS
from nims.framework.datatype import DataObject
from nims.framework.graph import model as M

from .. import icons
from ..views import views_for
from .common import APP_NAME


def _type_label(t: type) -> str:
    return getattr(t, "label", None) or t.__name__


class VisualizeActions:
    def open_channel_map_editor(self):
        """Channel map editor; with a loaded data block selected, its channels are listed."""
        from ..channel_maps import open_channel_map_editor
        node = self._single_selected()
        data = getattr(node, "data", None) if node is not None else None
        channels = list(getattr(data, "channels", []) or []) or None
        names = list(getattr(data, "channel_names", []) or []) or None
        self._channel_map_editor = open_channel_map_editor(None, channels, self, names=names)

    def open_viewer(self, node: M.ProcessorNode):
        """Open (or raise) the window of a block placed on the canvas."""
        from nims.framework.gui.windows import window_for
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
            QMessageBox.information(self, APP_NAME, f"No window registered for '{node.spec.window}'.")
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

    # View ▸ targets ---------------------------------------------------------------------
    def view_targets(self, node: M.Node) -> list[tuple[str, type, list]]:
        """[(output port, data type, view block specs)] for every output of a block."""
        if node is None or isinstance(node, (M.GroupInputNode, M.GroupOutputNode)):
            return []
        held = self._block_data(node)
        out = []
        for port, t in node.outputs().items():
            if (t is None or t is DataObject or not views_for(t)) and held is not None and port == "out":
                t = type(held)  # static type unknown: use the value the block holds
            out.append((port, t, views_for(t) if t is not None else []))
        return out

    def _fill_view_menu(self):
        """Toolbar View ▾: the View ▸ entries of the selected block."""
        self.view_on_menu.clear()
        node = self._single_selected()
        if node is None:
            self.view_on_menu.addAction("Select one block first").setEnabled(False)
            return
        self._view_menu(self.view_on_menu, node, nested=False)
        if self.view_on_menu.isEmpty():
            self.view_on_menu.addAction("(this block has no output to view)").setEnabled(False)

    def _view_menu(self, menu: QMenu, node: M.Node, nested: bool = True, port: str | None = None):
        """View ▸ <view block> for each output of the block (a sub-menu per port when there are several);
        `port`: only that output (right-click on a link)."""
        targets = [t for t in self.view_targets(node) if port is None or t[0] == port]
        if not targets:
            return
        if not any(specs for _, _, specs in targets):
            kinds = ", ".join(sorted({_type_label(t) for _, t, _ in targets if t is not None})) or "?"
            menu.addAction(icons.viewer(), f"View (no view for {kinds})").setEnabled(False)
            return
        target = menu.addMenu(icons.viewer(), "View") if nested else menu
        target.setToolTipsVisible(True)

        def add(sub, spec, port):
            a = sub.addAction(spec.name, lambda _=False, s=spec, p=port: self.open_view(node, s.name, p))
            a.setToolTip(f"{spec.doc}\n(opens a window on this output; no block is added)".strip())

        if len(targets) == 1:
            port, _, specs = targets[0]
            for s in specs:
                add(target, s, port)
            return
        for port, t, specs in targets:  # one sub-menu per output port
            sub = target.addMenu(f"{port}  ({_type_label(t) if t else '?'})")
            sub.setToolTipsVisible(True)
            if not specs:
                sub.addAction("(no view for this type)").setEnabled(False)
            for s in specs:
                add(sub, s, port)

    # open ---------------------------------------------------------------------------------
    def open_view(self, node: M.Node, view: str, port: str = "out"):
        """Open view block `view` as a temporary window on one output of a block (no block is added)."""
        from nims.framework.gui.windows import window_for
        spec = PROCESSORS.get(view)
        cls = window_for(spec)
        if cls is None or not getattr(cls, "temporary_ok", False):
            QMessageBox.warning(self, APP_NAME, f"'{view}' cannot be opened as a view.")
            return None
        view_node = M.ProcessorNode(spec.name)   # detached: never in a graph, never saved
        try:
            w = cls(view_node, self.live, self, source=(node, port))
        except Exception as e:
            QMessageBox.warning(self, APP_NAME, f"Could not open {view}:\n{type(e).__name__}: {e}")
            return None
        windows = getattr(self, "_temp_views", None)
        if windows is None:
            windows = self._temp_views = []
        windows.append(w)
        w.destroyed.connect(lambda *_, w=w: windows.remove(w) if w in windows else None)
        w.show()
        return w

    def view_windows(self) -> list:
        """Open temporary views (View ▸)."""
        return list(getattr(self, "_temp_views", []))
