"""Right-click menus on the canvas, blocks and links, and the drop-a-link-on-empty menu."""
from __future__ import annotations

from PySide6.QtCore import QPointF
from PySide6.QtWidgets import QMenu

from nims.data import DataObject
from nims.core.registry import types_compatible
from nims.graph import grouping
from nims.graph import model as M

from .. import icons


class ContextMenus:
    def on_link_dropped_on_empty(self, node: M.Node, port: str, is_output: bool, pos: QPointF):
        """Dragging a link into empty space offers the blocks that can take it."""
        if not is_output:
            return
        t = node.outputs().get(port) or DataObject
        menu = QMenu(self)
        procs = self._processor_menu(lambda name: self.add_processor(name, pos, node, port),
                                     accept=lambda s: any(types_compatible(t, it) for it in s.inputs.values()),
                                     parent=menu)
        procs.setTitle("Processor")
        menu.addMenu(procs)
        menu.addAction(icons.ram(), "RAM", lambda: self.add_sink(M.SinkNode.RAM, pos, node, port))
        menu.addAction(icons.save_block(), "Save…", lambda: self.add_sink(M.SinkNode.SAVE, pos, node, port))
        if len(self.stack) > 1:
            menu.addAction("Group output", lambda: self._add_group_port(M.GroupOutputNode, pos, node, port))
        menu.exec(self.view.mapToGlobal(self.view.mapFromScene(pos)))

    def on_context_menu(self, item, scene_pos: QPointF, screen_pos):
        menu = QMenu(self)
        if item is None:
            self._empty_menu(menu, scene_pos)
        elif hasattr(item, "link"):
            menu.addAction("Delete link", self.delete_selected)
        else:
            sel = self.scene.selected_nodes()
            if len(sel) > 1:
                self._multi_menu(menu, sel)
            else:
                self._node_menu(menu, item.node)
        if not menu.isEmpty():
            menu.exec(screen_pos)

    def _empty_menu(self, menu: QMenu, pos: QPointF):
        menu.addAction(icons.load_data(), "Load data…", lambda: self.load_data_dialog(pos))
        procs = self._processor_menu(lambda name: self.add_processor(name, pos), parent=menu)
        procs.setTitle("Processor")
        procs.setIcon(icons.processor())
        menu.addMenu(procs)
        menu.addAction(icons.ram(), "RAM block", lambda: self.add_sink(M.SinkNode.RAM, pos))
        menu.addAction(icons.save_block(), "Save block…", lambda: self.add_sink(M.SinkNode.SAVE, pos))
        menu.addAction(icons.template_load(), "Pipeline template…", lambda: self.load_template_dialog(pos))
        if len(self.stack) > 1:
            menu.addSeparator()
            menu.addAction("Group input", lambda: self._add_group_port(M.GroupInputNode, pos))
            menu.addAction("Group output", lambda: self._add_group_port(M.GroupOutputNode, pos))
            menu.addAction(icons.up(), "Leave group", self.exit_group)
        menu.addSeparator()
        menu.addAction(icons.fit(), "Fit view", self.view.fit_all)

    def _multi_menu(self, menu: QMenu, sel: list[M.Node]):
        menu.addAction(icons.group(), "Group", self.group_selected)
        if any(isinstance(n, (M.SinkNode, M.GroupNode)) for n in sel):
            menu.addAction(icons.run_selected(), "Run selected", self.run_selected)
        menu.addAction("Duplicate", self.duplicate_selected)
        menu.addSeparator()
        menu.addAction("Delete", self.delete_selected)

    def _add_after_menu(self, menu: QMenu, node: M.Node):
        outs = node.outputs()
        if not outs:
            return
        port = next(iter(outs))
        t = outs[port]
        procs = self._processor_menu(lambda name: self.add_processor(name, None, node, port),
                                     accept=lambda s: any(types_compatible(t, it) for it in s.inputs.values()),
                                     parent=menu)
        procs.setTitle("Add processor →")
        procs.setIcon(icons.processor())
        menu.addMenu(procs)
        menu.addAction(icons.ram(), "Add RAM →", lambda: self.add_sink(M.SinkNode.RAM, None, node, port))
        menu.addAction(icons.save_block(), "Add Save →", lambda: self.add_sink(M.SinkNode.SAVE, None, node, port))

    def _node_menu(self, menu: QMenu, node: M.Node):
        if isinstance(node, M.DataNode):
            menu.addAction("Details…", lambda: self.show_data_details(node))
            if node.data is None:
                menu.addAction("Load", lambda: self.run_targets([node], "loading"))
            else:
                menu.addAction("Unload from memory", node.unload)
            menu.addAction("Locate file…", lambda: self.relink(node))
            menu.addSeparator()
            menu.addAction(icons.processor(), "Add Select → (channels / time)",
                           lambda: self.add_processor("Select", None, node, "out"))
            self._add_after_menu(menu, node)
            self._scope_menu(menu, node, node.data)
        elif isinstance(node, M.ProcessorNode):
            menu.addAction("Parameters…", lambda: self.edit_params(node))
            menu.addSeparator()
            self._add_after_menu(menu, node)
        elif isinstance(node, M.SinkNode):
            menu.addAction(icons.run_selected(), "Run this output", lambda: self.run_targets([node]))
            menu.addAction("Details…", lambda: self.show_sink_details(node))
            menu.addAction("Output settings…", lambda: self.sink_settings(node))
            if node.result is not None:
                menu.addAction("Clear from memory", node.clear)
            menu.addSeparator()
            self._add_after_menu(menu, node)
            self._scope_menu(menu, node, self._block_data(node))
        elif isinstance(node, M.GroupNode):
            menu.addAction("Open group", lambda: self.enter_group(node))
            menu.addAction(icons.run_selected(), "Run group", lambda: self.run_targets([node]))
            menu.addAction(icons.template_save(), "Save as pipeline template…", lambda: self._save_template(node))
            menu.addAction(icons.ungroup(), "Ungroup", lambda: grouping.ungroup(self.graph, node))
            menu.addSeparator()
            self._add_after_menu(menu, node)
        menu.addSeparator()
        menu.addAction("Rename…", lambda: self.rename(node))
        if not isinstance(node, (M.GroupInputNode, M.GroupOutputNode)):
            menu.addAction("Duplicate", self.duplicate_selected)
        menu.addAction("Delete", self.delete_selected)
