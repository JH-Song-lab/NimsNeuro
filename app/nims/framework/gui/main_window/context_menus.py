"""Right-click menus on the canvas, blocks and links, and the drop-a-link-on-empty menu.

A block's menu ends with View ▸: the view blocks that can show its output, opened as temporary windows
(nims/framework/gui/main_window/visualize_actions.py).

Chosen blocks (one block, several, or a rectangle dragged with the right button) get Run / Stop / Clear from memory
(nims/framework/gui/main_window/run_actions.py); Clear shows how much it frees.
"""
from __future__ import annotations

from PySide6.QtCore import QPointF
from PySide6.QtWidgets import QMenu

from nims.framework.datatype import DataObject
from nims.framework.core import code_approval
from nims.framework.core.registry import readers_for, types_compatible
from nims.framework.graph import foreach, grouping, memory
from nims.framework.graph import model as M

from .. import icons


def _accepts(t: type):
    """Filter: blocks with at least one input that can take data of type t."""
    return lambda spec: any(types_compatible(t, it) for it in spec.inputs.values())


class ContextMenus:
    def on_link_dropped_on_empty(self, node: M.Node, port: str, is_output: bool, pos: QPointF):
        """Dragging a link into empty space offers the blocks that can take it."""
        if not is_output:
            return
        t = node.outputs().get(port) or DataObject
        menu = QMenu(self)
        self._block_menus(menu, lambda name: self.add_processor(name, pos, node, port), accept=_accepts(t))
        menu.addAction(icons.ram(), "RAM", lambda: self.add_sink(M.SinkNode.RAM, pos, node, port))
        menu.addAction(icons.save_block(), "Save…", lambda: self.add_sink(M.SinkNode.SAVE, pos, node, port))
        frame = node.graph.parent if node.graph is not None else None
        if isinstance(frame, M.ForEachNode):
            menu.addAction(icons.foreach(), "Loop output (leave the frame)", lambda: self._add_loop_output(node, port, pos))
        if len(self.stack) > 1:
            menu.addAction("Group output", lambda: self._add_group_port(M.GroupOutputNode, pos, node, port))
        menu.exec(self.view.mapToGlobal(self.view.mapFromScene(pos)))

    def on_context_menu(self, item, scene_pos: QPointF, screen_pos):
        menu = QMenu(self)
        if item is None:
            self._empty_menu(menu, scene_pos)
        elif hasattr(item, "link"):
            menu.addAction("Delete link", self.delete_selected)
            g = self.scene.link_graph(item.link)
            src = g.nodes.get(item.link.src) if g is not None else None
            if src is not None:   # View ▸ what flows through the link
                menu.addSeparator()
                self._view_menu(menu, src, port=item.link.src_port)
        elif hasattr(item, "note"):
            if len(self.scene.selected_nodes()) + len(self.scene.selected_notes()) > 1:
                self._multi_menu(menu, self.scene.selected_nodes())
            else:
                self._note_menu(menu, item.note)
        else:
            sel = self.scene.selected_nodes()
            if len(sel) > 1:
                self._multi_menu(menu, sel)
            else:
                self._node_menu(menu, item.node)
        if not menu.isEmpty():
            menu.exec(screen_pos)

    def on_selection_menu(self, screen_pos):
        """A rectangle dragged with the right button chose blocks: their menu at once."""
        sel = self.scene.selected_nodes()
        if not sel:
            return
        menu = QMenu(self)
        if len(sel) > 1:
            self._multi_menu(menu, sel)
        else:
            self._node_menu(menu, sel[0])
        menu.exec(screen_pos)

    def _compute_entries(self, menu: QMenu, nodes: list, run_text: str | None = "Run"):
        """Run (when given) / Stop / Clear from memory (with the size it frees) for the chosen blocks."""
        if run_text and self.runnable(nodes):
            menu.addAction(icons.run_selected(), run_text, lambda: self.run_nodes(nodes)).setEnabled(not self.busy)
        menu.addAction(icons.stop(), "Stop", lambda: self.stop_nodes(nodes)).setEnabled(self.can_stop(nodes))
        size = memory.held_bytes(self.ws.graph, nodes, self.live.cache)
        disk = sum(n.disk_bytes for n in memory.expand_groups(nodes) if isinstance(n, M.SinkNode) and n.disk_dir)
        parts = ([memory.format_bytes(size)] if size else []) + ([f"{memory.format_bytes(disk)} on disk"] if disk
                                                                 else [])
        clear = menu.addAction(icons.clear_cache(), f"Clear from memory ({' + '.join(parts)})" if parts
                               else "Clear from memory (holds nothing)", lambda: self.clear_nodes_memory(nodes))
        clear.setEnabled(bool(parts) and not self.busy)

    def _empty_menu(self, menu: QMenu, pos: QPointF):
        menu.addAction(icons.load_data(), "Load data…", lambda: self.load_data_dialog(pos))
        self._block_menus(menu, lambda name: self.add_processor(name, pos))
        menu.addAction(icons.ram(), "RAM block", lambda: self.add_sink(M.SinkNode.RAM, pos))
        menu.addAction(icons.save_block(), "Save block…", lambda: self.add_sink(M.SinkNode.SAVE, pos))
        menu.addAction(icons.template_load(), "Pipeline template…", lambda: self.load_template_dialog(pos))
        menu.addAction(icons.note(), "Add note", lambda: self.add_note(pos))
        frame = self.scene.frame_at(pos)
        if frame is None:
            menu.addAction(icons.foreach(), "For each file frame", lambda: self.add_foreach(pos))
        else:
            menu.addSeparator()
            self._frame_menu(menu, frame)
        if len(self.stack) > 1:
            menu.addSeparator()
            menu.addAction("Group input", lambda: self._add_group_port(M.GroupInputNode, pos))
            menu.addAction("Group output", lambda: self._add_group_port(M.GroupOutputNode, pos))
            menu.addAction(icons.up(), "Leave group", self.exit_group)
        menu.addSeparator()
        paste = menu.addAction(icons.paste(), "Paste here", lambda: self.paste(at=pos))
        paste.setEnabled(self._clipboard_payload() is not None)
        menu.addAction(icons.arrange(), "Tidy up all blocks", self.tidy_up)
        menu.addAction(icons.fit(), "Fit view", self.view.fit_all)
        menu.addSeparator()
        self.fill_examples_menu(menu.addMenu(icons.help_icon(), "Examples"))   # the same as Help ▸ Examples

    def _multi_menu(self, menu: QMenu, sel: list[M.Node]):
        if sel:
            menu.addAction(icons.group(), "Group", self.group_selected)
        if any(n.graph is self.graph and foreach.can_be_member(n) for n in sel):
            menu.addAction(icons.foreach(), "Wrap in For each file", self.wrap_selected_in_foreach)
        menu.addSeparator()
        self._compute_entries(menu, sel, "Run selected")
        menu.addSeparator()
        self._edit_entries(menu)
        arrange = menu.addMenu(icons.arrange(), "Arrange")
        arrange.setToolTipsVisible(True)
        self.fill_arrange_menu(arrange)
        menu.addSeparator()
        menu.addAction("Delete", self.delete_selected)

    def _edit_entries(self, menu: QMenu):
        for name in ("copy", "cut", "duplicate"):
            menu.addAction(self.clip_actions[name])

    def _chain_menu(self, menu: QMenu):
        sub = menu.addMenu("Select")
        sub.addAction("Upstream (what feeds this)", lambda: self.select_chain(up=True, down=False))
        sub.addAction("Downstream (what this feeds)", lambda: self.select_chain(up=False, down=True))
        sub.addAction("Whole chain", lambda: self.select_chain(up=True, down=True))

    def _add_after_menu(self, menu: QMenu, node: M.Node):
        outs = node.outputs()
        if not outs:
            return
        port = next(iter(outs))
        t = outs[port]
        self._block_menus(menu, lambda name: self.add_processor(name, None, node, port), accept=_accepts(t),
                          prefix="Add ", suffix=" →")
        menu.addAction(icons.ram(), "Add RAM →", lambda: self.add_sink(M.SinkNode.RAM, None, node, port))
        menu.addAction(icons.save_block(), "Add Save →", lambda: self.add_sink(M.SinkNode.SAVE, None, node, port))

    def _frame_menu(self, menu: QMenu, frame: M.ForEachNode):
        menu.addAction(icons.run_selected(), "Run for each file", lambda: self.run_frame(frame))
        menu.addAction("Choose folder…", lambda: self.choose_frame_folder(frame))
        menu.addAction("Pick files…", lambda: self.pick_frame_files(frame))
        menu.addAction("Edit file pattern…", lambda: self.edit_frame_pattern(frame))
        menu.addAction("Parameter sweep…", lambda: self.edit_frame_sweep(frame))
        menu.addAction("File status…", lambda: self.show_frame_status(frame))
        if frame.result is not None:
            menu.addAction("Clear loop results", frame.clear)

    def _add_loop_output(self, node: M.Node, port: str, pos):
        frame = node.graph.parent
        lo = M.LoopOutputNode(name=frame.free_output_name())
        self._add(lo, pos, node, port)
        if node.graph.input_link(lo, "in") is None:
            node.graph.remove_node(lo)
            self.statusBar().showMessage(M.LoopOutputNode.type_hint, 6000)

    def _node_menu(self, menu: QMenu, node: M.Node):
        if isinstance(node, M.ForEachNode):
            self._frame_menu(menu, node)
            menu.addSeparator()
            self._view_menu(menu, node)
            menu.addAction(icons.template_save(), "Save as pipeline template…", lambda: self._save_template(node))
            menu.addAction(icons.ungroup(), "Remove frame (keep the blocks)", lambda: self.remove_frame(node))
        elif isinstance(node, M.CurrentFileNode):
            menu.addAction("Details…", lambda: self.on_double_click(node))
            menu.addSeparator()
            self._add_after_menu(menu, node)
            self._view_menu(menu, node)
        elif isinstance(node, M.LoopOutputNode):
            pass
        elif isinstance(node, M.DataNode):
            menu.addAction("Details…", lambda: self.show_data_details(node))
            if node.data is None:
                menu.addAction("Load into memory", lambda: self.run_targets([node], "loading"))
            self._compute_entries(menu, [node], None)
            readers = readers_for(node.path) if node.path else []
            if len(readers) > 1:   # e.g. a CSV as a signal or as a table
                sub = menu.addMenu("Read as")
                for spec in readers:
                    act = sub.addAction(spec.description or spec.name,
                                        lambda _=False, r=spec.name: self.read_as(node, r))
                    act.setCheckable(True)
                    act.setChecked(spec.name == node.reader)
            if not node.cached_summary and node.state != M.MISSING:
                menu.addAction("Read metadata", node.probe)
            menu.addAction("Locate file…", lambda: self.relink(node))
            menu.addSeparator()
            menu.addAction(icons.data_editor(), "Add Channel editor → (choose channels)",
                           lambda: self.add_processor("Channel editor", None, node, "out"))
            menu.addAction(icons.data_editor(), "Add Time editor → (cut a time range)",
                           lambda: self.add_processor("Time editor", None, node, "out"))
            self._add_after_menu(menu, node)
            self._view_menu(menu, node)
        elif isinstance(node, M.ProcessorNode):
            if code_approval.unapproved([node]):   # someone else's code: read and approve it in its window
                menu.addAction("Approve code… (read it first)", lambda: self.open_viewer(node))
                menu.addSeparator()
            if node.is_view:
                menu.addAction(icons.viewer(), "Open window", lambda: self.open_viewer(node))
            elif self._has_editor_window(node):
                editor = node.spec.category == "Data Editor"
                menu.addAction(icons.data_editor() if editor else icons.processor(),
                               "Open editor…" if editor else "Open window", lambda: self.open_viewer(node))
            menu.addAction("Parameters…", lambda: self.edit_params(node))
            if not node.is_view:
                self._compute_entries(menu, [node])
            menu.addSeparator()
            self._add_after_menu(menu, node)
            self._view_menu(menu, node)
        elif isinstance(node, M.SinkNode):
            self._compute_entries(menu, [node])
            menu.addAction("Details…", lambda: self.show_sink_details(node))
            menu.addAction("Output settings…", lambda: self.sink_settings(node))
            menu.addSeparator()
            self._add_after_menu(menu, node)
            self._view_menu(menu, node)
        elif isinstance(node, M.GroupNode):
            menu.addAction("Open group", lambda: self.enter_group(node))
            self._compute_entries(menu, [node])
            menu.addAction(icons.template_save(), "Save as pipeline template…", lambda: self._save_template(node))
            menu.addAction(icons.ungroup(), "Ungroup", lambda: (grouping.ungroup(node.graph, node),
                                                                 self.scene.sync_frames()))
            menu.addSeparator()
            self._add_after_menu(menu, node)
            self._view_menu(menu, node)
        menu.addSeparator()
        if node.graph is self.graph and foreach.can_be_member(node):
            menu.addAction(icons.foreach(), "Wrap in For each file", self.wrap_selected_in_foreach)
        menu.addAction("Rename…", lambda: self.rename(node))
        menu.addAction(icons.note(), "Memo…", lambda: self.edit_memo(node))
        if not isinstance(node, (M.GroupInputNode, M.GroupOutputNode, M.CurrentFileNode)):
            self._edit_entries(menu)
        self._chain_menu(menu)
        if not isinstance(node, M.CurrentFileNode):
            menu.addAction("Delete", self.delete_selected)
