"""Blocks section: load data, add processor / viewer / data editor / RAM / Save, edit, rename,
delete, double-click."""
from __future__ import annotations

import os
from collections import defaultdict

from PySide6.QtCore import QPointF
from PySide6.QtWidgets import QFileDialog, QInputDialog, QMenu, QMessageBox, QPushButton

from nims.core.registry import PROCESSORS, READERS
from nims.graph import foreach, project
from nims.graph import model as M
from nims.graph.serialize import WS_EXT
from nims.graph.template import PIPE_EXT

from ..dialogs import DetailsDialog, ParamDialog, SinkDialog

from .. import icons
from .common import APP_NAME, _snap

EDITOR_CATEGORY = "Data Editor"
STATISTICS_CATEGORY = "Statistics"
KIND_LABEL = {"processor": "Processor", "viewer": "Viewer", "editor": "Data Editor", "statistics": "Statistics"}


def block_kind(spec) -> str:
    """Palette group of a registered block: "viewer", "editor" (Data Editor category), "statistics"
    (Statistics category) or "processor"."""
    if spec.kind == "viewer":
        return "viewer"
    if spec.category == EDITOR_CATEGORY:
        return "editor"
    if spec.category == STATISTICS_CATEGORY:
        return "statistics"
    return "processor"


def in_palette(spec, kind: str) -> bool:
    """Palette membership; a viewer of the Data Editor category (e.g. manual artifact marking) is in both."""
    if kind == "editor":
        return spec.category == EDITOR_CATEGORY
    return block_kind(spec) == kind


class BlockActions:
    def _processor_menu(self, on_pick, accept=None, parent=None, kind: str | None = "processor") -> QMenu:
        """Menu of blocks grouped by category. kind: "processor" / "viewer" / "editor" / None (all);
        accept(spec) filters entries further."""
        menu = QMenu(parent or self)
        self._fill_block_menu(menu, on_pick, accept, kind)
        return menu

    def _fill_block_menu(self, menu: QMenu, on_pick, accept=None, kind: str | None = "processor"):
        menu.clear()
        by_cat = defaultdict(list)
        for spec in PROCESSORS.values():
            if spec.category.startswith("_"):  # test / hidden blocks
                continue
            if kind is not None and not in_palette(spec, kind):
                continue
            if accept is None or accept(spec):
                by_cat[spec.category].append(spec)

        def add(target, spec):
            a = target.addAction(spec.name)
            a.setToolTip(spec.doc)
            a.triggered.connect(lambda _=False, n=spec.name: on_pick(n))

        if len(by_cat) == 1:  # a single category (e.g. all viewers): no sub-menu
            for spec in sorted(next(iter(by_cat.values())), key=lambda s: s.name):
                add(menu, spec)
        else:
            for cat in sorted(by_cat):
                sub = menu.addMenu(cat)
                sub.setToolTipsVisible(True)
                for spec in sorted(by_cat[cat], key=lambda s: s.name):
                    add(sub, spec)
        if menu.isEmpty():
            menu.addAction(f"(no matching {KIND_LABEL.get(kind, 'block').lower()} blocks)").setEnabled(False)
        menu.setToolTipsVisible(True)

    def _block_menus(self, menu: QMenu, on_pick, accept=None, prefix: str = "", suffix: str = ""):
        """Processor / Data Editor / Statistics / Viewer sub-menus (only those that have entries)."""
        for kind, icon in (("processor", icons.processor()), ("editor", icons.data_editor()),
                           ("statistics", icons.statistics()), ("viewer", icons.viewer())):
            sub = self._processor_menu(on_pick, accept, parent=menu, kind=kind)
            if all(not a.isEnabled() for a in sub.actions()):
                continue
            sub.setTitle(f"{prefix}{KIND_LABEL[kind]}{suffix}")
            sub.setIcon(icon)
            menu.addMenu(sub)

    def _add(self, node: M.Node, pos: QPointF | None = None, connect_from: M.Node | None = None,
             from_port: str | None = None) -> M.Node:
        """Add a node; optionally wire it after `connect_from` (first compatible ports).

        Inside a For-each frame (placed in its rectangle, or after a block inside it) the node goes
        into the frame's inner graph, and the frame grows to fit it.
        """
        new_pos = self._new_pos(pos, connect_from if pos is None else None)
        if isinstance(node, M.ForEachNode):
            node.move_to(new_pos)
        else:
            node.pos = new_pos
        g = self._target_graph(node, connect_from)
        g.add_node(node)
        if connect_from is not None:
            self._auto_connect(connect_from, node, from_port)
        if g is not self.graph:
            self.scene.sync_frames()
        self.scene.clearSelection()
        item = self.scene.node_items.get(node.id)
        if item:
            item.setSelected(True)
        return node

    def _target_graph(self, node: M.Node, connect_from: M.Node | None = None) -> M.Graph:
        """Graph a new block goes into: the source block's graph, else by position (frames)."""
        if not foreach.can_be_member(node):
            return self.graph
        if connect_from is not None and connect_from.graph is not None and self.scene.is_shown(connect_from.graph):
            return connect_from.graph
        return self.scene.graph_at(QPointF(node.pos[0] + 30, node.pos[1] + 20))

    def _auto_connect(self, src: M.Node, dst: M.Node, src_port: str | None = None):
        g = src.graph
        if g is None or dst.graph is not g:
            return False
        outs = [src_port] if src_port else list(src.outputs())
        for sp in outs:
            for dp in dst.inputs():
                if g.input_link(dst, dp) is None and g.can_connect(src, sp, dst, dp) is None:
                    g.connect(src, sp, dst, dp)
                    return True
        return False

    def add_processor(self, name: str, pos: QPointF | None = None, after: M.Node | None = None,
                      port: str | None = None):
        if not self._guard():
            return
        after = after if after is not None else (self._single_selected() if pos is None else None)
        if after is not None and not after.outputs():
            after = None
        return self._add(M.ProcessorNode(name), pos, after, port)

    def add_sink(self, mode: str, pos: QPointF | None = None, after: M.Node | None = None,
                 port: str | None = None):
        if not self._guard():
            return
        node = M.SinkNode(mode)
        after = after if after is not None else (self._single_selected() if pos is None else None)
        if mode == M.SinkNode.SAVE:
            node.pos = self._new_pos(pos, after if pos is None else None)
            if self._target_graph(node, after) is not self.graph:  # inside a For-each frame: one file per recording
                node.path = "{name}_result.npz"   # one file per recording, in the project's results folder
            dlg = self._sink_dialog(node)
            if not dlg.exec():
                return
            node.mode, node.path, title = dlg.values()
            node.title = title or node.title
        if after is not None and not after.outputs():
            after = None
        return self._add(node, pos, after, port)

    def _reader_filter(self) -> str:
        exts = []
        parts = []
        for spec in READERS.values():
            pats = [f"*.{e}" for e in spec.extensions] or (["*.ns1 *.ns2 *.ns3 *.ns4 *.ns5 *.ns6"]
                                                           if spec.matcher else [])
            exts += pats
            parts.append(f"{spec.description or spec.name} ({' '.join(pats)})")
        return ";;".join([f"All supported ({' '.join(exts)})"] + parts + ["All files (*.*)"])

    def load_data_dialog(self, pos: QPointF | None = None):
        if not self._guard():
            return
        paths, _ = QFileDialog.getOpenFileNames(self, "Load data", self.ws.base_dir, self._reader_filter())
        if paths:
            self.add_data_files(paths, pos)

    def add_data_files(self, paths: list[str], pos: QPointF | None = None):
        start = QPointF(*self._new_pos(pos))
        nodes = []
        for i, p in enumerate(paths):
            node = M.DataNode(path=p)
            if node.reader is None:
                self.log(f"no reader for {os.path.basename(p)} — skipped")
                continue
            node.pos = _snap(start + QPointF(0, i * 160))
            g = self._target_graph(node)
            if any(type(n) is M.DataNode and n.path == node.path for n in g.nodes.values()):
                self.log(f"{node.title} is already on the canvas")
                continue
            g.add_node(node)
            node.probe()  # metadata only; samples load when a block or viewer needs them
            nodes.append(node)
        if nodes:
            self.log(f"placed {len(nodes)} data block(s) (metadata only)")

    def on_files_dropped(self, paths: list[str], pos: QPointF):
        if not self._guard():
            return
        # a workspace file, or a project folder holding one, opens the workspace
        ws = [p for p in paths if p.endswith(WS_EXT) or (os.path.isdir(p) and project.find_workspace(p))]
        if ws:
            self.open_workspace(ws[0])
            return
        pipes = [p for p in paths if p.endswith(PIPE_EXT)]
        for p in pipes:
            self._place_template(p, pos)
        data = [p for p in paths if p not in pipes]
        frame = self.scene.frame_at(pos) if data and pos is not None else None
        if frame is not None:  # recordings dropped onto a For-each frame become its file list
            recs = [M.DataNode(path=p) for p in data]
            recs = [n.path for n in recs if n.reader is not None]
            if recs:
                self.set_frame_files(frame, recs)
                return
        if data:
            self.add_data_files(data, pos)

    def delete_selected(self):
        if not self._guard():
            return
        for link in self.scene.selected_links():
            g = self.scene.link_graph(link)
            if g is not None:
                g.disconnect(link)
        kept = 0
        for node in self.scene.selected_nodes():
            if isinstance(node, M.CurrentFileNode) and any(n is node.frame for n in self.scene.selected_nodes()):
                continue  # goes with its frame
            if isinstance(node, M.CurrentFileNode):
                kept += 1
                continue
            g = node.graph
            if g is not None and g.nodes.get(node.id) is node:
                g.remove_node(node)
        for note in self.scene.selected_notes():
            for g in self.scene.shown_graphs():
                if note.id in g.notes:
                    g.remove_note(note)
        if kept:
            self.statusBar().showMessage("The 'Current file' block belongs to its For-each frame "
                                         "(right-click the frame → Remove frame to keep the blocks).", 6000)

    def duplicate_selected(self):
        if not self._guard():
            return
        new = []
        for node in self.scene.selected_nodes():
            g = node.graph if node.graph is not None else self.graph
            if isinstance(node, M.CurrentFileNode):
                continue  # one per frame
            if isinstance(node, M.ForEachNode):
                new.append(g.add_node(foreach.copy_frame(node, offset=(0.0, node.size[1] + 60.0))))  # below it
                continue
            d = node.to_dict()
            d["id"] = M.new_id()
            d["pos"] = [node.pos[0] + 40, node.pos[1] + 40]
            if d["type"] == "sink":
                d["saved"] = False
                d["summary"] = {}
                if d.get("path"):
                    stem, ext = os.path.splitext(d["path"])
                    d["path"] = f"{stem}_copy{ext}"
            if d["type"] == "group":
                d["inner"] = foreach.reid_dict(d["inner"])
            if d["type"] == "foreach_output":
                d["name"] = d["title"] = g.parent.free_output_name(d.get("name", "table"))
            new.append(g.add_node(M.node_from_dict(d)))
        notes = []
        for note in self.scene.selected_notes():
            d = dict(note.to_dict(), id=M.new_id(), pos=[note.pos[0] + 40, note.pos[1] + 40])
            notes.append(self.graph.add_note(M.Note.from_dict(d)))
        self.scene.clearSelection()
        for n in new:
            self.scene.node_items[n.id].setSelected(True)
        for n in notes:
            self.scene.note_items[n.id].setSelected(True)
        if new and self.scene.frames():
            self.scene.sync_frames()  # a copy may have landed inside / outside a For-each frame

    def rename(self, node: M.Node):
        text, ok = QInputDialog.getText(self, "Rename block", "Name:", text=node.title)
        if ok and text.strip():
            if isinstance(node, (M.GroupInputNode, M.GroupOutputNode)):
                self._rename_group_port(node, text.strip())
            elif isinstance(node, M.LoopOutputNode):
                self._rename_loop_output(node, text.strip())
            else:
                node.title = text.strip()
                node.graph.emit("node_changed", node=node)

    def _rename_group_port(self, port: M.Node, new: str):
        group = port.graph.parent
        taken = group.inputs() if isinstance(port, M.GroupInputNode) else group.outputs()
        if new in taken and new != port.name:
            QMessageBox.warning(self, APP_NAME, f"A port named '{new}' already exists.")
            return
        old = port.name
        outer = group.graph
        for l in outer.links.values():
            if isinstance(port, M.GroupInputNode) and l.dst == group.id and l.dst_port == old:
                l.dst_port = new
            if isinstance(port, M.GroupOutputNode) and l.src == group.id and l.src_port == old:
                l.src_port = new
        port.name = port.title = new
        port.graph.emit("node_changed", node=port)
        outer.emit("node_changed", node=group)

    def on_double_click(self, node: M.Node):
        if isinstance(node, M.ProcessorNode) and (node.is_viewer or self._has_editor_window(node)):
            self.open_viewer(node)
        elif isinstance(node, M.ProcessorNode):
            self.edit_params(node)
        elif isinstance(node, M.CurrentFileNode):
            DetailsDialog(node.title, node.details(), self).exec()
        elif isinstance(node, M.DataNode):
            self.show_data_details(node)
        elif isinstance(node, M.SinkNode):
            self.show_sink_details(node)
        elif isinstance(node, M.GroupNode):
            self.enter_group(node)
        elif isinstance(node, M.ForEachNode):
            self.show_frame_status(node)
        elif isinstance(node, (M.GroupInputNode, M.GroupOutputNode, M.LoopOutputNode)):
            self.rename(node)

    def _has_editor_window(self, node: M.ProcessorNode) -> bool:
        """A processor with its own editor window (spec.window registered), e.g. the Channel editor."""
        from ..viewers import load_windows, window_for
        load_windows()
        return bool(node.spec and node.spec.window and window_for(node.spec) is not None)

    def edit_params(self, node: M.ProcessorNode):
        if not self._guard():
            return
        if node.spec is None:
            QMessageBox.warning(self, APP_NAME, node.error)
            return
        dlg = ParamDialog(node, self)
        if not dlg.exec():
            return
        try:
            params = dlg.result_params()
        except (TypeError, ValueError) as e:
            QMessageBox.warning(self, APP_NAME, f"Invalid parameter: {e}")
            return
        title = dlg.title_edit.text().strip() or node.title
        if title != node.title:
            node.title = title
            node.graph.emit("node_changed", node=node)
        if params != node.params:
            node.set_params(params)

    def show_data_details(self, node: M.DataNode):
        extra = None
        if node.data is None:
            if node.state == M.MISSING:
                extra = QPushButton("File is missing — locate it…")
                extra.clicked.connect(lambda: (dlg.reject(), self.relink(node)))
            else:
                extra = QPushButton("Not loaded — load now to see the full header")
                extra.clicked.connect(lambda: (dlg.reject(), self.run_targets([node], "loading")))
        dlg = DetailsDialog(node.title, node.details(), self, extra)
        dlg.exec()

    def show_sink_details(self, node: M.SinkNode):
        btn = QPushButton("Output settings (RAM / Save)…")
        btn.clicked.connect(lambda: (dlg.reject(), self.sink_settings(node)))
        dlg = DetailsDialog(node.title, node.details(), self, btn)
        dlg.exec()

    def _sink_dialog(self, node: M.SinkNode) -> SinkDialog:
        """Save settings: a file name in the project's results folder (OK on an unsaved workspace saves it first)."""
        def ensure_project():
            return project.subfolder(self.ws.path, project.RESULTS) if self.save_workspace_as() else None
        taken = [n.path for n in self.ws.graph.iter_all()
                 if isinstance(n, M.SinkNode) and n is not node and n.mode == M.SinkNode.SAVE and n.path]
        return SinkDialog(node, project.subfolder(self.ws.path, project.RESULTS), self, ensure_project, taken)

    def sink_settings(self, node: M.SinkNode):
        if not self._guard():
            return
        dlg = self._sink_dialog(node)
        if not dlg.exec():
            return
        old_format = getattr(node, "format", None)
        mode, path, title = dlg.values()
        fmt = dlg.format() if hasattr(dlg, "format") else old_format
        changed = (mode, path, fmt) != (node.mode, node.path, old_format)
        node.mode, node.path = mode, path
        if fmt is not None:
            node.format = fmt
        node.title = title or ("RAM" if mode == M.SinkNode.RAM else os.path.basename(path))
        node.graph.emit("node_changed", node=node)
        if changed and node.state == M.DONE:
            if mode == M.SinkNode.SAVE and node.result is not None:
                node.set_state(M.STALE)  # needs a run to write the file

    def relink(self, node: M.DataNode):
        path, _ = QFileDialog.getOpenFileName(self, f"Locate {node.title}", self.ws.base_dir, self._reader_filter())
        if path:
            fresh = M.DataNode(path=path)
            node.path, node.reader = fresh.path, fresh.reader
            node.data = None
            node.set_state(M.IDLE)
            node.changed()
            self.run_targets([node], "loading")
