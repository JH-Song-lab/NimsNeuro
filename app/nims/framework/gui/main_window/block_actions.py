"""Blocks section: load data, add processor / editor / statistics / viewer / RAM / Save, edit, rename,
delete, double-click.

The four block palettes (toolbar menus, right-click "Add …" menus) group blocks by what they do:
  Processor   every analysis / processing block, by category (Filter, Preprocess, Events,
              Spike, Spectral, Connectivity, Complexity, Custom, …). Whether a block has a window (settings form,
              preview, result view, hand editing) does not matter: double-click opens it.
  Editor      blocks that change the data's structure: channels, time, sampling rate ("Data Editor").
  Statistics  blocks for result tables ("Statistics").
  Viewer      display-only view blocks ("Viewer", nims/framework/core/view_blocks/): show data, no result of their own.
"""
from __future__ import annotations

import os
from collections import defaultdict

from PySide6.QtCore import QPointF
from PySide6.QtWidgets import (QComboBox, QFileDialog, QHBoxLayout, QInputDialog, QLabel, QMenu, QMessageBox,
                               QPushButton, QVBoxLayout, QWidget)

from nims.framework.core import block_defaults
from nims.framework.core.registry import PROCESSORS, READERS, readers_for
from nims.framework.core.view_blocks import VIEW_CATEGORY
from nims.framework.graph import foreach, project
from nims.framework.graph.nodes.foreach_node import inside_loop
from nims.framework.graph import model as M
from nims.framework.graph.serialize import WS_EXT
from nims.framework.graph.template import PIPE_EXT

from ..dialogs import DetailsDialog, ParamDialog, SinkDialog

from .. import icons
from .common import APP_NAME, _snap

EDITOR_CATEGORY = "Data Editor"
STATISTICS_CATEGORY = "Statistics"
KIND_LABEL = {"processor": "Processor", "viewer": "Viewer", "editor": "Data Editor", "statistics": "Statistics"}


def foreach_frame_of(graph) -> M.ForEachNode | None:
    """The For-each frame a graph is in (directly, or inside groups in the frame); None outside frames."""
    for _ in range(64):
        parent = getattr(graph, "parent", None)
        if parent is None:
            return None
        if isinstance(parent, M.ForEachNode):
            return parent
        graph = parent.graph
    return None


def block_kind(spec) -> str:
    """Palette of a registered block, by its category: "viewer" (Viewer: view blocks), "editor"
    (Data Editor), "statistics" (Statistics) or "processor" (everything else)."""
    if spec.category == VIEW_CATEGORY:
        return "viewer"
    if spec.category == EDITOR_CATEGORY:
        return "editor"
    if spec.category == STATISTICS_CATEGORY:
        return "statistics"
    return "processor"


def in_palette(spec, kind: str) -> bool:
    """Each block is in exactly one palette."""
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

        if len(by_cat) == 1:  # a single category (e.g. the view blocks): sub-menus only from its sub-folders
            specs = sorted(next(iter(by_cat.values())), key=lambda s: s.name)
            subs = sorted({s.submenu for s in specs if s.submenu})
            for name in subs:
                sub = menu.addMenu(name)
                sub.setToolTipsVisible(True)
                for spec in specs:
                    if spec.submenu == name:
                        add(sub, spec)
            if subs:
                menu.addSeparator()
            for spec in specs:
                if not spec.submenu:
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
        node = M.ProcessorNode(name)
        if node.params is not None:
            node.params = block_defaults.new_params(name, type(node.params))
        return self._add(node, pos, after, port)

    def add_sink(self, mode: str, pos: QPointF | None = None, after: M.Node | None = None,
                 port: str | None = None):
        if not self._guard():
            return
        node = M.SinkNode(mode)
        after = after if after is not None else (self._single_selected() if pos is None else None)
        if mode == M.SinkNode.SAVE:
            node.pos = self._new_pos(pos, after if pos is None else None)
            target = self._target_graph(node, after)
            frame = foreach_frame_of(target)          # inside a For-each frame: one file per recording
            dlg = self._sink_dialog(node, frame)
            if not dlg.exec():
                return
            node.mode, node.path, title = dlg.values()
            node.title = title or node.title
        if after is not None and not after.outputs():
            after = None
        return self._add(node, pos, after, port)

    def _reader_filters(self) -> dict[str, str | None]:
        """File dialog filter text -> the reader it stands for (None: chosen by the file's extension)."""
        exts, parts = [], {}
        for spec in READERS.values():
            pats = [f"*.{e}" for e in spec.extensions] or (["*.ns1 *.ns2 *.ns3 *.ns4 *.ns5 *.ns6"]
                                                           if spec.matcher else [])
            exts += pats
            parts[f"{spec.description or spec.name} ({' '.join(pats)})"] = spec.name
        return {f"All supported ({' '.join(dict.fromkeys(exts))})": None, **parts, "All files (*.*)": None}

    def _reader_filter(self) -> str:
        return ";;".join(self._reader_filters())

    def load_data_dialog(self, pos: QPointF | None = None):
        if not self._guard():
            return
        filters = self._reader_filters()
        paths, chosen = QFileDialog.getOpenFileNames(self, "Load data", self.ws.base_dir, ";;".join(filters))
        if paths:   # a format's own filter (e.g. "CSV as a table") reads the files with that reader
            self.add_data_files(paths, pos, reader=filters.get(chosen))

    def add_data_files(self, paths: list[str], pos: QPointF | None = None, reader: str | None = None):
        start = QPointF(*self._new_pos(pos))
        nodes = []
        for i, p in enumerate(paths):
            spec = READERS.get(reader or "")
            node = M.DataNode(path=p, reader=reader if spec is not None and spec.matches(os.path.splitext(p)[1])
                              else None)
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
        if isinstance(node, M.ProcessorNode) and (node.is_view or self._has_editor_window(node)):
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
        from nims.framework.gui.windows import load_windows, window_for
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
        """Double-click on a data block: its details; "Read as" when more than one reader can open the file."""
        extra = QWidget()
        lay = QVBoxLayout(extra)
        lay.setContentsMargins(0, 0, 0, 0)
        readers = readers_for(node.path) if node.path else []
        if len(readers) > 1:
            row = QHBoxLayout()
            row.addWidget(QLabel("Read as"))
            combo = QComboBox()
            for spec in readers:
                combo.addItem(spec.description or spec.name, spec.name)
            combo.setCurrentIndex(max(0, combo.findData(node.reader)))
            combo.setToolTip("How the file is read: e.g. a CSV as a signal (columns = channels) or as a table")
            combo.currentIndexChanged.connect(lambda _i: (dlg.reject(), self.read_as(node, combo.currentData())))
            row.addWidget(combo, 1)
            lay.addLayout(row)
        if node.data is None:
            if node.state == M.MISSING:
                btn = QPushButton("File is missing — locate it…")
                btn.clicked.connect(lambda: (dlg.reject(), self.relink(node)))
            else:
                btn = QPushButton("Not loaded — load now to see the full header")
                btn.clicked.connect(lambda: (dlg.reject(), self.run_targets([node], "loading")))
            lay.addWidget(btn)
        dlg = DetailsDialog(node.title, node.details(), self, extra if lay.count() else None)
        dlg.exec()

    def read_as(self, node: M.DataNode, reader: str):
        """Read a data block's file with another reader (undoable); links the new data cannot feed are removed."""
        if not self._guard() or not reader or reader == node.reader:
            return
        dropped = node.set_reader(reader)
        spec = READERS.get(reader)
        self.log(f"{node.title}: read as {spec.description if spec else reader}"
                 + (f"; removed {len(dropped)} link(s) that cannot take it: " + "; ".join(dropped) if dropped else ""))

    def show_sink_details(self, node: M.SinkNode):
        btn = QPushButton("Output settings (RAM / Save)…")
        btn.clicked.connect(lambda: (dlg.reject(), self.sink_settings(node)))
        dlg = DetailsDialog(node.title, node.details(), self, btn)
        dlg.exec()

    def _sink_dialog(self, node: M.SinkNode, frame: M.ForEachNode | None = None) -> SinkDialog:
        """Save settings: a file name in the project's results folder (OK on an unsaved workspace saves it first).
        Inside a For-each frame (`frame`, or the frame the block is in): one file per recording."""
        def ensure_project():
            return project.subfolder(self.ws.path, project.RESULTS) if self.save_workspace_as() else None
        taken = [n.path for n in self.ws.graph.iter_all()
                 if isinstance(n, M.SinkNode) and n is not node and n.mode == M.SinkNode.SAVE and n.path]
        if frame is None and node.graph is not None:
            frame = inside_loop(node)
        files = frame.listed_files() if frame is not None else None
        values = frame.sweep_values() if frame is not None and frame.sweep else None
        return SinkDialog(node, project.subfolder(self.ws.path, project.RESULTS), self, ensure_project, taken,
                          loop_files=files, sweep_values=values)

    def sink_settings(self, node: M.SinkNode):
        if not self._guard():
            return
        dlg = self._sink_dialog(node)
        if not dlg.exec():
            return
        old_format = getattr(node, "format", None)
        mode, path, title = dlg.values()
        if hasattr(dlg, "disk"):
            node.set_disk(dlg.disk())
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
