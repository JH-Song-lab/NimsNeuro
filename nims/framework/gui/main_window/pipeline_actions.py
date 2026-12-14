"""Pipeline section: group / ungroup / enter & leave groups / pipeline templates (For-each frames: foreach_actions)."""
from __future__ import annotations

import os

from PySide6.QtCore import QPointF
from PySide6.QtWidgets import QFileDialog, QInputDialog, QMessageBox

from nims.framework.graph import grouping
from nims.framework.graph import model as M
from nims.framework.graph.template import PIPE_EXT, load_template, save_template

from .common import APP_NAME


class PipelineActions:
    def enter_group(self, group: M.GroupNode):
        self.stack.append(group.inner)
        self.scene.set_graph(group.inner)
        self._update_title()
        self.view.fit_all()

    def exit_group(self):
        if len(self.stack) <= 1:
            return
        left = self.stack.pop().parent
        self.scene.set_graph(self.graph)
        self._update_title()
        item = self.scene.node_items.get(left.id)
        if item:
            item.refresh()
            item.setSelected(True)
            self.view.centerOn(item)

    def group_selected(self):
        if not self._guard():
            return
        nodes = [n for n in self.scene.selected_nodes()
                 if not isinstance(n, (M.GroupInputNode, M.GroupOutputNode, M.CurrentFileNode, M.LoopOutputNode))]
        # blocks of this graph; or, if only blocks inside one For-each frame are selected, group them there
        graph = self.graph
        ids = {n.id for n in nodes if n.graph is self.graph}
        if not ids:
            inner = {id(n.graph): n.graph for n in nodes if n.graph is not None}
            if len(inner) == 1:
                graph = next(iter(inner.values()))
                ids = {n.id for n in nodes}
        if not ids:
            self.statusBar().showMessage("Select the blocks to group first.", 4000)
            return
        title, ok = QInputDialog.getText(self, "Group", "Group name:", text="Pipeline")
        if not ok:
            return
        notes = {n.id for n in self.scene.selected_notes()} if graph is self.graph else set()
        g = grouping.group_nodes(graph, ids, title.strip() or "Group", note_ids=notes)
        self.scene.clearSelection()
        self.scene.node_items[g.id].setSelected(True)

    def ungroup_selected(self):
        if not self._guard():
            return
        groups = [n for n in self.scene.selected_nodes() if isinstance(n, M.GroupNode)]
        for g in groups:
            grouping.ungroup(g.graph, g)
        frames = [n for n in self.scene.selected_nodes() if isinstance(n, M.ForEachNode)]
        for f in frames:
            self.remove_frame(f)
        if groups:
            self.scene.sync_frames()

    def save_template_selected(self):
        groups = [n for n in self.scene.selected_nodes() if isinstance(n, (M.GroupNode, M.ForEachNode))]
        if len(groups) != 1:
            QMessageBox.information(self, APP_NAME, "Select one group block to save as a pipeline template.\n"
                                    "(Select blocks and press Group first.)")
            return
        self._save_template(groups[0])

    def _save_template(self, group: M.GroupNode | M.ForEachNode):
        path, _ = QFileDialog.getSaveFileName(self, "Save pipeline template",
                                              os.path.join(self.ws.base_dir, group.title + PIPE_EXT),
                                              f"NIMS pipeline (*{PIPE_EXT})")
        if path:
            if not path.endswith(PIPE_EXT):
                path += PIPE_EXT
            save_template(group, path)
            self.log(f"saved pipeline template {path}")

    def load_template_dialog(self, pos: QPointF | None = None):
        if not self._guard():
            return
        path, _ = QFileDialog.getOpenFileName(self, "Load pipeline template", self.ws.base_dir,
                                              f"NIMS pipeline (*{PIPE_EXT})")
        if path:
            self._place_template(path, pos)

    def _place_template(self, path: str, pos: QPointF | None):
        try:
            group = load_template(path)
        except Exception as e:
            QMessageBox.critical(self, APP_NAME, f"Could not load template:\n{e}")
            return
        after = self._single_selected() if pos is None else None
        if after is not None and (not after.outputs() or isinstance(group, M.ForEachNode)):
            after = None
        if isinstance(group, M.ForEachNode) and pos is not None and self.scene.frame_at(pos) is not None:
            QMessageBox.warning(self, APP_NAME, "For-each frames cannot be placed inside another frame.")
            return
        self._add(group, pos, after)
        self.note_unapproved(list(group.inner.iter_all()), "This template")
        unknown = [n.processor for n in group.inner.iter_all()
                   if isinstance(n, M.ProcessorNode) and n.spec is None]
        if unknown:
            QMessageBox.warning(self, APP_NAME, "Template uses processors that are not installed:\n"
                                + ", ".join(sorted(set(unknown))))

    def _add_group_port(self, cls, pos, after=None, port=None):
        existing = {n.name for n in self.graph.nodes.values() if isinstance(n, cls)}
        prefix = "in" if cls is M.GroupInputNode else "out"
        k = 1
        while f"{prefix}{k}" in existing:
            k += 1
        node = self._add(cls(name=f"{prefix}{k}"), pos, after, port)
        self.graph.parent.graph.emit("node_changed", node=self.graph.parent)
        return node
