"""For-each frames on the canvas: create / wrap a selection / remove, file list dialogs, parameter sweep, run & stop.

A sweep whose block left the frame (deleted, moved out) is removed after the edit and the log says so; the check
waits for the edit to finish, because moving a block into a group inside the frame removes it for a moment.

The model side is Qt-free (nims/framework/graph/foreach.py, nims/framework/graph/foreach_run.py); the frame item and its
header are in nims/framework/gui/canvas/items/foreach_item.py / foreach_header.py. Running a frame uses the
normal run thread (Engine -> run_loop -> worker processes), so the GUI stays responsive and Stop works.
"""
from __future__ import annotations

import os

from PySide6.QtCore import QPointF, QTimer
from PySide6.QtWidgets import QFileDialog, QInputDialog, QMessageBox

from nims.framework.graph import foreach
from nims.framework.graph import model as M

from ..dialogs import DetailsDialog
from ..dialogs.sweep_dialog import SweepDialog
from .common import APP_NAME, _snap


class ForEachActions:
    # creating ---------------------------------------------------------------------------------
    def add_foreach(self, pos: QPointF | None = None) -> M.ForEachNode | None:
        """Toolbar "For each": wrap the selected blocks, or place an empty frame."""
        if not self._guard():
            return None
        sel = [n for n in self.scene.selected_nodes() if n.graph is self.graph and foreach.can_be_member(n)]
        if sel and pos is None:
            return self.wrap_selected_in_foreach()
        if pos is None:
            c = self.view.center_scene_pos()
            w, h = M.ForEachNode.DEFAULT_SIZE
            pos = QPointF(c.x() - w / 2, c.y() - h / 2)
        if self.scene.frame_at(pos) is not None:
            self.statusBar().showMessage("For-each frames cannot be placed inside another frame.", 5000)
            return None
        frame = foreach.new_frame(self.graph, pos=_snap(pos))
        self._select_only(frame)
        self.log("placed a For-each frame: choose a folder or files in its header, then put blocks inside")
        return frame

    def wrap_selected_in_foreach(self) -> M.ForEachNode | None:
        if not self._guard():
            return None
        ids = {n.id for n in self.scene.selected_nodes() if n.graph is self.graph and foreach.can_be_member(n)}
        if not ids:
            self.statusBar().showMessage("Select the blocks to run for each file first.", 4000)
            return None
        frame, report = foreach.wrap_in_foreach(self.graph, ids)
        for line in report:
            self.log(line)
        self.scene.sync_frames()  # the frame grows to fit the wrapped blocks
        self._push_out_of(frame)
        self._select_only(frame)
        n = len(frame.listed_files())
        self.statusBar().showMessage(f"For each file: {n} file(s) — {frame.source_text()}"
                                     + (f"  ({len(report)} link(s) removed, see the log)" if report else ""), 8000)
        return frame

    def remove_frame(self, frame: M.ForEachNode):
        """Remove the frame and keep its blocks (Current file becomes a data block of the preview file)."""
        if not self._guard() or frame.graph is None:
            return
        ids = foreach.remove_frame(frame.graph, frame)
        self.scene.clearSelection()
        for nid in ids:
            item = self.scene.node_items.get(nid)
            if item is not None:
                item.setSelected(True)
            node = item.node if item is not None else None
            if isinstance(node, M.DataNode) and not node.cached_summary and os.path.exists(node.path):
                node.probe()

    def _push_out_of(self, frame: M.ForEachNode):
        """Blocks that were not wrapped but lie under the new frame move to its right (else the frame
        would take them in)."""
        item = self.scene.node_items.get(frame.id)
        if item is None:
            return
        rect = item.frame_rect()
        for n in list(frame.graph.nodes.values()):
            it = self.scene.node_items.get(n.id)
            if n is frame or it is None or isinstance(n, M.ForEachNode):
                continue
            r = it.mapRectToScene(it.body.united(it.extra) if not it.extra.isNull() else it.body)
            if rect.intersects(r):
                it.moveBy(rect.right() + 60 - r.left(), 0)

    def _select_only(self, node: M.Node):
        self.scene.clearSelection()
        item = self.scene.node_items.get(node.id)
        if item is not None:
            item.setSelected(True)

    # files ------------------------------------------------------------------------------------
    def on_frame_action(self, frame: M.ForEachNode, action: str):
        if action == "run":
            self.run_frame(frame)
        elif action == "stop":
            self.stop_run()
        elif action == "folder":
            self.choose_frame_folder(frame)
        elif action == "files":
            self.pick_frame_files(frame)
        elif action == "loaded":
            self.use_loaded_files(frame)
        elif action == "pattern":
            self.edit_frame_pattern(frame)
        elif action == "sweep":
            self.edit_frame_sweep(frame)
        elif action == "no files":
            self.set_frame_without_files(frame)

    def set_frame_without_files(self, frame: M.ForEachNode):
        """The frame runs the sweep's combinations only (no recordings); the Sweep form opens when there is none."""
        if not self._guard():
            return
        frame.set_source(mode=M.ForEachNode.NONE)
        self.log(f"'{frame.title}': no files — {frame.runs_text()}")
        self.scene.sync_frames()
        if not frame.sweep:
            self.edit_frame_sweep(frame)

    def edit_frame_sweep(self, frame: M.ForEachNode):
        """The Sweep form: which block / parameter / values (or remove the sweep)."""
        if not self._guard():
            return
        dlg = SweepDialog(frame, self)
        if not dlg.exec():
            return
        res = dlg.result_value()
        if res and res[0] == "remove":
            frame.clear_sweep()
            self.log("removed the parameter sweep")
        elif res:
            frame.set_sweep(res[1])
            self.log(f"parameter sweep: {frame.sweep_column()} — {frame.runs_text()}")
        self.scene.sync_frames()

    def check_sweeps_soon(self):
        """After a block was removed: drop the sweeps whose block is no longer in their frame (once the edit is done)."""
        if not getattr(self, "_sweep_check_queued", False):
            self._sweep_check_queued = True
            QTimer.singleShot(0, self._check_sweeps)

    def _check_sweeps(self):
        self._sweep_check_queued = False
        for n in list(self.ws.graph.iter_all()):
            if isinstance(n, M.ForEachNode) and n.sweep and not all(n.sweep_targets()):
                n.clear_sweep()
                self.log(f"'{n.title}': the parameter sweep was removed (its block is no longer in the frame)")

    def _frame_start_dir(self, frame: M.ForEachNode) -> str:
        if frame.preview:
            return os.path.dirname(frame.preview)
        if frame.pattern:
            return os.path.dirname(frame.pattern.split("*")[0]) or self.ws.base_dir
        return self.ws.base_dir

    def choose_frame_folder(self, frame: M.ForEachNode):
        if not self._guard():
            return
        folder = QFileDialog.getExistingDirectory(self, "For each file: folder with the recordings",
                                                  self._frame_start_dir(frame))
        if not folder:
            return
        exts = self._extensions_in(folder)
        if not exts:
            QMessageBox.information(self, APP_NAME, "No readable recordings in that folder.")
            return
        ext = exts[0]
        if len(exts) > 1:
            ext, ok = QInputDialog.getItem(self, "For each file", "File type to process:", exts, 0, False)
            if not ok:
                return
        self.set_frame_pattern(frame, os.path.join(folder, f"*{ext}"))

    @staticmethod
    def _extensions_in(folder: str) -> list[str]:
        from nims.framework.core.registry import find_reader
        counts: dict[str, int] = {}
        try:
            names = os.listdir(folder)
        except OSError:
            return []
        for fn in names:
            if os.path.isfile(os.path.join(folder, fn)) and find_reader(fn) is not None:
                ext = os.path.splitext(fn)[1].lower()
                counts[ext] = counts.get(ext, 0) + 1
        return sorted(counts, key=lambda e: -counts[e])

    def pick_frame_files(self, frame: M.ForEachNode):
        if not self._guard():
            return
        paths, _ = QFileDialog.getOpenFileNames(self, "For each file: recordings", self._frame_start_dir(frame),
                                                self._reader_filter())
        if paths:
            self.set_frame_files(frame, paths)

    def loaded_files(self) -> list[tuple[str, str]]:
        """[(block title, path)] of the data blocks on the canvas (and in groups; not inside For-each frames),
        each file once, in canvas order (top to bottom, left to right)."""
        from nims.framework.graph.nodes.foreach_node import inside_loop
        found, seen = [], set()
        nodes = [n for n in self.ws.graph.iter_all()
                 if type(n) is M.DataNode and n.path and os.path.exists(n.path) and inside_loop(n) is None]
        for n in sorted(nodes, key=lambda n: (n.pos[1], n.pos[0])):
            key = os.path.normcase(os.path.normpath(n.path))
            if key not in seen:
                seen.add(key)
                found.append((n.title or os.path.basename(n.path), os.path.normpath(n.path)))
        return found

    def use_loaded_files(self, frame: M.ForEachNode):
        """The frame's files: some or all of the files loaded on the canvas (its data blocks)."""
        if not self._guard():
            return
        files = self.loaded_files()
        if not files:
            QMessageBox.information(self, APP_NAME, "There are no data blocks on the canvas. Load files first "
                                                    "(drop them on the canvas, or use Load data).")
            return
        from ..dialogs.loaded_files_dialog import LoadedFilesDialog
        dlg = LoadedFilesDialog(files, frame.files if frame.mode == M.ForEachNode.FILES else None, self)
        if dlg.exec() and dlg.paths():
            self.set_frame_files(frame, dlg.paths())

    def edit_frame_pattern(self, frame: M.ForEachNode):
        if not self._guard():
            return
        start = frame.pattern or os.path.join(self._frame_start_dir(frame), "*.rhs")
        text, ok = QInputDialog.getText(self, "For each file",
                                        "Files to process (* = any characters, ** = any sub-folder):", text=start)
        if ok and text.strip():
            self.set_frame_pattern(frame, text.strip())

    def set_frame_pattern(self, frame: M.ForEachNode, pattern: str):
        frame.set_source(mode=M.ForEachNode.PATTERN, pattern=pattern)
        n = len(frame.resolved_files())
        self.log(f"For each file: {pattern} — {n} file(s)")

    def set_frame_files(self, frame: M.ForEachNode, paths: list[str]):
        frame.set_source(mode=M.ForEachNode.FILES, files=paths)
        self.log(f"For each file: {len(paths)} file(s) picked")

    # run ----------------------------------------------------------------------------------------
    def run_frame(self, frame: M.ForEachNode):
        from nims.framework.graph.foreach_run import check_frame
        problems = check_frame(frame)
        if problems:
            QMessageBox.warning(self, APP_NAME, "Cannot run the For-each frame:\n\n• " + "\n• ".join(problems))
            return
        self.scene.end_editing()
        self.run_targets([frame], f"for each file: {len(frame.resolved_files())} file(s) on "
                                  f"{min(frame.n_workers, max(1, len(frame.resolved_files())))} core(s)")

    def show_frame_status(self, frame: M.ForEachNode):
        DetailsDialog(frame.title, frame.details(), self).exec()

    def _refresh_frames(self):
        for f in self.scene.frames():
            item = self.scene.node_items.get(f.id)
            if item is not None:
                item.refresh()

    def _rename_loop_output(self, lo: M.LoopOutputNode, new: str):
        frame = lo.graph.parent
        if new in frame.outputs() and new != lo.name:
            QMessageBox.warning(self, APP_NAME, f"An output named '{new}' already exists.")
            return
        old = lo.name
        outer = frame.graph
        for l in outer.links.values():
            if l.src == frame.id and l.src_port == old:
                l.src_port = new
        lo.name = lo.title = new
        lo.graph.emit("node_changed", node=lo)
        outer.emit("node_changed", node=frame)
