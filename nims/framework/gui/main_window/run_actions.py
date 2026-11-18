"""Run section: run all / selected / step / stop / clear results.

After a run, the steps before finished RAM/Save blocks are released from memory (nims/framework/graph/memory.py):
data blocks unload their samples and processors drop their cached results; both come back when needed.
What an open window or view still pulls from is kept."""
from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication, QMessageBox

from nims.framework.graph import memory
from nims.framework.graph import model as M
from nims.framework.graph.engine import Engine

from .common import APP_NAME
from .run_thread import RunThread


class RunActions:
    def run_all(self):
        self.run_targets(None, "running")

    def run_selected(self):
        targets = [n for n in self.scene.selected_nodes()
                   if isinstance(n, (M.SinkNode, M.DataNode, M.GroupNode, M.ForEachNode))]
        if not targets:
            self.statusBar().showMessage("Select RAM/Save blocks (or groups / For-each frames) to run.", 4000)
            return
        self.run_targets(targets, "running")

    def step_run(self):
        pending = [n for n in self.ws.graph.output_blocks() if n.state != M.DONE]
        if not pending:
            self.statusBar().showMessage("All result blocks are up to date.", 4000)
            return
        node = pending[0]
        item = self.scene.node_items.get(node.id)
        if item:  # visible in the current view
            self.scene.clearSelection()
            item.setSelected(True)
            self.view.centerOn(item)
        self.run_targets([node], f"step: {node.title} ({len(pending) - 1} more after this)")

    def clear_results(self):
        if not self._guard():
            return
        n = 0
        for node in self.ws.graph.iter_all():
            if isinstance(node, (M.SinkNode, M.ForEachNode)) and node.result is not None:
                node.clear()
                n += 1
        self.log(f"cleared {n} result(s) from memory")

    def run_targets(self, targets, what="running"):
        if not self._guard():
            return
        self._set_busy(True)
        self.log(f"{what}…")
        self.runner = RunThread(self.ws.graph, targets, cache=self.live.cache)
        self.runner.log.connect(self.log)
        self.runner.done.connect(self._run_done)
        self.runner.start()

    def stop_run(self):
        if self.runner:
            self.runner.engine.cancel()

    def _run_done(self, errors):
        self._set_busy(False)
        self.runner = None
        self._mark_dirty()
        self.scene.sync_frames()  # blocks moved during the run settle into / out of frames now
        self.free_upstream_memory()
        if errors:
            msg = "\n".join(str(e) for e in errors[:10])
            self.log(f"finished with {len(errors)} error(s)")
            QMessageBox.warning(self, APP_NAME, f"Some blocks failed:\n\n{msg}")
        else:
            self.log("done")

    def free_upstream_memory(self) -> dict:
        """Release what finished RAM/Save blocks made unnecessary (logged when something was freed)."""
        keep = memory.pulled_by([s.node for s in self.live.subscriptions() if s.node.graph is not None])
        freed = memory.release(self.ws.graph, self.live.cache, Engine(log=lambda *_: None), keep=keep)
        if freed["data"] or freed["results"]:
            parts = ([f"{freed['data']} data block(s) unloaded"] if freed["data"] else []) +                     ([f"{freed['results']} cached step(s) dropped"] if freed["results"] else [])
            self.log(f"freed {memory.format_bytes(freed['bytes'])} before finished RAM/Save blocks: "
                     + ", ".join(parts))
        return freed

    def _set_busy(self, busy: bool):
        self.busy = busy
        self.scene.busy = busy
        for a in (self.a_run, self.a_run_sel, self.a_step, self.a_clear):
            a.setEnabled(not busy)
        self.a_stop.setEnabled(busy)
        self._refresh_frames()  # Run / Stop buttons of For-each frames
        QApplication.setOverrideCursor(Qt.BusyCursor) if busy else QApplication.restoreOverrideCursor()
