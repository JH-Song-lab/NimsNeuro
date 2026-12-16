"""Run section: run all / selected / step / stop / clear results.

After a run, the steps before finished RAM/Save blocks are released from memory (nims/framework/graph/memory.py):
data blocks unload their samples and processors drop their cached results; both come back when needed.
What an open window or view still pulls from is kept.

Chosen blocks (right-click, or right-drag a rectangle): run_nodes computes them (processors too: their results go
to the cache), stop_nodes stops whatever is computing them (the Run, or Live for open windows), clear_nodes_memory
drops what they keep in memory."""
from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication, QMessageBox

from nims.framework.core import memory_guard
from nims.framework.graph import memory, run_check
from nims.framework.graph import model as M
from nims.framework.graph.engine import Engine
from nims.framework.graph.nodes.foreach_node import inside_loop

from .common import APP_NAME
from .run_thread import RunThread


class RunActions:
    def run_all(self):
        self.run_targets(None, "running")

    def run_selected(self):
        self.run_nodes(self.scene.selected_nodes())

    @staticmethod
    def runnable(nodes) -> list:
        """The blocks among `nodes` that a Run can compute (not view blocks, not blocks inside a For-each frame:
        the frame runs them for each file)."""
        return [n for n in nodes
                if isinstance(n, (M.SinkNode, M.DataNode, M.GroupNode, M.ForEachNode, M.ProcessorNode))
                and not (isinstance(n, M.ProcessorNode) and n.is_view) and not isinstance(n, M.CurrentFileNode)
                and inside_loop(n) is None]

    def run_nodes(self, nodes):
        targets = self.runnable(nodes)
        if not targets:
            self.statusBar().showMessage("Select blocks to run (view blocks only show their input).", 4000)
            return
        self.run_targets(targets, "running")

    def _computing(self, nodes) -> tuple[bool, list]:
        """(the Run computes one of `nodes`, the open windows whose computation pulls one of them)."""
        ids = {n.id for n in memory.expand_groups(nodes)}
        run = bool(self.busy and self.runner is not None
                   and (self._run_ids is None or ids & self._run_ids or any(n.state == M.RUNNING for n in nodes)))
        subs = [s for s in self.live.computing() if s.node.graph is not None and memory.pulled_by([s.node]) & ids]
        return run, subs

    def can_stop(self, nodes) -> bool:
        run, subs = self._computing(nodes)
        return run or bool(subs)

    def stop_nodes(self, nodes):
        run, subs = self._computing(nodes)
        if run:
            self.stop_run()
        if subs:
            self.live.stop(subs)
            self.log(f"stopped computing {len(subs)} window(s)")

    def clear_nodes_memory(self, nodes):
        if not self._guard():
            return
        freed = memory.clear_held(self.ws.graph, nodes, self.live.cache)
        self.log(f"freed {memory.format_bytes(freed['bytes'])} from {freed['blocks']} block(s)" if freed["blocks"]
                 else "the chosen blocks keep nothing in memory")
        self.scene.update()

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
        if not self._fits(targets):
            return
        self._set_busy(True)
        self.log(f"{what}…")
        # what this run computes (None: everything), for Stop on chosen blocks
        self._run_ids = None if targets is None else memory.pulled_by(targets)
        self.runner = RunThread(self.ws.graph, targets, cache=self.live.cache)
        self.runner.log.connect(self.log)
        self.runner.done.connect(self._run_done)
        self.runner.start()

    def _fits(self, targets) -> bool:
        """Memory and disk checked before the Run starts (nims/framework/graph/run_check.py); False: not started."""
        try:
            problems = run_check.check_run(self.ws.graph, targets, self.live.cache)
        except Exception as e:   # the check must never stop a Run by itself failing
            self.log(f"[warning] memory check before the run failed: {type(e).__name__}: {e}")
            return True
        if not problems:
            return True
        self.log("run not started: " + "; ".join(problems))
        more = f"\n… and {len(problems) - 12} more" if len(problems) > 12 else ""
        QMessageBox.warning(self, APP_NAME, "This Run was not started: it would not fit.\n\n"
                            + "\n".join(f"• {p}" for p in problems[:12]) + more + "\n\n" + memory_guard.FIXES
                            + " Results too large for memory can be kept on disk (RAM block ▸ Keep on disk).")
        return False

    def stop_run(self):
        if self.runner:
            self.runner.engine.cancel()

    def _run_done(self, errors):
        self._set_busy(False)
        self.runner = None
        self._run_ids = set()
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
