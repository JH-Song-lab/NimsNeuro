"""Undo / Redo (Ctrl+Z, Ctrl+Y / Ctrl+Shift+Z) for everything done on the canvas.

The history itself is Qt-free (nims/framework/graph/history.py): snapshots of the workspace graph, restored
in place so loaded data, RAM results and open windows survive an undo. This mixin feeds it:
  * every graph change (blocks, links, parameters, renames, notes) and every move / resize schedules
    a step; the step is taken a moment later, so one action that emits many events (grouping, a
    drag, a dialog) becomes one step;
  * nothing is recorded while a pipeline run is in progress (the step is taken after the run) or
    while a step is being restored.
"""
from __future__ import annotations

from PySide6.QtCore import QTimer

from nims.framework.graph.history import History, is_attached

RECORD_EVENTS = ("node_added", "node_removed", "link_added", "link_removed", "node_changed",
                 "note_added", "note_removed", "note_changed")


class UndoActions:
    UNDO_DELAY_MS = 60
    history: History | None = None

    def _setup_undo(self):
        self.history = None
        self._undo_timer = QTimer(self)
        self._undo_timer.setSingleShot(True)
        self._undo_timer.timeout.connect(self._record_step)

    def _reset_history(self):
        if getattr(self, "_undo_timer", None) is None:
            self._setup_undo()
        self._undo_timer.stop()
        self.history = History(self.ws.graph)
        self._update_undo_actions()

    # recording ----------------------------------------------------------------------------
    def _history_event(self, event: str, kw: dict):
        """Called for every model event on the GUI thread."""
        h = self.history
        if h is None:
            return
        h.on_event(event, kw)
        if event in RECORD_EVENTS and not h.restoring:
            self._schedule_step()

    def _schedule_step(self):
        if self.history is not None and not self.history.restoring:
            self._undo_timer.start(self.UNDO_DELAY_MS)
            if getattr(self, "a_undo", None) is not None:
                self.a_undo.setEnabled(True)  # Ctrl+Z right after an edit takes the pending step first

    def _record_step(self) -> bool:
        if self.history is None:
            return False
        if self.busy:  # a run is in progress: record once it has finished
            self._undo_timer.start(300)
            return False
        changed = self.history.record()
        if changed:
            self._revive_windows()
        self._update_undo_actions()
        return changed

    def flush_history(self):
        """Take a pending step now (before undo / redo, and in tests)."""
        if self._undo_timer.isActive():
            self._undo_timer.stop()
            self._record_step()

    # undo / redo -----------------------------------------------------------------------------
    def undo(self):
        self._step_history(back=True)

    def redo(self):
        self._step_history(back=False)

    def _step_history(self, back: bool):
        if self.history is None or not self._guard():
            return
        self.scene.end_editing()  # commit a field / note being typed first: it becomes its own step
        self._undo_timer.stop()
        self.history.record()
        ok = self.history.undo() if back else self.history.redo()
        if not ok:
            self.statusBar().showMessage("Nothing to undo." if back else "Nothing to redo.", 3000)
            self._update_undo_actions()
            return
        self._after_restore()
        self.statusBar().showMessage("Undone." if back else "Redone.", 2000)

    def _after_restore(self):
        root = self.ws.graph
        stack = [root]
        for g in self.stack[1:]:  # stay inside the open group if it still exists
            parent = g.parent
            if parent is None or parent.graph is not stack[-1] or not is_attached(parent, root):
                break
            stack.append(g)
        self.stack = stack
        selected = {i.node.id for i in self.scene.selectedItems() if hasattr(i, "node")}
        selected |= {i.note.id for i in self.scene.selectedItems() if hasattr(i, "note")}
        self.scene.set_graph(self.graph)  # rebuild the items: positions, ports and notes all match
        for nid in selected:
            item = self.scene.node_items.get(nid) or self.scene.note_items.get(nid)
            if item is not None:
                item.setSelected(True)
        self._update_title()
        self._mark_dirty()
        self._revive_windows()
        self._update_undo_actions()

    def _revive_windows(self):
        """Windows whose block came back (undo of a delete, grouping) subscribe again; a temporary
        view follows the block it shows."""
        root = self.ws.graph
        windows = list(getattr(self, "_viewer_windows", {}).values()) + list(self.view_windows())
        for w in windows:
            try:
                if is_attached(w.followed_node, root):
                    w.resubscribe()
            except RuntimeError:  # window already deleted
                pass

    def _update_undo_actions(self):
        h = self.history
        for name, ok in (("a_undo", h is not None and h.can_undo), ("a_redo", h is not None and h.can_redo)):
            a = getattr(self, name, None)
            if a is not None:
                a.setEnabled(bool(ok))
