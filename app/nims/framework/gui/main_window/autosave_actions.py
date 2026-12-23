"""Autosave: a recovery copy of the unsaved workspace every 30 s, and recovery after a crash
(files and folder: nims/framework/graph/autosave.py).

Each window holds a lock on its own copy while it runs; at start, copies whose lock is free belong to
a NIMS that did not close normally, and the user is asked whether to recover them.
"""
from __future__ import annotations

from PySide6.QtCore import QLockFile, QTimer
from PySide6.QtWidgets import QMessageBox

from nims.framework.graph import autosave

from .common import APP_NAME


def _lock(path: str) -> QLockFile:
    lock = QLockFile(autosave.lock_path(path))
    lock.setStaleLockTime(0)  # held for the whole session: stale only when its process is gone
    return lock


class AutosaveActions:
    def _setup_autosave(self):
        self._autosave_path = autosave.new_session_path()
        self._autosave_lock = _lock(self._autosave_path)
        self._autosave_lock.tryLock(0)
        self._autosave_text: str | None = None
        self._autosave_timer = QTimer(self)
        self._autosave_timer.setInterval(autosave.AUTOSAVE_SECONDS * 1000)
        self._autosave_timer.timeout.connect(self.autosave_now)
        self._autosave_timer.start()

    def autosave_now(self) -> bool:
        """Write the recovery copy if there are unsaved changes (not during a run). True if written."""
        if not self.dirty or self.busy:
            return False
        try:
            text = autosave.write(self.ws, self._autosave_path, self._autosave_text)
        except Exception as e:  # never interrupt the user for a recovery copy
            self.log(f"[autosave] could not write the recovery copy: {e}")
            return False
        written = text != self._autosave_text
        self._autosave_text = text
        return written

    def _discard_autosave(self):
        """The workspace was saved, closed or replaced: its recovery copy is no longer needed."""
        if getattr(self, "_autosave_path", None):
            autosave.remove(self._autosave_path)
            self._autosave_text = None

    def _stop_autosave(self):
        self._autosave_timer.stop()
        self._discard_autosave()
        self._autosave_lock.unlock()

    def offer_recovery(self) -> bool:
        """Ask about recovery copies left by a NIMS that did not close normally (newest first).
        Returns True if one was opened."""
        for path in autosave.recovery_files():
            if path == self._autosave_path:
                continue
            lock = _lock(path)
            if not lock.tryLock(0):  # another NIMS window is using it
                continue
            try:
                info = autosave.read_info(path)
                if info is None:
                    autosave.remove(path)
                    continue
                answer = self._ask_recovery(info)
                if answer == "discard":
                    autosave.remove(path)
                elif answer == "recover" and self._recover(path):
                    return True
            finally:
                lock.unlock()
        return False

    def _ask_recovery(self, info: dict) -> str:
        """"recover", "discard" or "later" (keep the copy and ask at the next start)."""
        box = QMessageBox(QMessageBox.Question, APP_NAME,
                          f"NIMS was closed without saving:\n\n{autosave.describe(info)}\n\n"
                          "Recover these changes?", parent=self)
        recover = box.addButton("Recover", QMessageBox.AcceptRole)
        discard = box.addButton("Discard", QMessageBox.DestructiveRole)
        box.addButton("Ask next time", QMessageBox.RejectRole)
        box.setDefaultButton(recover)
        box.exec()
        clicked = box.clickedButton()
        return "recover" if clicked is recover else "discard" if clicked is discard else "later"

    def _recover(self, path: str) -> bool:
        if not self._guard() or not self._confirm_discard():
            return False
        self._use_project_modules((autosave.read_info(path) or {}).get("of"))   # the copy's project, before reading it
        try:
            ws = autosave.load(path)
        except Exception as e:
            QMessageBox.critical(self, APP_NAME, f"Could not recover the workspace:\n{e}")
            self._use_project_modules(self.ws.path)
            return False
        self._set_workspace(ws)
        self.probe_data_blocks()
        self._mark_dirty()  # recovered changes are not saved yet
        self.autosave_now()  # now kept by this session's copy
        autosave.remove(path)
        self.log("recovered the unsaved workspace" + (f" {ws.path}" if ws.path else "") + " (not saved yet)")
        return True
