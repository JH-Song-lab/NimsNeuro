"""Updates: a check for a newer version at start (Help ▸ Updates ▸ Check at start) and when asked for.

The check runs in a thread (nims/framework/core/updates.py). A newer version shows a button in the status bar;
nothing pops up unless the user asked. A check at start that failed is only written to the log.
"""
from __future__ import annotations

import threading

from PySide6.QtCore import QThread, Signal
from PySide6.QtGui import QAction
from PySide6.QtWidgets import QMenu, QMessageBox, QToolButton

from nims.framework.core import updates

from ..dialogs.update_dialog import UpdateDialog
from ..settings import app_settings
from .common import APP_NAME

SETTINGS_KEY = "updates/check_at_start"
STOP_WAIT_MS = 5000


class UpdateThread(QThread):
    done = Signal(object)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.stop = threading.Event()

    def run(self):
        result = updates.check(stop=self.stop)
        if not self.stop.is_set():
            self.done.emit(result)


class UpdateActions:
    def _setup_updates(self):
        self._update_thread: UpdateThread | None = None
        self._update_asked = False      # the user waits for the answer of the running check
        self._update: updates.UpdateCheck | None = None
        self.update_btn = QToolButton()
        self.update_btn.setText("New version available")
        self.update_btn.setToolTip("A newer version of NIMS Neuro is on GitHub. Click: what changed, and update")
        self.update_btn.setStyleSheet("QToolButton { color:white; background:#1e88e5; border:none; "
                                      "border-radius:3px; padding:2px 8px; font-weight:bold; }")
        self.update_btn.clicked.connect(self.show_update)
        self.update_btn.hide()
        self.statusBar().addPermanentWidget(self.update_btn)

    def _updates_menu(self) -> QMenu:
        menu = QMenu(self)
        menu.addAction("Check for updates", self.check_for_updates)
        self.a_check_at_start = QAction("Check at start", menu, checkable=True)
        self.a_check_at_start.setChecked(self._checks_at_start())
        self.a_check_at_start.toggled.connect(
            lambda on: app_settings().setValue(SETTINGS_KEY, "true" if on else "false"))
        menu.addAction(self.a_check_at_start)
        return menu

    @staticmethod
    def _checks_at_start() -> bool:
        return str(app_settings().value(SETTINGS_KEY, "true")).lower() == "true"

    def check_updates_at_start(self):
        """Called once by nims/__main__.py, when the window is open."""
        if self._checks_at_start():
            self._start_update_check()

    def check_for_updates(self):
        """The user asks: the answer is always shown."""
        self._update_asked = True
        self.statusBar().showMessage("Checking for updates…")
        self._start_update_check()

    def _start_update_check(self):
        if self._update_thread is not None:     # its answer counts for both
            return
        self._update_thread = UpdateThread(self)
        self._update_thread.done.connect(self._on_update_checked)
        self._update_thread.start()

    def _on_update_checked(self, result: updates.UpdateCheck):
        thread, self._update_thread = self._update_thread, None
        if thread is None:      # the window was closed meanwhile
            return
        thread.wait()
        thread.deleteLater()
        asked, self._update_asked = self._update_asked, False
        if result.state == updates.FAILED:      # what an earlier check found still holds
            self.log_view.appendPlainText(f"[updates] {result.message}")
        else:
            self._update = result if result.state == updates.AVAILABLE else None
        self.update_btn.setVisible(self._update is not None)
        if not asked:
            return
        self.statusBar().clearMessage()
        if result.state == updates.AVAILABLE:
            self.show_update()
        elif result.state == updates.NEWEST:
            QMessageBox.information(self, APP_NAME, result.message)
        else:
            QMessageBox.warning(self, APP_NAME, result.message)

    def show_update(self):
        """What changed; Update now closes NIMS and starts update_nims.bat."""
        if self._update is None or not UpdateDialog(self._update.changes, self).exec() or not self._guard():
            return
        if not updates.can_start_updater():
            QMessageBox.warning(self, APP_NAME, f"{updates.UPDATER} was not found in {updates.HOME}.")
        elif self.close():
            updates.start_updater()

    def _stop_update_check(self) -> bool:
        """The window closes: end a running check. False when it did not end in time."""
        thread, self._update_thread = self._update_thread, None
        if thread is None:
            return True
        thread.stop.set()
        return thread.wait(STOP_WAIT_MS)
