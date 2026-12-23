"""The update check in the main window: nothing pops up by itself, closing does not wait for the internet, and the
updater starts only after NIMS has closed. (What the check finds out: tests/framework/test_updates.py.)"""
import time
from unittest import mock

from PySide6.QtWidgets import QMessageBox

from helpers.qt import close_window, main_window, pump
from nims.framework.core import updates
from nims.framework.gui.main_window import update_actions
from nims.framework.gui.main_window.update_actions import UpdateActions

NEW = updates.UpdateCheck(updates.AVAILABLE, "new", ["b", "a"])


def answers(result):
    return mock.patch.object(updates, "check", lambda **kw: result)


def at_start(on):
    return mock.patch.object(UpdateActions, "_checks_at_start", staticmethod(lambda: on))


def test_check_at_start_only_shows_the_button():
    w = main_window()
    with answers(NEW), at_start(False):
        w.check_updates_at_start()
        assert w._update_thread is None
    with answers(NEW), at_start(True), mock.patch.object(update_actions, "UpdateDialog") as dialog:
        assert not w.update_btn.isVisible()
        w.check_updates_at_start()
        assert pump(lambda: w.update_btn.isVisible())
        assert not dialog.called
    with answers(updates.UpdateCheck(updates.FAILED, "no internet")), mock.patch.object(QMessageBox, "warning") as box:
        w._start_update_check()
        assert pump(lambda: "no internet" in w.log_view.toPlainText())
        assert not box.called and w.update_btn.isVisible()      # what was found before still holds
        w.check_for_updates()                                   # asked by the user: answered
        assert pump(lambda: box.called)
    close_window(w)


def test_closing_stops_the_check():
    def waits(stop):
        stop.wait(60)
        return NEW
    w = main_window()
    with mock.patch.object(updates, "check", waits):
        w._start_update_check()
        thread = w._update_thread
        assert pump(thread.isRunning)
        start = time.monotonic()
        assert w.close() and not w.still_computing
        assert time.monotonic() - start < 5 and not thread.isRunning()


def test_updater_starts_only_when_nims_closed():
    w = main_window()
    w._update = NEW
    started = []
    with mock.patch.object(update_actions, "UpdateDialog") as dialog, \
            mock.patch.object(updates, "can_start_updater", lambda: True), \
            mock.patch.object(updates, "start_updater", lambda: started.append(w.isVisible())):
        dialog.return_value.exec.return_value = 0       # Later
        w.show_update()
        assert w.isVisible() and not started
        dialog.return_value.exec.return_value = 1       # Update now, but Cancel at "Save changes?"
        with mock.patch.object(w, "_confirm_discard", lambda: False):
            w.show_update()
        assert w.isVisible() and not started
        w.dirty = False
        w.show_update()
        assert started == [False]
