"""The Leave group button on the canvas: there exactly while a group is open, however it was opened or left."""
from PySide6.QtCore import QPointF, Qt
from PySide6.QtTest import QTest

from helpers.qt import add_sample, close_window, main_window
from nims.framework.gui.canvas.leave_group import LeaveGroupButton
from nims.framework.graph import grouping
from nims.framework.graph.serialize import Workspace


def test_leave_group_button():
    w = main_window()
    button: LeaveGroupButton = w.view.leave_group
    a, b = add_sample(w, "signal"), add_sample(w, "signal", QPointF(0, 300))
    inner = grouping.group_nodes(w.graph, {a.id, b.id}, "Inner")
    w.flush_history()
    outer = grouping.group_nodes(w.graph, {inner.id}, "Outer")
    w.flush_history()
    assert not button.isVisible()
    w.enter_group(outer)
    w.enter_group(inner)
    assert button.isVisible() and "Inner" in button.text()
    QTest.mouseClick(button, Qt.LeftButton)             # one level at a time
    assert w.graph is outer.inner and button.isVisible() and "Outer" in button.text()
    QTest.mouseClick(button, Qt.LeftButton)
    assert w.graph is w.ws.graph and not button.isVisible()
    w.enter_group(outer)
    w.undo()                                            # the open group disappears
    assert w.graph is w.ws.graph and not button.isVisible()
    w.enter_group(inner)
    w._set_workspace(Workspace())                       # another workspace is opened
    assert not button.isVisible()
    close_window(w)
