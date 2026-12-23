"""Autosave: recovery copies of the unsaved workspace and recovery after a crash (GUI offscreen)."""
import os
import tempfile

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication

from nims.framework.core import load_plugins
from nims.framework.graph import autosave
from nims.framework.graph import model as M
from nims.framework.graph.serialize import Workspace

APP = QApplication.instance() or QApplication([])
load_plugins()

from nims.framework.gui.main_window import MainWindow  # noqa: E402  (needs the QApplication)


def _clear_recovery_folder():
    for p in autosave.recovery_files():
        autosave.remove(p)


def test_recovery_copy_round_trip_keeps_paths():
    _clear_recovery_folder()
    with tempfile.TemporaryDirectory() as tmp:
        raw = os.path.join(tmp, "data", "raw.npz")
        g = M.Graph()
        d = g.add_node(M.DataNode(path=raw))
        s = g.add_node(M.SinkNode("save", path=os.path.join(tmp, "out.npz")))
        g.add_node(M.ProcessorNode("Frequency filter"))
        ws = Workspace(g, os.path.join(tmp, "w.nimsws"))
        path = autosave.new_session_path()
        text = autosave.write(ws, path)
        assert autosave.write(ws, path, last=text) == text  # unchanged: nothing rewritten
        info = autosave.read_info(path)
        assert info["of"] == ws.path and info["blocks"] == 3 and "w.nimsws (3 blocks" in autosave.describe(info)
        back = autosave.load(path)
        assert back.path == ws.path  # saving the recovered workspace writes the original file
        assert os.path.normcase(back.graph.nodes[d.id].path) == os.path.normcase(os.path.normpath(raw))
        assert os.path.normcase(back.graph.nodes[s.id].path) == os.path.normcase(os.path.join(tmp, "out.npz"))
        assert autosave.recovery_files() == [path]
        autosave.remove(path)
        assert autosave.recovery_files() == []


def test_window_autosaves_and_recovers_after_a_crash():
    _clear_recovery_folder()
    with tempfile.TemporaryDirectory() as tmp:
        a = MainWindow()
        assert not a.autosave_now()  # nothing unsaved
        node = a.graph.add_node(M.ProcessorNode("Frequency filter"))
        assert a.dirty and a.autosave_now() and not a.autosave_now()  # second time: unchanged
        assert autosave.recovery_files() == [a._autosave_path]
        # saving removes the copy; the next change makes a new one
        a.ws.path = os.path.join(tmp, "w.nimsws")
        assert a.save_workspace() and autosave.recovery_files() == []
        node.title = "Edited"
        a.graph.emit("node_changed", node=node)
        assert a.dirty and a.autosave_now()
        # another window does not take over a copy that a running window holds
        b = MainWindow()
        b._ask_recovery = lambda info: (_ for _ in ()).throw(AssertionError("asked about a live session"))
        assert not b.offer_recovery()
        # "crash": the process is gone (lock released) but the copy stays
        a._autosave_timer.stop()
        a._autosave_lock.unlock()
        asked = []
        b._ask_recovery = lambda info: asked.append(info) or "later"
        assert not b.offer_recovery() and len(asked) == 1 and len(autosave.recovery_files()) == 1
        b._ask_recovery = lambda info: "recover"
        assert b.offer_recovery()
        assert b.ws.path == a.ws.path and b.dirty
        assert [n.title for n in b.graph.nodes.values()] == ["Edited"]
        assert autosave.recovery_files() == [b._autosave_path]  # now kept by b's own copy
        b.dirty = False
        b.close()
        assert autosave.recovery_files() == []  # closed normally: no copy left
        # "Discard" removes a crashed copy
        c = MainWindow()
        c.graph.add_node(M.ProcessorNode("Frequency filter"))
        c.autosave_now()
        c._autosave_lock.unlock()
        d = MainWindow()
        d._ask_recovery = lambda info: "discard"
        assert not d.offer_recovery() and autosave.recovery_files() == []
        for w in (a, c, d):
            w.dirty = False
            w.close()
