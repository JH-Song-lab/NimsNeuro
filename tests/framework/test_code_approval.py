"""Code approval (nims/framework/core/code_approval.py): a Python block runs only code approved on this PC — the
user's own (written in its window), the app's own (defaults, examples), or code the user read and approved."""
import json
import os
import tempfile

import numpy as np
from PySide6.QtCore import QPointF

from helpers.qt import close_window, main_window, pump
from nims.framework.core import code_approval, load_plugins
from nims.framework.core.registry import PROCESSORS

from nims.framework.graph import examples
from nims.framework.graph import foreach as F
from nims.framework.graph import model as M
from nims.framework.graph.engine import Engine, EvalError
from nims.framework.graph.foreach_run import check_frame
from nims.framework.graph.serialize import Workspace
from nims.modules.processor.custom.python_block import DEFAULT_CODE, EXAMPLES

load_plugins()


def _code(tag: str) -> str:
    """Code nobody approved yet (unique per test)."""
    return f"# {tag} {os.urandom(4).hex()}\nreturn x.data * 3\n"


def _graph(code: str):
    g = M.Graph()
    src = g.add_node(M.ProcessorNode("Signal generator", {"n_channels": 1, "duration": 0.1, "fs": 1000.0}))
    py = g.add_node(M.ProcessorNode("Python", {"code": code}))
    below = g.add_node(M.ProcessorNode("Expression", {"formula": "x + 1"}))
    g.connect(src, "out", py, "in1")
    g.connect(py, "out", below, "x")
    return g, py, below


def test_the_fingerprint_is_the_code_itself():
    a = "return x\n"
    assert code_approval.fingerprint(a) == code_approval.fingerprint("return x\r\n")
    assert code_approval.fingerprint(a) != code_approval.fingerprint("return  x\n")


def test_unapproved_code_does_not_run_and_stops_the_blocks_below():
    code = _code("engine")
    g, py, below = _graph(code)
    eng = Engine(log=lambda m: None, commit=False)
    for node in (py, below):
        try:
            eng.evaluate(g, node, inputs=False)
            raise AssertionError("ran unapproved code")
        except EvalError as e:
            assert "approved" in str(e)
    code_approval.approve(code)
    out = eng.evaluate(g, below, inputs=False)["outputs"]["out"]
    src = eng.evaluate(g, next(n for n in g.nodes.values() if n.title == "Signal generator"), inputs=False)
    assert np.allclose(out.data, np.asarray(src["outputs"]["out"].data) * 3 + 1, atol=1e-4)
    g2, py2, _ = _graph(code + " ")                     # changed by one character: not approved
    assert code_approval.unapproved([py2]) == [py2]


def test_the_apps_own_code_runs_without_approval():
    for code in [DEFAULT_CODE] + [c for _, c in EXAMPLES]:
        assert code_approval.is_approved(code)
    g, py, below = _graph(DEFAULT_CODE)
    Engine(log=lambda m: None, commit=False).evaluate(g, below, inputs=False)


def test_a_workspace_never_carries_an_approval():
    code = _code("workspace")
    g, py, _ = _graph(code)
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "w.nimsws")
        Workspace(g, path).save()
        text = open(path, encoding="utf-8").read()
        assert code_approval.fingerprint(code) not in text and "approv" not in text.lower()
        back = Workspace.load(path).graph
        assert len(code_approval.unapproved(back.iter_all())) == 1
    record = code_approval.store_path()
    assert not os.path.exists(record) or code_approval.fingerprint(code) not in json.load(open(record))["approved"]


def test_a_for_each_frame_refuses_to_run_unapproved_code_before_any_file():
    g = M.Graph()
    fr = F.new_frame(g, pattern="")
    fr.set_source(mode=M.ForEachNode.NONE)
    gen = fr.inner.add_node(M.ProcessorNode("Signal generator", {"n_channels": 1, "duration": 0.1}))
    py = fr.inner.add_node(M.ProcessorNode("Python", {"code": _code("frame")}))
    fr.inner.connect(gen, "out", py, "in1")
    fr.set_sweep(gen.id, "seed", [1, 2])
    assert any("not been approved" in p for p in check_frame(fr))
    code_approval.approve(py.params.code)
    assert not check_frame(fr)


def test_the_window_shows_unapproved_code_read_only_until_approved_and_approves_what_the_user_writes():
    code = _code("window")
    w = main_window()
    try:
        src = w.add_processor("Signal generator", QPointF(0, 0))
        py = w.add_processor("Python", QPointF(300, 0))
        w.graph.connect(src, "out", py, "in1")
        py.set_params(PROCESSORS["Python"].params_cls(code=code))     # code from elsewhere
        win = w.open_viewer(py)
        pump(timeout=0.5)
        assert win.editor.isReadOnly() and not win.approve_box.isHidden() and not win.run_btn.isEnabled()
        win.approve()
        assert code_approval.is_approved(code) and not win.editor.isReadOnly() and win.approve_box.isHidden()
        assert pump(lambda: "Result" in win.result.text(), timeout=20)
        mine = code.replace("* 3", "* 4")                               # the user changes it and runs it
        win.set_code(mine)
        assert code_approval.is_approved(mine) and py.params.code == mine
        win.close()
    finally:
        close_window(w)


def test_opening_an_example_shipped_with_the_app_approves_its_code_and_other_workspaces_are_flagged():
    code = _code("example")
    g, py, _ = _graph(code)
    code_approval.approve(code)                                         # the author's PC
    info = examples.save_as_example(Workspace(g), "Approval demo")     # into the (test) examples folder
    before = os.environ[code_approval.ENV]
    os.environ[code_approval.ENV] = os.path.join(tempfile.mkdtemp(), "other_pc.json")   # a PC that never saw it
    w = main_window()
    try:
        assert not code_approval.is_approved(code)
        w.open_workspace(info["path"])
        assert code_approval.is_approved(code)
        other = _code("elsewhere")
        g2, _, _ = _graph(other)
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "w.nimsws")
            Workspace(g2, path).save()
            w.dirty = False
            w.open_workspace(path)
            assert not code_approval.is_approved(other)
            assert "not approved on this PC" in w.log_view.toPlainText()
    finally:
        close_window(w)
        os.environ[code_approval.ENV] = before


def test_keys_cannot_change_read_only_code_and_ctrl_enter_does_not_run_it():
    """Enter / Tab in the read-only window of unapproved code change nothing; Ctrl+Enter does not run or approve it."""
    from PySide6.QtCore import Qt
    from PySide6.QtGui import QKeyEvent
    code = _code("keys")
    w = main_window()
    try:
        src = w.add_processor("Signal generator", QPointF(0, 0))
        py = w.add_processor("Python", QPointF(300, 0))
        w.graph.connect(src, "out", py, "in1")
        py.set_params(PROCESSORS["Python"].params_cls(code=code))
        win = w.open_viewer(py)
        pump(timeout=0.3)
        for key in (Qt.Key_Return, Qt.Key_Tab):
            win.editor.keyPressEvent(QKeyEvent(QKeyEvent.KeyPress, key, Qt.NoModifier))
        assert not win.dirty
        win.editor.keyPressEvent(QKeyEvent(QKeyEvent.KeyPress, Qt.Key_Return, Qt.ControlModifier))
        pump(timeout=0.3)
        assert not code_approval.is_approved(code) and py.params.code == code
        win.close()
    finally:
        close_window(w)


def test_unapproved_code_cannot_become_an_example():
    """Examples count as the app's own code, so a workspace with code not approved here is not saved as one."""
    g, py, _ = _graph(_code("as example"))
    try:
        examples.save_as_example(Workspace(g), "Not mine")
        raise AssertionError("saved unapproved code as an example")
    except ValueError as e:
        assert "not approved" in str(e)
    assert not examples.exists("Not mine")
    code_approval.approve(py.params.code)
    assert examples.save_as_example(Workspace(g), "Mine now")["path"]
