"""Example workspaces made by the user: saving one copies the files it links into it (so it opens anywhere), it is
locked (opening gives an untitled copy, the example stays unchanged), replacing one asks first, Help ▸ Examples
lists them, and the examples folder ships with NIMS."""
import json
import os
import shutil
import tempfile

import numpy as np

from helpers.foreach import write_recs
from nims.framework.core import load_plugins
from nims.framework.datatype import SignalData
from nims.framework.graph import examples
from nims.framework.graph import foreach as F
from nims.framework.graph import model as M
from nims.framework.graph.serialize import Workspace

load_plugins()


def _workspace(src):
    """A workspace using files outside any example: a data block's recording, a For-each frame's folder."""
    rec = os.path.join(src, "rec.npz")
    SignalData(data=np.zeros((2, 100), np.float32), fs=1000.0, channels=[1, 2]).save(rec)
    loop = os.path.join(src, "loop")
    os.makedirs(loop)
    write_recs(loop, n=2)
    ws = Workspace()
    d = ws.graph.add_node(M.DataNode(path=rec))
    ram = ws.graph.add_node(M.SinkNode("ram"))
    ws.graph.connect(d, "out", ram, "in")
    F.new_frame(ws.graph, pos=(0, 300), pattern=os.path.join(loop, "*.npz"))
    return ws


def test_saving_copies_the_linked_files_and_the_example_opens_anywhere():
    src, root = tempfile.mkdtemp(), tempfile.mkdtemp()
    ws = _workspace(src)
    info = examples.save_as_example(ws, "Demo", folder=root)
    assert info["path"] == os.path.join(root, "Demo", "Demo.nimsws") and info["files"] == 3
    saved = json.load(open(info["path"], encoding="utf-8"))
    assert saved["locked"] is True
    assert os.path.exists(os.path.join(root, "Demo", "data", "rec.npz"))
    assert len(os.listdir(os.path.join(root, "Demo", "data", "For each file"))) == 2
    # moved to another PC (folder): every path still resolves inside the example
    moved = os.path.join(tempfile.mkdtemp(), "elsewhere")
    shutil.copytree(os.path.join(root, "Demo"), moved)
    shutil.rmtree(src)
    back = Workspace.load(os.path.join(moved, "Demo.nimsws"))
    assert back.locked
    data = next(n for n in back.graph.nodes.values() if type(n) is M.DataNode)
    assert data.path.startswith(moved) and os.path.exists(data.path)
    frame = next(n for n in back.graph.nodes.values() if isinstance(n, M.ForEachNode))
    assert [os.path.basename(f) for f in frame.resolved_files()] == ["rec0.npz", "rec1.npz"]
    assert examples.list_examples(root) == [("Demo", info["path"])]


def test_a_loop_folder_of_recordings_with_sidecars_is_found_again_in_the_example():
    """CSV recordings with "<name>.events.csv" next to them: the loop takes the recordings, not the sidecars, and
    the example (each recording in a folder of its own with its sidecar) finds the same recordings."""
    import pandas as pd
    src, root = tempfile.mkdtemp(), tempfile.mkdtemp()
    loop = os.path.join(src, "loop")
    os.makedirs(loop)
    for i in range(2):
        pd.DataFrame({"time": np.arange(50) / 1000.0, "ch1": np.zeros(50)}).to_csv(
            os.path.join(loop, f"rec{i}.csv"), index=False)
        pd.DataFrame({"time": [0.01], "label": ["stim"]}).to_csv(os.path.join(loop, f"rec{i}.events.csv"), index=False)
    ws = Workspace()
    fr = F.new_frame(ws.graph, pos=(0, 0), pattern=os.path.join(loop, "*.csv"))
    assert [os.path.basename(f) for f in fr.resolved_files()] == ["rec0.csv", "rec1.csv"]
    info = examples.save_as_example(ws, "Csv", folder=root)
    back = Workspace.load(info["path"])
    frame = next(n for n in back.graph.nodes.values() if isinstance(n, M.ForEachNode))
    files = frame.resolved_files()
    assert [os.path.basename(f) for f in files] == ["rec0.csv", "rec1.csv"]
    assert all(os.path.exists(f[:-4] + ".events.csv") for f in files)


def test_opening_an_example_gives_an_untitled_copy_and_replacing_asks():
    from PySide6.QtWidgets import QInputDialog, QMessageBox
    from helpers.qt import close_window, main_window
    root = os.environ[examples.ENV]
    path = examples.save_as_example(_workspace(tempfile.mkdtemp()), "Locked demo")["path"]
    before = open(path, encoding="utf-8").read()
    w = main_window()
    real_text, real_question = QInputDialog.getText, QMessageBox.question
    try:
        w.fill_examples_menu(w.examples_menu)
        names = [a.text() for a in w.examples_menu.actions()]
        assert "Locked demo" in names
        w.examples_menu.actions()[names.index("Locked demo")].trigger()
        assert w.ws.path is None and w.ws.example == "Locked demo" and not w.ws.locked
        assert "Example: Locked demo (locked" in w.windowTitle()
        w.ws.graph.add_node(M.SinkNode("ram"))                     # edit the copy …
        assert open(path, encoding="utf-8").read() == before        # … the example is unchanged
        # saving under its name replaces it only after a yes
        QInputDialog.getText = staticmethod(lambda *a, **k: ("Locked demo", True))
        QMessageBox.question = staticmethod(lambda *a, **k: QMessageBox.Cancel)
        w.save_as_example()
        assert open(path, encoding="utf-8").read() == before
        QMessageBox.question = staticmethod(lambda *a, **k: QMessageBox.Yes)
        w.save_as_example()
        assert open(path, encoding="utf-8").read() != before and json.load(open(path, encoding="utf-8"))["locked"]
        assert "saved the example 'Locked demo' (locked)" in w.log_view.toPlainText()
    finally:
        QInputDialog.getText, QMessageBox.question = real_text, real_question
        close_window(w)
        shutil.rmtree(os.path.join(root, "Locked demo"), ignore_errors=True)


def test_the_examples_folder_ships_with_nims():
    import importlib.util
    here = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    spec = importlib.util.spec_from_file_location("make_release", os.path.join(here, "tools", "make_release.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert "app" in mod.INCLUDE and os.path.isfile(os.path.join(os.path.dirname(here), "app", "examples", "README.md"))
    assert 'robocopy "%~dp0app\\examples"' in open(os.path.join(os.path.dirname(here), "install_nims.bat"), encoding="utf-8").read()
