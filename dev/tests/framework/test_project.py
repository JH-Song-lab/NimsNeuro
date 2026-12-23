"""Project folders: create / number / find the workspace, and the Save-block file name (offscreen Qt)."""
import os
import tempfile

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication  # noqa: E402

from nims.framework.core import load_plugins  # noqa: E402
from nims.framework.graph import model as M  # noqa: E402
from nims.framework.graph import project  # noqa: E402
from nims.framework.graph.serialize import Workspace  # noqa: E402

load_plugins()


def _app():
    return QApplication.instance() or QApplication([])


def test_create_numbers_taken_names_and_find_workspace():
    root = tempfile.mkdtemp()
    p1 = project.create(root, "Rabbit week2")
    assert p1 == os.path.join(root, "Rabbit week2", "Rabbit week2.nimsws")
    assert all(os.path.isdir(os.path.join(root, "Rabbit week2", s)) for s in project.SUBFOLDERS)
    Workspace(path=p1).save()
    p2 = project.create(root, "Rabbit week2")
    assert p2 == os.path.join(root, "Rabbit week2 (2)", "Rabbit week2 (2).nimsws")
    os.makedirs(os.path.join(root, "Rabbit week2 (3)"))
    assert project.free_folder_name(root, "Rabbit week2 (2)") == "Rabbit week2 (4)"
    # the folder or the file opens the same workspace
    assert project.find_workspace(os.path.join(root, "Rabbit week2")) == p1
    assert project.find_workspace(p1) == p1
    assert project.find_workspace(os.path.join(root, "Rabbit week2 (3)")) is None
    # an old workspace with another name inside a folder is still found
    old = os.path.join(root, "old")
    os.makedirs(old)
    Workspace(path=os.path.join(old, "analysis.nimsws")).save()
    assert project.find_workspace(old) == os.path.join(old, "analysis.nimsws")


def test_names():
    assert project.name_error("ok name_1")== ""
    assert project.name_error("a/b") and project.name_error("con") and project.name_error("x.") and project.name_error(" ")
    d = tempfile.mkdtemp()
    open(os.path.join(d, "spikes.npz"), "w").close()
    assert project.free_file_path(os.path.join(d, "spikes.npz")) == os.path.join(d, "spikes (2).npz")
    assert project.free_file_path(os.path.join(d, "other.npz"), [os.path.join(d, "other.npz")]) == \
        os.path.join(d, "other (2).npz")


def test_save_dialog_marks_a_taken_name_red_without_asking():
    _app()
    from nims.framework.gui.dialogs.project_dialog import ProjectSaveDialog
    root = tempfile.mkdtemp()
    project.create(root, "exp")
    dlg = ProjectSaveDialog(None, "exp", root)
    assert dlg.final_name() == "exp (2)" and "exp (2)" in dlg.note.text() and dlg.name.styleSheet()
    dlg.name.setText("fresh")
    assert dlg.final_name() == "fresh" and not dlg.note.text() and not dlg.name.styleSheet()
    dlg.name.setText("bad:name")
    assert not dlg.buttons.button(dlg.buttons.StandardButton.Save).isEnabled()


def test_open_dialog_accepts_a_project_folder():
    _app()
    from nims.framework.gui.dialogs.project_dialog import WorkspaceOpenDialog
    root = tempfile.mkdtemp()
    ws = project.create(root, "exp")
    Workspace(path=ws).save()
    dlg = WorkspaceOpenDialog(None, root)
    dlg.selectFile(os.path.dirname(ws))
    dlg.accept()
    assert dlg.workspace == ws and dlg.result() == dlg.DialogCode.Accepted


def test_save_block_takes_a_name_and_writes_into_results():
    _app()
    from nims.framework.gui.dialogs.sink_dialog import SinkDialog
    root = tempfile.mkdtemp()
    ws = project.create(root, "exp")
    results = project.subfolder(ws, project.RESULTS)
    open(os.path.join(results, "spikes.npz"), "w").close()
    node = M.SinkNode("save")
    dlg = SinkDialog(node, results, None, taken=[os.path.join(results, "lfp.npz")])
    dlg.name_edit.setText("spikes")
    assert dlg.final_path() == os.path.join(results, "spikes (2).npz") and "spikes (2).npz" in dlg.note.text()
    dlg.name_edit.setText("lfp")          # another Save block's file
    assert dlg.final_path() == os.path.join(results, "lfp (2).npz")
    dlg.name_edit.setText("new")
    assert dlg.final_path() == os.path.join(results, "new.npz") and not dlg.note.text()
    dlg._accept()
    mode, path, title = dlg.values()
    assert (mode, path, title) == ("save", os.path.join(results, "new.npz"), "new")
    # the block's own existing file is not numbered when the dialog is opened again
    node.path = os.path.join(results, "spikes.npz")
    again = SinkDialog(node, results, None)
    assert again.name_edit.text() == "spikes" and again.final_path() == node.path


def test_unsaved_workspace_creates_the_project_on_ok():
    _app()
    from nims.framework.gui.dialogs.sink_dialog import SinkDialog
    root = tempfile.mkdtemp()
    made = {}

    def ensure():
        made["ws"] = project.create(root, "later")
        return project.subfolder(made["ws"], project.RESULTS)
    dlg = SinkDialog(M.SinkNode("save"), None, None, ensure)
    dlg.name_edit.setText("out")
    assert dlg.final_path() == "" and "not saved yet" in dlg.where.text()
    dlg._accept()
    assert dlg.values()[1] == os.path.join(root, "later", "results", "out.npz")
