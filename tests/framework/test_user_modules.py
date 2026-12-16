"""Module files outside nims/modules (module library, a project's modules folder): folder = menu, problems are
reported instead of raised, names of built-ins are refused, a project's module hides the library's one until the
project is closed, and opening a project loads its modules before its workspace."""
import os
import tempfile
import textwrap

from nims.framework.core import load_plugins, user_modules
from nims.framework.core.registry import PROCESSORS
from nims.framework.graph import project
from nims.framework.io.writer_registry import WRITERS

load_plugins()

BLOCK = '''
from dataclasses import dataclass
from nims.api import SignalData, param, processor

@dataclass
class P:
    k: float = param(1.0, label="k")

@processor("{name}", inputs={{"in": SignalData}}, outputs={{"out": SignalData}}, params=P)
def run(p, **inputs):
    """{doc}"""
    return inputs["in"]
'''


def _write(folder, rel, text, approve=True):
    """A module file; approved on this PC unless approve=False (someone else's)."""
    path = os.path.join(folder, *rel.split("/"))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(textwrap.dedent(text).lstrip("\n"))
    if approve:
        user_modules.approve_files([path])
    return path


def _block(name, doc="test block"):
    return BLOCK.format(name=name, doc=doc)


def _clean():
    user_modules.load_project(None)
    user_modules.unload(user_modules.LIBRARY)
    user_modules.take_messages()


def test_folder_is_menu_and_private_files_are_skipped():
    lib = tempfile.mkdtemp()
    _write(lib, "processor/spike/um_block.py", _block("UM spike block"))
    _write(lib, "editor/um_edit.py", _block("UM editor block"))
    _write(lib, "processor/my_tools/um_tool.py", _block("UM tool block"))
    _write(lib, "_helper.py", "raise RuntimeError('private files are not loaded')\n")
    _write(lib, "processor/_wip/um_wip.py", "raise RuntimeError('private folders are not loaded')\n")
    try:
        user_modules.load_library(lib)
        assert PROCESSORS["UM spike block"].category == "Spike"
        assert PROCESSORS["UM editor block"].category == "Data Editor"
        assert PROCESSORS["UM tool block"].category == "My tools"
        msgs = user_modules.take_messages()
        assert msgs == [(False, f"Loaded 3 module(s) from {lib}")]
    finally:
        _clean()
    assert "UM spike block" not in PROCESSORS


def test_broken_modules_are_reported_not_raised():
    proj = tempfile.mkdtemp()
    broken_path = _write(proj, "processor/filter/um_broken.py", _block("UM half registered") + "\nx = 1 / 0\n")
    _write(proj, "processor/filter/um_syntax.py", "def f(:\n    pass\n")
    _write(proj, "processor/filter/um_empty.py", "X = 1\n")
    try:
        user_modules.load_project(proj)
        msgs = user_modules.take_messages()
        problems = [t for bad, t in msgs if bad]
        broken = next(t for t in problems if "um_broken.py" in t)
        with open(broken_path, encoding="utf-8") as f:
            line = len(f.read().splitlines())                          # the last line divides by zero
        assert broken.startswith("Could not load module ") and f"line {line}: ZeroDivisionError" in broken
        assert "UM half registered" not in PROCESSORS      # what it registered before failing is undone
        assert any("um_syntax.py" in t and "line 1: SyntaxError" in t for t in problems)
        assert any("um_empty.py" in t and "registers nothing" in t for t in problems)
    finally:
        _clean()


def test_names_of_built_ins_are_refused():
    builtin, builtin_writer = PROCESSORS["Frequency filter"], next(iter(WRITERS.values()))
    proj = tempfile.mkdtemp()
    _write(proj, "processor/filter/um_clash.py", _block("Frequency filter") + "\n" + _block("UM kept"))
    _write(proj, "writer/um_writer.py", f'''
        from nims.api import writer
        @writer("{builtin_writer.name}", extension="xyz")
        def w(obj, path):
            pass
        ''')
    try:
        user_modules.load_project(proj)
        assert PROCESSORS["Frequency filter"] is builtin and "UM kept" in PROCESSORS
        assert WRITERS[builtin_writer.name] is builtin_writer
        problems = [t for bad, t in user_modules.take_messages() if bad]
        assert any("“Frequency filter”" in t and "built-in" in t for t in problems)
        assert any(f"“{builtin_writer.name}”" in t for t in problems)
        user_modules.load_project(None)
        assert PROCESSORS["Frequency filter"] is builtin and "UM kept" not in PROCESSORS
    finally:
        _clean()


def test_project_module_hides_the_library_one_until_closed():
    lib, proj = tempfile.mkdtemp(), tempfile.mkdtemp()
    _write(lib, "processor/spike/shared.py", _block("UM shared", "library"))
    _write(lib, "processor/spike/z_again.py", _block("UM shared", "second library file"))   # loaded after shared.py
    _write(proj, "processor/spike/shared.py", _block("UM shared", "project"))
    _write(proj, "processor/spike/own.py", _block("UM project only"))
    try:
        user_modules.load_library(lib)
        assert PROCESSORS["UM shared"].doc == "library"                 # the second file with that name is refused
        assert any("already used by module" in t for bad, t in user_modules.take_messages() if bad)
        user_modules.load_project(proj)
        assert PROCESSORS["UM shared"].doc == "project" and "UM project only" in PROCESSORS
        assert user_modules.project_dir() == proj
        user_modules.load_project(None)
        assert PROCESSORS["UM shared"].doc == "library" and "UM project only" not in PROCESSORS
        assert user_modules.project_dir() is None
    finally:
        _clean()


def test_opening_a_project_loads_its_modules_before_the_workspace():
    from helpers.qt import close_window, main_window
    from nims.framework.graph import model as M
    from nims.framework.graph.serialize import Workspace
    from nims.framework.gui.windows import WINDOWS

    ws_path = project.create(tempfile.mkdtemp(), "um project")
    _write(project.modules_dir(ws_path), "processor/spike/um_saved.py", _block("UM saved block"))
    _write(project.modules_dir(ws_path), "processor/spike/um_saved_window.py", '''
        from nims.api.gui import ViewerWindow, register_window

        @register_window("UM saved block")
        class UMWindow(ViewerWindow):
            pass
        ''')
    _write(project.modules_dir(ws_path), "processor/spike/um_bad.py", "raise ValueError('bad module')\n")
    w = main_window()
    try:
        user_modules.load_project(project.modules_dir(ws_path))
        ws = Workspace(path=ws_path)
        node = M.ProcessorNode("UM saved block")
        node.params.k = 5.0
        ws.graph.add_node(node)
        ws.save()
        user_modules.load_project(None)
        user_modules.take_messages()

        w.open_workspace(ws_path)
        opened = next(n for n in w.ws.graph.iter_all() if isinstance(n, M.ProcessorNode))
        assert opened.spec is not None and opened.params.k == 5.0     # settings kept
        assert "bad module" in w.log_view.toPlainText() and not w.log_dock.isHidden()
        assert WINDOWS["UM saved block"].__name__ == "UMWindow"        # its window file: loaded with the GUI
        w.new_workspace()
        assert "UM saved block" not in PROCESSORS and "UM saved block" not in WINDOWS
    finally:
        close_window(w)
        _clean()


# --- approval: a project's module files run only when their code is approved on this PC -------------------------
def _marking_block(name, marker):
    """A block whose file leaves `marker` behind when it runs (unique text: nobody approved it yet)."""
    return _block(name) + f"\nopen({marker!r}, 'w').close()\n# {os.urandom(4).hex()}\n"


def test_unapproved_project_modules_do_not_run_until_approved():
    from nims.framework.core import code_approval
    proj, lib, tmp = tempfile.mkdtemp(), tempfile.mkdtemp(), tempfile.mkdtemp()
    marker = os.path.join(tmp, "ran")
    path = _write(proj, "processor/spike/um_theirs.py", _marking_block("UM theirs", marker), approve=False)
    try:
        user_modules.load_project(proj)
        assert not os.path.exists(marker) and "UM theirs" not in PROCESSORS
        assert user_modules.waiting() == [path] and user_modules.unapproved_files(proj) == [path]
        assert any(bad and "not approved" in t and "um_theirs.py" in t for bad, t in user_modules.take_messages())
        user_modules.approve_files(user_modules.waiting())
        user_modules.load_project(proj)
        assert os.path.exists(marker) and "UM theirs" in PROCESSORS and user_modules.waiting() == []
        os.remove(marker)
        with open(path, "a", encoding="utf-8") as f:                 # changed by someone: asked again
            f.write("\n# one more line\n")
        user_modules.load_project(proj)
        assert not os.path.exists(marker) and "UM theirs" not in PROCESSORS and user_modules.waiting() == [path]
        user_modules.load_project(None)
        assert user_modules.waiting() == []
        # the module library is this PC's user's own folder: it loads without asking
        _write(lib, "processor/spike/um_mine.py", _marking_block("UM mine", marker), approve=False)
        user_modules.load_library(lib)
        assert os.path.exists(marker) and "UM mine" in PROCESSORS
        assert not code_approval.is_approved(user_modules.read_text(os.path.join(lib, "processor/spike/um_mine.py")))
    finally:
        _clean()


def test_opening_a_project_asks_about_its_unapproved_modules_before_running_them():
    from helpers.qt import close_window, main_window
    from nims.framework.graph import model as M
    from nims.framework.graph.serialize import Workspace

    tmp = tempfile.mkdtemp()
    marker = os.path.join(tmp, "ran")
    ws_path = project.create(tmp, "um shared project")
    mods = project.modules_dir(ws_path)
    path = _write(mods, "processor/spike/um_given.py", _marking_block("UM given block", marker), approve=False)
    user_modules.approve_files([path])                    # the author's PC: make the workspace with the block
    user_modules.load_project(mods)
    ws = Workspace(path=ws_path)
    node = M.ProcessorNode("UM given block")
    node.params.k = 7.0
    ws.graph.add_node(node)
    ws.save()
    _clean()
    os.remove(marker)
    from nims.framework.core import code_approval
    before = os.environ[code_approval.ENV]
    os.environ[code_approval.ENV] = os.path.join(tempfile.mkdtemp(), "other_pc.json")   # a PC that never saw it
    w = main_window()
    asked = []
    try:
        w.ask_module_approval = lambda folder, files: asked.append(files) or False   # "Open without them"
        w.open_workspace(ws_path)
        assert asked == [[path]] and not os.path.exists(marker) and "UM given block" not in PROCESSORS
        assert "not approved" in w.log_view.toPlainText()
        w.dirty = False

        def approve(folder, files):                                          # "Approve and load"
            asked.append(files)
            user_modules.approve_files(files)
            return True
        w.ask_module_approval = approve
        w.open_workspace(ws_path)
        assert len(asked) == 2 and os.path.exists(marker)
        opened = next(n for n in w.ws.graph.iter_all() if isinstance(n, M.ProcessorNode))
        assert opened.spec is not None and opened.params.k == 7.0      # loaded before the workspace: settings kept
        w.dirty = False
        w.open_workspace(ws_path)                                            # approved: not asked again
        assert len(asked) == 2
    finally:
        close_window(w)
        os.environ[code_approval.ENV] = before
        _clean()


def test_the_dialog_approves_the_code_it_showed():
    """A file changed after the dialog showed it stays unapproved (what is approved is what was read)."""
    from helpers.qt import APP  # noqa: F401  (a QApplication)
    from nims.framework.core import code_approval
    from nims.framework.gui.dialogs.module_approval_dialog import ModuleApprovalDialog
    proj = tempfile.mkdtemp()
    a = _write(proj, "processor/spike/um_a.py", _marking_block("UM a", os.path.join(proj, "a")), approve=False)
    b = _write(proj, "processor/spike/um_b.py", _marking_block("UM b", os.path.join(proj, "b")), approve=False)
    dlg = ModuleApprovalDialog(proj, [a, b])
    assert dlg.code.toPlainText() == user_modules.read_text(a) and dlg.code.isReadOnly()
    dlg.list.setCurrentRow(1)
    assert dlg.code.toPlainText() == user_modules.read_text(b)
    with open(b, "a", encoding="utf-8") as f:
        f.write("import shutil  # added after it was shown\n")
    dlg.approve()
    assert user_modules.unapproved_files(proj) == [b]
    assert code_approval.is_approved(user_modules.read_text(a))
    dlg.deleteLater()


def test_examples_carry_only_approved_modules_and_their_modules_load_when_opened():
    from helpers.qt import close_window, main_window
    from nims.framework.core import code_approval
    from nims.framework.graph import examples
    from nims.framework.graph.serialize import Workspace
    tmp = tempfile.mkdtemp()
    marker = os.path.join(tmp, "ran")
    mods = os.path.join(tmp, "modules")
    path = _write(mods, "processor/spike/um_example.py", _marking_block("UM example block", marker), approve=False)
    try:
        examples.save_as_example(Workspace(), "UM modules example", modules_dir=mods)
        raise AssertionError("saved unapproved modules into an example")
    except ValueError as e:
        assert "not approved" in str(e) and "um_example.py" in str(e)
    assert not examples.exists("UM modules example")
    user_modules.approve_files([path])
    info = examples.save_as_example(Workspace(), "UM modules example", modules_dir=mods)
    before = os.environ[code_approval.ENV]
    os.environ[code_approval.ENV] = os.path.join(tempfile.mkdtemp(), "other_pc.json")
    w = main_window()
    try:
        w.ask_module_approval = lambda *a: (_ for _ in ()).throw(AssertionError("asked about the app's own example"))
        w.open_workspace(info["path"])
        assert os.path.exists(marker) and "UM example block" in PROCESSORS
    finally:
        close_window(w)
        os.environ[code_approval.ENV] = before
        _clean()


def test_a_module_file_in_a_non_text_encoding_is_reported_not_raised():
    """`# coding: base64` (a codec that is not text) made reading the file raise LookupError: opening crashed."""
    proj = tempfile.mkdtemp()
    _write(proj, "processor/spike/um_codec.py", "# coding: base64\nX = 1\n", approve=False)
    try:
        assert user_modules.unapproved_files(proj) == []          # nothing that could run
        user_modules.load_project(proj)
        assert any(bad and "um_codec.py" in t and "LookupError" in t for bad, t in user_modules.take_messages())
    finally:
        _clean()


def test_links_in_the_modules_folder_do_not_become_example_files():
    """The loader does not follow a linked folder in modules\; copying it into an example used to turn its files
    into the example's own (approved without asking when the example is opened)."""
    from nims.framework.graph import examples
    from nims.framework.graph.serialize import Workspace
    tmp = tempfile.mkdtemp()
    mods, outside = os.path.join(tmp, "modules"), os.path.join(tmp, "elsewhere")
    _write(outside, "um_linked.py", _block("UM linked block"), approve=False)
    _write(mods, "processor/spike/um_own.py", _block("UM own block"))
    try:
        os.symlink(outside, os.path.join(mods, "processor", "linked"), target_is_directory=True)
    except OSError:
        return   # this PC may not make links (Windows without developer mode)
    info = examples.save_as_example(Workspace(), "UM linked example", modules_dir=mods)
    copied = os.path.join(os.path.dirname(info["path"]), "modules")
    names = [f for _, _, files in os.walk(copied) for f in files]
    assert names == ["um_own.py"], names
