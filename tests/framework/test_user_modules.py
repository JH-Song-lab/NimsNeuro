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


def _write(folder, rel, text):
    path = os.path.join(folder, *rel.split("/"))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(textwrap.dedent(text).lstrip("\n"))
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
