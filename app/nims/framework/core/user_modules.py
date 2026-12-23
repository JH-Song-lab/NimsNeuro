"""Modules from outside nims/modules: the module library and a project's own modules folder.

    library   %LOCALAPPDATA%/NIMS Neuro/modules (or $NIMS_MODULE_DIR)   loaded at start-up, offered in every project
    project   <project folder>/modules                                  loaded when the project is opened, before its
                                                                        workspace (so its blocks keep their settings)

Both are laid out like nims/modules (folder = menu): modules/processor/spike/my_block.py -> Processor > Spike,
modules/editor/ -> Data Editor, ... Files and folders starting with "_" or "." are skipped. <block file>_window.py
is the block's window: loaded once the GUI starts (it registers under the block name, written out as text).

Names: a file that reuses the name of a built-in block, reader, writer or window is not loaded (that would silently
change every workspace using the built-in one). A project module with the name of a library one is used instead of
it while the project is open, like channel maps; closing the project brings the library one back.

Approval: a project's module files are code that comes with the project (maybe someone else's), so a project file
runs only when its text is approved on this PC (core/code_approval.py, the same record as the Python block's code);
the others are not loaded and listed by waiting() — the app shows their code and asks (approve_files() then
load_project() again). The module library is this PC's user's own folder (next to the approval record): it loads
without asking. The text that is checked is the text that runs (it is read once).

Problems never stop the app: they become messages (take_messages()) that the main window writes to its log.
"""
from __future__ import annotations

import importlib.util
import os
import re
import sys
import traceback

from .registry import PROCESSORS, READERS, USER_PACKAGE, WINDOW_SUFFIX

ENV = "NIMS_MODULE_DIR"
LIBRARY, PROJECT = "library", "project"

# what a module file can register: kind -> table (name -> spec). Other registries add theirs with track().
_TABLES: dict[str, dict] = {"block": PROCESSORS, "reader": READERS}
_owner: dict[tuple[str, str], tuple[str, str]] = {}       # (kind, name) -> (source, file label); built-ins: absent
_shadowed: dict[tuple[str, str], tuple] = {}              # project entry -> (library spec, library owner) it hides
_dirs: dict[str, str | None] = {LIBRARY: None, PROJECT: None}
_messages: list[tuple[bool, str]] = []                    # (is a problem, text)
_waiting: list[str] = []                                  # project files not loaded: not approved on this PC
_gui = False
# a file that cannot be read as Python text: missing, bad encoding line, a non-text codec (# coding: base64)
READ_ERRORS = (OSError, SyntaxError, ValueError, LookupError)


def track(kind: str, table: dict):
    """Let module files register into `table` too (writers, windows, views): its names are checked and a project's
    entries removed again like blocks."""
    _TABLES[kind] = table


def library_dir(make: bool = False) -> str:
    d = os.environ.get(ENV)
    if not d:
        if sys.platform == "win32":
            d = os.path.join(os.environ.get("LOCALAPPDATA") or os.path.expanduser("~"), "NIMS Neuro", "modules")
        else:
            d = os.path.join(os.path.expanduser("~"), ".local", "share", "nims-neuro", "modules")
    if make:
        try:
            os.makedirs(d, exist_ok=True)
        except OSError:
            pass
    return d


def project_dir() -> str | None:
    """The modules folder of the open project, if its modules are loaded."""
    return _dirs[PROJECT]


def take_messages() -> list[tuple[bool, str]]:
    """Messages since the last call: [(is a problem, text)]."""
    out = _messages[:]
    _messages.clear()
    return out


def waiting() -> list[str]:
    """The open project's module files that were not loaded because their code is not approved on this PC."""
    return _waiting[:]


def read_text(path: str) -> str:
    """A module file's text as Python reads it (its encoding line honoured)."""
    with open(path, "rb") as f:
        return importlib.util.decode_source(f.read())


def _approved_file(path: str) -> bool:
    from . import code_approval
    try:
        return code_approval.is_approved(read_text(path))
    except READ_ERRORS:
        return True   # unreadable: reported when it is loaded, nothing to approve


def unapproved_files(folder: str | None) -> list[str]:
    """The module files under `folder` (blocks and windows) whose code is not approved on this PC."""
    if not folder or not os.path.isdir(folder):
        return []
    return [p for windows in (False, True) for p in _files(folder, windows) if not _approved_file(p)]


def approve_files(paths, what: str = "project module"):
    """Approve the current text of these module files on this PC (load_project() again to load them)."""
    approve_texts({path: read_text(path) for path in paths}, what)


def approve_texts(texts: dict[str, str], what: str = "project module"):
    """Approve these texts of module files ({path: text}, e.g. the code the user was shown)."""
    from . import code_approval
    for path, text in texts.items():
        code_approval.approve(text, f"{what}: {os.path.basename(path)}")


# --- loading ---------------------------------------------------------------------------------------------------
def load_library(folder: str | None = None):
    """The library folder (created when missing, so it is there to copy modules into)."""
    unload(LIBRARY)
    _load(LIBRARY, folder or library_dir(make=True))


def load_project(folder: str | None):
    """Use the modules of the project whose modules folder is `folder` (None: no project). The previous project's
    modules are removed first; opening the same project again reads its files again."""
    unload(PROJECT)
    if folder:
        _load(PROJECT, folder)


def relocate_project(folder: str):
    """The open project's modules now live in `folder` (Save as copied them): For each workers load them there."""
    if _dirs[PROJECT] is not None:
        _dirs[PROJECT] = folder


def load_windows():
    """The GUI started: load the window files of the modules loaded so far (and of every project opened later)."""
    global _gui
    if _gui:
        return
    _gui = True
    for source in (LIBRARY, PROJECT):
        if _dirs[source]:
            for path in _files(_dirs[source], windows=True):
                _exec(source, _dirs[source], path)


def unload(source: str = PROJECT):
    """Remove what the modules of `source` registered (a library entry a project module hid comes back)."""
    for key, (owner_source, _label) in list(_owner.items()):
        if owner_source != source:
            continue
        kind, name = key
        del _owner[key]
        if key in _shadowed:
            spec, owner = _shadowed.pop(key)
            _TABLES[kind][name] = spec
            _owner[key] = owner
        else:
            _TABLES[kind].pop(name, None)
    for key, (_spec, owner) in list(_shadowed.items()):
        if owner[0] == source:
            del _shadowed[key]
    prefix = f"{USER_PACKAGE}.{source}."
    for mod in [m for m in sys.modules if m.startswith(prefix)]:
        del sys.modules[mod]
    _dirs[source] = None
    if source == PROJECT:
        _waiting.clear()


def _load(source: str, folder: str):
    if not os.path.isdir(folder):
        return
    _dirs[source] = folder
    n = sum(_exec(source, folder, p) for p in _files(folder, windows=False))
    for p in _files(folder, windows=True):
        if _gui:
            _exec(source, folder, p)
        elif source == PROJECT and not _approved_file(p) and p not in _waiting:
            _waiting.append(p)   # listed now so one approval covers the block and its window
    if n:
        _messages.append((False, f"Loaded {n} module(s) from {folder}"))
    if _waiting:
        _messages.append((True, f"Not loaded: {len(_waiting)} module file(s) of this project whose code is not "
                                f"approved on this PC ({', '.join(os.path.relpath(p, folder) for p in _waiting)})"))


def _files(folder: str, windows: bool) -> list[str]:
    """Module files under `folder` (sorted; private ones skipped): the block files, or only the window files."""
    out = []
    for root, dirs, files in os.walk(folder):
        dirs[:] = sorted(d for d in dirs if not d.startswith(("_", ".")))
        for fn in sorted(files):
            stem, ext = os.path.splitext(fn)
            if ext.lower() == ".py" and not stem.startswith(("_", ".")) and stem.endswith(WINDOW_SUFFIX) == windows:
                out.append(os.path.join(root, fn))
    return out


def module_name(source: str, folder: str, path: str) -> str:
    """nims_user.<source>.<folders>.<file>: category_of() reads the menu from the folders, as for nims.modules."""
    rel = os.path.splitext(os.path.relpath(path, folder))[0]
    parts = [re.sub(r"\W", "_", p) or "_" for p in rel.replace("\\", "/").split("/")]
    return ".".join([USER_PACKAGE, source, *parts])


def _exec(source: str, folder: str, path: str) -> bool:
    """Run one module file; keep what it registered unless a name is taken. True when it loaded."""
    label = f"{os.path.relpath(path, folder)} ({source})"
    name = module_name(source, folder, path)
    try:
        text = read_text(path)
    except READ_ERRORS as e:
        _messages.append((True, f"Could not read module {label}: {type(e).__name__}: {e}"))
        return False
    if source == PROJECT:
        from . import code_approval
        if not code_approval.is_approved(text):
            if path not in _waiting:
                _waiting.append(path)
            return False
    before = {kind: dict(t) for kind, t in _TABLES.items()}
    try:
        spec = importlib.util.spec_from_file_location(name, path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        exec(compile(text, path, "exec", dont_inherit=True), mod.__dict__)   # the text checked above
    except Exception as e:  # a broken module must not stop the app
        sys.modules.pop(name, None)
        for kind, old in before.items():       # undo what it registered before failing
            _TABLES[kind].clear()
            _TABLES[kind].update(old)
        _messages.append((True, f"Could not load module {label}{_where(e, path)}: {type(e).__name__}: {e}"))
        return False
    added = [(kind, n) for kind, t in _TABLES.items() for n, s in t.items() if before.get(kind, {}).get(n) is not s]
    if not added:
        _messages.append((True, f"Module {label} registers nothing (no @processor, @reader, @writer, ... in it)"))
        return True
    for key in added:
        kind, n = key
        old, owner = before.get(kind, {}).get(n), _owner.get(key)
        if old is None:
            _owner[key] = (source, label)
        elif owner is None:
            _TABLES[kind][n] = old
            _messages.append((True, f"Not loaded from module {label}: the {kind} name “{n}” is a built-in {kind}'s. "
                                    "Give it another name."))
        elif owner[0] == LIBRARY and source == PROJECT:
            _shadowed[key] = (old, owner)
            _owner[key] = (source, label)
            _messages.append((False, f"{kind} “{n}”: this project's module {label} is used instead of the library's"))
        else:
            _TABLES[kind][n] = old
            _messages.append((True, f"Not loaded from module {label}: the {kind} name “{n}” is already used by "
                                    f"module {owner[1]}"))
    return True


def _where(e: Exception, path: str) -> str:
    """", line 12" — the line of the module file the error came from (when there is one)."""
    line = getattr(e, "lineno", None) if isinstance(e, SyntaxError) else None
    if line is None:
        norm = os.path.normcase(os.path.abspath(path))
        for frame in reversed(traceback.extract_tb(e.__traceback__)):
            if os.path.normcase(os.path.abspath(frame.filename)) == norm:
                line = frame.lineno
                break
    return f", line {line}" if line else ""
