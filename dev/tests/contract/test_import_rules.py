"""Which code may import which: the folder rules of nims/ (docs/DEVELOPING.md, "Folders and import rules").

    nims/modules          -> nims.api, nims.modlib            (never another module; a block's own window may
                                                               import its block)
    nims/modlib/internal  -> nims.api, nims.modlib            (never a module)
    nims/modlib/external  -> nothing of ours                   (code taken from elsewhere, kept as it came)
    nims/api              -> nims.framework
    nims/framework        -> nims.framework                    (finds the modules only by walking nims.modules)

Imports inside functions count too. A failure names the file, the line and the import.
"""
import ast
import os
import subprocess
import sys
from functools import lru_cache

from helpers.changed import changed

ROOT = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))), "app")


@lru_cache(maxsize=None)
def imports() -> tuple:
    """(file, line, importing module, imported module) for every nims import under nims/ (read once)."""
    out = []
    for r, _, fs in os.walk(os.path.join(ROOT, "nims")):
        if "__pycache__" in r:
            continue
        for f in fs:
            if not f.endswith(".py"):
                continue
            path = os.path.join(r, f)
            rel = os.path.relpath(path, ROOT).replace(os.sep, "/")
            me = rel[:-3].replace("/", ".").removesuffix(".__init__")
            tree = ast.parse(open(path, encoding="utf-8").read())
            for n in ast.walk(tree):
                if isinstance(n, ast.ImportFrom) and n.level == 0 and (n.module or "").startswith("nims"):
                    out.append((rel, n.lineno, me, n.module))
                elif isinstance(n, ast.ImportFrom) and n.level > 0:
                    out.append((rel, n.lineno, me, "." * n.level + (n.module or "")))
                elif isinstance(n, ast.Import):
                    out += [(rel, n.lineno, me, a.name) for a in n.names if a.name.startswith("nims")]
    return tuple(out)


def under(mod: str, *packages: str) -> bool:
    return any(mod == p or mod.startswith(p + ".") for p in packages)


def check(rule, bad):
    assert not bad, f"{rule}:\n" + "\n".join(f"  {f}:{ln}  imports {t}" for f, ln, _, t in bad)


def test_modules_never_import_another_module():
    def own_block(me, t):   # <block>_window imports <block>
        return me.endswith("_window") and t == me[: -len("_window")]
    bad = [i for i in imports() if under(i[2], "nims.modules") and under(i[3], "nims.modules")
           and i[3] != i[2] and not own_block(i[2], i[3])]
    check("a module imports another module (move the shared code to nims/modlib/internal)", bad)


def test_modules_and_modlib_reach_the_framework_only_through_nims_api():
    bad = [i for i in imports() if under(i[2], "nims.modules", "nims.modlib.internal")
           and (under(i[3], "nims.framework") or i[3].startswith("."))]
    check("import the framework from nims.api / nims.api.gui (add the name there if it is missing)", bad)


def test_modlib_never_imports_a_module():
    bad = [i for i in imports() if under(i[2], "nims.modlib") and under(i[3], "nims.modules")]
    check("shared code imports a module", bad)


def test_external_code_imports_nothing_of_ours():
    bad = [i for i in imports() if under(i[2], "nims.modlib.external") and not under(i[3], "nims.modlib.external")]
    check("code in nims/modlib/external imports our code", bad)


def test_the_api_only_re_exports_the_framework():
    bad = [i for i in imports() if under(i[2], "nims.api") and not under(i[3], "nims.framework", "nims.api")]
    check("nims.api imports something that is not the framework", bad)


def test_framework_never_imports_modules_or_modlib():
    bad = [i for i in imports() if under(i[2], "nims.framework") and under(i[3], "nims.modules", "nims.modlib")]
    check("the framework imports module code (it may only find modules by walking nims.modules)", bad)


def test_every_api_name_exists():
    import nims.api
    import nims.api.gui
    for mod in (nims.api, nims.api.gui):
        missing = [n for n in mod.__all__ if not hasattr(mod, n)]
        assert not missing, f"{mod.__name__}.__all__ lists names it does not have: {missing}"
        public = {n for n, v in vars(mod).items() if not n.startswith("_") and n != "annotations"
                  and not getattr(v, "__name__", "").startswith(mod.__name__ + ".")}   # its own sub-modules
        unlisted = sorted(public - set(mod.__all__))
        assert not unlisted, f"{mod.__name__} has names missing from __all__: {unlisted}"


def test_the_api_needs_no_qt():
    if changed() is not None:  # a --changed run where only modules changed: nims.api and the framework did not
        return
    code = ("import sys; import nims.api; "
            "print(sorted(m for m in sys.modules if m.split('.')[0] in ('PySide6', 'pyqtgraph')))")
    out = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, timeout=120)
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip() == "[]", f"importing nims.api loads Qt: {out.stdout.strip()}"
