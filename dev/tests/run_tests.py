"""Test runner (no pytest needed). Runs every test_* function in every tests/**/test_*.py file.

    python dev/tests/run_tests.py                     # everything
    python dev/tests/run_tests.py contract            # one folder (or any part of a file path)
    python dev/tests/run_tests.py modules/processor/spike io    # several
    python dev/tests/run_tests.py --slow              # also list the slowest files at the end
    python dev/tests/run_tests.py --changed           # only what the uncommitted changes (git) can affect
    python dev/tests/run_tests.py --jobs 1            # one file after another in this process (to debug)

Each test file runs in its own process, several at a time (half the CPU cores; a file with a line `PARTS = n` is
split into n processes). A file whose process dies counts as failed, also when it dies while closing.

--changed while developing and before a commit; everything before a release. What --changed picks:
    a module in nims/modules (block, window, view, reader, writer)   the tests naming it, plus contract/
    code in nims/modlib (what modules use)    the tests of the modules that use it, plus contract/
    nims/framework                            everything
    a test file                               that file;  tests/helpers or the runner: everything
    anything else (docs, TODO)                nothing
In the first two cases contract/ checks only the changed modules (the others passed before and did not
change), unless a contract test itself changed.

Folders:
    framework/   the block-diagram machinery: graph, engine, cache, Live, groups, For each, workspace files
    contract/    rules every module must keep, checked automatically on every registered block / view /
                 window / data type / file format (a new module is covered without writing a test)
    modules/     known-answer tests of what a module computes, one file per module; the same folders as
                 nims/modules (processor/<sub>, editor, statistics, viewer)
    io/          file formats: readers, writers, round trips
    gui/         canvas and main-window behaviour (offscreen Qt)
    helpers/     shared sample data and Qt helpers (not tests)
"""
import concurrent.futures
import gc
import importlib.util
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
DEV = os.path.dirname(HERE)
ROOT = os.path.dirname(DEV)
APP = os.path.join(ROOT, "app")
sys.path.insert(0, APP)
sys.path.insert(0, HERE)
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
# autosave copies, channel maps and the module library of tests are temporary folders, never the user's own
# (test files running at the same time each get their own: a child process does not inherit these)
_GIVEN = set(os.environ)
os.environ.setdefault("NIMS_AUTOSAVE_DIR", tempfile.mkdtemp(prefix="nims-autosave-"))
os.environ.setdefault("NIMS_CHANNEL_MAP_DIR", tempfile.mkdtemp(prefix="nims-probes-"))
os.environ.setdefault("NIMS_APPROVAL_FILE", os.path.join(tempfile.mkdtemp(prefix="nims-approved-"), "approved.json"))
os.environ.setdefault("NIMS_MODULE_DIR", tempfile.mkdtemp(prefix="nims-modules-"))
os.environ.setdefault("NIMS_DEFAULTS_FILE", os.path.join(tempfile.mkdtemp(prefix="nims-defaults-"), "defaults.json"))
os.environ.setdefault("NIMS_EXAMPLES_DIR", tempfile.mkdtemp(prefix="nims-examples-"))


def test_files(filters: list[str]) -> list[str]:
    out = []
    for root, dirs, files in os.walk(HERE):
        dirs[:] = sorted(d for d in dirs if d not in ("helpers", "__pycache__") and not d.startswith("."))
        for fn in sorted(files):
            if fn.startswith("test_") and fn.endswith(".py"):
                rel = os.path.relpath(os.path.join(root, fn), HERE).replace(os.sep, "/")
                if not filters or any(f.replace(".py", "") in rel for f in filters):
                    out.append(rel)
    return out


# --- --changed: from the files git reports as changed to the tests they can affect ----------------------
MODULE_DIRS = ("nims/modules/", "nims/modlib/")
NAME_PATTERNS = [r'BLOCK_NAME\s*=\s*"([^"]+)"', r'@(?:processor|viewer|view|reader|writer|register_window)\(\s*"([^"]+)"',
                 r'view_block\(\s*"([^"]+)"']


def changed_files() -> list[str]:
    def git(*args):
        out = subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout
        return [p.strip() for p in out.splitlines() if p.strip()]
    files = git("diff", "--name-only", "HEAD") + git("ls-files", "--others", "--exclude-standard")
    return sorted({f.removeprefix("app/").removeprefix("dev/") for f in files})     # nims/..., tests/... as below


def _read(rel: str) -> str:
    try:
        with open(os.path.join(DEV if rel.startswith("tests/") else APP, rel), encoding="utf-8") as f:
            return f.read()
    except OSError:
        return ""


def _dotted(rel: str) -> str:
    return rel[:-3].replace("/", ".").removesuffix(".__init__")


def _names(rel: str, text: str, sources: dict) -> set[str]:
    """Block / format / window names a file registers (also a BLOCK_NAME it imports from another module)."""
    names = {m for p in NAME_PATTERNS for m in re.findall(p, text)}
    for mod in re.findall(r"from\s+(nims[\w.]*)\s+import[^\n]*\bBLOCK_NAME\b", text):
        other = mod.replace(".", "/") + ".py"
        names |= {m for m in re.findall(NAME_PATTERNS[0], sources.get(other, ""))}
    return names


def tests_for_changes(changed: list[str]) -> tuple[list[str] | None, list[str], set[str]]:
    """(test files to run, notes, names of the changed modules); None = run everything."""
    notes, keys, picked = [], set(), set()
    sources = {}
    for root, _dirs, files in os.walk(os.path.join(APP, "nims")):
        for fn in files:
            if fn.endswith(".py"):
                rel = os.path.relpath(os.path.join(root, fn), APP).replace(os.sep, "/")
                sources[rel] = _read(rel)
    for rel in changed:
        if rel.startswith("tests/"):
            if re.match(r"tests/.+/test_[^/]+\.py$", rel):
                picked.add(rel[len("tests/"):])
            elif rel.endswith(".py"):
                return None, [f"{rel}: test helpers / runner changed"], set()
            continue
        if not (rel.startswith("nims/") and rel.endswith(".py")):
            continue
        if not rel.startswith(MODULE_DIRS) or os.path.basename(rel) == "__init__.py":
            return None, [f"{rel}: shared code"], set()
        # the module itself, or the modules that use it (an algorithm, a window's part, a _helper file)
        found, todo, seen = set(), [rel], set()
        for _depth in range(3):
            nxt = []
            for f in todo:
                if f in seen:
                    continue
                seen.add(f)
                n = _names(f, sources.get(f, ""), sources)
                if n:
                    found |= n | {_dotted(f)}
                    continue
                dotted, folder, base = _dotted(f), os.path.dirname(f), os.path.basename(f)[:-3]
                relative = rf"from\s+\.{re.escape(base)}\b|from\s+\.\s+import[^\n]*\b{re.escape(base)}\b"
                nxt += [o for o, t in sources.items() if o not in seen and (
                    re.search(rf"\b{re.escape(dotted)}\b", t)
                    or (os.path.dirname(o) == folder and re.search(relative, t)))]
            todo = nxt
        if not found:
            return None, [f"{rel}: no module found that uses it"], set()
        keys |= found | {_dotted(rel)}
    if keys:
        picked |= {f for f in test_files([]) if f.startswith("contract/")}
        for f in test_files([]):
            text = _read("tests/" + f)
            if any(f'"{k}"' in text or (("." in k) and k in text) for k in keys):
                picked.add(f)
        names = sorted(k for k in keys if not k.startswith("nims."))
        covered = {k for k in names if any(f'"{k}"' in _read("tests/" + f) for f in picked if not f.startswith("contract/"))}
        notes += [f"no test names '{k}' (only contract/ checks it)" for k in names if k not in covered]
    return sorted(picked), notes, {k for k in keys if not k.startswith("nims.")}


def load(rel: str):
    name = "tests_" + rel[:-3].replace("/", "_")
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, rel))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _parts(rel: str) -> int:
    m = re.search(r"^PARTS = (\d+)", _read("tests/" + rel), re.M)
    return int(m.group(1)) if m else 1


def _run_file(job: tuple[str, int, int]) -> tuple[str, str, int, int, float]:
    """One test file (or one part of it) in its own process: (label, output, passed, total, seconds)."""
    rel, part, parts = job
    env = {k: v for k, v in os.environ.items() if k in _GIVEN or k == "NIMS_TEST_CHANGED"}
    env.update(PYTHONIOENCODING="utf-8", NIMS_TEST_PART=f"{part}/{parts}")
    for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        env.setdefault(k, "2")                    # the processes share the cores
    label = rel[:-3] + (f" (part {part + 1} of {parts})" if parts > 1 else "")
    start = time.time()
    try:
        r = subprocess.run([sys.executable, os.path.abspath(__file__), "--jobs", "1", "--exact", rel], cwd=ROOT,
                           env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=FILE_TIMEOUT)
        out, code = r.stdout.decode("utf-8", "replace"), r.returncode
    except subprocess.TimeoutExpired as e:
        out, code = (e.stdout or b"").decode("utf-8", "replace"), f"none: stopped after {FILE_TIMEOUT} s"
    m = re.search(r"^(\d+)/(\d+) passed in ", out, re.M)
    passed, total = (int(m.group(1)), int(m.group(2))) if m else (0, 0)
    if m is None or (code != 0 and passed == total):
        total += 1
        out += f"\nFAIL {label} (its process ended badly, exit code {code})\n"
    return label, re.sub(r"\n*^\d+/\d+ passed in .*\n", "\n", out, flags=re.M).strip("\n"), passed, total, time.time() - start


def run_parallel(files: list[str], jobs: int, show_slow: bool) -> int:
    work = [(f, k, _parts(f)) for f in files for k in range(_parts(f))]
    work.sort(key=lambda j: (-j[2], -os.path.getsize(os.path.join(HERE, j[0]))))   # the long ones first
    start, done = time.time(), []
    with concurrent.futures.ThreadPoolExecutor(jobs) as pool:
        for f in concurrent.futures.as_completed([pool.submit(_run_file, j) for j in work]):
            done.append(f.result())
            print(done[-1][1], flush=True)
    passed, total = sum(d[2] for d in done), sum(d[3] for d in done)
    if passed < total:
        print("\nfailed:")
        for d in done:
            for line in re.findall(r"^FAIL .*", d[1], re.M):
                print("  " + line)
    print(f"\n{passed}/{total} passed in {time.time() - start:.0f} s ({jobs} at a time)")
    if show_slow:
        for d in sorted(done, key=lambda d: -d[4])[:15]:
            print(f"  {d[4]:6.1f} s  {d[0]}")
    return 1 if passed < total else 0


FILE_TIMEOUT = 900


def close_qt():
    """Delete the windows the tests left open, as closing them in the program does. Otherwise PySide deletes them when
    Python ends, in any order, and Qt crashed in one run of three. (It also crashes at the end when its clipboard
    without a screen still holds something.)"""
    widgets = sys.modules.get("PySide6.QtWidgets")
    app = widgets.QApplication.instance() if widgets else None
    if app is None:
        return
    from PySide6.QtCore import QCoreApplication, QEvent
    app.clipboard().clear()
    for w in app.topLevelWidgets():     # not those inside a graphics scene: they go with their window
        if w.parent() is None and w.graphicsProxyWidget() is None and type(w).__module__.startswith("nims"):
            w.deleteLater()
    QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)
    app.processEvents()
    gc.collect()


def main(argv: list[str]) -> int:
    show_slow = "--slow" in argv
    argv, jobs = list(argv), max(1, (os.cpu_count() or 2) // 2)
    if "--jobs" in argv:
        i = argv.index("--jobs")
        jobs = int(argv[i + 1])
        del argv[i:i + 2]
    filters = [a.replace("\\", "/").removeprefix("tests/") for a in argv if not a.startswith("--")]
    files = filters if "--exact" in argv else test_files(filters)
    if filters and not files:
        print(f"no test file matches: {' '.join(filters)}")
        return 1
    if "--changed" in argv:
        changed = changed_files()
        picked, notes, names = tests_for_changes(changed)
        print(f"changed: {len(changed)} file(s)")
        for n in notes:
            print(f"  {n}")
        if picked is not None:
            files = [f for f in files if f in picked]
            print(f"running {len(files)} test file(s)" + ("" if files else ": nothing to test"))
            # contract/ checks only the changed modules (the others passed before), unless a contract test changed
            if names and not any(c.startswith("tests/contract/") for c in changed):
                os.environ["NIMS_TEST_CHANGED"] = json.dumps(sorted(names))
                print(f"contract/ checks only: {', '.join(sorted(names))}")
        else:
            print("running everything")
    if jobs > 1 and len(files) > 1:
        return run_parallel(files, jobs, show_slow)
    failed, total, times = 0, 0, {}
    for rel in files:
        start = time.time()
        label = rel[:-3]
        try:
            mod = load(rel)
        except Exception:
            failed += 1
            total += 1
            print(f"FAIL {label} (import)")
            traceback.print_exc()
            continue
        for name, test in list(vars(mod).items()):
            if not (name.startswith("test_") and callable(test) and getattr(test, "__module__", "") == mod.__name__):
                continue
            total += 1
            try:
                test()
                print(f"PASS {label}.{name}")
            except Exception:
                failed += 1
                print(f"FAIL {label}.{name}")
                traceback.print_exc()
        times[rel] = time.time() - start
    print(f"\n{total - failed}/{total} passed in {sum(times.values()):.0f} s")
    if show_slow:
        for rel, t in sorted(times.items(), key=lambda kv: -kv[1])[:15]:
            print(f"  {t:6.1f} s  {rel}")
    return 1 if failed else 0


if __name__ == "__main__":
    code = main(sys.argv[1:])
    close_qt()
    sys.exit(code)
