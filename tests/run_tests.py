"""Minimal test runner for environments without pytest.

    python tests/run_tests.py                 # all tests
    python tests/run_tests.py test_editor     # only files whose name contains "test_editor"
"""
import importlib
import os
import sys
import tempfile
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
# autosave copies of test windows go to a temporary folder, never the user's recovery folder
os.environ.setdefault("NIMS_AUTOSAVE_DIR", tempfile.mkdtemp(prefix="nims-autosave-"))
os.environ.setdefault("NIMS_PROBE_DIR", tempfile.mkdtemp(prefix="nims-probes-"))

failed = total = 0
for fn in sorted(os.listdir(HERE)):
    if not (fn.startswith("test_") and fn.endswith(".py")):
        continue
    if len(sys.argv) > 1 and not any(a.replace(".py", "") in fn for a in sys.argv[1:]):
        continue
    mod = importlib.import_module(fn[:-3])
    for name, test in list(vars(mod).items()):
        if not (name.startswith("test_") and callable(test)):
            continue
        total += 1
        try:
            test()
            print(f"PASS {fn[:-3]}.{name}")
        except Exception:
            failed += 1
            print(f"FAIL {fn[:-3]}.{name}")
            traceback.print_exc()
print(f"\n{total - failed}/{total} passed")
sys.exit(1 if failed else 0)
