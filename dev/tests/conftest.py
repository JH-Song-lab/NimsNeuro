"""For running the tests with pytest too (python dev/tests/run_tests.py needs nothing): the same setup as the runner."""
import os
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(HERE)), "app"))
sys.path.insert(0, HERE)  # tests import helpers.*
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
# autosave copies, channel maps and the module library of tests are temporary folders, never the user's own
os.environ.setdefault("NIMS_AUTOSAVE_DIR", tempfile.mkdtemp(prefix="nims-autosave-"))
os.environ.setdefault("NIMS_CHANNEL_MAP_DIR", tempfile.mkdtemp(prefix="nims-probes-"))
os.environ.setdefault("NIMS_APPROVAL_FILE", os.path.join(tempfile.mkdtemp(prefix="nims-approved-"), "approved.json"))
os.environ.setdefault("NIMS_MODULE_DIR", tempfile.mkdtemp(prefix="nims-modules-"))
os.environ.setdefault("NIMS_DEFAULTS_FILE", os.path.join(tempfile.mkdtemp(prefix="nims-defaults-"), "defaults.json"))
os.environ.setdefault("NIMS_EXAMPLES_DIR", tempfile.mkdtemp(prefix="nims-examples-"))
