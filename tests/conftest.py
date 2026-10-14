import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
# autosave copies of test windows go to a temporary folder, never the user's recovery folder
os.environ.setdefault("NIMS_AUTOSAVE_DIR", tempfile.mkdtemp(prefix="nims-autosave-"))
# probe layouts saved "to my library" by tests go to a temporary folder too
os.environ.setdefault("NIMS_PROBE_DIR", tempfile.mkdtemp(prefix="nims-probes-"))
