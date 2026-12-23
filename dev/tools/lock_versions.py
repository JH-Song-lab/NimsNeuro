"""Write requirements-lock.txt: the library versions of a NIMS environment whose tests all pass.

    conda activate nimsneuro
    python dev/tests/run_tests.py              # all passed?
    python dev/tools/lock_versions.py          # then commit app/requirements-lock.txt

install_nims.bat / update_nims.bat install these versions (pip constraints), so every PC runs what was
tested. Packages conda installed from local builds ("name @ file:///...") are left out.
"""
from __future__ import annotations

import datetime
import os
import platform
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(ROOT, "app", "requirements-lock.txt")


def main():
    frozen = subprocess.run([sys.executable, "-m", "pip", "freeze", "--exclude-editable"],
                            capture_output=True, text=True, check=True).stdout.splitlines()
    pins = sorted((l for l in frozen if "==" in l and " @ " not in l), key=str.lower)
    head = [f"# Library versions tested with NIMS Neuro (made by dev/tools/lock_versions.py, {datetime.date.today()})",
            f"# Python {platform.python_version()} on {platform.system()}; used as pip constraints by install_nims.bat",
            ""]
    with open(OUT, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(head + pins) + "\n")
    print(f"{len(pins)} versions written to {OUT}")


if __name__ == "__main__":
    main()
