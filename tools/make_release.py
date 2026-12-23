"""Make the NIMS Neuro folder to hand over (USB etc.): only what users need, from committed code.

    python tools/make_release.py                  # dist/NimsNeuro/ and dist/NimsNeuro-<version>.zip, from HEAD
    python tools/make_release.py --ref main       # from another branch / tag / commit

The folder holds nims/, examples/ (the example workspaces), README.md, docs/MANUAL_ko.md, docs/SETUP.md, pyproject.toml, requirements-lock.txt, the run / install /
update / uninstall files and VERSION.txt (version, commit, recent changes). Development files (tests/, tools/,
TODO.md, docs/DEVELOPING.md) and uncommitted changes are left out. The receiver puts the NimsNeuro
folder anywhere and double-clicks install_nims.bat, then run_nims.bat (docs/SETUP.md).
"""
from __future__ import annotations

import argparse
import datetime
import io
import os
import re
import shutil
import subprocess
import sys
import tarfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NAME = "NimsNeuro"
INCLUDE = ["nims", "examples", "README.md", "docs/MANUAL_ko.md", "docs/SETUP.md", "pyproject.toml", "requirements-lock.txt",
           "run_nims.bat", "install_nims.bat", "update_nims.bat", "uninstall_nims.bat", "uninstall_nims.ps1"]


def git(*args, binary=False):
    out = subprocess.run(["git", *args], cwd=ROOT, capture_output=True, check=True)
    return out.stdout if binary else out.stdout.decode("utf-8", "replace").rstrip()


def version_at(ref: str) -> str:
    m = re.search(r'__version__\s*=\s*"([^"]+)"', git("show", f"{ref}:nims/__init__.py"))
    if not m:
        raise SystemExit("nims/__init__.py has no __version__")
    return m.group(1)


def build(ref: str, out_dir: str) -> tuple[str, str]:
    """Extract the release files of `ref` into out_dir/NimsNeuro; returns (folder, version)."""
    missing = [p for p in INCLUDE if subprocess.run(["git", "cat-file", "-e", f"{ref}:{p}"], cwd=ROOT,
                                                    capture_output=True).returncode]
    if missing:
        raise SystemExit(f"not committed in {ref}: {', '.join(missing)}")
    version = version_at(ref)
    folder = os.path.join(out_dir, NAME)
    if os.path.exists(folder):
        shutil.rmtree(folder)
    os.makedirs(folder)
    tar = git("archive", "--format=tar", ref, "--", *INCLUDE, binary=True)
    with tarfile.open(fileobj=io.BytesIO(tar)) as t:
        t.extractall(folder, filter="data")
    for dirpath, _, files in os.walk(folder):        # .bat files must have CRLF line ends
        for f in files:
            if f.endswith(".bat"):
                p = os.path.join(dirpath, f)
                data = open(p, "rb").read().replace(b"\r\n", b"\n").replace(b"\n", b"\r\n")
                open(p, "wb").write(data)
    commit = git("rev-parse", "--short", ref)
    date = git("show", "-s", "--format=%cs", ref)
    changes = git("log", "--format=  %cs  %s", "-15", ref)
    with open(os.path.join(folder, "VERSION.txt"), "w", encoding="utf-8", newline="\r\n") as fh:
        fh.write(f"NIMS Neuro {version}\ncommit {commit} ({date}), released {datetime.date.today()}\n\n"
                 f"Recent changes:\n{changes}\n")
    return folder, version


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--ref", default="HEAD", help="branch / tag / commit to release (default: HEAD)")
    ap.add_argument("--out", default=os.path.join(ROOT, "dist"), help="where the folder and .zip go")
    a = ap.parse_args(argv)
    if a.ref == "HEAD" and git("status", "--porcelain", "--untracked-files=no", "--", *INCLUDE):
        print("Note: uncommitted changes are not in the release (commit them first to include them).")
    folder, version = build(a.ref, a.out)
    zip_path = shutil.make_archive(os.path.join(a.out, f"{NAME}-{version}"), "zip", a.out, NAME)
    print(f"Folder: {folder}\nZIP:    {zip_path}")
    print(open(os.path.join(folder, "VERSION.txt"), encoding="utf-8").read().split("\n\n")[0])
    return 0


if __name__ == "__main__":
    sys.exit(main())
