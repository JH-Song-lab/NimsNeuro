"""Release to the public branch main: only what users need (RELEASE), taken from the committed dev.

    python dev/tools/release_main.py "Figures: export as PDF" "Fixed: ..."          # show what would be released
    python dev/tools/release_main.py "Figures: export as PDF" "Fixed: ..." --push   # run all tests, then release

The texts say what is new, for users: the update window of NIMS lists them. main gets one new commit on top of its
own last one, so `git pull` (update_nims.bat) always works; dev and its development files (dev/) never go there.
Only when the user asks for a release (dev/AGENTS.md).
"""
from __future__ import annotations

import argparse
import datetime
import os
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RELEASE = ["app", "docs", "install_nims.bat", "run_nims.bat", "update_nims.bat", "uninstall_nims.bat"]
TITLE = "NIMS Neuro update"      # nims/framework/core/updates.py shows the "- " lines of such commits


def git(root: str, *args: str, given: str | None = None, env: dict | None = None) -> str:
    r = subprocess.run(["git", *args], cwd=root, input=None if given is None else given.encode("utf-8"),
                       env={**os.environ, **(env or {})}, capture_output=True)
    if r.returncode:
        raise SystemExit(f"git {' '.join(args[:2])}: {r.stderr.decode('utf-8', 'replace').strip()}")
    return r.stdout.decode("utf-8", "replace").strip()


def make_commit(root: str, source: str, parent: str, notes: list[str]) -> str:
    """A commit on top of `parent` with the RELEASE files of `source` and nothing else; returns its id. No branch,
    file or index of the repository changes."""
    files = git(root, "-c", "core.quotepath=off", "ls-tree", "-r", source, "--", *RELEASE)
    missing = [n for n in RELEASE if not any(line.split("\t")[1].split("/")[0] == n for line in files.splitlines())]
    if missing:
        raise SystemExit(f"not committed in {source}: {', '.join(missing)}")
    with tempfile.TemporaryDirectory() as tmp:
        env = {"GIT_INDEX_FILE": os.path.join(tmp, "index")}
        git(root, "read-tree", "--empty", env=env)
        git(root, "update-index", "--index-info", given=files + "\n", env=env)
        tree = git(root, "write-tree", env=env)
    if tree == git(root, "rev-parse", f"{parent}^{{tree}}"):
        raise SystemExit("nothing new for users: main already has these files")
    text = f"{TITLE} {datetime.date.today()}\n\n" + "\n".join(f"- {n}" for n in notes) + "\n"
    return git(root, "commit-tree", tree, "-p", parent, "-F", "-", given=text)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("notes", nargs="+", help="what is new, for users (one text per change)")
    ap.add_argument("--push", action="store_true", help="run all tests and release")
    a = ap.parse_args(argv)
    if any("\n" in n or not n.strip() for n in a.notes):
        ap.error("one line per change")
    git(ROOT, "fetch", "--quiet", "origin")
    if git(ROOT, "rev-parse", "--abbrev-ref", "HEAD") != "dev" or git(ROOT, "status", "--porcelain"):
        raise SystemExit("release from a clean dev: commit first")
    if git(ROOT, "rev-parse", "dev") != git(ROOT, "rev-parse", "origin/dev"):
        raise SystemExit("dev and origin/dev differ: push (or pull) first")
    commit = make_commit(ROOT, "dev", "origin/main", a.notes)
    print(git(ROOT, "log", "-1", "--format=%an <%ae>%n%n%B", commit))
    print("\nFiles, compared with main now:", git(ROOT, "diff", "--shortstat", "origin/main", commit))
    print("At the top:", ", ".join(git(ROOT, "ls-tree", "--name-only", commit).splitlines()))
    if not a.push:
        print("\nNothing was released (add --push).")
        return 0
    if subprocess.run([sys.executable, os.path.join(ROOT, "dev", "tests", "run_tests.py")], cwd=ROOT).returncode:
        raise SystemExit("not released: tests failed")
    git(ROOT, "push", "origin", f"{commit}:refs/heads/main")      # refused by git unless it continues main
    print(f"\nReleased: main is now {commit[:7]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
