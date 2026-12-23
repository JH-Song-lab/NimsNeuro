"""Release to the public branch main: only what users need (RELEASE), taken from the committed dev.

    python dev/tools/release_main.py "Figures: export as PDF" "Fixed: ..."          # show what would be released
    python dev/tools/release_main.py "Figures: export as PDF" "Fixed: ..." --push   # run all tests, then release

The texts say what is new, for users: the update window of NIMS lists them. They also go into app/release.json (only on
main: the number of the release and what each one changed), which a folder without git compares with GitHub's. main gets one new commit on top of its
own last one, so `git pull` (update_nims.bat) always works; dev and its development files (dev/) never go there.
Only when the user asks for a release (dev/AGENTS.md).
"""
from __future__ import annotations

import argparse
import datetime
import json
import os
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RELEASE = ["app", "docs", "install_nims.bat", "run_nims.bat", "update_nims.bat", "uninstall_nims.bat"]
NOTES_FILE = "app/release.json"   # {"number": 3, "releases": [{"number": 3, "date": "2026-12-24", "notes": [...]}, ...]}
KEEP = 200                       # releases listed in it
TITLE = "NIMS Neuro update"      # nims/framework/core/updates.py shows the "- " lines of such commits


def git(root: str, *args: str, given: str | None = None, env: dict | None = None) -> str:
    r = subprocess.run(["git", *args], cwd=root, input=None if given is None else given.encode("utf-8"),
                       env={**os.environ, **(env or {})}, capture_output=True)
    if r.returncode:
        raise SystemExit(f"git {' '.join(args[:2])}: {r.stderr.decode('utf-8', 'replace').strip()}")
    return r.stdout.decode("utf-8", "replace").strip()


def notes_file(root: str, ref: str) -> str | None:
    """app/release.json of a commit; None when it has none (releases before 2026-12-24, dev)."""
    return git(root, "show", f"{ref}:{NOTES_FILE}") if git(root, "ls-tree", ref, "--", NOTES_FILE) else None


def next_notes(before: str | None, notes: list[str]) -> str:
    d = json.loads(before) if before else {"number": 0, "releases": []}
    n = d["number"] + 1
    new = {"number": n, "date": str(datetime.date.today()), "notes": notes}
    return json.dumps({"number": n, "releases": [new, *d["releases"]][:KEEP]}, ensure_ascii=False, indent=1) + "\n"


def make_commit(root: str, source: str, parent: str, notes: list[str]) -> str:
    """A commit on top of `parent` with the RELEASE files of `source`, the next NOTES_FILE and nothing else; returns its id. No branch,
    file or index of the repository changes."""
    def listed(ref):
        lines = git(root, "-c", "core.quotepath=off", "ls-tree", "-r", ref, "--", *RELEASE).splitlines()
        return [line for line in lines if line.split("\t")[1] != NOTES_FILE]
    now = git(root, "-c", "core.quotepath=off", "ls-tree", "-r", parent).splitlines()
    if listed(source) == [line for line in now if line.split("\t")[1] != NOTES_FILE]:
        raise SystemExit("nothing new for users: main already has these files")
    blob = git(root, "hash-object", "-w", "--stdin", given=next_notes(notes_file(root, parent), notes))
    files = "\n".join([*listed(source), f"100644 blob {blob}\t{NOTES_FILE}"])
    missing = [n for n in RELEASE if not any(line.split("\t")[1].split("/")[0] == n for line in files.splitlines())]
    if missing:
        raise SystemExit(f"not committed in {source}: {', '.join(missing)}")
    with tempfile.TemporaryDirectory() as tmp:
        env = {"GIT_INDEX_FILE": os.path.join(tmp, "index")}
        git(root, "read-tree", "--empty", env=env)
        git(root, "update-index", "--index-info", given=files + "\n", env=env)
        tree = git(root, "write-tree", env=env)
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
