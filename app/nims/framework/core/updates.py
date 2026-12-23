"""Is a newer NIMS Neuro on GitHub? (for a folder made with git clone; the update itself is update_nims.bat)

check() asks GitHub for the newest commits of the branch this folder uses (git fetch: only git's own records in
.git change, never the program's files) and compares them with the installed commit. The version number is not used:
it does not change with every release. A folder with commits of its own (a developer's) is not "older" for that.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
import threading
import time
from dataclasses import dataclass, field

import nims

HOME = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(nims.__file__))))   # NimsNeuro/app/nims
UPDATER = "update_nims.bat"
RELEASE_TITLE = "NIMS Neuro update"     # commits made by dev/tools/release_main.py: their "- " lines are for users
TIMEOUT_S = 60.0

NEWEST, AVAILABLE = "newest", "available"
UNABLE = "unable"      # this folder cannot be updated from GitHub (made from a USB stick, no git, ...)
FAILED = "failed"      # GitHub could not be asked (no internet, ...)
STOPPED = "stopped"


@dataclass
class UpdateCheck:
    state: str
    message: str
    changes: list[str] = field(default_factory=list)    # what is new, newest first


class _GitError(Exception):
    pass


class _Stopped(Exception):
    pass


def check(folder: str = HOME, stop: threading.Event | None = None, timeout: float = TIMEOUT_S) -> UpdateCheck:
    """Compare `folder` with GitHub. Takes as long as the internet does (at most about `timeout` s): call it from a
    thread; setting `stop` ends it."""
    stop = stop or threading.Event()
    if not os.path.exists(os.path.join(folder, ".git")):
        return UpdateCheck(UNABLE, "This NimsNeuro folder was not made with git clone, so it cannot ask GitHub for a "
                                   "newer version. It is updated with a new NimsNeuro folder (USB) and "
                                   "install_nims.bat.")
    if shutil.which("git") is None:
        return UpdateCheck(UNABLE, "git was not found. Install Git for Windows (https://git-scm.com/download/win).")

    def git(*args):
        return _git(folder, args, stop, timeout)

    try:
        here = f"{git('rev-parse', '--abbrev-ref', 'HEAD')} {git('rev-parse', '--short', 'HEAD')}"
        try:
            git("rev-parse", "--abbrev-ref", "@{upstream}")
        except _GitError:
            return UpdateCheck(UNABLE, f"This folder ({here}) does not follow a branch on GitHub.")
        git("fetch", "--quiet")
        new = _changes(git("log", "--format=%B%x00", "HEAD..@{upstream}"))
        own = git("rev-list", "--count", "@{upstream}..HEAD")
    except _Stopped:
        return UpdateCheck(STOPPED, "The check was stopped.")
    except (_GitError, OSError) as e:
        return UpdateCheck(FAILED, f"Could not ask GitHub for a newer version: {e}")
    if not new:
        return UpdateCheck(NEWEST, f"This is the newest version ({here}).")
    if own != "0":     # git pull --ff-only of the updater would refuse
        return UpdateCheck(UNABLE, f"There is a newer version, but this folder ({here}) has changes of its own that "
                                   f"are not on GitHub (commits: {own}). {UPDATER} cannot combine them.", new)
    return UpdateCheck(AVAILABLE, "A newer version of NIMS Neuro is available.", new)


def _changes(log: str) -> list[str]:
    """What the commits changed: the notes for users of a release, else the title of the commit."""
    out = []
    for text in log.split("\0"):
        lines = text.strip().splitlines()
        notes = [n[2:].strip() for n in lines if n.startswith("- ")]
        if lines:
            out += notes if notes and lines[0].startswith(RELEASE_TITLE) else lines[:1]
    return out


def can_start_updater(folder: str = HOME) -> bool:
    return hasattr(os, "startfile") and os.path.isfile(os.path.join(folder, UPDATER))


def start_updater(folder: str = HOME):
    """Run update_nims.bat in its own window, as a double-click does. NIMS must close: its files are replaced."""
    os.startfile(os.path.join(folder, UPDATER), cwd=folder)


def _git(folder: str, args, stop: threading.Event, timeout: float) -> str:
    """Output of a git command; never asks for a login. The output goes to files, not pipes: git's helper
    processes keep a pipe open after git itself was ended."""
    env = dict(os.environ, GIT_TERMINAL_PROMPT="0", GCM_INTERACTIVE="never", LC_ALL="C")
    with tempfile.TemporaryFile() as out, tempfile.TemporaryFile() as err:
        p = subprocess.Popen(["git", *args], cwd=folder, env=env, stdin=subprocess.DEVNULL, stdout=out, stderr=err,
                             creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        end = time.monotonic() + timeout
        while True:
            try:
                p.wait(0.1)
                break
            except subprocess.TimeoutExpired:
                late = time.monotonic() > end
                if late or stop.is_set():
                    _end(p)
                    raise (_GitError("GitHub did not answer") if late else _Stopped()) from None
        out.seek(0)
        err.seek(0)
        if p.returncode:
            text = err.read().decode("utf-8", "replace").strip()
            raise _GitError(text.splitlines()[-1] if text else f"git {args[0]} failed")
        return out.read().decode("utf-8", "replace").strip()


def _end(p: subprocess.Popen):
    """End git and the helper processes it started (the one that talks to GitHub)."""
    if os.name == "nt":
        subprocess.run(["taskkill", "/F", "/T", "/PID", str(p.pid)], capture_output=True,
                       creationflags=subprocess.CREATE_NO_WINDOW)
    if p.poll() is None:
        p.kill()
    p.wait()
