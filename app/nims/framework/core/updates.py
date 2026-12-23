"""Is a newer NIMS Neuro on GitHub? (the update itself is update_nims.bat)

A folder without git (ZIP, USB): the number in app/release.json, written by every release (dev/tools/release_main.py),
is compared with the one on GitHub.

A folder made with git clone: check() asks GitHub for the newest commits of the branch this folder uses (git fetch: only git's own records in
.git change, never the program's files) and compares them with the installed commit. The version number is not used:
it does not change with every release. A folder with commits of its own (a developer's) is not "older" for that.
"""
from __future__ import annotations

import json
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
RELEASE_FILE = os.path.join("app", "release.json")
RELEASE_URL = "https://raw.githubusercontent.com/JH-Song-lab/NimsNeuro/main/app/release.json"
RELEASE_TITLE = "NIMS Neuro update"     # commits made by dev/tools/release_main.py: their "- " lines are for users
TIMEOUT_S = 60.0

NEWEST, AVAILABLE = "newest", "available"
UNABLE = "unable"      # this folder cannot be updated from GitHub (no release number, git not installed, ...)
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


def check(folder: str = HOME, stop: threading.Event | None = None, timeout: float = TIMEOUT_S,
          url: str = RELEASE_URL) -> UpdateCheck:
    """Compare `folder` with GitHub. Takes as long as the internet does (at most about `timeout` s): call it from a
    thread; setting `stop` ends it."""
    stop = stop or threading.Event()
    if not os.path.exists(os.path.join(folder, ".git")):
        return _check_release(folder, stop, timeout, url)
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


def _check_release(folder: str, stop: threading.Event, timeout: float, url: str) -> UpdateCheck:
    """A folder without git: is the release on GitHub a later one?"""
    try:
        with open(os.path.join(folder, RELEASE_FILE), encoding="utf-8") as fh:
            here, _ = _release(fh.read(), 0)
    except (OSError, ValueError):
        return UpdateCheck(UNABLE, f"This NimsNeuro folder does not say which release it is ({RELEASE_FILE}). Double-click "
                                   f"{UPDATER} to get the newest one.")
    try:
        # curl is part of Windows and uses its certificates and proxy settings
        there, new = _release(_run(["curl", "-L", "--fail", "--silent", "--show-error", url], folder, stop, timeout), here)
    except _Stopped:
        return UpdateCheck(STOPPED, "The check was stopped.")
    except (_GitError, OSError, ValueError) as e:
        return UpdateCheck(FAILED, f"Could not ask GitHub for a newer version: {e}")
    if there <= here:
        return UpdateCheck(NEWEST, f"This is the newest version (release {here}).")
    return UpdateCheck(AVAILABLE, "A newer version of NIMS Neuro is available.", new)


def _release(text: str, after: int) -> tuple[int, list[str]]:
    """(number, what the releases after number `after` changed, newest first) of a release.json; ValueError when it is
    not one."""
    try:
        d = json.loads(text)
        return int(d["number"]), [str(n) for r in d["releases"] if r["number"] > after for n in r["notes"]]
    except (KeyError, TypeError) as e:
        raise ValueError(f"unexpected release file ({e})") from None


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
    """Output of a git command; never asks for a login."""
    return _run(["git", *args], folder, stop, timeout)


def _run(command: list[str], folder: str, stop: threading.Event, timeout: float) -> str:
    """Output of a program. It goes to files, not pipes: git's helper processes keep a pipe open after git itself was
    ended."""
    env = dict(os.environ, GIT_TERMINAL_PROMPT="0", GCM_INTERACTIVE="never", LC_ALL="C")
    with tempfile.TemporaryFile() as out, tempfile.TemporaryFile() as err:
        p = subprocess.Popen(command, cwd=folder, env=env, stdin=subprocess.DEVNULL, stdout=out, stderr=err,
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
            raise _GitError(text.splitlines()[-1] if text else f"{command[0]} failed")
        return out.read().decode("utf-8", "replace").strip()


def _end(p: subprocess.Popen):
    """End git and the helper processes it started (the one that talks to GitHub)."""
    if os.name == "nt":
        subprocess.run(["taskkill", "/F", "/T", "/PID", str(p.pid)], capture_output=True,
                       creationflags=subprocess.CREATE_NO_WINDOW)
    if p.poll() is None:
        p.kill()
    p.wait()
