"""The check for a newer version, on small git repositories made here (no internet): "github" is a local repository,
"pc" a clone of it, as a user's NimsNeuro folder is a clone of the real one."""
import os
import socket
import subprocess
import tempfile
import threading
import time

from nims.framework.core import updates


def git(folder, *args):
    subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.com", *args], cwd=folder, check=True,
                   capture_output=True)


def commit(folder, title):
    with open(os.path.join(folder, "code.txt"), "a", encoding="utf-8") as f:
        f.write(title + "\n")
    git(folder, "add", "code.txt")
    git(folder, "commit", "-m", title + "\n\nLonger text.")


def github_and_pc():
    root = tempfile.mkdtemp(prefix="nims-updates-")
    github, pc = os.path.join(root, "github"), os.path.join(root, "pc")
    os.mkdir(github)
    git(github, "init", "-b", "main")
    commit(github, "first")
    git(root, "clone", github, pc)
    return github, pc


def code(folder):
    with open(os.path.join(folder, "code.txt"), encoding="utf-8") as f:
        return f.read()


def test_same_version():
    _github, pc = github_and_pc()
    r = updates.check(pc)
    assert r.state == updates.NEWEST and r.changes == []


def test_newer_version_lists_changes_and_touches_no_file():
    github, pc = github_and_pc()
    commit(github, "second")
    commit(github, "셋째 µV")
    git(github, "checkout", "-b", "dev")
    commit(github, "not released")       # another branch: not for this folder
    before = code(pc)
    r = updates.check(pc)
    assert r.state == updates.AVAILABLE and r.changes == ["셋째 µV", "second"]
    assert code(pc) == before
    git(pc, "pull", "--ff-only")          # what update_nims.bat does
    assert updates.check(pc).state == updates.NEWEST


def test_a_release_shows_its_notes_for_users():
    github, pc = github_and_pc()
    git(github, "commit", "--allow-empty", "-m", updates.RELEASE_TITLE + " 2026-12-23\n\n- Figures as PDF\n- 새 블록\n\nNot this.")
    git(github, "commit", "--allow-empty", "-m", "An ordinary commit\n\n- detail")
    assert updates.check(pc).changes == ["An ordinary commit", "Figures as PDF", "새 블록"]


def test_own_commits_are_not_an_older_version():
    github, pc = github_and_pc()
    commit(pc, "mine")
    assert updates.check(pc).state == updates.NEWEST
    commit(github, "second")              # now both have their own: the updater could not pull
    assert updates.check(pc).state == updates.UNABLE


def test_folders_that_cannot_ask():
    assert updates.check(tempfile.mkdtemp()).state == updates.UNABLE     # copied from USB: no .git
    _github, pc = github_and_pc()
    git(pc, "checkout", "-b", "alone")    # follows no branch on GitHub
    assert updates.check(pc).state == updates.UNABLE


def test_no_internet():
    github, pc = github_and_pc()
    commit(github, "second")
    git(pc, "remote", "set-url", "origin", os.path.join(os.path.dirname(pc), "gone"))
    r = updates.check(pc)
    assert r.state == updates.FAILED and r.changes == []


def test_no_answer_ends_in_time():
    """A server that accepts the connection and never answers: the check gives up, or ends when it is stopped."""
    _github, pc = github_and_pc()
    with socket.create_server(("127.0.0.1", 0)) as server:
        git(pc, "remote", "set-url", "origin", f"http://127.0.0.1:{server.getsockname()[1]}/x.git")
        git(pc, "config", "http.proxy", "")
        start = time.monotonic()
        assert updates.check(pc, timeout=2).state == updates.FAILED
        assert 2 <= time.monotonic() - start < 15
        stop = threading.Event()
        threading.Timer(1.0, stop.set).start()
        start = time.monotonic()
        assert updates.check(pc, stop, timeout=60).state == updates.STOPPED
        assert time.monotonic() - start < 15
