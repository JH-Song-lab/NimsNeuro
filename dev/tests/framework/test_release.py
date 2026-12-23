"""A release puts only the user's files on main, and people who installed an earlier version can still update; what an
update from the old folder layout (before app/) leaves behind is tidied up without losing the user's files."""
import json
import os
import runpy
import subprocess
import sys
import tempfile
import zipfile

DEV = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(DEV, "tools"))
import release_main  # noqa: E402

tidy = runpy.run_path(os.path.join(os.path.dirname(DEV), "app", "old_layout.py"))["tidy"]
BATS = [f for f in release_main.RELEASE if f.endswith(".bat")]


def git(folder, *args):
    return subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.com", *args], cwd=folder, check=True,
                          capture_output=True, text=True, encoding="utf-8").stdout.strip()


def put(root, *files, text="x"):
    for f in files:
        path = os.path.join(root, f)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(text)


def files_in(root):
    return sorted(os.path.relpath(os.path.join(d, f), root).replace("\\", "/")
                  for d, _, files in os.walk(root) for f in files if ".git" not in os.path.relpath(d, root).split(os.sep))


def test_release_and_update_from_the_old_layout():
    root = tempfile.mkdtemp(prefix="nims-release-")
    github, work, pc = (os.path.join(root, n) for n in ("github.git", "work", "pc"))
    git(root, "init", "--bare", "-b", "main", github)
    git(root, "clone", github, work)
    git(work, "config", "user.name", "t")
    git(work, "config", "user.email", "t@example.com")
    git(work, "checkout", "-b", "main")
    old = ["nims/__init__.py", "nims/old.py", "tests/run_tests.py", "AGENTS.md", "README.md", "examples/README.md",
           "examples/Demo - all features/d.nimsws", *BATS]
    put(work, ".gitignore", text="__pycache__/\n")
    put(work, *old)
    git(work, "add", ".")
    git(work, "commit", "-m", "old layout")
    git(work, "push", "-u", "origin", "main")
    git(root, "clone", github, pc)
    put(pc, "nims/__pycache__/old.pyc", "tests/__pycache__/t.pyc", "nims_neuro.egg-info/PKG-INFO",
        "examples/내 예제/m.nimsws", "my project/a.nimsws", "nims/my_block.py")

    git(work, "checkout", "-b", "dev")
    git(work, "rm", "-r", "-q", "nims", "tests", "examples", "README.md", "AGENTS.md")
    put(work, "app/nims/__init__.py", "app/examples/Demo - all features/d.nimsws", "docs/README.md", "dev/AGENTS.md",
        "dev/tests/run_tests.py", "secret.txt")
    git(work, "add", ".")
    git(work, "commit", "-m", "new layout")
    before = git(work, "status", "--porcelain", "--branch")
    commit = release_main.make_commit(work, "dev", "origin/main", ["새 기능", "Fixed"])
    released = sorted(["app/release.json", "app/nims/__init__.py", "app/examples/Demo - all features/d.nimsws", "docs/README.md", *BATS])
    assert sorted(git(work, "ls-tree", "-r", "--name-only", commit).splitlines()) == released
    assert "- 새 기능\n- Fixed" in git(work, "log", "-1", "--format=%B", commit)
    assert git(work, "status", "--porcelain", "--branch") == before
    git(work, "push", "origin", f"{commit}:refs/heads/main")
    git(work, "fetch")
    try:
        release_main.make_commit(work, "dev", "origin/main", ["again"])
        assert False, "the same files were released twice"
    except SystemExit:
        pass
    put(work, "app/nims/new.py")
    git(work, "add", ".")
    git(work, "commit", "-m", "more")
    second = release_main.make_commit(work, "dev", "origin/main", ["third thing"])
    d = json.loads(git(work, "show", f"{second}:app/release.json"))
    assert d["number"] == 2 and [(r["number"], r["notes"]) for r in d["releases"]] == [(2, ["third thing"]), (1, ["새 기능", "Fixed"])]

    git(pc, "pull", "--ff-only")                    # what update_nims.bat does; then install_nims.bat tidies up
    done = tidy(pc)
    assert files_in(pc) == sorted([*released, "app/examples/내 예제/m.nimsws", "my project/a.nimsws", "nims/my_block.py"])
    assert not any(os.path.exists(os.path.join(pc, n)) for n in ("tests", "examples", "nims_neuro.egg-info"))
    assert len(done) == 1 and "내 예제" in done[0]
    assert tidy(pc) == []


def test_tidy_a_folder_updated_from_usb():
    """No git: the old program files are still there next to the new ones."""
    pc = tempfile.mkdtemp(prefix="nims-usb-")
    new = ["app/nims/__init__.py", "app/examples/README.md", "app/examples/Demo - all features/d.nimsws", "docs/SETUP.md", *BATS]
    mine = ["my project/a.nimsws", "examples/mine/m.nimsws", "tests/my measurement.txt"]
    put(pc, *new, *mine, "nims/__init__.py", "nims/modules/x.py", "pyproject.toml", "VERSION.txt",
        "examples/Demo - all features/d.nimsws")
    put(pc, "README.md", text="# NIMS Neuro\n")
    put(pc, "examples/README.md", text="# Example workspaces\n")
    tidy(pc)
    assert files_in(pc) == sorted([*new, "my project/a.nimsws", "app/examples/mine/m.nimsws", "tests/my measurement.txt"])


def test_a_folder_without_the_new_program_is_left_alone():
    pc = tempfile.mkdtemp(prefix="nims-old-")
    put(pc, "nims/__init__.py", "examples/mine/m.nimsws", "pyproject.toml")
    assert tidy(pc) == [] and len(files_in(pc)) == 3


def test_updating_from_usb_keeps_the_examples_the_user_saved():
    """install_nims.bat copies a new version (USB) over an installed one; run here up to the copying."""
    if sys.platform != "win32":
        return
    root = tempfile.mkdtemp(prefix="nims-usb-")
    usb, pc = os.path.join(root, "usb"), os.path.join(root, "pc 한글", "NimsNeuro")
    demo = "app/examples/Demo - all features/"
    put(usb, "app/nims/__init__.py", "app/examples/README.md", demo + "d.nimsws", "docs/SETUP.md", "run_nims.bat", text="new")
    put(usb, "install_nims.bat", text="@exit /b 0\r\n")          # what runs after the copying: not the point here
    with open(os.path.join(os.path.dirname(DEV), "install_nims.bat"), "rb") as f, \
            open(os.path.join(usb, "copy_part.bat"), "wb") as g:
        g.write(f.read())
    put(pc, "app/nims/__init__.py", "app/nims/gone.py", demo + "d.nimsws", demo + "gone.nimsws", "run_nims.bat",
        "app/examples/my example/m.nimsws", "app/examples/my example/data/r.npz", "my project/a.nimsws", text="old")
    r = subprocess.run(["cmd", "/d", "/c", ".\\copy_part.bat"], cwd=usb, stdin=subprocess.DEVNULL, capture_output=True,
                       env={**os.environ, "NIMS_INSTALL_TO": os.path.dirname(pc)}, timeout=120)
    assert r.returncode == 0 and b"Copied." in r.stdout, r.stdout
    assert files_in(pc) == sorted(["app/nims/__init__.py", "app/examples/README.md", demo + "d.nimsws", "docs/SETUP.md",
                                   "app/examples/my example/m.nimsws", "app/examples/my example/data/r.npz",
                                   "my project/a.nimsws", "run_nims.bat", "install_nims.bat", "copy_part.bat"])
    with open(os.path.join(pc, demo, "d.nimsws")) as f:
        assert f.read() == "new"


def update(pc, address):
    """The real update_nims.bat of the folder pc, with another address for the ZIP."""
    temp = tempfile.mkdtemp(prefix="nims-temp-")
    r = subprocess.run(["cmd", "/d", "/c", ".\\update_nims.bat"], cwd=pc, stdin=subprocess.DEVNULL, capture_output=True,
                       env={**os.environ, "TEMP": temp, "TMP": temp, "NIMS_UPDATE_ZIP": address}, timeout=120)
    assert not os.path.exists(os.path.join(temp, "nims_update"))
    return r.stdout.decode("utf-8", "replace")


def contents(folder):
    out = {}
    for f in files_in(folder):
        with open(os.path.join(folder, f), "rb") as fh:
            out[f] = fh.read()
    return out


def test_a_folder_without_git_updates_itself():
    """update_nims.bat downloads the new version; run here up to the copying (then a stand-in for the installation)."""
    if sys.platform != "win32":
        return
    root = tempfile.mkdtemp(prefix="nims-zip-")
    new, pc = os.path.join(root, "NimsNeuro-main"), os.path.join(root, "받은 파일", "NimsNeuro-main (1)")
    program = ["app/nims/__init__.py", "app/pyproject.toml", "docs/SETUP.md", "app/examples/Demo - all features/d.nimsws"]
    mine = ["app/examples/my example/m.nimsws", "my project/a.nimsws", "notes.txt"]
    put(new, *program, "app/release.json", text="new")
    put(pc, *program, *mine, "app/nims/gone.py", "app/release.json", text="old")
    for bat in BATS:
        with open(os.path.join(os.path.dirname(DEV), bat), "rb") as f:
            text = f.read()
        if bat == "install_nims.bat":       # from :install on it needs conda and the internet: not the point here
            text = text[:text.index(b"\r\n:install\r\n")] + b"\r\n:install\r\necho INSTALL in %HOME_DIR%\r\nexit /b 0\r\n"
        for folder in (new, pc):
            with open(os.path.join(folder, bat), "wb") as g:
                g.write(text)
    good, broken, other = (os.path.join(root, n) for n in ("good.zip", "broken.zip", "other.zip"))
    with zipfile.ZipFile(good, "w", zipfile.ZIP_DEFLATED) as z:
        for f in files_in(new):
            z.write(os.path.join(new, f), "NimsNeuro-main/" + f)
    with open(good, "rb") as f, open(broken, "wb") as g:
        g.write(f.read()[:-2000])
    with zipfile.ZipFile(other, "w") as z:
        z.writestr("NimsNeuro-main/install_nims.bat", "echo wrong")

    before = contents(pc)
    for address in (broken, other, os.path.join(root, "gone.zip")):
        said = update(pc, "file:///" + address.replace("\\", "/"))
        assert "Nothing was changed" in said and "INSTALL" not in said, said
        assert contents(pc) == before
    said = update(pc, "file:///" + good.replace("\\", "/"))
    assert said.count("INSTALL in") == 1 and "Copied." in said, said
    assert contents(pc) == {**contents(new), **{f: b"old" for f in mine}}
    said = update(pc, "file:///" + good.replace("\\", "/"))
    assert "Already the newest version" in said and "INSTALL in" in said, said


def test_bat_files_are_released_with_windows_line_ends():
    """GitHub's ZIP has the files as committed, and cmd can lose its place in a .bat with Unix line ends."""
    for bat in BATS:
        data = subprocess.run(["git", "show", f":{bat}"], cwd=os.path.dirname(DEV), check=True, capture_output=True).stdout
        assert data.count(b"\n") == data.count(b"\r\n") > 0, f"git -c core.autocrlf=false add {bat}"
