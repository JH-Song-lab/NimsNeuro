"""The uninstaller (uninstall_nims.ps1) without its window, on an installation imitated in a temporary folder: what is
ticked at first, what is removed, and above all what stays. Every place it looks at is given here, so it never sees
the real installation of this PC."""
import json
import os
import subprocess
import sys
import tempfile
import uuid

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SCRIPT = os.path.join(ROOT, "uninstall_nims.ps1")
WINDOWS = sys.platform == "win32"


def put(*path):
    path = os.path.join(*path)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write("x")
    return path


def git(folder, *args):
    return subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.com", *args], cwd=folder, check=True,
                          capture_output=True, text=True, encoding="utf-8").stdout


class Pc:
    """A PC with NIMS Neuro: program folder, data folder, desktop, conda with the environments nimsneuro and other."""

    def __init__(self, home_name="NimsNeuro 한글 & (1)"):
        self.root = tempfile.mkdtemp(prefix="nims-uninstall-")
        self.home = os.path.join(self.root, home_name)
        self.data, self.desktop = os.path.join(self.root, "data"), os.path.join(self.root, "desktop")
        self.temp, self.pip = os.path.join(self.root, "temp"), os.path.join(self.root, "pip", "cache")
        self.conda = os.path.join(self.root, "conda")
        self.key = "NIMS Neuro test " + uuid.uuid4().hex
        os.makedirs(self.desktop)
        for f in ("run_nims.bat", "uninstall_nims.bat", "README.md", "nims/__init__.py", "docs/SETUP.md",
                  "examples/README.md", "examples/Demo - all features/Demo - all features.nimsws"):
            put(self.home, f)
        for f in ("modules/mine.py", "channel maps/my map.json", "autosave/session-1.nimsws", "approved_code.json"):
            put(self.data, f)
        put(self.temp, "Miniforge3-Windows-x86_64.exe")
        put(self.temp, "nims_cache", "1", "a.npy")
        put(self.temp, "of another program.txt")
        put(self.pip, "wheel")
        put(self.conda, "Uninstall-Miniforge3.exe")
        for env in ("nimsneuro", "other"):
            put(self.conda, "envs", env, "conda-meta", "history")
        # conda itself: `info` tells the folders, `env remove` leaves files behind, as the real one can
        info = {"root_prefix": self.conda, "envs_dirs": [os.path.join(self.conda, "envs")],
                "envs": [self.conda] + [os.path.join(self.conda, "envs", e) for e in ("nimsneuro", "other")]}
        with open(os.path.join(self.conda, "info.json"), "w", encoding="utf-8") as f:
            json.dump(info, f)
        self.bat = os.path.join(self.conda, "conda.bat")
        with open(self.bat, "w", encoding="ascii", newline="\r\n") as f:
            f.write('@echo off\nif "%1"=="info" type "%~dp0info.json"\necho %*>>"%~dp0calls.txt"\n')
        self.run_ps("$s=(New-Object -ComObject WScript.Shell).CreateShortcut($env:LINK); $s.TargetPath=$env:TARGET; $s.Save()",
                    LINK=os.path.join(self.desktop, "NimsNeuro.lnk"), TARGET=os.path.join(self.home, "run_nims.bat"))
        self.run_ps("New-Item -Path $env:KEY -Force | Out-Null", KEY=f"HKCU:\\Software\\{self.key}")

    @staticmethod
    def run_ps(code, **env):
        return subprocess.run(["powershell", "-NoProfile", "-Command", code], env={**os.environ, **env}, check=True,
                              capture_output=True, text=True).stdout.strip()

    def has_key(self):
        return self.run_ps("Test-Path $env:KEY", KEY=f"HKCU:\\Software\\{self.key}") == "True"

    def call(self, *args):
        env = {**os.environ, "NIMS_UNINSTALL_HOME": self.home + "\\"}      # as uninstall_nims.bat gives it
        env.pop("NIMS_ENV", None)
        r = subprocess.run(["powershell", "-NoProfile", "-STA", "-ExecutionPolicy", "Bypass", "-File", SCRIPT,
                            "-Desktop", self.desktop, "-DataDir", self.data, "-PipCache", self.pip,
                            "-TempDir", self.temp, "-RegKey", f"HKCU:\\Software\\{self.key}", "-CondaBat", self.bat,
                            "-NoRecycle", *args], env=env, capture_output=True, text=True, encoding="utf-8", timeout=120)
        assert r.returncode == 0, r.stdout + r.stderr
        return r.stdout

    def items(self):
        return {i["Id"]: i for i in json.loads(self.call("-List"))}

    def exists(self, *path):
        return os.path.exists(os.path.join(self.root, *path))

    def close(self):
        self.run_ps("if (Test-Path $env:KEY) { Remove-Item $env:KEY -Recurse }", KEY=f"HKCU:\\Software\\{self.key}")


def test_only_the_program_itself_is_ticked_and_looking_removes_nothing():
    if not WINDOWS:
        return
    pc = Pc()
    try:
        before = sorted(os.path.join(d, f) for d, _, files in os.walk(pc.root) for f in files if f != "calls.txt")
        items = pc.items()
        assert {i for i, v in items.items() if v["Ticked"]} == {"env", "shortcut", "files", "temp"}
        assert {i for i, v in items.items() if not v["Ticked"]} == {"settings", "library", "autosave", "pipcache", "conda"}
        assert "other" in items["conda"]["Note"] and "nimsneuro" not in items["conda"]["Note"]
        assert before == sorted(os.path.join(d, f) for d, _, files in os.walk(pc.root) for f in files if f != "calls.txt")
        assert pc.has_key()
    finally:
        pc.close()


def test_removes_the_program_and_keeps_what_the_user_made():
    if not WINDOWS:
        return
    pc = Pc()
    try:
        for f in ("my project/a.nimsws", "tools/hammer.txt", "examples/my example/b.nimsws"):
            put(pc.home, f)
        out = pc.call("-Remove", "env,shortcut,files,temp")
        assert "NOT REMOVED" not in out
        with open(os.path.join(pc.conda, "calls.txt"), encoding="utf-8", errors="replace") as f:
            assert "envs\\nimsneuro\" --all" in f.read()     # conda takes it off its own list
        assert not pc.exists("conda", "envs", "nimsneuro") and pc.exists("conda", "envs", "other")
        assert os.listdir(pc.desktop) == [] and os.listdir(pc.temp) == ["of another program.txt"]
        left = sorted(os.path.relpath(os.path.join(d, f), pc.home).replace("\\", "/")
                      for d, _, files in os.walk(pc.home) for f in files)
        assert left == ["examples/my example/b.nimsws", "my project/a.nimsws", "tools/hammer.txt"]
        assert "my project" in out                      # the user is told what is still there
        assert pc.exists("data", "modules", "mine.py") and pc.exists("data", "autosave", "session-1.nimsws")
        assert pc.exists("pip", "cache", "wheel") and pc.has_key()
        pc.call("-Remove", "settings,library,autosave,pipcache")
        assert not os.path.exists(pc.data) and not os.path.exists(pc.pip) and not pc.has_key()
    finally:
        pc.close()


def test_an_untouched_folder_goes_completely():
    if not WINDOWS:
        return
    pc = Pc()
    try:
        pc.call("-Remove", "files")
        assert not os.path.exists(pc.home) and pc.exists("conda", "envs", "nimsneuro", "conda-meta", "history")
    finally:
        pc.close()


def test_a_shortcut_to_another_copy_stays():
    if not WINDOWS:
        return
    pc = Pc()
    try:
        pc.home = os.path.join(pc.root, "second copy")
        put(pc.home, "run_nims.bat")
        assert "shortcut" not in pc.items()
    finally:
        pc.close()


def test_when_something_fails_the_uninstaller_stays_to_run_again():
    if not WINDOWS:
        return
    pc = Pc()
    try:
        with open(os.path.join(pc.conda, "envs", "nimsneuro", "in use.dll"), "w"):     # Windows does not delete open files
            out = pc.call("-Remove", "env,files")
        assert out.count("NOT REMOVED") == 2 and os.path.exists(os.path.join(pc.home, "uninstall_nims.bat"))
        assert "NOT REMOVED" not in pc.call("-Remove", "env,files") and not os.path.exists(pc.home)
    finally:
        pc.close()


def test_code_that_is_nowhere_else_is_never_removed():
    """A git clone goes only when GitHub has everything in it."""
    if not WINDOWS:
        return
    pc = Pc()
    try:
        github = os.path.join(pc.root, "github.git")
        git(pc.root, "init", "--bare", "-b", "main", github)
        git(pc.home, "init", "-b", "main")
        git(pc.home, "add", ".")
        git(pc.home, "commit", "-m", "released")
        git(pc.home, "remote", "add", "origin", github)
        git(pc.home, "push", "-u", "origin", "main")
        put(pc.home, "my project", "a.nimsws")                       # the user's, not code
        assert pc.items()["files"]["Allowed"]

        def refused():
            assert not pc.items()["files"]["Allowed"]
            pc.call("-Remove", "files")                              # not even when asked for
            assert os.path.exists(os.path.join(pc.home, "nims", "__init__.py"))
        new = put(pc.home, "nims", "my_block.py")                    # a file added to the program
        refused()
        os.remove(new)
        with open(os.path.join(pc.home, "nims", "__init__.py"), "a") as f:
            f.write("changed")
        refused()
        git(pc.home, "stash")
        refused()
        git(pc.home, "stash", "drop")
        git(pc.home, "commit", "--allow-empty", "-m", "mine")
        refused()
        git(pc.home, "reset", "--hard", "origin/main")
        git(pc.home, "checkout", "-b", "dev")
        refused()
        git(pc.home, "checkout", "main")
        git(pc.home, "branch", "-D", "dev")
        assert pc.items()["files"]["Allowed"]
        pc.call("-Remove", "files")
        assert os.listdir(pc.home) == ["my project"]
    finally:
        pc.close()


def test_the_list_of_program_files_is_complete():
    """Every file of the repository is on the uninstaller's list (a new file next to nims/ or a new example must be
    added there, or it stays behind)."""
    with open(SCRIPT, encoding="ascii") as f:
        text = f.read()
    names = text[text.index("$ProgramNames = @("):text.index("# --- helpers")]
    for path in subprocess.run(["git", "ls-files", "-z"], cwd=ROOT, check=True, capture_output=True, text=True,
                               encoding="utf-8").stdout.strip("\0").split("\0"):
        parts = path.split("/")
        top = "\\".join(parts[:2]) if parts[0] == "examples" else parts[0]
        assert f"'{top}'" in names, f"{top} is not in $ProgramNames of uninstall_nims.ps1"
