"""Tidy up a NimsNeuro folder from before 2026-12-23, when the program lay next to the .bat files instead of in app/.
Run by install_nims.bat (so also after an update):  python -I old_layout.py <NimsNeuro folder>

An update leaves behind what the user or Python put into the old folders. Examples the user saved move to
app/examples; Python's own leftovers are removed. In a folder without git (from a USB stick) the old program files are
still there too: those are removed by name. Everything else stays where it is.
"""
from __future__ import annotations

import os
import shutil
import sys

OLD_FILES = ("pyproject.toml", "requirements-lock.txt", "uninstall_nims.ps1", "VERSION.txt")


def tidy(home: str) -> list[str]:
    """What was done, one line each."""
    done: list[str] = []
    if not os.path.isfile(os.path.join(home, "app", "nims", "__init__.py")):
        return done
    done += _move_examples(home)
    if not os.path.exists(os.path.join(home, ".git")) and os.path.isfile(os.path.join(home, "nims", "__init__.py")):
        shutil.rmtree(os.path.join(home, "nims"))
        for name in OLD_FILES:
            if os.path.isfile(os.path.join(home, name)):
                os.remove(os.path.join(home, name))
        if _first_line(os.path.join(home, "README.md")) == "# NIMS Neuro":
            os.remove(os.path.join(home, "README.md"))
        done.append("removed the program files of the old version")
    shutil.rmtree(os.path.join(home, "nims_neuro.egg-info"), ignore_errors=True)
    for name in ("nims", "tests", "tools"):       # git removed the files, not what Python made from them
        _remove_bytecode(os.path.join(home, name))
    return done


def _move_examples(home: str) -> list[str]:
    old, new = os.path.join(home, "examples"), os.path.join(home, "app", "examples")
    if not os.path.isdir(old):
        return []
    done = []
    for name in sorted(os.listdir(old)):
        path = os.path.join(old, name)
        if os.path.isdir(path) and not os.path.exists(os.path.join(new, name)):
            shutil.move(path, os.path.join(new, name))
            done.append(f"moved your example '{name}' to app\\examples")
    if not os.path.exists(os.path.join(home, ".git")):       # the shipped ones: now in app/examples
        shutil.rmtree(os.path.join(old, "Demo - all features"), ignore_errors=True)
        if _first_line(os.path.join(old, "README.md")) == "# Example workspaces":
            os.remove(os.path.join(old, "README.md"))
    if not os.listdir(old):
        os.rmdir(old)
    return done


def _first_line(path: str) -> str:
    try:
        with open(path, encoding="utf-8") as f:
            return f.readline().strip()
    except (OSError, UnicodeDecodeError):
        return ""


def _remove_bytecode(folder: str):
    """Remove __pycache__ folders in `folder`, and the folders that are empty then."""
    for path, _dirs, _files in os.walk(folder, topdown=False):
        if os.path.basename(path) == "__pycache__":
            shutil.rmtree(path, ignore_errors=True)
        elif not os.listdir(path):
            os.rmdir(path)


if __name__ == "__main__":
    for line in tidy(sys.argv[1]):
        print("    " + line)
