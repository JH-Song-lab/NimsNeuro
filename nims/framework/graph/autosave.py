"""Autosave: recovery copies of the open workspace, so a crash does not lose the pipeline.

Every running NIMS window (session) writes its unsaved workspace to its own file in the recovery
folder every AUTOSAVE_SECONDS while there are unsaved changes. The user's .nimsws file is never
written by autosave. Saving, closing, or starting a new / opening another workspace removes the copy;
after a crash it stays, and the next start offers to recover it (nims/framework/gui/main_window/autosave_actions.py,
which also locks each session's copy so a second window does not take it over).

Recovery folder: $NIMS_AUTOSAVE_DIR, else %LOCALAPPDATA%/NIMS Neuro/autosave (Windows) or
~/.local/share/nims-neuro/autosave. Like a workspace, a copy holds the graph, parameters and file
paths, never data.
"""
from __future__ import annotations

import glob
import json
import os
import sys
import time
import uuid

from .serialize import WS_EXT, Workspace

AUTOSAVE_SECONDS = 30
ENV = "NIMS_AUTOSAVE_DIR"
PREFIX = "session-"


def recovery_dir() -> str:
    d = os.environ.get(ENV)
    if not d:
        if sys.platform == "win32":
            base = os.environ.get("LOCALAPPDATA") or os.path.expanduser("~")
            d = os.path.join(base, "NIMS Neuro", "autosave")
        else:
            d = os.path.join(os.path.expanduser("~"), ".local", "share", "nims-neuro", "autosave")
    os.makedirs(d, exist_ok=True)
    return d


def new_session_path() -> str:
    return os.path.join(recovery_dir(), f"{PREFIX}{uuid.uuid4().hex[:12]}{WS_EXT}")


def lock_path(path: str) -> str:
    return os.path.splitext(path)[0] + ".lock"


def recovery_files() -> list[str]:
    """Every recovery copy in the folder, newest first."""
    files = glob.glob(os.path.join(recovery_dir(), f"{PREFIX}*{WS_EXT}"))
    return sorted(files, key=os.path.getmtime, reverse=True)


def write(ws: Workspace, path: str, last: str | None = None) -> str:
    """Write the recovery copy of `ws` (atomically) unless it equals `last`. Returns the text written."""
    d = ws.to_dict(base_dir=os.path.dirname(path))
    d["autosave"] = {"of": ws.path, "blocks": sum(1 for _ in ws.graph.iter_all())}
    text = json.dumps(d, indent=1, ensure_ascii=False)
    if text != last:
        tmp = path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            f.write(text)
        os.replace(tmp, path)
    return text


def read_info(path: str) -> dict | None:
    """{"path", "of" (workspace file or None), "blocks", "time"} of a recovery copy (None if unreadable)."""
    try:
        with open(path, encoding="utf-8") as f:
            d = json.load(f)
        info = d.get("autosave") or {}
        return {"path": path, "of": info.get("of"), "blocks": int(info.get("blocks", 0)),
                "time": os.path.getmtime(path)}
    except (OSError, ValueError, TypeError):
        return None


def describe(info: dict) -> str:
    name = os.path.basename(info["of"]) if info.get("of") else "an untitled workspace"
    when = time.strftime("%Y-%m-%d %H:%M", time.localtime(info["time"]))
    return f"{name} ({info['blocks']} blocks, autosaved {when})"


def load(path: str) -> Workspace:
    """The workspace of a recovery copy; its path is the file it was a copy of (None if untitled)."""
    info = read_info(path) or {}
    ws = Workspace.load(path)
    ws.path = info.get("of")
    return ws


def remove(path: str):
    for p in (path, path + ".tmp"):
        try:
            os.remove(p)
        except OSError:
            pass
