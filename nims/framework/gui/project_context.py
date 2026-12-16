"""The open workspace's project, for windows that do not know the main window (block windows, views, editors).

The main window registers how to get the workspace path and how to save it as a project:

    set_source(lambda: ws.path, lambda: save_workspace_as() and ws.path)

ws_path() is None while the workspace is unsaved; ensure() saves it first (None = cancelled).
"""
from __future__ import annotations

_source = {"ws_path": lambda: None, "ensure": None, "recordings": lambda: []}


def set_recordings(fn):
    """fn() -> [(title, load)] of the workspace's recordings; load() -> (channels, electrodes, channel names) (may
    read the file)."""
    _source["recordings"] = fn


def recordings() -> list:
    try:
        return list(_source["recordings"]())
    except Exception:
        return []


def set_source(ws_path_fn, ensure_fn=None):
    _source["ws_path"] = ws_path_fn
    _source["ensure"] = ensure_fn


def ws_path() -> str | None:
    return _source["ws_path"]()


def ensure() -> str | None:
    """The workspace path, saving the workspace as a project first when needed."""
    p = ws_path()
    if p is None and _source["ensure"] is not None:
        p = _source["ensure"]() or None
    return p
