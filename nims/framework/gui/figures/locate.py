"""Where figures are saved: the open project's figures folder, one subfolder per category.

The project comes from nims/framework/gui/project_context.py (registered by the main window). While the workspace
is unsaved, ensure_figures_dir() first saves it as a project (the same Save-as dialog).
"""
from __future__ import annotations

import os

from nims.framework.graph import project

from .. import project_context


def set_project_source(ws_path_fn, ensure_fn=None):
    """Same as project_context.set_source (kept for scripts and tests)."""
    project_context.set_source(ws_path_fn, ensure_fn)


def figures_dir(category: str = "", make: bool = True) -> str | None:
    root = project.subfolder(project_context.ws_path(), project.FIGURES, make=make)
    if root is None:
        return None
    d = os.path.join(root, category) if category else root
    if make:
        os.makedirs(d, exist_ok=True)
    return d


def ensure_figures_dir(category: str = "") -> str | None:
    """The figures folder, saving the workspace as a project first when needed (None = cancelled)."""
    d = figures_dir(category)
    if d is None and project_context.ensure():
        d = figures_dir(category)
    return d


def categories() -> list[str]:
    """Existing category subfolders of the project's figures folder."""
    root = figures_dir(make=False)
    if not root or not os.path.isdir(root):
        return []
    return sorted(e.name for e in os.scandir(root) if e.is_dir())
