"""Registry of viewer windows, keyed by the viewer block's window name (spec.window).

View blocks (nims/framework/core/view_blocks/) get their window when their widget registers (nims/framework/gui/views/registry.py);
window_for() loads those widgets the first time a name is not found.
"""
from __future__ import annotations

from nims.framework.core import user_modules

WINDOWS: dict[str, type] = {}
user_modules.track("window", WINDOWS)   # window files of modules outside nims/modules


def register_window(name: str):
    def deco(cls):
        WINDOWS[name] = cls
        return cls
    return deco


def window_for(spec) -> type | None:
    if spec is None:
        return None
    name = spec.window or spec.name
    if name not in WINDOWS:
        from nims.framework.gui.views import load_views   # view block windows register with their widgets
        load_views()
    return WINDOWS.get(name)


def shows_plot(spec) -> bool:
    """A computing block whose window draws its data (Spectral analysis, Spike Detection, PSTH, …): marked
    with a small chart on the canvas. View blocks are drawn as monitors instead; editors keep their pencil."""
    if spec is None or spec.kind == "view" or not spec.window:
        return False
    from nims.framework.gui.windows import load_windows
    load_windows()
    return bool(getattr(window_for(spec), "shows_plot", False))
