"""Live viewer windows (one per file). Every module here is imported by load_windows().

Block definitions (Qt-free compute + params) live in nims/viewers/; their windows live here.
"""
from .base import ViewerWindow
from .channel_link import channel_bus
from .registry import WINDOWS, register_window, shows_plot, window_for

_loaded = False


def load_windows():
    global _loaded
    if not _loaded:
        _loaded = True
        from nims.framework.core.registry import import_all
        import_all("nims.framework.gui.viewers")
