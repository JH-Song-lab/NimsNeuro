"""Block windows: the base class, the registry and the windows shared by many blocks (Settings form, ...).

Each block's own window is <block file>_window.py next to the block in nims/modules/; load_windows() imports
those and every module here when the GUI starts (the block files themselves stay Qt-free).
"""
from nims.framework.gui.windows.base import ViewerWindow
from nims.framework.gui.windows.channel_link import channel_bus
from nims.framework.gui.windows.registry import WINDOWS, register_window, shows_plot, window_for

_loaded = False


def load_windows():
    global _loaded
    if not _loaded:
        _loaded = True
        from nims.framework.core.registry import MODULES_PACKAGE, import_all, load_plugins
        load_plugins()
        import_all("nims.framework.gui.windows")            # windows shared by many blocks (Settings form, ...)
        import_all(MODULES_PACKAGE, windows=True)            # each block's own window (<block>_window.py)
        from nims.framework.core import user_modules
        user_modules.load_windows()                          # and those of the module library / open project
