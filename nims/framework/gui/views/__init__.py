"""View blocks in the GUI: which widget draws each view block, and the window that hosts it.

  registry.py      register_view(block name)(factory): the widget of a view block; views_for(type): the
                   view blocks that can show a data type (the right-click View ▸ menu)
  view_window.py   ViewBlockWindow: the window of every view block registered here, fed from the block's
                   "in" input, or — as a temporary View — from another block's output

The widgets themselves are in nims/framework/gui/scopes/ (one file per view); the Qt-free block definitions are in
nims/viewers/views/. load_views() imports them all.
"""
from .registry import VIEWS, ViewSpec, register_view, view_order, views_for

_loaded = False


def load_views():
    """Import every view widget (they register themselves) and every viewer window."""
    global _loaded
    if not _loaded:
        _loaded = True
        from nims.framework.core.registry import import_all
        from ..viewers import load_windows
        import_all("nims.framework.gui.scopes")
        load_windows()
