"""Probe layouts in the GUI: the editor, the layout picker used by probe-shaped views, and the library list.

    editor.py    ProbeEditor — grid and µm editing, save to the project / my library, import / export
    picker.py    LayoutPicker — "Probe layout: [list] [Edit…]"
    library.py   layouts for a recording (project, library, built-in) and probe_bus.saved
"""
from .library import all_layouts, layouts_for_channels, probe_bus
from .picker import LayoutPicker


def open_probe_editor(layout=None, channels=None, parent=None):
    from .editor import ProbeEditor
    ed = ProbeEditor(layout, channels, parent)
    ed.show()
    return ed


__all__ = ["LayoutPicker", "all_layouts", "layouts_for_channels", "open_probe_editor", "probe_bus"]
