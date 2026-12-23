"""Channel maps in the GUI: the editor, the map picker used by probe-shaped views, and the library list.

    editor.py    ChannelMapEditor — grid and µm editing, save to the project / my library, import / export
    picker.py    ChannelMapPicker — "Channel map: [list] [Edit…]"
    library.py   layouts for a recording (project, library, built-in) and map_bus.saved
"""
from .library import all_maps, maps_for_channels, map_bus
from .picker import ChannelMapPicker


def open_channel_map_editor(layout=None, channels=None, parent=None, names=None):
    from .editor import ChannelMapEditor
    ed = ChannelMapEditor(layout, channels, parent, names=names)
    ed.show()
    return ed


__all__ = ["ChannelMapPicker", "all_maps", "maps_for_channels", "open_channel_map_editor", "map_bus"]
