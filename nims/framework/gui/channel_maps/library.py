"""Channel maps offered by the views, and a signal when one is saved (views refresh their lists)."""
from __future__ import annotations

from PySide6.QtCore import QObject, Signal

from nims.framework.datatype.channel_map import BUILT_IN, LIBRARY, PROJECT, RECORDING, ChannelMap, maps_for
from nims.framework.io import channel_map_library

from .. import project_context

ORIGIN_TEXT = {PROJECT: "project", LIBRARY: "my library", BUILT_IN: "built-in"}


class _MapBus(QObject):
    saved = Signal(str)      # name of a layout that was saved (or imported and saved)


map_bus = _MapBus()


def all_maps() -> list[ChannelMap]:
    """Project, library and built-in layouts (first of each name)."""
    return channel_map_library.available(project_context.ws_path())


def maps_for_channels(channels: list) -> list[ChannelMap]:
    """Layouts that contain some of these channels (project, library, built-in), then the automatic one."""
    return maps_for(channels, extra=[l for l in all_maps() if l.origin != BUILT_IN])


def label(layout: ChannelMap) -> str:
    if layout.origin == RECORDING:
        return f"{layout.name}   (positions in the file)"
    where = ORIGIN_TEXT.get(layout.origin)
    return f"{layout.name}   ({where})" if where else layout.name
