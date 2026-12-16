"""Channel maps offered by the views, and a signal when one is saved (views refresh their lists)."""
from __future__ import annotations

from PySide6.QtCore import QObject, Signal

from nims.framework.datatype.channel_map import (BUILT_IN, HEAD, LIBRARY, PROBE, PROJECT, RECORDING, ChannelMap,
                                                 maps_for)
from nims.framework.io import channel_map_library

from .. import project_context

ORIGIN_TEXT = {PROJECT: "project", LIBRARY: "my library", BUILT_IN: "built-in"}


class _MapBus(QObject):
    saved = Signal(str)      # name of a map that was saved (or imported and saved)


map_bus = _MapBus()


def all_maps(standard: bool = True) -> list[ChannelMap]:
    """Project, library and built-in maps (first of each name); `standard`: with the standard EEG montages."""
    return channel_map_library.available(project_context.ws_path(), standard=standard)


def maps_for_channels(channels: list, names: list | None = None, kinds: tuple = (PROBE,)) -> list[ChannelMap]:
    """Maps of these kinds that place some of these channels (project, library, built-in), then the automatic one
    (probe maps only). Head maps matched by name look at `names` (the recording's channel names)."""
    return maps_for(channels, extra=all_maps(standard=HEAD in kinds), names=names, kinds=kinds)


def label(layout: ChannelMap) -> str:
    head = " · head" if layout.kind == HEAD else ""
    if layout.origin == RECORDING:
        return f"{layout.name}   (positions in the file{head})"
    where = ORIGIN_TEXT.get(layout.origin)
    return f"{layout.name}   ({where}{head})" if where else layout.name
