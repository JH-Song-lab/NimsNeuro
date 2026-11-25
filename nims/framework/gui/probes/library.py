"""Probe layouts offered by the views, and a signal when one is saved (views refresh their lists)."""
from __future__ import annotations

from PySide6.QtCore import QObject, Signal

from nims.framework.datatype.probe import BUILT_IN, LIBRARY, PROJECT, RECORDING, ProbeLayout, layouts_for
from nims.framework.io import probe_library

from .. import project_context

ORIGIN_TEXT = {PROJECT: "project", LIBRARY: "my library", BUILT_IN: "built-in"}


class _ProbeBus(QObject):
    saved = Signal(str)      # name of a layout that was saved (or imported and saved)


probe_bus = _ProbeBus()


def all_layouts() -> list[ProbeLayout]:
    """Project, library and built-in layouts (first of each name)."""
    return probe_library.available(project_context.ws_path())


def layouts_for_channels(channels: list) -> list[ProbeLayout]:
    """Layouts that contain some of these channels (project, library, built-in), then the automatic one."""
    return layouts_for(channels, extra=[l for l in all_layouts() if l.origin != BUILT_IN])


def label(layout: ProbeLayout) -> str:
    if layout.origin == RECORDING:
        return f"{layout.name}   (positions in the file)"
    where = ORIGIN_TEXT.get(layout.origin)
    return f"{layout.name}   ({where})" if where else layout.name
