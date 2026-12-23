"""Registry of view widgets: one widget factory per view block (nims/framework/core/view_blocks/), keyed by block name.

    @register_view("Epochs view", order=10)
    def open_epochs(data: EpochedData, title: str, parent) -> QWidget: ...

The widget gets new data with `update_data(data)` when it has that method (it then keeps the selected
channel, zoom, ...); otherwise it is rebuilt. Registering a view also registers ViewBlockWindow as the
block's window, so double-clicking the block opens it.

views_for(data type) lists the view blocks whose input accepts that type, for the right-click View ▸
menu: every view block whose window can follow another block's output (`temporary_ok`), i.e. the
views registered here and the Signal view. The most specific type comes first, then `order`.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from nims.framework.core import user_modules
from nims.framework.core.registry import PROCESSORS
from nims.framework.core.view_blocks import is_view_block, view_input_type


@dataclass
class ViewSpec:
    name: str          # the view block's name
    factory: Callable  # (data, title, parent) -> QWidget
    order: int = 100   # place in the View ▸ menu (smaller first)


VIEWS: dict[str, ViewSpec] = {}
user_modules.track("view", VIEWS)   # view widgets of modules outside nims/modules


def register_view(name: str, order: int = 100):
    def deco(factory):
        from nims.framework.gui.windows.registry import register_window
        from .view_window import ViewBlockWindow
        VIEWS[name] = ViewSpec(name, factory, order)
        register_window(name)(ViewBlockWindow)
        return factory
    return deco


def view_order(spec, window_cls=None) -> int:
    if spec.name in VIEWS:
        return VIEWS[spec.name].order
    return getattr(window_cls, "view_order", 100)


def views_for(data_type: type | None) -> list:
    """View block specs that can show data of this type (temporary View ▸ menu), best match first."""
    if data_type is None:
        return []
    from . import load_views
    from nims.framework.gui.windows.registry import window_for
    load_views()
    found = []
    for spec in PROCESSORS.values():
        t = view_input_type(spec)
        if t is None or spec.category.startswith("_") or not issubclass(data_type, t):
            continue
        cls = window_for(spec)
        if cls is None or not getattr(cls, "temporary_ok", False):
            continue
        found.append(((data_type.__mro__.index(t), view_order(spec, cls), spec.name), spec))
    return [spec for _, spec in sorted(found, key=lambda f: f[0])]


__all__ = ["VIEWS", "ViewSpec", "is_view_block", "register_view", "view_order", "views_for"]
