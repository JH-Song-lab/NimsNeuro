"""Registry of scopes (viewers). A scope shows one data type and appears in the Scope menus.

    @register_scope("Traces", SignalData)
    def open_traces(data: SignalData, title: str, parent) -> QWidget: ...
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable


@dataclass
class ScopeSpec:
    name: str
    data_type: type
    factory: Callable  # (data, title, parent) -> QWidget (shown as its own window)
    order: int = 100


SCOPES: list[ScopeSpec] = []


def register_scope(name: str, data_type: type, order: int = 100):
    def deco(factory):
        SCOPES.append(ScopeSpec(name, data_type, factory, order))
        return factory
    return deco


def scopes_for(data_type: type | None) -> list[ScopeSpec]:
    """Scopes that can show this type; the most specific type first, then by `order`."""
    if data_type is None:
        return []
    found = [s for s in SCOPES if issubclass(data_type, s.data_type)]
    return sorted(found, key=lambda s: (data_type.__mro__.index(s.data_type), s.order, s.name))
