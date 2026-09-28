"""Registry of viewer windows, keyed by the viewer block's window name (spec.window)."""
from __future__ import annotations

WINDOWS: dict[str, type] = {}


def register_window(name: str):
    def deco(cls):
        WINDOWS[name] = cls
        return cls
    return deco


def window_for(spec) -> type | None:
    return WINDOWS.get(spec.window or spec.name) if spec is not None else None
