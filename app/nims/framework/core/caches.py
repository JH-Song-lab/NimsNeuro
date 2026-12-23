"""Caches that modules keep for themselves (per-channel spike results, ...), emptied together with the block
results when the user clicks Clear cache in the status bar.

    from nims.framework.core.caches import on_clear_cache
    on_clear_cache(my_cache.clear)        # at import time of the module that owns the cache

The framework never needs to know which modules keep caches.
"""
from __future__ import annotations

from typing import Callable

_CLEARERS: list[Callable[[], None]] = []


def on_clear_cache(fn: Callable[[], None]) -> Callable[[], None]:
    """Call `fn` (no arguments) whenever the caches are cleared. Returns fn, so it also works as a decorator."""
    if fn not in _CLEARERS:
        _CLEARERS.append(fn)
    return fn


def clear_module_caches():
    """Empty every registered module cache."""
    for fn in list(_CLEARERS):
        fn()
