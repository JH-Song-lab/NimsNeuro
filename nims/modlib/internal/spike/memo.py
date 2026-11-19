"""Small result memo for per-channel spike work (noise σ, peaks, cluster labels), bounded in bytes.

Entries belong to a source object (the input signal or a loaded sorting) and die with it: the key
holds id(source) and a weak reference checks it is still the same object. Only small arrays are
memoized (peak indices, labels, PCA scores — never waveforms), so editing one channel recomputes
that channel only without keeping extra copies of the large spike arrays.

`weak_result` remembers whole outputs only weakly: the same inputs and settings give back the very
same object while something else (the result cache, a window) keeps it alive, at no memory cost.
"""
from __future__ import annotations

import threading
import weakref
from collections import OrderedDict

import numpy as np

from nims.framework.core.caches import on_clear_cache

BUDGET_BYTES = 128 * 1024 ** 2
_ALL: "weakref.WeakSet[ChannelMemo]" = weakref.WeakSet()


@on_clear_cache
def clear_all():
    """Empty every ChannelMemo (the status bar's Clear cache)."""
    for m in list(_ALL):
        m.clear()


def _size(v) -> int:
    if isinstance(v, np.ndarray):
        return int(v.nbytes)
    if isinstance(v, (list, tuple)):
        return 64 + sum(_size(i) for i in v)
    if isinstance(v, dict):
        return 64 + sum(_size(i) for i in v.values())
    return 32


class ChannelMemo:
    def __init__(self, budget_bytes: int = BUDGET_BYTES):
        self.budget = budget_bytes
        self._items: OrderedDict = OrderedDict()   # key -> (weakref to source, value, size)
        self._used = 0
        self._lock = threading.Lock()
        _ALL.add(self)

    def get(self, source, key: tuple, fn):
        full = (id(source),) + tuple(key)
        with self._lock:
            hit = self._items.get(full)
            if hit is not None and hit[0]() is source:
                self._items.move_to_end(full)
                return hit[1]
        value = fn()
        size = _size(value)
        with self._lock:
            old = self._items.pop(full, None)
            if old is not None:
                self._used -= old[2]
            if size <= self.budget:
                self._items[full] = (weakref.ref(source), value, size)
                self._used += size
            while self._used > self.budget and self._items:
                self._used -= self._items.popitem(last=False)[1][2]
        return value

    def peek(self, source, key: tuple):
        """The remembered value, or None (nothing is computed)."""
        full = (id(source),) + tuple(key)
        with self._lock:
            hit = self._items.get(full)
            if hit is not None and hit[0]() is source:
                self._items.move_to_end(full)
                return hit[1]
        return None

    def put(self, source, key: tuple, value):
        """Remember a value computed elsewhere (e.g. in a worker process)."""
        return self.get(source, key, lambda: value) if self.peek(source, key) is None else value

    def clear(self):
        with self._lock:
            self._items.clear()
            self._used = 0

    @property
    def used_bytes(self) -> int:
        return self._used


class WeakResults:
    """key -> {port: data object}, each held weakly (see the module docstring). Sources (None allowed)
    are checked like in ChannelMemo."""

    def __init__(self):
        self._items: dict = {}
        self._lock = threading.Lock()

    @staticmethod
    def _alive(entry, sources) -> dict | None:
        refs, outs = entry
        if any((r() if r is not None else None) is not s for r, s in zip(refs, sources)):
            return None
        value = {k: r() for k, r in outs.items()}
        return None if any(v is None for v in value.values()) else value

    def get(self, sources: tuple, key, fn) -> dict:
        full = (tuple(id(s) for s in sources), key)
        with self._lock:
            hit = self._items.get(full)
            value = self._alive(hit, sources) if hit is not None else None
            if value is not None:
                return value
        value = fn()
        refs = tuple(weakref.ref(s) if s is not None else None for s in sources)
        with self._lock:
            self._items = {k: e for k, e in self._items.items() if all(r() is not None for r in e[1].values())}
            self._items[full] = (refs, {k: weakref.ref(v) for k, v in value.items()})
        return value
