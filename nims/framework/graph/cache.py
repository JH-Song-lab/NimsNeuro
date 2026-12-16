"""Result cache keyed by pipeline fingerprints, with a memory budget (least recently used first out).

A block's fingerprint = its kind + parameters + the fingerprints of everything upstream
(files: path + size + modification time). Same fingerprint => same result, so changing one
parameter only recomputes that block and what is downstream of it.

A result bigger than the whole budget is not kept (put() returns False; the engine then tells the user on the
block). Every cache registers with the memory check (nims/framework/core/memory_guard.py), which may drop the
oldest results (drop_oldest) to make room for a step that would not fit otherwise.
"""
from __future__ import annotations

import threading
from collections import OrderedDict

import numpy as np

from nims.framework.core import memory_guard
from nims.framework.datatype.lazy import ComputedArray, LazyArray

DEFAULT_BUDGET = 2 * 1024 ** 3  # bytes


def estimate_bytes(obj, _depth=0) -> int:
    """Rough size of a DataObject in memory (sum of its numpy arrays; samples still in their file and results kept
    on disk count 0; a ComputedArray counts what it holds itself, e.g. the filter states of a long recording, and
    what its source holds — the blocks above it stay in memory with it, even when their own cached results go; that
    may count them twice, on the safe side)."""
    if isinstance(obj, ComputedArray):
        return estimate_bytes(obj.params) + estimate_bytes(obj.source, _depth)
    if isinstance(obj, (LazyArray, np.memmap)):   # still in its file / kept on disk: not in memory
        return 0
    if isinstance(obj, np.ndarray):
        return int(obj.nbytes)
    if _depth > 3:
        return 0
    if isinstance(obj, dict):
        return sum(estimate_bytes(v, _depth + 1) for v in obj.values())
    if isinstance(obj, (list, tuple)):
        return sum(estimate_bytes(v, _depth + 1) for v in obj)
    d = getattr(obj, "__dict__", None)
    return sum(estimate_bytes(v, _depth + 1) for v in d.values()) if d else 0


class OutputCache:
    def __init__(self, budget_bytes: int = DEFAULT_BUDGET):
        self.budget = budget_bytes
        self._items: OrderedDict[str, tuple[dict, int]] = OrderedDict()
        self._used = 0
        self._lock = threading.Lock()
        self.hits = self.misses = 0
        memory_guard.register_cache(self)

    def get(self, fp: str):
        with self._lock:
            item = self._items.get(fp)
            if item is None:
                self.misses += 1
                return None
            self._items.move_to_end(fp)
            self.hits += 1
            return item[0]

    def put(self, fp: str, outputs) -> bool:
        """Keep a result. False when it is bigger than the whole budget (then it is not kept)."""
        size = estimate_bytes(outputs)
        if size > self.budget:
            return False
        with self._lock:
            if fp in self._items:
                self._used -= self._items.pop(fp)[1]
            self._items[fp] = (outputs, size)
            self._used += size
            while self._used > self.budget and self._items:
                _, (_, s) = self._items.popitem(last=False)
                self._used -= s
        return True

    def drop_oldest(self, nbytes: int) -> int:
        """Drop the least recently used results until about `nbytes` are freed. Returns the bytes dropped."""
        freed = 0
        with self._lock:
            while freed < nbytes and self._items:
                _, (_, s) = self._items.popitem(last=False)
                self._used -= s
                freed += s
        return freed

    def set_budget(self, budget_bytes: int):
        """Change the memory budget; a smaller one drops the least recently used results at once."""
        with self._lock:
            self.budget = int(budget_bytes)
            while self._used > self.budget and self._items:
                _, (_, s) = self._items.popitem(last=False)
                self._used -= s

    def discard(self, fp: str) -> int | None:
        """Drop one result. Returns its size, or None if it was not cached."""
        with self._lock:
            item = self._items.pop(fp, None)
            if item is None:
                return None
            self._used -= item[1]
            return item[1]

    def entries(self) -> list[tuple[str, object, int]]:
        """[(fingerprint, what was put, size)] now (a copy: the cache may change meanwhile)."""
        with self._lock:
            return [(fp, out, size) for fp, (out, size) in self._items.items()]

    def size_of(self, fp: str) -> int | None:
        """Size of one cached result (None if it is not cached); it stays cached."""
        with self._lock:
            item = self._items.get(fp)
            return None if item is None else item[1]

    def clear(self):
        with self._lock:
            self._items.clear()
            self._used = 0

    @property
    def used_bytes(self) -> int:
        return self._used

    def __len__(self):
        return len(self._items)
