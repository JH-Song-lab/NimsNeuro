"""The check made before a large amount of memory is taken: does it fit now? If not, stop and say why.

    usable()                  free memory now + what the result caches would give back − reserve
    reserve()                 max(2 GB, 20 % of this computer's memory), kept for the computer and the program
    require(nbytes, what)     returns when `nbytes` fits; empties the oldest cached results first when that is
                              what makes it fit; else raises NotEnoughMemory (what, how much, how to make it fit)

Used by the engine before a block runs (nims/framework/graph/engine.py: the block's own estimate, else 3 × its
input), by FileArray before it reads a large part of a file (nims/framework/datatype/lazy.py) and by the decision
to read a file at once (a recording is read at once when it takes at most half of usable()).

Amounts below SMALL are never checked, so small data runs as it always did even when the computer is short of
memory. When this computer's free memory cannot be found out, nothing is checked.

Result caches register themselves (register_cache) so the check knows what they would give back.
"""
from __future__ import annotations

import weakref
from contextlib import contextmanager

from . import system_memory

GB = 1024 ** 3
SMALL = 64 * 1024 ** 2
RESERVE_MIN = 2 * GB
RESERVE_FRACTION = 0.2

FIXES = ("To make it fit, make the data smaller before this step: fewer channels (Channel editor), a shorter "
         "part (Time editor) or a lower sampling rate (Downsample); or clear results you no longer need "
         "(status bar ▸ Memory).")

_caches: "weakref.WeakSet" = weakref.WeakSet()
_pretend: dict | None = None     # tests: {"free": bytes, "total": bytes}


class NotEnoughMemory(MemoryError):
    """A step was not started because it would not fit in memory (the message says what to do)."""


def register_cache(cache):
    """A cache of results that can give memory back: needs `used_bytes` and `drop_oldest(nbytes) -> freed`."""
    _caches.add(cache)


@contextmanager
def pretend(free: int, total: int | None = None, cached: int | None = None):
    """Act as if the computer had `free` bytes free (and `total` in all), and, when given, as if the result caches
    held `cached` bytes — for tests."""
    global _pretend
    before = _pretend
    _pretend = {"free": int(free), "total": int(total if total is not None else max(free, 8 * GB)),
                "cached": None if cached is None else int(cached)}
    try:
        yield
    finally:
        _pretend = before


def free_ram() -> int | None:
    return _pretend["free"] if _pretend is not None else system_memory.available_ram()


def total_ram() -> int | None:
    return _pretend["total"] if _pretend is not None else system_memory.total_ram()


def reserve() -> int:
    total = total_ram()
    return max(RESERVE_MIN, int(RESERVE_FRACTION * total)) if total else RESERVE_MIN


def cached_bytes() -> int:
    if _pretend is not None and _pretend.get("cached") is not None:
        return _pretend["cached"]
    return sum(int(getattr(c, "used_bytes", 0) or 0) for c in list(_caches))


def usable() -> int | None:
    """Bytes a step may take now (None when the free memory is unknown)."""
    free = free_ram()
    if free is None:
        return None
    return free + cached_bytes() - reserve()


def format_bytes(n: float) -> str:
    n = float(max(0, n))
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024 or unit == "GB":
            return f"{n:.0f} {unit}" if unit == "B" else f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} GB"


def require(nbytes: int, what: str, fixes: str = FIXES):
    """Make sure `nbytes` can be taken now (see the module docstring). Raises NotEnoughMemory."""
    nbytes = int(nbytes or 0)
    if nbytes < SMALL:
        return
    free = free_ram()
    if free is None:
        return
    room = free - reserve()
    if nbytes <= room:
        return
    cached = cached_bytes()
    if nbytes <= room + cached:
        short = nbytes - room
        for cache in list(_caches):
            if short <= 0:
                break
            short -= int(cache.drop_oldest(short) or 0)
        return
    can = max(0, room + cached)
    raise NotEnoughMemory(f"{what} needs about {format_bytes(nbytes)} of memory, but only {format_bytes(can)} "
                          f"can be used now ({format_bytes(reserve())} is kept free for the computer). {fixes}")


def signal_bytes(x, per_value: int = 4) -> int:
    """Bytes of a signal's samples: channels × samples × per_value (4: float32; 8 for float64 work, 16 complex);
    0 for None. For @processor(memory=…) estimates."""
    if x is None:
        return 0
    shape = getattr(getattr(x, "data", None), "shape", None)
    if not shape:
        return 0
    n = 1
    for k in shape:
        n *= int(k)
    return n * per_value
