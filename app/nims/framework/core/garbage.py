"""Python's garbage collection, kept to the thread of the windows.

Python frees objects that only refer to each other (plots and their menus do) at a moment of its own choosing, in the
thread that happens to run: also in a worker computing a block. Qt objects must not be deleted there. The worker then
holds a lock of Qt and waits for Python, the window thread holds Python and waits for that lock, and the app hangs (or
crashes). So the main window calls keep_to_this_thread() and then step() again and again from a timer.
Without a window (scripts, tests of the engine) nothing changes.
"""
from __future__ import annotations

import gc
import threading
import time

FULL_EVERY_S = 10.0     # at least this long between two complete collections …
FULL_SHARE = 0.01       # … and never more than this share of the time

_owner: int | None = None       # the only thread that may collect (None: any)
_last_full = 0.0
_full_cost = 0.0


def keep_to_this_thread():
    global _owner
    _owner = threading.get_ident()
    gc.disable()                # no more automatic collections, in whatever thread


def collect():
    """gc.collect(), left out in a thread that must not collect."""
    global _last_full, _full_cost
    if _owner not in (None, threading.get_ident()):
        return
    start = time.perf_counter()
    gc.collect()
    _last_full = time.perf_counter()
    _full_cost = _last_full - start


def step():
    """Collect when enough new objects were made since the last time: mostly the new ones only."""
    if gc.get_count()[0] < 700:                  # Python's usual threshold
        return
    if time.perf_counter() - _last_full >= max(FULL_EVERY_S, _full_cost / FULL_SHARE):
        collect()
    elif _owner in (None, threading.get_ident()):
        gc.collect(1)
