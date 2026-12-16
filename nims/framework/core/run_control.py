"""Progress and cancelling inside one block's run.

Inside a processor / viewer compute function (from nims.api):

    for i, ch in enumerate(channels):
        progress(i, len(channels), f"channel {ch}")   # a bar with 42% under the block, and its window
        ...                                           # stops here with Cancelled when Stop was pressed
    check_cancel()                                    # only the stop check, without a progress value

The engine sets the control of the run around each block (as warnings are collected, warnings.py): whether the
run was cancelled, and where the progress goes. Outside a run (scripts, tests) both calls do nothing.
thread_map / compute_pool.map (workers.py) report one step per finished item and check the stop between items.

Blocks do not catch Cancelled: the engine does (the block goes back to idle, its result is not cached).
"""
from __future__ import annotations

import contextvars
from typing import Callable


class Cancelled(BaseException):
    """The run was stopped (Stop, or Live no longer needs the value). A BaseException, like KeyboardInterrupt,
    so that a block's own `except Exception:` does not swallow it."""


class RunControl:
    def __init__(self, cancelled: Callable[[], bool], report: Callable[[float, str], None] = lambda f, t: None):
        self.cancelled = cancelled
        self.report = report


_current: contextvars.ContextVar[RunControl | None] = contextvars.ContextVar("nims_run_control", default=None)


def current() -> RunControl | None:
    return _current.get()


def check_cancel():
    """Stop here (raise Cancelled) when the run was cancelled."""
    rc = _current.get()
    if rc is not None and rc.cancelled():
        raise Cancelled()


def progress(done: float, total: float = 1.0, text: str = ""):
    """Report how far the block is (done / total, e.g. progress(i + 1, n)); stops here when cancelled."""
    rc = _current.get()
    if rc is None:
        return
    if rc.cancelled():
        raise Cancelled()
    try:
        frac = min(1.0, max(0.0, float(done) / float(total))) if total else 0.0
    except (TypeError, ValueError):
        frac = 0.0
    rc.report(frac, str(text))


class control:
    """Context manager used by the engine: `with control(RunControl(...)): spec.run(...)`."""

    def __init__(self, rc: RunControl):
        self.rc = rc

    def __enter__(self):
        self._token = _current.set(self.rc)
        return self.rc

    def __exit__(self, *exc):
        _current.reset(self._token)
        return False


__all__ = ["Cancelled", "RunControl", "check_cancel", "control", "current", "progress"]
