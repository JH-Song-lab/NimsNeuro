"""Non-fatal block warnings.

Inside a processor / viewer compute function:

    from nims.framework.core.warnings import warn
    warn("Channel counts differ: truncated to the common 16 channels")

The engine collects them per block run: they are logged, stored on the node (`node.warnings`)
and shown on the block. Raise an exception instead when the block cannot produce a result.
"""
from __future__ import annotations

import contextvars

_current: contextvars.ContextVar[list | None] = contextvars.ContextVar("nims_warnings", default=None)


def warn(message: str):
    bucket = _current.get()
    if bucket is not None:
        if str(message) not in bucket:     # the same warning once per block run
            bucket.append(str(message))
    else:
        try:
            print(f"[nims warning] {message}")
        except UnicodeEncodeError:   # a console that cannot show some characters (e.g. cp949)
            print(f"[nims warning] {message}".encode("ascii", "replace").decode("ascii"))


class collect:
    """Context manager used by the engine: `with collect() as w: ...; w.messages`."""

    def __enter__(self):
        self.messages: list[str] = []
        self._token = _current.set(self.messages)
        return self

    def __exit__(self, *exc):
        _current.reset(self._token)
        return False
