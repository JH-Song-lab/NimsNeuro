"""Comparing data objects in tests, and reporting every problem of a sweep at once."""
from __future__ import annotations

import numpy as np
import pandas as pd

from nims.framework.datatype import TableData


def snapshot(obj):
    """A copy of what a data object holds, to compare later (None and lists of objects too)."""
    if obj is None:
        return None
    if isinstance(obj, list):
        return [snapshot(o) for o in obj]
    if isinstance(obj, dict):       # a grouped input: {group: {port: object}}
        return {"__grouped__": [(g, p, snapshot(o)) for g, ports in obj.items() for p, o in ports.items()]}
    if isinstance(obj, TableData):
        return (obj.df.copy(), dict(obj.roles))
    return {k: np.array(v, copy=True) for k, v in obj._arrays().items()}


def same(a, b) -> bool:
    """Two snapshots hold the same values (NaN equals NaN; table column types must match)."""
    if a is None or b is None:
        return a is b
    if isinstance(a, list):
        return len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
    if isinstance(a, dict) and "__grouped__" in a:
        x, y = a["__grouped__"], b.get("__grouped__", [])
        return [k[:2] for k in x] == [k[:2] for k in y] and all(same(p[2], q[2]) for p, q in zip(x, y))
    if isinstance(a, tuple):        # a table: rows and column roles
        return a[1] == b[1] and same(a[0], b[0])
    if isinstance(a, pd.DataFrame):
        try:
            pd.testing.assert_frame_equal(a, b)
            return True
        except AssertionError:
            return False
    return a.keys() == b.keys() and all(
        np.array_equal(a[k], b[k], equal_nan=a[k].dtype.kind in "fc") for k in a)


def check(problems: list[str]):
    """Fail once with every problem listed (a sweep over all blocks reports all offenders)."""
    assert not problems, "\n" + "\n".join(problems)
