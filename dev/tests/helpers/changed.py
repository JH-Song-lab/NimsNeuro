"""What a `run_tests.py --changed` run checks.

When only modules changed (blocks, windows, views, readers, writers, or the modlib code they use), the runner
sets NIMS_TEST_CHANGED to their names, and the contract tests check only those: the other modules passed
before and did not change. Unset (a full run, or shared code / a contract test changed): everything.
"""
from __future__ import annotations

import json
import os


def changed() -> set[str] | None:
    """Names of the changed modules, or None = check everything."""
    value = os.environ.get("NIMS_TEST_CHANGED")
    return None if value is None else set(json.loads(value))


def pick(names, names_of=lambda n: {n}) -> list:
    """The `names` to check: all of them, or on a --changed run only those `names_of(name)` marks as changed."""
    ch = changed()
    return list(names) if ch is None else [n for n in names if names_of(n) & ch]
