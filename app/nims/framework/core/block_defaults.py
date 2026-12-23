"""The user's own default settings of each block: "Set as default" in a block's window, used by new blocks of that kind.

    file   %LOCALAPPDATA%/NIMS Neuro/block_defaults.json (or $NIMS_DEFAULTS_FILE)   {block name: {setting: value}}

One default per kind of block, for every project on this PC. Only settings are kept: what belongs to one recording
(chosen channels, event labels, files, thresholds of single channels, edits; ParamField.recording in params.py) is
never written here, and stays as it is in a block that takes a default.
"""
from __future__ import annotations

import dataclasses
import json
import math
import os

from . import params as P

ENV = "NIMS_DEFAULTS_FILE"


def store_path() -> str:
    p = os.environ.get(ENV)
    if p:
        return p
    base = os.environ.get("LOCALAPPDATA") or os.path.expanduser("~")
    return os.path.join(base, "NIMS Neuro", "block_defaults.json")


def settings(params) -> dict:
    """{name: value} of the parameters a default holds (`params`: an instance)."""
    values = P.to_dict(params)
    return {f.name: values[f.name] for f in P.describe(type(params)) if not f.recording}


def has_settings(params) -> bool:
    return params is not None and bool(settings(params))


def _read() -> dict:
    """The file's content; {} when there is none or it is damaged."""
    try:
        with open(store_path(), encoding="utf-8") as fh:
            d = json.load(fh)
    except (FileNotFoundError, ValueError):
        return {}
    return d if isinstance(d, dict) else {}


def saved(name: str, params_cls) -> dict | None:
    """The user's default of block `name`: {setting: value}, without values the block does not take (any more);
    None when there is no default."""
    try:
        d = _read().get(name)
    except OSError:            # the file is there but cannot be read now: NIMS defaults
        return None
    if not isinstance(d, dict):
        return None
    return {f.name: d[f.name] for f in P.describe(params_cls) if f.name in d and not f.recording and _fits(f, d[f.name])}


def _fits(f: P.ParamField, v) -> bool:
    number = isinstance(v, (int, float)) and not isinstance(v, bool)
    if f.type in (int, float):
        if not number or not math.isfinite(v) or (f.type is int and v != int(v)):
            return False
        if (f.min is not None and v < f.min) or (f.max is not None and v > f.max):
            return False
    elif not isinstance(v, f.type):
        return False
    return not f.choices or v in f.choices


def with_saved(name: str, params):
    """`params` with the user's default settings; None when there is no default."""
    d = saved(name, type(params))
    return None if d is None else dataclasses.replace(params, **settings(P.from_dict(type(params), d)))


def with_builtin(params):
    """`params` with the settings NIMS (or the module's author) gives a new block."""
    return dataclasses.replace(params, **settings(type(params)()))


def new_params(name: str, params_cls):
    """Parameters of a new block: the user's default when there is one."""
    p = params_cls()
    return with_saved(name, p) or p


def save(name: str, params):
    """Make the settings of `params` the default of block `name`. The same as the NIMS defaults: no default of the
    user's own is kept. Raises OSError when the file cannot be written."""
    d = _read()
    d.pop(name, None)
    if settings(params) != settings(type(params)()):
        d[name] = settings(params)
    path = store_path()
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(d, fh, ensure_ascii=False, indent=1)
    os.replace(tmp, path)      # never half a file
