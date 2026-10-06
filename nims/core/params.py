"""Parameter schema for processor blocks.

A processor declares its parameters as a dataclass. Each field may carry metadata
(via `param(...)`) that the GUI uses to build the parameter dialog automatically.

    @dataclass
    class BandpassParams:
        low: float = param(300.0, label="Low cut (Hz)", min=0)
        high: float = param(6000.0, label="High cut (Hz)", min=0)
        zero_phase: bool = param(True, label="Zero phase (filtfilt)")

View-only parameters (`view=True`, or a function of the params) only change how a viewer shows
its data, not its results. They are left out of the cache fingerprint, so changing them does not
make downstream blocks out of date:

        colormap: str = param("viridis", choices=[...], view=True)
        channel: str = param("", view=lambda p: p.all_channels)   # view-only only in this mode

Hidden parameters (`hidden=True`) are not shown as inline editors or in the parameter dialog: they
are edited in the block's own editor window (e.g. the Channel editor's channel lists).
"""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from typing import Any


def param(default, *, label: str | None = None, min=None, max=None, step=None,
          choices: list | None = None, help: str = "", decimals: int | None = None, view=None,
          hidden: bool = False):
    meta = {k: v for k, v in dict(label=label, min=min, max=max, step=step, choices=choices,
                                  help=help, decimals=decimals, view=view,
                                  hidden=hidden or None).items() if v not in (None, "")}
    if isinstance(default, (list, dict)):
        return field(default_factory=lambda: type(default)(default), metadata=meta)
    return field(default=default, metadata=meta)


@dataclass
class ParamField:
    name: str
    type: type
    default: Any
    label: str
    min: Any = None
    max: Any = None
    step: Any = None
    choices: list | None = None
    help: str = ""
    decimals: int | None = None
    view: Any = None  # bool or callable(params) -> bool: display-only (not part of the fingerprint)
    hidden: bool = False  # edited only in the block's editor window


@dataclass
class NoParams:
    pass


def describe(params_cls) -> list[ParamField]:
    """Field descriptions of a params dataclass, for building forms."""
    out = []
    hints = _resolved_types(params_cls)
    for f in dataclasses.fields(params_cls):
        default = f.default if f.default is not dataclasses.MISSING else (
            f.default_factory() if f.default_factory is not dataclasses.MISSING else None)
        m = f.metadata
        out.append(ParamField(
            name=f.name, type=hints.get(f.name, type(default)), default=default,
            label=m.get("label", f.name), min=m.get("min"), max=m.get("max"), step=m.get("step"),
            choices=m.get("choices"), help=m.get("help", ""), decimals=m.get("decimals"), view=m.get("view"),
            hidden=bool(m.get("hidden", False)),
        ))
    return out


def is_view_only(params, name: str) -> bool:
    """True if field `name` currently only affects display (see module docstring)."""
    for f in dataclasses.fields(type(params)):
        if f.name == name:
            v = f.metadata.get("view")
            if callable(v):
                try:
                    return bool(v(params))
                except Exception:
                    return False
            return bool(v)
    return False


def result_dict(params) -> dict:
    """Parameters that determine a block's results (view-only ones removed)."""
    return {k: v for k, v in to_dict(params).items() if not is_view_only(params, k)}


def _resolved_types(params_cls) -> dict[str, type]:
    import typing
    try:
        hints = typing.get_type_hints(params_cls)
    except Exception:
        hints = {}
    out = {}
    for name, h in hints.items():
        out[name] = h if isinstance(h, type) else str
    return out


def to_dict(params) -> dict:
    return dataclasses.asdict(params)


def from_dict(params_cls, d: dict | None):
    """Build params, ignoring unknown keys and coercing basic types (robust to schema changes)."""
    d = d or {}
    kw = {}
    types = _resolved_types(params_cls)
    for f in dataclasses.fields(params_cls):
        if f.name not in d:
            continue
        v = d[f.name]
        t = types.get(f.name)
        try:
            if t is float:
                v = float(v)
            elif t is int:
                v = int(v)
            elif t is bool:
                v = bool(v)
            elif t is str:
                v = str(v)
        except (TypeError, ValueError):
            continue
        kw[f.name] = v
    return params_cls(**kw)


def parse_id_list(text: str) -> list[int] | None:
    """Parse "all" / "" -> None, or "1-4, 7, 9-10" -> [1, 2, 3, 4, 7, 9, 10]."""
    text = (text or "").strip().lower()
    if text in ("", "all", "*"):
        return None
    out = []
    for part in text.replace(";", ",").split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part[1:]:
            i = part.index("-", 1)
            a, b = int(part[:i]), int(part[i + 1:])
            out.extend(range(a, b + 1) if a <= b else range(a, b - 1, -1))
        else:
            out.append(int(part))
    return out
