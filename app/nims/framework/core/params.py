"""Parameter schema for processor blocks.

A processor declares its parameters as a dataclass. Each field may carry metadata
(via `param(...)`) that the GUI uses to build the parameter dialog automatically.

    @dataclass
    class FrequencyFilterParams:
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

Conditional parameters (`show=`) appear only when they apply. `show` gets the params, and may take a
second argument: the set of connected input ports (None when unknown, e.g. outside a graph):

        interval: float = param(1.0, show=lambda p: p.source == "Periodic")
        length: float = param(1.0, show=lambda p, ports: "events" not in ports)

The inline block editors and the parameter dialog add / remove the rows live; hidden rows keep their
value (and still count for the result).

Picked parameters (`pick=Pick(...)`) are text parameters chosen from the actual data instead of typed:
a drop-down of the input's channels, a check list of the event labels present, a Browse… button. The
block face shows the current choice as a button that opens the block's editor window, where the lists
are filled from the block's inputs (see nims/framework/gui/windows/settings_form_window.py). The stored text
format does not change (e.g. "stim, tone"), so saved workspaces keep loading:

        labels: str = param("", label="Event labels", pick=Pick("many", label_options("events"),
                                                                    empty="all", all_toggle=True))

Parameters of one recording (`recording=True`): what fits only the data at hand (channels, event labels, files, marks,
times in the recording) is left out of the block's default settings ("Set as default": block_defaults.py). Without
`recording=`, picked parameters, free text, lists and dicts count as such; numbers, tick boxes and choices are settings.
Give recording=False for a text that is a setting (e.g. a band's name), True for a number that is not (a time in the file).
"""
from __future__ import annotations

import dataclasses
import inspect
from dataclasses import dataclass, field
from typing import Any, Callable


def split_list(text) -> list[str]:
    """Stored list text -> values: 'stim, tone; x' -> ['stim', 'tone', 'x'] (empty text -> [])."""
    return [s.strip() for s in str(text or "").replace(";", ",").split(",") if s.strip()]


@dataclass(frozen=True)
class Pick:
    """How a text parameter is chosen in the GUI (see the module docstring).

    kind        "one"          one value from `options` (drop-down; "" = `empty`, e.g. "(none)")
                "many"         several values from `options` (check list), stored joined with ", "
                "file"         a file path (Browse… button); `filter` = file dialog filter
                "times"        a list of times with optional labels ("1.5, 10:stim"): a small table
                "auto_number"  "auto" or a number (check box "Automatic" + number box)
    options     (inputs: {port: value}, params) -> [value] or [(value, text)]; inputs are the block's
                connected input values (port names without "?"). Return [] when they do not apply.
    empty       how the empty value reads ("all", "none", "(choose…)")
    all_toggle  many: "" means every option; the editor shows a "Use all" check box
    display     value -> short text for the block face (default: the value itself, or `empty`)
    """
    kind: str
    options: Callable | None = None
    empty: str = ""
    all_toggle: bool = False
    display: Callable | None = None
    filter: str = "All files (*)"

    def split(self, value) -> list[str]:
        """Stored text -> list of values (many)."""
        return split_list(value)

    @staticmethod
    def join(values) -> str:
        return ", ".join(str(v) for v in values)

    def text(self, value) -> str:
        """Short text of a value for buttons / block faces."""
        if self.display is not None:
            try:
                return str(self.display(value))
            except Exception:
                pass
        value = "" if value is None else str(value)
        if not value.strip():
            return self.empty or "–"
        if self.kind == "file":
            import os
            return os.path.basename(value) or value
        return value

    def choices(self, inputs: dict, params) -> list[tuple[str, str]]:
        """[(value, text)] from the inputs (never raises: [] when they do not apply)."""
        if self.options is None:
            return []
        try:
            raw = self.options(inputs or {}, params) or []
        except Exception:
            return []
        out = []
        for o in raw:
            v, t = (o if isinstance(o, (tuple, list)) else (o, o))
            out.append((str(v), str(t)))
        return out


def param(default, *, label: str | None = None, min=None, max=None, step=None,
          choices: list | None = None, help: str = "", decimals: int | None = None, view=None,
          hidden: bool = False, show: Callable | None = None, pick: Pick | None = None,
          recording: bool | None = None):
    meta = {k: v for k, v in dict(label=label, min=min, max=max, step=step, choices=choices,
                                  help=help, decimals=decimals, view=view,
                                  hidden=hidden or None, show=show, pick=pick,
                                  recording=recording).items() if v not in (None, "")}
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
    show: Any = None      # callable(params[, ports]) -> bool: shown only when it applies
    pick: Pick | None = None  # chosen from the data (see Pick)
    recording: bool = False   # belongs to one recording: not part of the block's default settings

    def shown(self, params, ports=None) -> bool:
        return shown(self.show, params, ports)


def shown(show, params, ports=None) -> bool:
    """Evaluate a `show` condition (None = always). `ports`: connected input ports, or None if unknown.
    Never raises: a condition that fails shows the parameter."""
    if show is None or params is None:
        return True
    try:
        n = len([q for q in inspect.signature(show).parameters.values()
                 if q.kind in (q.POSITIONAL_ONLY, q.POSITIONAL_OR_KEYWORD)])
    except (TypeError, ValueError):
        n = 1
    try:
        if n >= 2:
            return True if ports is None else bool(show(params, set(ports)))
        return bool(show(params))
    except Exception:
        return True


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
            hidden=bool(m.get("hidden", False)), show=m.get("show"), pick=m.get("pick"),
            recording=_of_recording(hints.get(f.name, type(default)), m),
        ))
    return out


def _of_recording(t: type, meta) -> bool:
    if meta.get("recording") is not None:
        return bool(meta["recording"])
    if meta.get("pick") is not None:
        return meta["pick"].kind != "auto_number"
    return t not in (int, float, bool) and not meta.get("choices")


def connected_ports(node) -> set[str] | None:
    """Input ports of a graph node that have a link (None when the node is not in a graph)."""
    graph = getattr(node, "graph", None)
    if graph is None:
        return None
    try:
        return {l.dst_port.rstrip("?") for l in graph.links.values() if l.dst == node.id}
    except Exception:
        return None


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
