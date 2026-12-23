"""Processor block: one registered processing function (triangle on the canvas).

Also used for view blocks (spec.kind == "view": display only, drawn as a monitor) and for blocks with a
window of their own (spec.window).
Ports can be variadic (in1, in2, ... growing as links are added), grouped (group sections in1.1, in1.2 | in2.1 …
for group comparisons, each section growing, and a new section once the last is used: core/registry.py) and outputs
can depend on the parameters (e.g. a channel divider with one output per group).

Disk input (`|▶` on the port, chosen by the user; large recordings): a block that goes over its input more than
once (stream "two_pass" / "reduce") may take a signal that is computed when read (ComputedArray) from a copy
on disk instead, so the blocks before it compute it once. The copy is written when the block runs and kept
while its input stays the same (nims/framework/graph/disk_cache.py); it goes when the input changes, when the
option is turned off, when the block is cleared or deleted, and when the app closes.
"""
from __future__ import annotations

import re

from nims.framework.core import params as P
from nims.framework.core.registry import PROCESSORS, group_letter, group_port, parse_group_port

from .. import disk_cache
from .base import ERROR, Node

DISK_INPUT_STREAMS = ("two_pass", "reduce")


class ProcessorNode(Node):
    type_name = "processor"

    def __init__(self, processor: str = "", params=None, **kw):
        super().__init__(**kw)
        self.processor = processor
        if not self.title:
            self.title = processor
        spec = self.spec
        self._raw_params = {}
        if spec is None:
            self.params = None
        elif params is None:
            self.params = spec.params_cls()
        elif isinstance(params, dict):
            self.params = P.from_dict(spec.params_cls, params)
        else:
            self.params = params
        self._last_result = self._result_snapshot()
        self.disk_inputs: set[str] = set()        # input ports read from a copy on disk (saved with the workspace)
        self._disk_copies: dict[str, tuple] = {}  # port -> (input fingerprint, folder, value read from the copy)

    @property
    def spec(self):
        return PROCESSORS.get(self.processor)

    @property
    def is_view(self) -> bool:
        """A display-only view block (Viewer menu, drawn as a monitor)."""
        return bool(self.spec and self.spec.kind == "view")

    @property
    def has_window(self) -> bool:
        return bool(self.spec and self.spec.window)

    # ports ----------------------------------------------------------------
    def variadic_ports(self, base: str) -> list[str]:
        """Connected ports of a variadic input, in port-number order (e.g. ["in1", "in3"])."""
        if self.graph is None:
            return []
        pat = re.compile(rf"^{re.escape(base)}(\d+)$")
        found = []
        for l in self.graph.links.values():
            m = pat.match(l.dst_port) if l.dst == self.id else None
            if m:
                found.append((int(m.group(1)), l.dst_port))
        return [p for _, p in sorted(found)]

    def grouped_ports(self, base: str) -> dict[int, list[str]]:
        """Connected ports of a grouped input by group section, in number order ({1: ["in1.1", "in1.3"], 2: [...]})."""
        out: dict[int, list[tuple[int, str]]] = {}
        if self.graph is not None:
            for l in self.graph.links.values():
                g = parse_group_port(base, l.dst_port) if l.dst == self.id else None
                if g is not None:
                    out.setdefault(g[0], []).append((g[1], l.dst_port))
        return {g: [p for _, p in sorted(ports)] for g, ports in sorted(out.items())}

    def group_sections(self, base: str) -> list[int]:
        """The group sections drawn: at least the fewest the block shows, and one empty section after the last
        used one (up to the most it takes)."""
        fewest, most = self.spec.groups if self.spec is not None else (2, None)
        used = self.grouped_ports(base)
        n = max(fewest, max(used, default=0) + 1)
        return list(range(1, (n if most is None else min(n, most)) + 1))

    def group_names(self) -> dict[int, str]:
        """Names of the group sections (the block's names, else A, B, C, …) for every section drawn."""
        spec = self.spec
        if spec is None:
            return {}
        names = spec.group_names(self.params)
        return {g: names.get(g) or group_letter(g)
                for base in spec.grouped() for g in self.group_sections(base)}

    def inputs(self):
        spec = self.spec
        if spec is None:
            return {}
        ports = dict(spec.fixed_inputs())
        for base, t in spec.variadic().items():
            used = [int(p[len(base):]) for p in self.variadic_ports(base)]
            for i in range(1, max(used, default=0) + 2):  # one free port more than the highest used
                ports[f"{base}{i}"] = t
        for base, t in spec.grouped().items():
            used = self.grouped_ports(base)
            for g in self.group_sections(base):
                last = max((parse_group_port(base, p)[1] for p in used.get(g, [])), default=0)
                for n in range(1, last + 2):   # each section: one free port more than its highest used
                    ports[group_port(base, g, n)] = t
        return ports

    def input_type(self, port: str):
        """Also any port of a variadic / grouped input that is not drawn yet (e.g. "in1.3" while only in1.1 is
        used): copies, ungrouping and undo put links back in any order and with gaps."""
        t = self.inputs().get(port)
        spec = self.spec
        if t is not None or spec is None:
            return t
        role = spec.port_role(port)
        if role[0] == "variadic" and port[len(role[1]):].isdecimal() and int(port[len(role[1]):]) >= 1:
            return spec.variadic()[role[1]]
        if role[0] == "grouped":
            most = spec.groups[1]
            if most is None or role[2] <= most:
                return spec.grouped()[role[1]]
        return None

    def outputs(self):
        return self.spec.outputs_for(self.params) if self.spec else {}

    def _result_snapshot(self):
        return P.result_dict(self.params) if self.params is not None else None

    def set_params(self, params):
        before = getattr(self, "_last_result", None)
        self.params = params
        if self.graph is not None:  # drop links from outputs that no longer exist
            outs = self.outputs()
            for l in self.graph.output_links(self):
                if l.src_port not in outs:
                    self.graph.disconnect(l)
        # compare with a snapshot: callers may have mutated the same params object in place
        self._last_result = self._result_snapshot()
        view_only = before is not None and self._last_result == before
        if view_only and self.graph is not None:
            # only display settings changed: refresh windows/editors, results downstream stay valid
            self.graph.emit("node_changed", node=self)
        else:
            self.changed()

    def summary(self):
        if self.params is None:
            return {}
        out = dict(self.spec.describe(self.params)) if self.spec else {}
        out.update({f.label: getattr(self.params, f.name) for f in P.describe(type(self.params)) if not f.hidden})
        return out

    # disk input (module docstring) ------------------------------------------------------------------------------
    def disk_input_ports(self) -> list[str]:
        """Input ports that may be read from a copy on disk: signal inputs of blocks that go over them more than once."""
        from nims.framework.datatype import SignalData
        spec = self.spec
        if spec is None or getattr(spec, "stream", "whole") not in DISK_INPUT_STREAMS:
            return []
        return [p for p, t in self.inputs().items() if isinstance(t, type) and issubclass(t, SignalData)]

    def set_disk_input(self, port: str, on: bool):
        if bool(on) == (port in self.disk_inputs):
            return
        if on:
            self.disk_inputs.add(port)
        else:
            self.disk_inputs.discard(port)
            self.drop_disk_copies([port])
        if self.graph is not None:
            self.graph.emit("node_changed", node=self)

    def disk_copy(self, port: str, fp: str, value):
        """`value` read from its copy on disk (written now unless the copy of this very input exists)."""
        held = self._disk_copies.get(port)
        if held is not None and held[0] == fp and disk_cache.copy_exists(held[1]):
            return held[2]
        self.drop_disk_copies([port])
        folder = disk_cache.new_folder(f"{self.id}_{port}")
        try:
            copy = disk_cache.write_input(value, folder)
        except Exception:
            disk_cache.remove_input(folder)
            raise
        self._disk_copies[port] = (fp, folder, copy)
        return copy

    def drop_disk_copies(self, ports=None):
        for port in list(self._disk_copies if ports is None else ports):
            held = self._disk_copies.pop(port, None)
            if held is not None:
                disk_cache.remove_input(held[1])

    def deleted(self):
        """The block was deleted (or its frame's file is done): its input copies on disk go."""
        self.drop_disk_copies()

    @property
    def disk_bytes(self) -> int:
        return sum(disk_cache.folder_bytes(folder) for _fp, folder, _v in self._disk_copies.values())

    def to_dict(self):
        p = P.to_dict(self.params) if self.params is not None else self._raw_params
        out = dict(super().to_dict(), processor=self.processor, params=p)
        if self.disk_inputs:
            out["disk_inputs"] = sorted(self.disk_inputs)
        return out

    @classmethod
    def from_dict(cls, d):
        n = cls(processor=d["processor"], params=d.get("params"))
        n._load_common(d)
        n.disk_inputs = set(d.get("disk_inputs") or [])
        if n.spec is None:  # plugin not available: keep params so saving doesn't lose them
            n._raw_params = d.get("params", {})
            n.state, n.error = ERROR, f"Unknown block '{n.processor}' (removed, or its module is not loaded)"
        return n
