"""Processor block: one registered processing function (triangle on the canvas).

Also used for view blocks (spec.kind == "view": display only, drawn as a monitor) and for blocks with a
window of their own (spec.window).
Ports can be variadic (in1, in2, ... growing as links are added) and outputs can depend on
the parameters (e.g. a channel divider with one output per group).
"""
from __future__ import annotations

import re

from nims.core import params as P
from nims.core.registry import PARAM_UPGRADES, PROCESSORS, REMOVED, RENAMED

from .base import ERROR, Node


class ProcessorNode(Node):
    type_name = "processor"

    def __init__(self, processor: str = "", params=None, **kw):
        super().__init__(**kw)
        if isinstance(params, dict) and processor in PARAM_UPGRADES:
            params = PARAM_UPGRADES[processor](params)
        processor = RENAMED.get(processor, processor)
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

    def inputs(self):
        spec = self.spec
        if spec is None:
            return {}
        ports = dict(spec.fixed_inputs())
        for base, t in spec.variadic().items():
            used = [int(p[len(base):]) for p in self.variadic_ports(base)]
            for i in range(1, max(used, default=0) + 2):  # one free port more than the highest used
                ports[f"{base}{i}"] = t
        return ports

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

    def to_dict(self):
        p = P.to_dict(self.params) if self.params is not None else self._raw_params
        return dict(super().to_dict(), processor=self.processor, params=p)

    @classmethod
    def from_dict(cls, d):
        n = cls(processor=d["processor"], params=d.get("params"))
        n._load_common(d)
        if n.title in RENAMED and n.title == d.get("processor"):  # default title of a renamed block
            n.title = RENAMED[n.title]
        if n.spec is None:  # plugin not available: keep params so saving doesn't lose them
            n._raw_params = d.get("params", {})
            n.state, n.error = ERROR, (f"The '{n.processor}' block was removed: {REMOVED[n.processor]}."
                                       if n.processor in REMOVED else
                                       f"Unknown processor '{n.processor}' (plugin not loaded?)")
        return n
