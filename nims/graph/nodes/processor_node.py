"""Processor block: one registered processing function (triangle on the canvas)."""
from __future__ import annotations

from nims.core import params as P
from nims.core.registry import PROCESSORS

from .base import ERROR, Node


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

    @property
    def spec(self):
        return PROCESSORS.get(self.processor)

    def inputs(self):
        return dict(self.spec.inputs) if self.spec else {}

    def outputs(self):
        return dict(self.spec.outputs) if self.spec else {}

    def set_params(self, params):
        self.params = params
        self.changed()

    def summary(self):
        if self.params is None:
            return {}
        return {f.label: getattr(self.params, f.name) for f in P.describe(type(self.params))}

    def to_dict(self):
        p = P.to_dict(self.params) if self.params is not None else self._raw_params
        return dict(super().to_dict(), processor=self.processor, params=p)

    @classmethod
    def from_dict(cls, d):
        n = cls(processor=d["processor"], params=d.get("params"))
        n._load_common(d)
        if n.spec is None:  # plugin not available: keep params so saving doesn't lose them
            n._raw_params = d.get("params", {})
            n.state, n.error = ERROR, f"Unknown processor '{n.processor}' (plugin not loaded?)"
        return n
