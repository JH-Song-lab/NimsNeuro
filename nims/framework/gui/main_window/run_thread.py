"""Background execution: model events -> GUI thread bridge, and the pipeline run thread."""
from __future__ import annotations

from PySide6.QtCore import QObject, QThread, Signal

from nims.framework.graph import model as M
from nims.framework.graph.engine import Engine


class GraphBridge(QObject):
    """Forwards model events (possibly from the worker thread) to the GUI thread."""

    event = Signal(str, object)

    def __call__(self, event, **kw):
        self.event.emit(event, kw)


class RunThread(QThread):
    log = Signal(str)
    done = Signal(list)

    def __init__(self, graph: M.Graph, targets=None, cache=None):
        super().__init__()
        self.graph = graph
        self.targets = targets
        self.engine = Engine(log=self.log.emit, cache=cache)

    def run(self):
        errors = self.engine.run(self.graph, self.targets)
        self.done.emit(errors)
