"""Live controller: keeps open windows (block windows, views) up to date with the pipeline.

- Windows subscribe to a block (`subscribe(node, ...)`); they get {"inputs", "outputs"} values.
- Any graph change (parameter edit, re-wiring, a RAM/Save block refreshed by a run) marks the
  affected subscriptions dirty.
  Live mode ON  -> recompute them in a worker thread after a short debounce and push results.
  Live mode OFF -> tell the windows they are out of date (they show a Refresh button).
- Values are computed in preview mode through the shared fingerprint cache, so only blocks
  whose inputs/parameters changed are recomputed.
- `busy` / busyChanged: a recompute is running or queued (status bar indicator).
- subBusy(subscription id, busy): one window's values are being computed (its header shows a moving bar).
- RAM/Save blocks above a window are filled before its values are computed and the steps before
  them are released (nims/framework/graph/live.py, auto_fill); `message` reports it for the log. `can_fill`
  returns False while a Run is writing those blocks itself.
- A RAM/Save block refreshed with the value the windows below it already show (same fingerprint)
  does not mark them out of date.
"""
from __future__ import annotations

from PySide6.QtCore import QObject, QThread, QTimer, Signal

from nims.framework.graph.cache import OutputCache
from nims.framework.graph.live import LiveSession, Subscription

CHANGE_EVENTS = ("node_changed", "result_changed", "link_added", "link_removed", "node_removed")


class _Worker(QThread):
    result = Signal(int, object)
    error = Signal(int, str)

    def __init__(self, session: LiveSession, subs: list[Subscription]):
        super().__init__()
        self.session = session
        self.subs = subs

    def run(self):
        for sub in self.subs:
            if sub.id not in self.session.subs:
                continue
            try:
                self.result.emit(sub.id, self.session.compute(sub))
            except Exception as e:  # EvalError or anything unexpected
                self.error.emit(sub.id, str(e))


class LiveController(QObject):
    liveChanged = Signal(bool)
    busyChanged = Signal(bool)
    subBusy = Signal(int, bool)         # subscription id, computing
    message = Signal(str)               # a RAM/Save block was filled for a window (from the worker)

    DEBOUNCE_MS = 150

    def __init__(self, cache: OutputCache | None = None, log=lambda *_: None, parent=None):
        super().__init__(parent)
        self.cache = cache if cache is not None else OutputCache()
        self.log = log
        self.session: LiveSession | None = None
        self.live = True
        self.busy = False
        self.can_fill = lambda: True
        self._pending: dict[int, Subscription] = {}
        self._running: set[int] = set()     # subscriptions the worker is computing
        self._recheck: set[int] = set()     # running ones whose input was refreshed meanwhile
        self._worker: _Worker | None = None
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.timeout.connect(self._start)

    # setup ------------------------------------------------------------------
    def set_root(self, graph):
        """New workspace: new session (the cache is kept; fingerprints make it safe)."""
        old = self.session.subs.values() if self.session else []
        for sub in list(old):
            sub.on_error("Workspace changed — close this window.")
        self.session = LiveSession(graph, self.cache, self.log)
        self.session.can_fill = lambda: self.can_fill()
        self.session.on_message = self.message.emit  # queued to the GUI thread
        self._pending.clear()

    def set_live(self, on: bool):
        self.live = bool(on)
        self.liveChanged.emit(self.live)
        if self.live and self.session:
            stale = [s for s in self.session.subs.values() if not self.session.is_current(s)]
            self.request(stale)

    # subscriptions ------------------------------------------------------------
    def subscribe(self, node, on_result, on_error=None, on_stale=None, inputs=True, outputs=True) -> Subscription:
        sub = Subscription(node=node, on_result=on_result, on_error=on_error or (lambda m: None),
                           on_stale=on_stale or (lambda: None), inputs=inputs, outputs=outputs)
        self.session.subscribe(sub)
        self.request([sub], now=True)
        return sub

    def unsubscribe(self, sub: Subscription):
        if self.session:
            self.session.unsubscribe(sub)
        self._pending.pop(sub.id, None)
        self.subBusy.emit(sub.id, False)

    def request(self, subs, now: bool = False):
        """Recompute these subscriptions (debounced unless `now`)."""
        for s in subs:
            self._pending[s.id] = s
            self.subBusy.emit(s.id, True)
        if not self._pending:
            return
        if now:
            self._start()
        else:
            self._timer.start(self.DEBOUNCE_MS)

    # graph events (GUI thread) --------------------------------------------------
    def on_graph_event(self, event: str, kw: dict):
        if self.session is None or event not in CHANGE_EVENTS:
            return
        if event == "node_removed":
            gone = kw["node"]
            for sub in list(self.session.subs.values()):
                if sub.node is gone:
                    sub.on_error("This block was deleted.")
                    self.unsubscribe(sub)
            return
        if event in ("link_added", "link_removed"):
            node = kw["graph"].nodes.get(kw["link"].dst)
        else:
            node = kw.get("node")
        if node is None:
            return
        subs = self.session.affected(node)
        if event == "result_changed":  # refreshed with what the windows already show: nothing to do
            self._recheck.update(s.id for s in subs if s.id in self._running)  # checked once delivered
            subs = [s for s in subs if s.id not in self._running and not self.session.is_current(s)]
        self._changed(subs)

    def _changed(self, subs):
        if not subs:
            return
        if self.live:
            self.request(subs)
        else:
            for s in subs:
                s.on_stale()

    # worker -------------------------------------------------------------------
    def _start(self):
        if self._worker is not None and self._worker.isRunning():
            return  # restarted from _finished
        subs = list(self._pending.values())
        self._pending.clear()
        if not subs or self.session is None:
            self._set_busy(False)
            return
        self._running = {s.id for s in subs}
        self._worker = _Worker(self.session, subs)
        self._worker.result.connect(self._deliver)
        self._worker.error.connect(self._fail)
        self._worker.finished.connect(self._finished)
        self._set_busy(True)
        self._worker.start()

    def _finished(self):
        self._running.clear()
        self._recheck.clear()
        if self._pending:
            self._timer.start(0)
        else:
            self._set_busy(False)

    def _set_busy(self, busy: bool):
        if busy != self.busy:
            self.busy = busy
            self.busyChanged.emit(busy)

    def _deliver(self, sub_id: int, result: dict):
        self._running.discard(sub_id)
        sub = self.session.subs.get(sub_id) if self.session else None
        if sub is not None:
            if sub_id not in self._pending:      # a newer request for it is queued: it stays busy
                self.subBusy.emit(sub_id, False)
            sub.on_result(result)
            if sub_id in self._recheck:
                self._recheck.discard(sub_id)
                if not self.session.is_current(sub):
                    self._changed([sub])

    def _fail(self, sub_id: int, message: str):
        self._running.discard(sub_id)
        self._recheck.discard(sub_id)
        sub = self.session.subs.get(sub_id) if self.session else None
        if sub is not None:
            self.subBusy.emit(sub_id, False)
            sub.on_error(message)

    def subscriptions(self) -> list:
        return list(self.session.subs.values()) if self.session else []

    def clear_cache(self):
        """Drop every cached block result (values are recomputed when needed)."""
        from nims.framework.core.caches import clear_module_caches
        self.cache.clear()
        clear_module_caches()  # caches modules keep themselves (e.g. per-channel spike results)

    def wait(self, ms: int = 5000):
        if self._worker is not None:
            self._worker.wait(ms)
