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
- subProgress(subscription id, block title, fraction): a block that window waits for reports its progress
  (nims.api progress()): the bar fills up instead.
- A computation that is no longer wanted is cancelled: its window asks again (a parameter changed while it ran) or
  closes. Then the newer request starts sooner; blocks above that were finished stay in the cache.
  stop(subs): Stop chosen windows' computations (they show Refresh).
- RAM/Save blocks above a window are filled before its values are computed and the steps before
  them are released (nims/framework/graph/live.py, auto_fill); `message` reports it for the log. `can_fill`
  returns False while a Run is writing those blocks itself.
- A RAM/Save block refreshed with the value the windows below it already show (same fingerprint)
  does not mark them out of date.
"""
from __future__ import annotations

import time

from PySide6.QtCore import QObject, QThread, QTimer, Signal

from nims.framework.core.run_control import Cancelled
from nims.framework.graph import memory
from nims.framework.graph.cache import OutputCache
from nims.framework.graph.live import LiveSession, Subscription

STOPPED = "Stopped — press Refresh to compute again."
CHANGE_EVENTS = ("node_changed", "result_changed", "link_added", "link_removed", "node_removed")


class _Worker(QThread):
    result = Signal(int, object)
    error = Signal(int, str)
    cancelled = Signal(int)

    def __init__(self, session: LiveSession, subs: list[Subscription]):
        super().__init__()
        self.session = session
        self.subs = subs
        self.current: int | None = None   # the subscription being computed now
        self.closing = False              # the app closes: nothing more is started

    def run(self):
        for sub in self.subs:
            if self.closing or sub.id not in self.session.subs:
                continue
            self.current = sub.id
            try:
                self.result.emit(sub.id, self.session.compute(sub))
            except Cancelled:
                self.cancelled.emit(sub.id)
            except Exception as e:  # EvalError or anything unexpected
                self.error.emit(sub.id, str(e))
            finally:
                self.current = None

    def cancel(self, sub_ids) -> bool:
        """Cancel the computation running now if it is one of `sub_ids`."""
        if self.current is not None and self.current in sub_ids:
            self.session.cancel()
            return True
        return False


class LiveController(QObject):
    liveChanged = Signal(bool)
    busyChanged = Signal(bool)
    subBusy = Signal(int, bool)         # subscription id, computing
    subProgress = Signal(int, str, float)   # subscription id, block title, fraction done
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
    def subscribe(self, node, on_result, on_error=None, on_stale=None, inputs=True, outputs=True,
                  keep_lazy=False) -> Subscription:
        sub = Subscription(node=node, on_result=on_result, on_error=on_error or (lambda m: None),
                           on_stale=on_stale or (lambda: None), inputs=inputs, outputs=outputs, keep_lazy=keep_lazy)
        self.session.subscribe(sub)
        self.request([sub], now=True)
        return sub

    def unsubscribe(self, sub: Subscription):
        if self.session:
            self.session.unsubscribe(sub)
        self._pending.pop(sub.id, None)
        self._cancel_running({sub.id})
        self.subBusy.emit(sub.id, False)

    def request(self, subs, now: bool = False):
        """Recompute these subscriptions (debounced unless `now`)."""
        for s in subs:
            self._pending[s.id] = s
            self.subBusy.emit(s.id, True)
        if not self._pending:
            return
        self._cancel_running(set(self._pending))   # computing an older value of one of them: not wanted now
        if now:
            self._start()
        else:
            self._timer.start(self.DEBOUNCE_MS)

    # graph events (GUI thread) --------------------------------------------------
    def on_graph_event(self, event: str, kw: dict):
        if self.session is not None and event == "node_progress":
            self._progress(kw["node"])
            return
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
        self._worker.cancelled.connect(self._cancelled)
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

    def _cancelled(self, sub_id: int):
        self._running.discard(sub_id)
        self._recheck.discard(sub_id)
        sub = self.session.subs.get(sub_id) if self.session else None
        if sub is not None and sub_id not in self._pending:   # stopped, not asked again: show Refresh
            self.subBusy.emit(sub_id, False)
            sub.on_error(STOPPED)

    def _cancel_running(self, sub_ids: set[int]) -> bool:
        w = self._worker
        return bool(w is not None and w.isRunning() and w.cancel(sub_ids))

    def _progress(self, node):
        """A block reported its progress: tell the window being computed, if it waits for that block."""
        w = self._worker
        sub_id = w.current if w is not None else None
        sub = self.session.subs.get(sub_id) if sub_id is not None else None
        if sub is None or node.run_progress is None or sub.node.graph is None:
            return
        if node.id in memory.pulled_by([sub.node]):
            self.subProgress.emit(sub_id, node.title, float(node.run_progress))

    def running_id(self) -> int | None:
        """The subscription being computed right now (None: none)."""
        w = self._worker
        return w.current if w is not None and w.isRunning() else None

    def computing(self) -> list[Subscription]:
        """Subscriptions being computed or waiting to be."""
        if self.session is None:
            return []
        ids = set(self._pending) | set(self._running)
        return [s for s in self.session.subs.values() if s.id in ids]

    def stop(self, subs) -> int:
        """Stop computing these windows' values (running or waiting); they show Refresh. Returns how many."""
        ids = {s.id for s in subs}
        n = 0
        for sid in list(self._pending):
            if sid in ids:
                sub = self._pending.pop(sid)
                self.subBusy.emit(sid, False)
                sub.on_error(STOPPED)
                n += 1
        if self._cancel_running(ids):
            n += 1
        return n

    def subscriptions(self) -> list:
        return list(self.session.subs.values()) if self.session else []

    def clear_cache(self):
        """Drop every cached block result (values are recomputed when needed)."""
        from nims.framework.core.caches import clear_module_caches
        self.cache.clear()
        clear_module_caches()  # caches modules keep themselves (e.g. per-channel spike results)

    def close(self, ms: int) -> bool:
        """The app closes: nothing waiting is started any more and the computation running now is cancelled. True
        once the worker has ended, False when it still runs after `ms` (a step that cannot be stopped midway)."""
        self._timer.stop()
        self._pending.clear()
        w, end = self._worker, time.monotonic() + ms / 1000
        if w is None:
            return True
        w.closing = True
        while not w.wait(50):
            w.session.cancel()     # again and again: a computation just starting clears the flag
            if time.monotonic() > end:
                return False
        return True

    def wait(self, ms: int = 5000):
        if self._worker is not None:
            self._worker.wait(ms)
