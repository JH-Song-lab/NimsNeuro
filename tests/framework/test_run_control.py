"""Progress and Stop inside one block's run (nims.api progress / check_cancel), the per-item helpers
(thread_map), cancelling a Live computation, and what chosen blocks keep in memory (held / clear_held)."""
import os
import tempfile
import threading
import time
from dataclasses import dataclass

import numpy as np

from nims.framework.core import load_plugins
from nims.framework.core.params import param
from nims.framework.core.registry import processor
from nims.framework.core.run_control import Cancelled, RunControl, check_cancel, control, progress
from nims.framework.core.workers import thread_map
from nims.framework.datatype import SignalData
from nims.framework.graph import memory
from nims.framework.graph.cache import OutputCache
from nims.framework.graph.engine import Engine
from nims.framework.graph.live import LiveSession, Subscription
from nims.framework.graph.model import DONE, IDLE, DataNode, Graph, ProcessorNode, SinkNode

load_plugins()

HOOK = {"at": None, "fn": None}   # called with the step number by _Steps (to cancel from inside the run)


@dataclass
class StepsParams:
    n: int = param(10)
    seconds: float = param(0.0)


@processor("_Steps", inputs={"in": SignalData}, outputs={"out": SignalData}, params=StepsParams, category="_test")
def _steps(p, **inputs):
    for k in range(p.n):
        progress(k, p.n, "steps")
        if HOOK["at"] == k and HOOK["fn"] is not None:
            HOOK["fn"]()
        if p.seconds:
            time.sleep(p.seconds)
    x = inputs["in"]
    return x.derive(x.data * 2)


def _sig(n_ch=2, n=1000):
    return SignalData(data=np.ones((n_ch, n), np.float32), fs=1000.0, channels=list(range(1, n_ch + 1)))


def _graph(tmp, steps=10):
    path = os.path.join(tmp, "raw.npz")
    _sig().save(path)
    g = Graph()
    d = g.add_node(DataNode(path=path))
    s = g.add_node(ProcessorNode("_Steps", {"n": steps}))
    ram = g.add_node(SinkNode("ram"))
    g.connect(d, "out", s, "in")
    g.connect(s, "out", ram, "in")
    return g, d, s, ram


def test_progress_is_reported_on_the_block_and_cleared_when_done():
    with tempfile.TemporaryDirectory() as tmp:
        g, _d, s, ram = _graph(tmp)
        seen = []
        g.listeners.append(lambda event, **kw: seen.append(kw["node"].run_progress)
                           if event == "node_progress" and kw["node"] is s else None)
        assert Engine(log=lambda *_: None).run(g) == []
        assert seen == [k / 10 for k in range(10)]           # every 10 % step (moves of 1 % or more are sent)
        assert s.state == DONE and s.run_progress is None and ram.state == DONE


def test_stop_inside_a_block_leaves_it_idle_and_uncached():
    with tempfile.TemporaryDirectory() as tmp:
        g, _d, s, ram = _graph(tmp)
        logs, cache = [], OutputCache()
        eng = Engine(log=logs.append, cache=cache)
        HOOK.update(at=3, fn=eng.cancel)
        try:
            assert eng.run(g) == []
        finally:
            HOOK.update(at=None, fn=None)
        assert "[cancelled] _Steps at 30%" in logs
        assert s.state == IDLE and ram.result is None
        assert memory.held_bytes(g, [s], cache) == 0             # a stopped block puts nothing in the cache
        assert Engine(log=lambda *_: None, cache=cache).run(g) == [] and ram.state == DONE   # runs again


def test_outside_a_run_progress_and_check_cancel_do_nothing():
    progress(3, 10)
    progress(1, 0)
    check_cancel()


def test_thread_map_reports_items_and_drops_the_rest_on_stop():
    stop, steps, calls = [False], [], []
    lock = threading.Lock()

    def work(i):
        with lock:
            calls.append(i)
            if len(calls) == 3:
                stop[0] = True
        time.sleep(0.02)
        return i * 2

    with control(RunControl(lambda: False, lambda f, t: steps.append(f))):
        assert thread_map(lambda i: i + 1, range(8)) == list(range(1, 9))
    assert steps[-1] == 1.0 and len(steps) >= 1
    try:
        with control(RunControl(lambda: stop[0])):
            thread_map(work, range(400))
        raise AssertionError("Stop did not stop thread_map")
    except Cancelled:
        pass
    assert len(calls) < 400                                       # items not started yet were dropped


def test_live_computation_can_be_cancelled_and_runs_again():
    with tempfile.TemporaryDirectory() as tmp:
        g, _d, s, _ram = _graph(tmp)
        g.remove_node(_ram)
        session = LiveSession(g, OutputCache(), auto_fill=False)
        sub = session.subscribe(Subscription(node=s, on_result=lambda r: None))
        HOOK.update(at=2, fn=session.cancel)
        try:
            session.compute(sub)
            raise AssertionError("cancel() did not stop the computation")
        except Cancelled:
            pass
        finally:
            HOOK.update(at=None, fn=None)
        assert s.state == IDLE
        res = session.compute(sub)                                # the next request computes normally
        assert np.allclose(res["outputs"]["out"].data, 2) and s.state == DONE


def test_held_and_clear_held_count_cache_results_and_loaded_data():
    with tempfile.TemporaryDirectory() as tmp:
        g, d, s, ram = _graph(tmp)
        cache = OutputCache()
        assert Engine(log=lambda *_: None, cache=cache).run(g) == []
        one = 2 * 1000 * 4                                         # 2 channels x 1000 float32 samples
        sizes = {n.id: size for n, size in memory.held(g, [d, s, ram], cache)}
        assert sizes == {d.id: one, s.id: one, ram.id: one}
        freed = memory.clear_held(g, [d, s, ram], cache)
        assert freed == {"blocks": 3, "bytes": 3 * one}
        assert d.data is None and ram.result is None and memory.held_bytes(g, [d, s, ram], cache) == 0


def test_summary_counts_each_object_once_and_earlier_results_can_be_dropped():
    with tempfile.TemporaryDirectory() as tmp:
        g, d, s, ram = _graph(tmp)
        cache = OutputCache()
        assert Engine(log=lambda *_: None, cache=cache).run(g) == []
        one = 2 * 1000 * 4
        cached = [entry[0]["out"] for _fp, entry, _size in cache.entries()]   # (outputs, warnings)
        shared = any(v is ram.result for v in cached)            # the RAM block keeps the processor's own result
        total = memory.summary(g, cache)
        assert total == {"disk": 0, "cache": one, "results": 0 if shared else one, "data": one,
                         "held": one * (2 if shared else 3)}
        ov = memory.overview(g, cache)
        assert [(n, kind) for n, kind, _size in ov["blocks"]] and ov["earlier"] == 0
        assert {kind for _n, kind, _size in ov["blocks"]} == {"data", "cache", "result"}
        s.set_params(type(s.params)(n=4))                         # new settings: the old result is "earlier"
        assert memory.overview(g, cache)["earlier"] == one
        assert memory.clear_earlier(g, cache) == one and len(cache) == 0
