"""Worker processes: the spawn set-up shared by NIMS, and a persistent pool for per-channel work.

Spawning (the only start method on Windows, and safe with threads)
  * Child processes never re-run the launching script: install_prep_hook() strips the "main module"
    part of multiprocessing's start-up data for processes whose class name starts with "Nims" (so a
    test runner or a script without an `if __name__ == "__main__"` guard is not executed again).
    For-each runs (nims/graph/foreach_run.py) and the compute pool below both use it.

Compute pool (POOL) — e.g. clustering every channel in Spike Clustering at once
  * Started on first use (or warmed up early, e.g. when a viewer window opens), then reused: starting
    workers costs seconds on Windows. Shut down after IDLE_S seconds without work to give the memory
    back (each worker holds numpy / scikit-learn, roughly 100 MB).
  * Each worker uses one BLAS / numba thread: the parallelism comes from the processes, so they do
    not fight over the cores.
  * Inside a worker process (a For-each run, or this pool) nothing is parallelised again: map() runs
    the jobs one after the other.
  * A crashed worker (e.g. out of memory) is not fatal: the jobs run again in this process.
  * Number of workers: set_max_workers() (status bar menu), or the NIMS_WORKERS environment variable;
    default cores - 1, at most 8; 0 or 1 = off. Each running worker holds about 120 MB (numpy, SciPy,
    scikit-learn).

Threads (thread_map) — for numpy work that releases the GIL (threshold crossings, medians): no start-up
cost and no copying, so short per-channel steps use threads instead of processes.
"""
from __future__ import annotations

import concurrent.futures as cf
import multiprocessing
import multiprocessing.spawn as mp_spawn
import os
import threading
import time
from multiprocessing.context import SpawnContext, SpawnProcess

MAX_DEFAULT = 8
IDLE_S = 300.0


class NimsWorker(SpawnProcess):
    """Base class of NIMS worker processes (recognised by its name, see _prep_without_main)."""


class NimsComputeWorker(NimsWorker):
    """Worker of the compute pool."""


_orig_prep = None


def _prep_without_main(name):
    data = _orig_prep(name)
    if str(name).startswith("Nims"):
        data.pop("init_main_from_path", None)
        data.pop("init_main_from_name", None)
    return data


def install_prep_hook():
    global _orig_prep
    if _orig_prep is None:
        _orig_prep = mp_spawn.get_preparation_data
        mp_spawn.get_preparation_data = _prep_without_main


def spawn_context(process_cls=NimsWorker) -> SpawnContext:
    """A spawn context whose processes are `process_cls` (install_prep_hook() must have run)."""
    return type(f"{process_cls.__name__}Context", (SpawnContext,), {"Process": process_cls})()


def in_worker() -> bool:
    """True inside a child process (a For-each worker or a compute-pool worker)."""
    return multiprocessing.parent_process() is not None


def limit_threads():
    """One BLAS / OpenMP / numba thread in this process (worker initializer)."""
    try:
        import importlib
        from threadpoolctl import threadpool_limits
        importlib.import_module("numpy")  # load BLAS first so the limit applies to it
        global _limits
        _limits = threadpool_limits(1)
    except Exception:
        pass
    try:
        import numba
        numba.set_num_threads(1)
    except Exception:
        pass


_limits = None


_configured: int | None = None   # set_max_workers (the status bar menu); None = automatic


def auto_workers() -> int:
    return max(1, min((os.cpu_count() or 2) - 1, MAX_DEFAULT))


def max_workers() -> int:
    env = os.environ.get("NIMS_WORKERS", "").strip()
    if env:
        try:
            return max(0, int(env))
        except ValueError:
            pass
    return auto_workers() if _configured is None else _configured


def set_max_workers(n: int | None):
    """Worker processes for the compute pool (None = automatic, 0 / 1 = off). A running pool of another
    size is stopped; the next job starts the new one."""
    global _configured
    _configured = None if n is None else max(0, int(n))
    if POOL.running and POOL.size != max_workers():
        POOL.shutdown()


class ComputePool:
    def __init__(self):
        self._ex: cf.ProcessPoolExecutor | None = None
        self._n = 0
        self._lock = threading.Lock()
        self._busy = 0
        self._last = 0.0
        self._timer: threading.Timer | None = None

    @property
    def enabled(self) -> bool:
        return max_workers() > 1 and not in_worker()

    @property
    def running(self) -> bool:
        return self._ex is not None

    def _executor(self) -> cf.ProcessPoolExecutor | None:
        if not self.enabled:
            return None
        with self._lock:
            if self._ex is None:
                install_prep_hook()
                self._n = max_workers()
                self._ex = cf.ProcessPoolExecutor(max_workers=self._n, mp_context=spawn_context(NimsComputeWorker),
                                                  initializer=limit_threads)
            return self._ex

    @property
    def size(self) -> int:
        return self._n if self._ex is not None else max_workers()

    def map(self, fn, items) -> list:
        """[fn(item) for item in items], spread over the worker processes (in order). Errors raised by
        fn are raised here; a broken pool falls back to running here."""
        items = list(items)
        ex = self._executor() if len(items) > 1 else None
        if ex is None:
            return [fn(i) for i in items]
        self._enter()
        try:
            futures = [ex.submit(fn, i) for i in items]
            return [f.result() for f in futures]
        except cf.process.BrokenProcessPool:
            self.shutdown()
            return [fn(i) for i in items]
        finally:
            self._leave()

    def warm(self, fn=None):
        """Start the workers in the background (and run `fn()` once in each, e.g. to import libraries),
        so the first real job does not wait for them."""
        if not self.enabled or self.running:
            return

        def start():
            ex = self._executor()
            if ex is None:
                return
            self._enter()
            try:
                if fn is not None:
                    for f in [ex.submit(fn) for _ in range(self._n)]:
                        f.result()
            except Exception:
                pass
            finally:
                self._leave()

        threading.Thread(target=start, name="nims-pool-warmup", daemon=True).start()

    def shutdown(self, wait: bool = False):
        with self._lock:
            ex, self._ex = self._ex, None
            if self._timer is not None:
                self._timer.cancel()
                self._timer = None
        if ex is not None:
            ex.shutdown(wait=wait, cancel_futures=True)

    # idle shutdown ----------------------------------------------------------------------
    def _enter(self):
        with self._lock:
            self._busy += 1

    def _leave(self):
        with self._lock:
            self._busy -= 1
            self._last = time.monotonic()
            if self._timer is not None:
                self._timer.cancel()
            self._timer = threading.Timer(IDLE_S, self._idle)
            self._timer.daemon = True
            self._timer.start()

    def _idle(self):
        with self._lock:
            idle = self._busy == 0 and time.monotonic() - self._last >= IDLE_S - 1
        if idle:
            self.shutdown()


POOL = ComputePool()


_threads: cf.ThreadPoolExecutor | None = None
_threads_lock = threading.Lock()


def thread_map(fn, items) -> list:
    """[fn(item) for item in items] on a shared thread pool (serially inside a worker process)."""
    global _threads
    items = list(items)
    if len(items) < 2 or in_worker() or max_workers() <= 1:
        return [fn(i) for i in items]
    with _threads_lock:
        if _threads is None:
            _threads = cf.ThreadPoolExecutor(max_workers=max(2, min(os.cpu_count() or 2, 16)),
                                             thread_name_prefix="nims-channel")
    return list(_threads.map(fn, items))
