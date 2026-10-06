"""Running a For-each frame: the inner pipeline once per file, in parallel worker processes (Qt-free).

    res = run_loop(frame, workers=4, log=print, should_cancel=lambda: False)
    res["outputs"]   # {loop output name: stacked TableData, "status": TableData}
    res["status"]    # [{"file", "status": "done"|"error"|"cancelled", "error", "seconds", "path"}]
    res["cancelled"] # True if should_cancel() stopped the run

How it works
  * The frame's inner graph is serialised once (`Graph.to_dict()`); each job = that dict + one file.
  * Workers are `spawn`ed processes (the only start method on Windows, and safe with threads): each
    imports the nims package, loads the plugins and rebuilds the inner graph from the dict — nothing
    Qt is imported. `process_file` is the worker entry point; it is a plain module-level function, so
    it also runs in-process (1 core, or a single file) without a pool.
  * In a worker the "Current file" block is pointed at the file, Save blocks fill their path template
    ({name}, {folder}, {index}, {file}, {ext}; relative paths go next to the recording), and the tables
    reaching the Loop output blocks are sent back. Each worker holds one recording at a time.
  * One failing file does not stop the others: its row in the status table says why, and its tables
    are left out of the stacked result. Cancelling drops the waiting files and stops the workers.
  * The child processes never re-run the launching script: our process class strips the "main module"
    part of multiprocessing's start-up data (so a test runner or a script without an
    `if __name__ == "__main__"` guard is not executed again in every worker).
"""
from __future__ import annotations

import concurrent.futures as cf
import multiprocessing.spawn as mp_spawn
import os
import time
import traceback
from multiprocessing.context import SpawnContext, SpawnProcess

from .nodes.foreach_node import (STATUS_PORT, CurrentFileNode, ForEachNode, LoopOutputNode, display_names,
                                 has_placeholder, inside_loop, loop_vars, stack_tables, status_table)

POLL_S = 0.2


# worker processes ----------------------------------------------------------------------------------
class NimsLoopWorker(SpawnProcess):
    """Spawned worker process of a For-each run (recognised by its name, see _prep_without_main)."""


class _LoopContext(SpawnContext):
    Process = NimsLoopWorker


_orig_prep = None


def _prep_without_main(name):
    data = _orig_prep(name)
    if str(name).startswith(NimsLoopWorker.__name__):
        data.pop("init_main_from_path", None)
        data.pop("init_main_from_name", None)
    return data


def _install_prep_hook():
    global _orig_prep
    if _orig_prep is None:
        _orig_prep = mp_spawn.get_preparation_data
        mp_spawn.get_preparation_data = _prep_without_main


def _init_worker():
    from nims.core.registry import load_plugins
    load_plugins()


def process_file(job: dict) -> dict:
    """Run the inner pipeline on one file (worker entry point; also usable in-process).

    job: {"inner": graph dict, "path": file, "index": 1-based, "name": display name}
    """
    from nims.core.registry import load_plugins
    from nims.data import TableData

    from .engine import Engine, EvalError, _Ctx
    from .graph import Graph
    from .model import ForEachNode as _FE

    t0 = time.perf_counter()
    out = {"index": job["index"], "path": job["path"], "file": job["name"], "status": "error", "error": "",
           "seconds": 0.0, "tables": {}, "saved": [], "log": []}
    try:
        load_plugins()
        g = Graph.from_dict(job["inner"])
        cur = next((n for n in g.nodes.values() if isinstance(n, CurrentFileNode)), None)
        if cur is None:
            raise ValueError("the frame has no 'Current file' block")
        cur.path = job["path"]
        log = out["log"]
        eng = Engine(log=log.append, cache=None, commit=True)
        ctx = _Ctx(eng, g, loop_vars=loop_vars(job["path"], job["index"]))
        errors = []
        for c, node in eng._targets(ctx, None):
            if isinstance(node, _FE):
                raise ValueError("For-each frames cannot be nested")
            try:
                if node.id not in c.memo:
                    c.memo[node.id] = eng._compute(c, node)
            except EvalError as e:
                errors.append(str(e))
        for o in sorted((n for n in g.nodes.values() if isinstance(n, LoopOutputNode)), key=lambda n: n.name):
            if g.input_link(o, "in") is None:
                continue
            try:
                value = ctx.output(o, "out")
            except EvalError as e:
                errors.append(str(e))
                continue
            if not isinstance(value, TableData):
                errors.append(f"Loop output '{o.name}' got {getattr(value, 'label', type(value).__name__)} data. "
                              f"{o.type_hint}")
                continue
            out["tables"][o.name] = value
        out["saved"] = [m[len("saved "):] for m in log if m.startswith("saved ")]
        if errors:
            out["error"] = "; ".join(dict.fromkeys(errors))
            out["tables"] = {}
        else:
            out["status"] = "done"
    except Exception as e:  # never raise out of a worker: report the file as failed
        out["error"] = f"{type(e).__name__}: {e}"
        out["traceback"] = traceback.format_exc()
    out["seconds"] = round(time.perf_counter() - t0, 3)
    return out


# checks ------------------------------------------------------------------------------------------------
def check_frame(frame: ForEachNode) -> list[str]:
    """Problems that stop a run before any file is processed (empty list = ok)."""
    from .model import ProcessorNode, SinkNode
    problems = []
    if not frame.resolved_files():
        problems.append("no files: choose a folder (pattern) or files in the frame header")
    if frame.current_node() is None:
        problems.append("the frame has no 'Current file' block")
    names = [o.name for o in frame.output_nodes()]
    if len(set(names)) != len(names):
        problems.append("two Loop outputs have the same name")
    for n in frame.inner.iter_all():
        if isinstance(n, ForEachNode):
            problems.append("For-each frames cannot be nested")
        elif isinstance(n, ProcessorNode) and n.spec is None:
            problems.append(f"'{n.title}': unknown block '{n.processor}' (plugin not loaded?)")
        elif isinstance(n, SinkNode) and n.mode == SinkNode.SAVE and inside_loop(n) is frame:
            if not n.path:
                problems.append(f"Save block '{n.title}' has no file name")
            elif not has_placeholder(n.path):
                problems.append(f"Save block '{n.title}' writes '{os.path.basename(n.path)}' for every file: "
                                "use {name} in its file name, e.g. {name}_filt.nwb")
    return problems


# the loop -----------------------------------------------------------------------------------------------
def _terminate(executor):
    procs = getattr(executor, "_processes", None) or {}
    for p in list(procs.values()):
        try:
            p.terminate()
        except Exception:
            pass


def run_loop(frame: ForEachNode, workers: int | None = None, log=print, should_cancel=lambda: False,
             on_progress=None) -> dict:
    """Process every file of `frame` (see the module docstring). Raises ValueError if check_frame fails."""
    problems = check_frame(frame)
    if problems:
        raise ValueError("; ".join(problems))
    files = frame.resolved_files()
    names = display_names(files)
    inner = frame.inner.to_dict()
    jobs = [{"inner": inner, "path": p, "index": i + 1, "name": names[i]} for i, p in enumerate(files)]
    n = len(jobs)
    n_workers = max(1, min(int(workers or frame.n_workers), n))
    status = [{"file": names[i], "status": "waiting", "error": "", "seconds": float("nan"), "path": p}
              for i, p in enumerate(files)]
    results: dict[int, dict] = {}

    def progress():
        frame.set_progress(status, n)
        if on_progress is not None:
            on_progress(status)

    def finish(res: dict):
        i = res["index"] - 1
        results[i] = res
        status[i].update(status=res["status"], error=res["error"], seconds=res["seconds"])
        for line in res.get("log", []):
            if line.startswith("saved "):
                log(f"  {names[i]}: {line}")
        log(f"{names[i]}: {res['status']}" + (f" — {res['error']}" if res["error"] else "")
            + f" ({res['seconds']:.1f} s)")

    log(f"For each file: {n} file(s) on {n_workers} core(s)")
    frame.running = True
    cancelled = False
    progress()
    try:
        if n_workers == 1:
            for i, job in enumerate(jobs):
                if should_cancel():
                    cancelled = True
                    break
                status[i]["status"] = "running"
                progress()
                finish(process_file(job))
                progress()
        else:
            _install_prep_hook()
            executor = cf.ProcessPoolExecutor(max_workers=n_workers, mp_context=_LoopContext(),
                                              initializer=_init_worker)
            try:
                futures = {executor.submit(process_file, job): k for k, job in enumerate(jobs)}
                for k in range(min(n_workers, n)):
                    status[k]["status"] = "running"
                progress()
                pending = set(futures)
                while pending:
                    done, pending = cf.wait(pending, timeout=POLL_S, return_when=cf.FIRST_COMPLETED)
                    for fut in done:
                        k = futures[fut]
                        try:
                            finish(fut.result())
                        except Exception as e:  # worker crashed (e.g. out of memory)
                            finish({"index": k + 1, "status": "error", "error": f"worker failed: {e!r}",
                                    "seconds": float("nan"), "tables": {}})
                    if done:
                        running = sum(1 for s in status if s["status"] == "running")
                        for s in status:  # roughly: as many files running as there are busy workers
                            if running >= n_workers:
                                break
                            if s["status"] == "waiting":
                                s["status"] = "running"
                                running += 1
                        progress()
                    if pending and should_cancel():
                        cancelled = True
                        for fut in pending:
                            fut.cancel()
                        _terminate(executor)
                        break
            finally:
                executor.shutdown(wait=True, cancel_futures=True)
    finally:
        frame.running = False
    if cancelled:
        for s in status:
            if s["status"] in ("waiting", "running"):
                s["status"], s["error"] = "cancelled", ""
        log("For each file: cancelled")
    order = sorted(results)
    outputs = {}
    for o in frame.output_nodes():
        ok = [(names[i], results[i]["tables"][o.name]) for i in order
              if results[i]["status"] == "done" and o.name in results[i]["tables"]]
        outputs[o.name] = stack_tables([t for _, t in ok], [nm for nm, _ in ok], o.name)
    outputs[STATUS_PORT] = status_table(status)
    progress()
    n_err = sum(1 for s in status if s["status"] == "error")
    if not cancelled:
        log(f"For each file: {n - n_err} done, {n_err} failed")
    return {"outputs": outputs, "status": status, "cancelled": cancelled, "results": results}


__all__ = ["check_frame", "process_file", "run_loop"]
