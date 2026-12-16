"""Running a For-each frame: the inner pipeline once per file (and per swept value), in parallel worker
processes (Qt-free).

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
  * With a parameter sweep (frame.sweep: one or more parameters, a grid) the jobs are files × combinations: each
    job also names the blocks and the values their parameters get in the worker; results and status rows carry
    one column per parameter after "file", and Save blocks fill {value} (the values joined; "_{value}" is added to
    a name without it) and {value1} … Without files (mode "none") the jobs are the combinations alone ("run").
  * One failing file does not stop the others: its row in the status table says why, and its tables
    are left out of the stacked result. Stop drops the waiting files; the files being processed get Stop too (a
    shared multiprocessing Event, the engine's stop flag in each worker) and stop at their blocks' next progress /
    stop check, reported "cancelled"; a worker still busy after STOP_GRACE_S is ended. A file a Save block was
    writing leaves no half-written file (writers write in a staging folder and move the files in at the end).
  * A worker process that dies (e.g. out of memory) breaks the whole pool: the unfinished runs then go again
    one at a time in a new pool, so only a run that stops its process again is reported failed.
  * The child processes never re-run the launching script (nims/framework/core/workers.py strips the "main module"
    part of multiprocessing's start-up data for NIMS worker processes).

Memory (large recordings)
  * Files at once = min(cores, memory that may be used ÷ one file's estimate) (files_at_once). One file's
    estimate (job_memory) goes through the frame's blocks in pipeline order: each block needs what it declares
    (@processor(memory=…)), else 3 × its input; what a block adds to memory is counted as held until the file
    is done (the worker keeps every block's value). The recording's size comes from the reader's probe of the
    largest file (channels × samples); blocks are given stand-ins of that shape, so nothing is read. A block's
    output is taken as big as its input (smaller when it says it needs less), so the estimate errs on the safe
    side (fewer files at once).
  * A RAM block with Keep on disk inside the frame: one file at a time, and each file's files on disk are
    deleted as soon as that file is done (in the worker that made them).
"""
from __future__ import annotations

import concurrent.futures as cf
import itertools
from concurrent.futures.process import BrokenProcessPool
import os
import time
import traceback

from nims.framework.core import code_approval, memory_guard, user_modules
from nims.framework.core.memory_guard import format_bytes
from nims.framework.core.workers import NimsWorker, install_prep_hook, spawn_context

from . import disk_cache

from .nodes.foreach_node import (STATUS_PORT, CurrentFileNode, ForEachNode, LoopOutputNode, display_names,
                                 format_value, has_placeholder, inside_loop, loop_vars, resolve_template,
                                 stack_tables, status_table, swept_params)

POLL_S = 0.2
STOP_GRACE_S = 3.0   # after Stop: how long the files being processed get to stop at their next check
_STOP = None         # in a worker process: the run's Stop (a multiprocessing Event), set by _init_worker


# worker processes ----------------------------------------------------------------------------------
class NimsLoopWorker(NimsWorker):
    """Spawned worker process of a For-each run (child start-up skips the launching script)."""


def _init_worker(project_modules: str | None = None, stop=None):
    global _STOP
    from nims.framework.core import user_modules
    from nims.framework.core.registry import load_plugins
    _STOP = stop
    load_plugins()
    user_modules.load_project(project_modules)   # the open project's own modules, as in the app


def process_file(job: dict, should_cancel=None) -> dict:
    """Run the inner pipeline on one file (worker entry point; also usable in-process).

    job: {"inner": graph dict, "path": file, "index": 1-based run number, "name": display name,
          "file_index": 1-based file number (default: index), "sweep": {"node", "param", "value"} or None}
    should_cancel: the run's Stop flag (in a worker process: the run's shared Stop) — the blocks stop at their next
    progress / stop check and the file is reported "cancelled".
    """
    from nims.framework.core.registry import load_plugins
    from nims.framework.core.run_control import Cancelled
    from nims.framework.datatype import TableData

    from .engine import Engine, EvalError, _Ctx
    from .graph import Graph
    from .model import ForEachNode as _FE

    t0 = time.perf_counter()
    out = {"index": job["index"], "path": job["path"], "file": job["name"], "status": "error", "error": "",
           "seconds": 0.0, "tables": {}, "saved": [], "log": []}
    ctx = None
    try:
        load_plugins()
        if job.get("cache_ws") and os.getpid() != job.get("parent_pid"):   # a worker: the app's cache folder
            disk_cache.set_workspace_source(lambda ws=job["cache_ws"]: ws)
        g = Graph.from_dict(job["inner"])
        cur = next((n for n in g.nodes.values() if isinstance(n, CurrentFileNode)), None)
        if job["path"] is not None:
            if cur is None:
                raise ValueError("the frame has no 'Current file' block")
            cur.path = job["path"]
        elif cur is not None and any(link.src == cur.id for link in g.links.values()):
            raise ValueError("a run without files has no file for the 'Current file' block: remove it, or let a "
                             "block such as Signal generator make the data")
        sweep = job.get("sweep") or []
        for axis in sweep:   # this run's value of each swept parameter
            node = next((n for n in g.iter_all() if n.id == axis["node"]), None)
            if node is None:
                raise ValueError("a swept block is no longer in the frame")
            node.params = swept_params(node, axis["param"], axis["value"])
        log = out["log"]
        eng = Engine(log=log.append, cache=None, commit=True)
        if should_cancel is None and _STOP is not None:
            should_cancel = _STOP.is_set
        if should_cancel is not None:
            eng.should_cancel = should_cancel
        index = job.get("file_index", job["index"]) if job["path"] is not None else job["index"]
        ctx = _Ctx(eng, g, loop_vars=loop_vars(job["path"], index, tuple(a["value"] for a in sweep),
                                               sweeping=bool(sweep)))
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
            if "NotEnoughMemory" in out["error"]:
                out["error"] += (" (For each: every block's result for a file stays in memory until that file is "
                                 "done. Keep large results with a Save block, or keep them on disk: RAM block ▸ "
                                 "Keep on disk.)")
            out["tables"] = {}
        else:
            out["status"] = "done"
    except Cancelled:
        out["status"], out["tables"] = "cancelled", {}
    except Exception as e:  # never raise out of a worker: report the file as failed
        out["error"] = f"{type(e).__name__}: {e}"
        out["traceback"] = traceback.format_exc()
    finally:
        if ctx is not None:   # this file's results kept on disk go now (nothing holds them any more)
            ctx.memo.clear()
            ctx.sub.clear()
            for n in g.iter_all():
                if getattr(n, "disk_dir", None) or getattr(n, "_disk_copies", None):
                    n.deleted()
    out["seconds"] = round(time.perf_counter() - t0, 3)
    return out


# memory -------------------------------------------------------------------------------------------------
def job_memory(frame: ForEachNode, files: list[str] | None = None) -> int | None:
    """Bytes one file of the frame is expected to need (module docstring); None when it cannot be told."""
    from .run_check import file_est, signal_shape
    files = frame.resolved_files() if files is None else files
    cur = frame.current_node()
    shapes = [s for s in (signal_shape(f, cur.reader if cur is not None else None) for f in files) if s is not None]
    if not shapes:
        return None
    recording = file_est(max(shapes, key=lambda s: s[0] * s[1]))
    targets = frame.sweep_targets()
    if not targets or not all(targets):
        return _one_job_memory(frame, recording)
    # with a sweep: the most any combination needs (a swept order or window may change the need a lot)
    combos = frame.sweep_combos()
    if len(combos) > MAX_MEMORY_COMBOS:   # many: the ends of every parameter's values, combined
        ends = [sorted({a["values"][0], a["values"][-1]}, key=repr) for a in frame.sweep]
        combos = list(itertools.product(*ends))
    nodes = [t[0] for t in targets]
    before = [n.params for n in nodes]
    worst = 0
    try:
        for combo in combos:
            for n, axis, value in zip(nodes, frame.sweep, combo):
                n.params = swept_params(n, axis["param"], value)
            worst = max(worst, _one_job_memory(frame, recording) or 0)
            for n, params in zip(nodes, before):
                n.params = params
    finally:
        for n, params in zip(nodes, before):
            n.params = params
    return worst


MAX_MEMORY_COMBOS = 64


def _one_job_memory(frame: ForEachNode, recording) -> int:
    from .model import GroupNode, ProcessorNode
    from .run_check import Est, block_estimate
    g = frame.inner
    out: dict[str, Est] = {}
    held = peak = 0
    for node in g.topo_order():
        ins = [(l.dst_port, out[l.src]) for l in g.links.values() if l.dst == node.id and l.src in out]
        if isinstance(node, CurrentFileNode):
            out[node.id] = recording
            held += 0 if recording.lazy else recording.bytes
            continue
        if isinstance(node, ProcessorNode) and node.spec is not None:
            need, est = block_estimate(node, ins)
        elif isinstance(node, GroupNode):
            in_bytes = sum(e.bytes for _p, e in ins)
            need, est = 3 * in_bytes, Est(in_bytes)
        else:   # RAM / Save / Loop output: the same value
            if ins:
                out[node.id] = ins[0][1]
            continue
        peak = max(peak, held + need)
        out[node.id] = est
        held += 0 if (est.lazy or need == 0) else est.bytes
    return max(peak, held)


def keeps_on_disk(frame: ForEachNode) -> bool:
    """A RAM block keeping its result on disk, or a block reading an input from a copy on disk, is in the frame."""
    from .model import ProcessorNode, SinkNode
    return any((isinstance(n, SinkNode) and n.mode == SinkNode.RAM and n.disk)
               or (isinstance(n, ProcessorNode) and n.disk_inputs) for n in frame.inner.iter_all())


def files_at_once(frame: ForEachNode, n_jobs: int, workers: int | None = None) -> tuple[int, str]:
    """(files processed at the same time, why fewer than the cores — "" when not limited)."""
    want = max(1, min(int(workers or frame.n_workers), n_jobs))
    if want > 1 and keeps_on_disk(frame):
        return 1, "one file at a time: a block in the frame keeps data on disk (RAM Keep on disk / disk input)"
    if want == 1 or workers:   # chosen in the call (tests, scripts): as given
        return want, ""
    need, room = job_memory(frame), memory_guard.usable()
    if need and room is not None:
        fit = max(1, int(room // need))
        if fit < want:
            return fit, (f"memory allows {fit} file(s) at a time (each needs about {format_bytes(need)}; "
                         f"{format_bytes(max(0, room))} can be used now)")
    return want, ""


# checks ------------------------------------------------------------------------------------------------
def check_frame(frame: ForEachNode) -> list[str]:
    """Problems that stop a run before any file is processed (empty list = ok)."""
    from .model import ProcessorNode, SinkNode
    problems = []
    no_files = frame.mode == ForEachNode.NONE
    if no_files:
        if not frame.sweep:
            problems.append("a run without files repeats the sweep only: set a parameter sweep (Sweep…)")
    elif not frame.resolved_files():
        problems.append("no files: choose a folder (pattern) or files in the frame header")
    if frame.current_node() is None and not no_files:
        problems.append("the frame has no 'Current file' block")
    names = [o.name for o in frame.output_nodes()]
    if len(set(names)) != len(names):
        problems.append("two Loop outputs have the same name")
    if frame.sweep:
        if not all(frame.sweep_targets()):
            problems.append("a block of the parameter sweep is no longer in the frame: set the sweep again (Sweep…)")
        elif not frame.sweep_combos():
            problems.append("a swept parameter has no values: add some (Sweep…)")
    for n in frame.inner.iter_all():
        if isinstance(n, ForEachNode):
            problems.append("For-each frames cannot be nested")
        elif isinstance(n, ProcessorNode) and n.spec is None:
            problems.append(f"'{n.title}': unknown block '{n.processor}' (plugin not loaded?)")
        elif isinstance(n, ProcessorNode) and code_approval.unapproved([n]):
            problems.append(f"'{n.title}': its Python code has not been approved on this PC: double-click it, read "
                            f"the code and press 'Approve and run'")
        elif isinstance(n, SinkNode) and n.mode == SinkNode.SAVE and inside_loop(n) is frame:
            if not n.path:
                problems.append(f"Save block '{n.title}' has no file name: double-click it and choose one")
            elif not has_placeholder(n.path):
                problems.append(f"Save block '{n.title}' would write '{os.path.basename(n.path)}' again for every "
                                "file: double-click it and choose how each recording's file is named")
            elif no_files and not os.path.isabs(n.path.split("{folder}")[0] or "."):
                problems.append(f"Save block '{n.title}' saves next to each recording, but a run without files has "
                                "none: double-click it and choose a folder")
            elif _collides(frame, n.path):
                problems.append(f"Save block '{n.title}' would write the same file for different runs: put "
                                "{name} and {value} in its file name (double-click it)")
    cur = frame.current_node()
    if no_files and cur is not None and any(link.src == cur.id for link in frame.inner.links.values()):
        problems.append("a run without files has no file for the 'Current file' block: remove it, or let a block "
                        "such as Signal generator make the data")
    return problems


MAX_CHECKED_RUNS = 2000


def _collides(frame: ForEachNode, template: str) -> bool:
    """Two runs of the frame would write the same file with this Save template."""
    no_files = frame.mode == ForEachNode.NONE
    combos = frame.sweep_combos() or [None]
    files = [None] if no_files else frame.resolved_files()
    seen = set()
    k = 0
    for i, f in enumerate(files):
        for v in combos:
            k += 1
            if k > MAX_CHECKED_RUNS:
                return False
            try:
                path = resolve_template(template, loop_vars(f, k if no_files else i + 1, v, sweeping=v is not None))
            except ValueError:
                return False
            key = os.path.normcase(path)
            if key in seen:
                return True
            seen.add(key)
    return False


# the loop -----------------------------------------------------------------------------------------------
def _terminate(executor):
    procs = getattr(executor, "_processes", None) or {}
    for p in list(procs.values()):
        try:
            p.terminate()
        except Exception:
            pass


def _pool_pass(jobs, left: list[int], at_once: int, status, finish, progress, should_cancel) -> tuple[bool, bool]:
    """Run the jobs `left` (indices, removed as they finish) in a new pool of `at_once` workers.
    Returns (cancelled, broken): broken = a worker process died, so the pool stopped (its other runs are lost too)."""
    context = spawn_context(NimsLoopWorker)
    stop = context.Event()   # Stop reaches the blocks in the workers (they stop at their next check)
    executor = cf.ProcessPoolExecutor(max_workers=at_once, mp_context=context,
                                      initializer=_init_worker, initargs=(user_modules.project_dir(), stop))
    cancelled = broken = False
    try:
        futures = {executor.submit(process_file, jobs[k]): k for k in left}
        for k in left[:at_once]:
            status[k]["status"] = "running"
        progress()
        pending = set(futures)
        while pending and not broken:
            done, pending = cf.wait(pending, timeout=POLL_S, return_when=cf.FIRST_COMPLETED)
            for fut in sorted(done, key=futures.get):
                k = futures[fut]
                try:
                    res = fut.result()
                except BrokenProcessPool:
                    broken = True
                    continue
                except Exception as e:  # the result could not come back
                    res = {"index": k + 1, "status": "error", "error": f"worker failed: {e!r}",
                           "seconds": float("nan"), "tables": {}}
                finish(res)
                left.remove(k)
            if done:
                running = sum(1 for s in status if s["status"] == "running")
                for k in left:  # roughly: as many files running as there are busy workers
                    if running >= at_once:
                        break
                    if status[k]["status"] == "waiting":
                        status[k]["status"] = "running"
                        running += 1
                progress()
            if pending and not broken and should_cancel():
                cancelled = True
                stop.set()
                for fut in pending:
                    fut.cancel()                      # not started yet: dropped
                busy = {f for f in pending if not f.cancelled()}
                done, busy = cf.wait(busy, timeout=STOP_GRACE_S)   # started: they stop at their next check …
                for fut in done:
                    try:
                        res = fut.result()
                    except Exception:
                        continue
                    finish(res)                       # (a file that finished meanwhile keeps its result)
                    left.remove(futures[fut])
                if busy:
                    _terminate(executor)              # … else (no check for that long) they are ended
                break
    finally:
        executor.shutdown(wait=True, cancel_futures=True)
    return cancelled, broken


def run_loop(frame: ForEachNode, workers: int | None = None, log=print, should_cancel=lambda: False,
             on_progress=None) -> dict:
    """Process every file of `frame` (see the module docstring). Raises ValueError if check_frame fails."""
    problems = check_frame(frame)
    if problems:
        raise ValueError("; ".join(problems))
    no_files = frame.mode == ForEachNode.NONE
    combos = frame.sweep_combos()
    files = [None] if no_files else frame.resolved_files()
    columns = [c for c in frame.sweep_columns() if c]
    if no_files:   # one run per combination, named run1, run2 …
        runs = [(0, v) for v in combos]
        run_names = [f"run{k + 1}" for k in range(len(runs))]
    else:
        file_names = display_names(files)
        runs = [(i, v) for i in range(len(files)) for v in (combos or [None])]   # files × combinations
        run_names = [file_names[i] for i, _ in runs]
    key = "run" if no_files else "file"
    names = [nm + (" · " + ", ".join(f"{c} = {format_value(x)}" for c, x in zip(columns, v)) if columns else "")
             for nm, (_i, v) in zip(run_names, runs)]
    inner = frame.inner.to_dict()
    cache_ws = disk_cache._ws_path() if keeps_on_disk(frame) else None
    jobs = [{"inner": inner, "path": files[i], "index": k + 1, "file_index": i + 1, "name": names[k],
             "sweep": [{"node": a["node"], "param": a["param"], "value": x} for a, x in zip(frame.sweep, v)]
             if columns else None,
             "cache_ws": cache_ws, "parent_pid": os.getpid()}
            for k, (i, v) in enumerate(runs)]
    n = len(jobs)
    n_workers, why = files_at_once(frame, n, workers)
    if why:
        log(f"For each file: {why}")
    status = []
    for k, (i, v) in enumerate(runs):
        row = {"file": run_names[k], "status": "waiting", "error": "", "seconds": float("nan"), "saved": "",
               "path": files[i] or ""}
        row.update(zip(columns, v or ()))
        status.append(row)
    results: dict[int, dict] = {}

    def progress():
        frame.set_progress(status, n)
        if on_progress is not None:
            on_progress(status)

    def finish(res: dict):
        i = res["index"] - 1
        results[i] = res
        status[i].update(status=res["status"], error=res["error"], seconds=res["seconds"],
                         saved="; ".join(res.get("saved") or []))
        for line in res.get("log", []):
            if line.startswith("saved "):
                log(f"  {names[i]}: {line}")
        log(f"{names[i]}: {res['status']}" + (f" — {res['error']}" if res["error"] else "")
            + f" ({res['seconds']:.1f} s)")

    log(f"For each file: {frame.runs_text(len(files)) if columns else f'{n} file(s)'} on {n_workers} core(s)")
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
                res = process_file(job, should_cancel)
                if res["status"] == "cancelled":
                    cancelled = True
                    break
                finish(res)
                progress()
        else:
            install_prep_hook()
            left = list(range(n))            # runs not finished, in order
            at_once = n_workers
            while left and not cancelled:
                cancelled, broken = _pool_pass(jobs, left, at_once, status, finish, progress, should_cancel)
                if broken and not cancelled:
                    if at_once == 1:          # one file at a time: the first unfinished one stopped the process
                        k = left[0]
                        finish({"index": k + 1, "status": "error", "seconds": float("nan"), "tables": {},
                                "error": "the worker process stopped while processing this file (out of memory?)"})
                        left.pop(0)
                    else:
                        log("For each file: a worker process stopped (out of memory?) — the unfinished "
                            f"{len(left)} run(s) go again one at a time")
                        at_once = 1
                    for k in left:
                        status[k]["status"] = "waiting"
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
        ok = [(run_names[k], runs[k][1], results[k]["tables"][o.name]) for k in order
              if results[k]["status"] == "done" and o.name in results[k]["tables"]]
        outputs[o.name] = stack_tables([t for _, _, t in ok], [nm for nm, _, _ in ok], o.name, columns,
                                       [v for _, v, _ in ok], key=key)
    outputs[STATUS_PORT] = status_table(status, columns, key=key)
    progress()
    n_err = sum(1 for s in status if s["status"] == "error")
    if not cancelled:
        log(f"For each file: {n - n_err} {'run' if columns else 'file'}(s) done, {n_err} failed")
    return {"outputs": outputs, "status": status, "cancelled": cancelled, "results": results}


__all__ = ["check_frame", "process_file", "run_loop"]
