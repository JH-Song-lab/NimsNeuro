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
  * With a parameter sweep (frame.sweep) the jobs are files × values: each job also names the block and the value
    its parameter gets in the worker; results and status rows carry the value in a column after "file", and
    Save blocks fill {value} ("_{value}" is added to a name without it).
  * One failing file does not stop the others: its row in the status table says why, and its tables
    are left out of the stacked result. Cancelling drops the waiting files and stops the workers.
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
import os
import time
import traceback

import numpy as np

from nims.framework.core import memory_guard, user_modules
from nims.framework.core.memory_guard import format_bytes
from nims.framework.core.workers import NimsWorker, install_prep_hook, spawn_context

from . import disk_cache

from .nodes.foreach_node import (STATUS_PORT, CurrentFileNode, ForEachNode, LoopOutputNode, display_names,
                                 format_value, has_placeholder, inside_loop, loop_vars, stack_tables, status_table,
                                 swept_params)

POLL_S = 0.2


# worker processes ----------------------------------------------------------------------------------
class NimsLoopWorker(NimsWorker):
    """Spawned worker process of a For-each run (child start-up skips the launching script)."""


def _init_worker(project_modules: str | None = None):
    from nims.framework.core import user_modules
    from nims.framework.core.registry import load_plugins
    load_plugins()
    user_modules.load_project(project_modules)   # the open project's own modules, as in the app


def process_file(job: dict) -> dict:
    """Run the inner pipeline on one file (worker entry point; also usable in-process).

    job: {"inner": graph dict, "path": file, "index": 1-based run number, "name": display name,
          "file_index": 1-based file number (default: index), "sweep": {"node", "param", "value"} or None}
    """
    from nims.framework.core.registry import load_plugins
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
        if cur is None:
            raise ValueError("the frame has no 'Current file' block")
        cur.path = job["path"]
        sweep = job.get("sweep")
        if sweep:   # this run's value of the swept parameter
            node = next((n for n in g.iter_all() if n.id == sweep["node"]), None)
            if node is None:
                raise ValueError("the swept block is no longer in the frame")
            node.params = swept_params(node, sweep["param"], sweep["value"])
        log = out["log"]
        eng = Engine(log=log.append, cache=None, commit=True)
        ctx = _Ctx(eng, g, loop_vars=loop_vars(job["path"], job.get("file_index", job["index"]),
                                               sweep["value"] if sweep else None, sweeping=bool(sweep)))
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
    except Exception as e:  # never raise out of a worker: report the file as failed
        out["error"] = f"{type(e).__name__}: {e}"
        out["traceback"] = traceback.format_exc()
    finally:
        if ctx is not None:   # this file's results kept on disk go now (nothing holds them any more)
            ctx.memo.clear()
            ctx.sub.clear()
            for n in g.iter_all():
                if getattr(n, "disk_dir", None):
                    n.deleted()
    out["seconds"] = round(time.perf_counter() - t0, 3)
    return out


# memory -------------------------------------------------------------------------------------------------
def _signal_shape(path: str) -> tuple[int, int, float] | None:
    """(channels, samples, fs) of a recording from its reader's probe (None when the probe does not tell)."""
    from nims.framework.core.registry import find_reader
    spec = find_reader(path)
    if spec is None or spec.probe is None:
        return None
    try:
        info = spec.probe(path) or {}
    except Exception:
        return None
    summary, header = info.get("summary") or {}, info.get("header") or {}
    n_ch, n = summary.get("channels"), header.get("samples")
    if info.get("kind") != "signal" or not n_ch or not n:
        return None
    try:
        fs = float(str(summary.get("fs", "")).split()[0])
    except (ValueError, IndexError):
        fs = 1.0
    return int(n_ch), int(n), fs


def _stand_in(n_ch: int, n: int, fs: float, in_file: bool):
    """A signal of this shape that holds no samples (memory estimates only)."""
    from nims.framework.datatype import SignalData
    from nims.framework.datatype.lazy import FileArray
    data = FileArray("", None, (n_ch, n)) if in_file else np.broadcast_to(np.float32(0), (n_ch, n))
    return SignalData(data=data, fs=fs, channels=list(range(1, n_ch + 1)))


def job_memory(frame: ForEachNode, files: list[str] | None = None) -> int | None:
    """Bytes one file of the frame is expected to need (module docstring); None when it cannot be told."""
    from .engine import Engine
    from .model import GroupNode, ProcessorNode
    files = frame.resolved_files() if files is None else files
    shapes = [s for s in (_signal_shape(f) for f in files) if s is not None]
    if not shapes:
        return None
    n_ch, n, fs = max(shapes, key=lambda s: s[0] * s[1])
    size = n_ch * n * 4
    room = memory_guard.usable()
    in_file = room is not None and size > room / 2   # how the worker will hold it (lazy.settle)
    g = frame.inner
    out: dict[str, tuple[int, bool]] = {}           # block id -> (bytes of its output, still in the file)
    held = peak = 0
    for node in g.topo_order():
        links = [l for l in g.links.values() if l.dst == node.id and l.src in out]
        in_bytes = sum(out[l.src][0] for l in links)
        if isinstance(node, CurrentFileNode):
            out[node.id] = (size, in_file)
            held += 0 if in_file else size
            continue
        spec = node.spec if isinstance(node, ProcessorNode) else None
        if spec is None and not isinstance(node, GroupNode):   # RAM / Save / Loop output: the same value
            out[node.id] = (in_bytes, bool(links) and all(out[l.src][1] for l in links))
            continue
        need = 3 * in_bytes
        if spec is not None:
            try:
                inputs = {}
                for l in links:
                    b, lazy = out[l.src]
                    x = _stand_in(n_ch, max(1, b // max(1, n_ch * 4)), fs, lazy)
                    base = l.dst_port.rstrip("0123456789") if l.dst_port not in spec.fixed_inputs() else None
                    if base and base in spec.variadic():
                        inputs.setdefault(base, []).append(x)
                    else:
                        inputs[l.dst_port] = x
                for port in spec.optional_inputs():
                    inputs.setdefault(port, None)
                need = Engine._need(spec, node.params, inputs)
                if not spec.lazy:   # the engine reads what is still in the file first
                    need = max(need, sum(out[l.src][0] for l in links if out[l.src][1]))
            except Exception:
                pass
        peak = max(peak, held + need)
        added = in_bytes if need == 0 else min(in_bytes, need)
        lazy_out = need == 0 and bool(links) and all(out[l.src][1] for l in links) and spec is not None and spec.lazy
        out[node.id] = (in_bytes if need == 0 else added, lazy_out)
        held += 0 if need == 0 else added
    return max(peak, held)


def keeps_on_disk(frame: ForEachNode) -> bool:
    from .model import SinkNode
    return any(isinstance(n, SinkNode) and n.mode == SinkNode.RAM and n.disk for n in frame.inner.iter_all())


def files_at_once(frame: ForEachNode, n_jobs: int, workers: int | None = None) -> tuple[int, str]:
    """(files processed at the same time, why fewer than the cores — "" when not limited)."""
    want = max(1, min(int(workers or frame.n_workers), n_jobs))
    if want > 1 and keeps_on_disk(frame):
        return 1, "one file at a time: a RAM block in the frame keeps its result on disk"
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
    if not frame.resolved_files():
        problems.append("no files: choose a folder (pattern) or files in the frame header")
    if frame.current_node() is None:
        problems.append("the frame has no 'Current file' block")
    names = [o.name for o in frame.output_nodes()]
    if len(set(names)) != len(names):
        problems.append("two Loop outputs have the same name")
    if frame.sweep:
        if frame.sweep_target() is None:
            problems.append("the parameter sweep's block is no longer in the frame: set the sweep again (Sweep…)")
        elif not frame.sweep_values():
            problems.append("the parameter sweep has no values: add some (Sweep…)")
    for n in frame.inner.iter_all():
        if isinstance(n, ForEachNode):
            problems.append("For-each frames cannot be nested")
        elif isinstance(n, ProcessorNode) and n.spec is None:
            problems.append(f"'{n.title}': unknown block '{n.processor}' (plugin not loaded?)")
        elif isinstance(n, SinkNode) and n.mode == SinkNode.SAVE and inside_loop(n) is frame:
            if not n.path:
                problems.append(f"Save block '{n.title}' has no file name: double-click it and choose one")
            elif not has_placeholder(n.path):
                problems.append(f"Save block '{n.title}' would write '{os.path.basename(n.path)}' again for every "
                                "file: double-click it and choose how each recording's file is named")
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
    file_names = display_names(files)
    inner = frame.inner.to_dict()
    column = frame.sweep_column()
    values = frame.sweep_values() if frame.sweep else [None]
    runs = [(i, v) for i in range(len(files)) for v in values]          # files × values
    names = [file_names[i] + (f" · {column} = {format_value(v)}" if column else "") for i, v in runs]
    cache_ws = disk_cache._ws_path() if keeps_on_disk(frame) else None
    jobs = [{"inner": inner, "path": files[i], "index": k + 1, "file_index": i + 1, "name": names[k],
             "sweep": {"node": frame.sweep["node"], "param": frame.sweep["param"], "value": v} if column else None,
             "cache_ws": cache_ws, "parent_pid": os.getpid()}
            for k, (i, v) in enumerate(runs)]
    n = len(jobs)
    n_workers, why = files_at_once(frame, n, workers)
    if why:
        log(f"For each file: {why}")
    status = []
    for k, (i, v) in enumerate(runs):
        row = {"file": file_names[i], "status": "waiting", "error": "", "seconds": float("nan"), "saved": "",
               "path": files[i]}
        if column:
            row[column] = v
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

    log(f"For each file: {frame.runs_text(len(files)) if column else f'{n} file(s)'} on {n_workers} core(s)")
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
            install_prep_hook()
            executor = cf.ProcessPoolExecutor(max_workers=n_workers, mp_context=spawn_context(NimsLoopWorker),
                                              initializer=_init_worker, initargs=(user_modules.project_dir(),))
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
        ok = [(file_names[runs[k][0]], runs[k][1], results[k]["tables"][o.name]) for k in order
              if results[k]["status"] == "done" and o.name in results[k]["tables"]]
        outputs[o.name] = stack_tables([t for _, _, t in ok], [nm for nm, _, _ in ok], o.name, column,
                                       [v for _, v, _ in ok])
    outputs[STATUS_PORT] = status_table(status, column)
    progress()
    n_err = sum(1 for s in status if s["status"] == "error")
    if not cancelled:
        log(f"For each file: {n - n_err} {'run' if column else 'file'}(s) done, {n_err} failed")
    return {"outputs": outputs, "status": status, "cancelled": cancelled, "results": results}


__all__ = ["check_frame", "process_file", "run_loop"]
