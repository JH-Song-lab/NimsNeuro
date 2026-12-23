"""Block: Python — your own Python code as a block (for advanced users).

Written in the block's code window (double-click the block). The code is the body of a function:

    x          the first input (in1), or None
    inputs     every connected input, in port order (in1, in2, …): any data (signal, table, epochs, …)
    np, pd     numpy, pandas;   signal, stats   scipy.signal, scipy.stats
    SignalData, TableData, EpochedData, EventData, warn(text)
    progress(done, total)   how far the code is, shown on the block (and stops there when Stop is pressed)

and must `return` the result:

    a data object                   e.g. x.derive(new_data, {"op": "my step"}) or TableData(...)
    a numpy array                   → a signal like x (same fs / start time; same channels when the
                                      channel count matches, else channels 1..n)
    a DataFrame, dict or list       → a table: {"channel": [...], "rms": [...]} (columns),
      of dicts, or one number         {"mean": 3.2} (one row), [{"a": 1}, {"a": 2}] (rows)

Errors are reported with the line number in your code. The code runs inside NimsNeuro with full Python
(it can import modules and read / write files), like a script you run yourself. So it runs only code approved on
this PC (nims/framework/core/code_approval.py): code written in its window, the app's own (the default and the
examples), or code the user read and approved — code in someone else's workspace waits read-only in the window
until then, and the blocks below it stop.

The `returns` parameter (set by the window from the last result, view-only) gives the output port its
type, so the matching views and blocks are offered.
"""
from __future__ import annotations

import ast
import builtins
import traceback
from dataclasses import dataclass

import numpy as np
import pandas as pd

from nims.api import (DATA_TYPES, DataObject, EpochedData, EventData, SignalData, TableData, param, processor,
                      progress, register_builtin_code, warn)

BLOCK_NAME = "Python"
FILENAME = "<Python block>"
DEFAULT_CODE = """# x = first input, inputs = every input (in1, in2, ...)
# np = numpy, pd = pandas, signal / stats = scipy.signal / scipy.stats
# Return a data object, a numpy array (-> signal like x) or a dict / list (-> table).

return x
"""
EXAMPLES = [
    ("Multiply by 2", "# array -> signal with x's channels and fs\nreturn x.data * 2\n"),
    ("RMS per channel (table)", "rms = np.sqrt(np.mean(x.data.astype(float) ** 2, axis=1))\n"
                                "return {\"channel\": x.channels, \"rms\": rms}\n"),
    ("Alpha band power (table)", "f, pxx = signal.welch(x.data, fs=x.fs, nperseg=int(x.fs))\n"
                                 "band = (f >= 8) & (f <= 12)\n"
                                 "return {\"channel\": x.channels, \"alpha power\": pxx[:, band].mean(axis=1)}\n"),
    ("Band-pass with scipy", "b, a = signal.butter(4, [300, 3000], btype=\"band\", fs=x.fs)\n"
                             "return signal.filtfilt(b, a, x.data, axis=1)\n"),
    ("Average of all inputs", "# connect signals of the same size to in1, in2, ...\n"
                              "return np.mean([s.data for s in inputs], axis=0)\n"),
    ("Table: keep rows", "df = x.df\nreturn df[df[\"p\"] < 0.05]\n"),
]
register_builtin_code(DEFAULT_CODE, *(code for _, code in EXAMPLES))   # the app's own code: runs without approval
RETURN_TYPES = {"Data": DataObject, **{cls.label: cls for cls in DATA_TYPES.values()}}


@dataclass
class PythonParams:
    code: str = param(DEFAULT_CODE, label="Code", hidden=True, recording=False)
    returns: str = param("Data", label="Output type", hidden=True, view=True, recording=False,
                         help="Type of the last result (set by the code window): decides the output port type")


def describe(p: PythonParams) -> list[tuple[str, str]]:
    lines = [s.strip() for s in str(p.code or "").splitlines()]
    code = [s for s in lines if s and not s.startswith("#")]
    first = next((s for s in code if not s.startswith("return")), code[0] if code else "(empty)")
    return [("code", first if len(first) <= 30 else first[:29] + "…"), ("lines", str(len(code)))]


def _outputs(p: PythonParams) -> dict:
    return {"out": RETURN_TYPES.get(p.returns, DataObject)}


def _where(code: str, line: int | None) -> str:
    lines = str(code or "").splitlines()
    if line is None or not 1 <= line <= len(lines):
        return ""
    return f"\n    {line} | {lines[line - 1].strip()}"


def compile_code(code: str):
    """The user's code as a function f(inputs, x). Raises ValueError (with the line number)."""
    try:
        tree = ast.parse(code or "", filename=FILENAME)
    except SyntaxError as e:
        raise ValueError(f"{BLOCK_NAME} block, line {e.lineno}: syntax error: {e.msg}"
                         f"{_where(code, e.lineno)}") from None
    fn = ast.FunctionDef(name="__nims_block__", args=ast.arguments(
        posonlyargs=[], args=[ast.arg("inputs"), ast.arg("x")], kwonlyargs=[], kw_defaults=[], defaults=[]),
        body=tree.body or [ast.Pass()], decorator_list=[], returns=None, type_params=[])
    module = ast.Module(body=[fn], type_ignores=[])
    ast.fix_missing_locations(module)  # the user's statements keep their own line numbers
    try:
        compiled = compile(module, FILENAME, "exec")
    except SyntaxError as e:
        raise ValueError(f"{BLOCK_NAME} block, line {e.lineno}: {e.msg}{_where(code, e.lineno)}") from None
    import scipy.signal
    import scipy.stats
    env = {"__builtins__": builtins, "__name__": "nims_python_block", "np": np, "pd": pd,
           "signal": scipy.signal, "stats": scipy.stats, "SignalData": SignalData, "TableData": TableData,
           "EpochedData": EpochedData, "EventData": EventData, "warn": warn, "progress": progress}
    exec(compiled, env)
    return env["__nims_block__"]


def run_code(code: str, inputs: list):
    """Run the user's code; returns its raw return value. Raises ValueError with the line number."""
    fn = compile_code(code)
    x = inputs[0] if inputs else None
    try:
        return fn(list(inputs), x)
    except Exception as e:
        frames = [f for f in traceback.extract_tb(e.__traceback__) if f.filename == FILENAME]
        line = frames[-1].lineno if frames else None
        at = f", line {line}" if line else ""
        raise ValueError(f"{BLOCK_NAME} block{at}: {type(e).__name__}: {e}{_where(code, line)}") from None


def to_data(value, x) -> DataObject:
    """Wrap a return value as a data object (see module docstring)."""
    pre = f"{BLOCK_NAME} block: "
    if isinstance(value, DataObject):
        return value
    table = _to_table(value, pre)
    if table is not None:
        table.source = dict(getattr(x, "source", {}) or {})
        table.history = list(getattr(x, "history", []) or []) + [{"op": BLOCK_NAME}]
        return table
    if isinstance(value, (np.ndarray, list, tuple)):
        return _array_to_signal(np.asarray(value), x, pre)
    raise ValueError(pre + f"cannot use a returned {type(value).__name__}. Return a data object, a numpy array, "
                           f"a DataFrame, a dict or a list of dicts.")


def _to_table(value, pre: str) -> TableData | None:
    if value is None:
        raise ValueError(pre + "the code returned nothing. End it with `return …` (e.g. `return x`).")
    if isinstance(value, pd.Series):
        value = value.to_frame()
    if isinstance(value, pd.DataFrame):
        return TableData(df=value)
    if isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(value, bool):
        return TableData.from_records([{"value": float(value)}])
    if isinstance(value, dict):
        try:
            if all(np.ndim(v) == 0 for v in value.values()):
                return TableData.from_records([value])
            return TableData(df=pd.DataFrame({str(k): list(np.ravel(v)) if np.ndim(v) else v
                                              for k, v in value.items()}))
        except ValueError as e:
            raise ValueError(pre + f"cannot make a table from the returned dict ({e}). "
                                   f"Columns must have the same length.") from None
    if isinstance(value, list) and value and all(isinstance(r, dict) for r in value):
        return TableData.from_records(value)
    return None


def _array_to_signal(arr: np.ndarray, x, pre: str) -> DataObject:
    if arr.dtype.kind not in "biuf":
        raise ValueError(pre + f"the returned array holds {arr.dtype} values, not numbers.")
    step = {"op": BLOCK_NAME}
    if isinstance(x, EpochedData) and arr.shape == x.data.shape:
        return x.derive(arr, step)
    if not isinstance(x, SignalData):
        raise ValueError(pre + "a returned array becomes a signal like the first input, but the first input is "
                               f"{'missing' if x is None else type(x).__name__}. Return SignalData(data=..., fs=...) "
                               "or a dict (table) instead.")
    if arr.ndim == 1:
        arr = arr[None, :]
    if arr.ndim != 2:
        raise ValueError(pre + f"a returned array must be channels × samples (2-D), got shape {arr.shape}.")
    if arr.shape[0] == x.n_channels:
        return x.derive(arr, step)
    events, lost = x.events.without_channels()  # which new channel came from which is unknown
    lost_text = f"; {lost} event(s) of single channels were left out" if lost else ""
    warn(f"{BLOCK_NAME} block: {arr.shape[0]} channels returned (input has {x.n_channels}): "
         f"numbered 1..{arr.shape[0]}{lost_text}")
    # positions and per-channel units belonged to the input's channels; with mixed units the new ones are unknown
    return x.derive(arr, step, channels=list(range(1, arr.shape[0] + 1)), channel_names=[], bad_channels=[],
                    events=events, electrodes={}, channel_units={},
                    unit=x.unit if not x.channel_units else "a.u.")


@processor(BLOCK_NAME, inputs={"in*": DataObject}, outputs={"out": DataObject}, params=PythonParams,
           window="Python block", describe=describe, outputs_fn=_outputs,
           needs_approval="code")   # runs only code approved on this PC (framework/core/code_approval.py)
def python_block(p: PythonParams, **inputs) -> DataObject:
    """Your own Python code (for advanced users): inputs as `x` / `inputs`, return a data object, an array
    (→ signal) or a dict (→ table). Open the block (Edit…) to write the code."""
    values = list(inputs.get("in") or [])
    x = values[0] if values else None
    out = to_data(run_code(p.code, values), x)
    want = RETURN_TYPES.get(p.returns, DataObject)
    if not isinstance(out, want):
        warn(f"{BLOCK_NAME} block: the result is {out.label}, the output port says {p.returns} "
             f"(open the code window to update it)")
    return out

