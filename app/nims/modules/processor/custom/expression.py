"""Block: Expression — a formula applied to every channel of a signal, e.g. "x * 2", "abs(x)", "x - mean(x)".

Written in the block's window (double-click): a formula field with buttons for the functions, a channel
picker and a live preview. Names in the formula:

    x        the input signal (every channel at once)
    y        the optional second signal (input "y"): same channels × samples as x, e.g. "x - y"
    ch3      channel 3 of x (same for every output channel), e.g. "x - ch1"; {CA1} = channel named CA1
    t, fs    time of each sample (s) and the sampling rate (Hz), e.g. "x * sin(2 * pi * 10 * t)"
    pi

Operators + - * / ** (power), brackets, comparisons (x > 0 gives 1 or 0). Functions:

    abs sqrt log log10 exp sin cos sign round      value by value
    mean median std var min max sum rms            one value per channel (over time): "x - mean(x)"
    min(a, b) max(a, b)                            the smaller / larger of two values, sample by sample
    clip(a, low, high)                             limit the values
    chmean chmedian                                across channels, sample by sample (bad channels of x
                                                   are left out): common average "x - chmean(x)"

The formula is parsed into a syntax tree and only the names, operators and functions above are
allowed (no attribute access, no other Python), so it is safe to evaluate. The output has the channels
and channel ids of x; values are float. Channels that are bad in x or y stay bad; if the formula reads a
bad channel by name (ch3), every output channel is marked bad. Bad time intervals of x and y are kept.
"""
from __future__ import annotations

import ast
import re
from dataclasses import dataclass, field

import numpy as np

from nims.api import signal_bytes
from nims.api import SignalData, merge_intervals, param, processor, to_dict, warn
from nims.modlib.internal.channels.channel_expr import Lookup, id_range_text

BLOCK_NAME = "Expression"

ELEMENTWISE = {"abs": np.abs, "sqrt": np.sqrt, "log": np.log, "log10": np.log10, "exp": np.exp, "sin": np.sin,
               "cos": np.cos, "sign": np.sign, "round": np.round}
OVER_TIME = {"mean": np.mean, "median": np.median, "std": np.std, "var": np.var, "min": np.min, "max": np.max,
             "sum": np.sum, "rms": lambda v, **kw: np.sqrt(np.mean(np.square(v), **kw))}
ACROSS = {"chmean": np.mean, "chmedian": np.median}
PAIRWISE = {"min": np.minimum, "max": np.maximum}
FUNCTIONS = sorted(set(ELEMENTWISE) | set(OVER_TIME) | set(ACROSS) | {"clip"})
NAMES = ("x", "y", "t", "fs", "pi")
_OPS = {ast.Add: np.add, ast.Sub: np.subtract, ast.Mult: np.multiply, ast.Div: np.divide, ast.Pow: np.power}
_CMP = {ast.Gt: np.greater, ast.GtE: np.greater_equal, ast.Lt: np.less, ast.LtE: np.less_equal}
_CH = re.compile(r"^ch(\d+)$", re.IGNORECASE)
_BRACE = re.compile(r"\{([^{}]*)\}")

# what the window's buttons and examples show: (text inserted, tooltip)
FUNCTION_HELP = {
    "abs": "absolute value (rectify)", "sqrt": "square root", "log": "natural logarithm", "log10": "base-10 logarithm",
    "exp": "e to the power", "sin": "sine", "cos": "cosine", "sign": "-1, 0 or 1", "round": "round to whole numbers",
    "mean": "mean of each channel (over time)", "median": "median of each channel",
    "std": "standard deviation of each channel",
    "var": "variance of each channel", "min": "minimum of each channel — or min(a, b): the smaller value",
    "max": "maximum of each channel — or max(a, b): the larger value", "sum": "sum of each channel",
    "rms": "root mean square of each channel", "chmean": "mean across channels at each sample (common average)",
    "chmedian": "median across channels at each sample", "clip": "clip(a, low, high): limit the values",
}
EXAMPLES = [
    ("x * 2", "multiply by 2 (gain)"),
    ("abs(x)", "absolute value (rectify)"),
    ("x - mean(x)", "remove each channel's offset"),
    ("x - chmean(x)", "common average reference"),
    ("x - ch1", "subtract channel 1 from every channel"),
    ("x - y", "difference of two signals (connect y)"),
    ("(x - mean(x)) / std(x)", "z-score each channel"),
    ("x ** 2", "power (square)"),
    ("clip(x, -100, 100)", "limit to ±100"),
]


@dataclass
class Formula:
    text: str
    tree: ast.AST
    refs: list = field(default_factory=list)   # channel references (id text or name), placeholder __r<i>
    uses: set = field(default_factory=set)     # names used: "x", "y", "t", "fs"
    n_brace: int = 0                           # refs written {name} (the first placeholders)


@dataclass
class ExpressionParams:
    formula: str = param("x", label="Formula", hidden=True, recording=False,
                         help='e.g. "x * 2", "abs(x)", "x - mean(x)", "x - y", "x - ch1"')
    unit: str = param("", label="Result unit", hidden=True, recording=False,
                      help="The unit of the result (empty: the same as x), e.g. µV² for x ** 2, a.u. for a ratio")


def describe(p: ExpressionParams) -> list[tuple[str, str]]:
    text = " ".join(str(p.formula or "").split())
    return [("out =", text if len(text) <= 34 else text[:33] + "…")]


# parsing ----------------------------------------------------------------------------------------
def parse(text: str) -> Formula:
    """Parse and check a formula. Raises ValueError with a readable message."""
    src = str(text or "").strip()
    if not src:
        raise ValueError("The formula is empty. Example: x * 2")
    refs: list = []

    def sub_brace(m):
        refs.append(m.group(1).strip())
        return f"__r{len(refs) - 1}"
    code = _BRACE.sub(sub_brace, src)
    try:
        tree = ast.parse(code, mode="eval")
    except SyntaxError:
        raise ValueError(f'Cannot read "{src}". Check the brackets and operators, e.g. "x - mean(x)".') from None
    f = Formula(text=src, tree=tree.body, refs=refs, n_brace=len(refs))
    _check(tree.body, f)
    return f


def _check(node, f: Formula):
    if isinstance(node, ast.BinOp):
        if type(node.op) not in _OPS:
            raise ValueError("Only + - * / ** are allowed as operators.")
        _check(node.left, f)
        _check(node.right, f)
    elif isinstance(node, ast.UnaryOp):
        if not isinstance(node.op, (ast.USub, ast.UAdd)):
            raise ValueError("Only + - * / ** are allowed as operators.")
        _check(node.operand, f)
    elif isinstance(node, ast.Compare):
        if len(node.ops) != 1 or type(node.ops[0]) not in _CMP:
            raise ValueError("Comparisons: use one of > >= < <= (e.g. x > 0).")
        _check(node.left, f)
        _check(node.comparators[0], f)
    elif isinstance(node, ast.Constant):
        if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
            raise ValueError(f"Unexpected {node.value!r}: only numbers are allowed.")
    elif isinstance(node, ast.Name):
        name = node.id
        if name.startswith("__r") and name[3:].isdigit() and int(name[3:]) < f.n_brace:
            return
        m = _CH.match(name)
        if m:
            f.refs.append(m.group(1))
            node.id = f"__r{len(f.refs) - 1}"
            return
        if name not in NAMES:
            hint = f" Did you mean {name}(…)?" if name in FUNCTIONS else ""
            raise ValueError(f'Unknown name "{name}". Use x, y, ch<number>, t, fs, pi.{hint}')
        f.uses.add(name)
    elif isinstance(node, ast.Call):
        fname = node.func.id if isinstance(node.func, ast.Name) else ""
        if fname not in FUNCTIONS:
            raise ValueError(f"Unknown function. Use: {', '.join(FUNCTIONS)}.")
        if node.keywords or any(isinstance(a, ast.Starred) for a in node.args):
            raise ValueError(f"{fname}(): write the arguments separated by commas, e.g. {fname}(x).")
        n = len(node.args)
        wanted = (3,) if fname == "clip" else (1, 2) if fname in PAIRWISE else (1,)
        if n not in wanted:
            raise ValueError(f"{fname}() takes {' or '.join(map(str, wanted))} argument(s).")
        for a in node.args:
            _check(a, f)
    elif isinstance(node, (ast.Attribute, ast.Subscript)):
        raise ValueError("Dots and square brackets (x.something, x[0]) are not allowed. Pick a channel with ch1, "
                         "or use the Python block for code.")
    else:
        raise ValueError("Only x, y, channels (ch1), numbers, + - * / **, brackets and the listed functions "
                         "are allowed.")


# evaluation -------------------------------------------------------------------------------------
def evaluate(f: Formula, x: SignalData, y: SignalData | None = None) -> np.ndarray:
    """Values of the formula, shape of x.data (float64). Raises ValueError."""
    if "y" in f.uses:
        if y is None:
            raise ValueError("The formula uses y: connect a second signal to the y input.")
        check_same_shape(x, y)
    names = [str(x.channel_names[i]) if i < len(x.channel_names) else "" for i in range(x.n_channels)]
    lookup = Lookup(list(x.channels), names)
    good = np.array([c not in set(x.bad_channels) for c in x.channels], bool)
    xd = np.asarray(x.data, dtype=np.float64)
    env = {"x": xd, "y": None if y is None else np.asarray(y.data, dtype=np.float64),
           "t": x.time() if hasattr(x, "time") else np.arange(x.n_samples) / x.fs, "fs": float(x.fs), "pi": np.pi}

    def row(ref):
        r = lookup.find(ref)
        if r is None:
            raise ValueError(f"Unknown channel {ref!r}. Channels: {id_range_text(list(x.channels))}")
        return xd[r]

    def ev(node):
        if isinstance(node, ast.BinOp):
            return _OPS[type(node.op)](ev(node.left), ev(node.right))
        if isinstance(node, ast.UnaryOp):
            v = ev(node.operand)
            return -v if isinstance(node.op, ast.USub) else v
        if isinstance(node, ast.Compare):
            return _CMP[type(node.ops[0])](ev(node.left), ev(node.comparators[0])).astype(np.float64)
        if isinstance(node, ast.Constant):
            return float(node.value)
        if isinstance(node, ast.Name):
            if node.id.startswith("__r"):
                return row(f.refs[int(node.id[3:])])
            return env[node.id]
        fname = node.func.id
        args = [np.asarray(ev(a), dtype=np.float64) for a in node.args]
        if fname == "clip":
            return np.clip(*args)
        if fname in PAIRWISE and len(args) == 2:
            return PAIRWISE[fname](*args)
        v = args[0]
        if fname in ELEMENTWISE:
            return ELEMENTWISE[fname](v)
        if v.ndim == 0:
            return v
        if fname in OVER_TIME:
            return OVER_TIME[fname](v, axis=-1, keepdims=True)
        if v.ndim == 2 and v.shape[0] == len(good) and good.any():
            v = v[good]  # leave bad channels out of the across-channel average
        return ACROSS[fname](v, axis=0, keepdims=True) if v.ndim == 2 else v

    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        out = np.asarray(ev(f.tree), dtype=np.float64)
    try:
        return np.broadcast_to(out, xd.shape).copy()
    except ValueError:
        raise ValueError(f"The result has shape {out.shape}, not {xd.shape[0]} channels × {xd.shape[1]} "
                         f"samples.") from None


def check_same_shape(x: SignalData, y: SignalData):
    if y.data.shape != x.data.shape:
        raise ValueError(f"x and y must have the same size: x has {x.n_channels} channels × {x.n_samples} samples, "
                         f"y has {y.n_channels} channels × {y.n_samples} samples. Use a Channel editor / Time editor "
                         f"to make them match.")


def bad_refs(f: Formula, x: SignalData) -> list:
    names = [str(x.channel_names[i]) if i < len(x.channel_names) else "" for i in range(x.n_channels)]
    lookup = Lookup(list(x.channels), names)
    bad = set(x.bad_channels)
    rows = [lookup.find(r) for r in f.refs]
    return [x.channels[r] for r in rows if r is not None and x.channels[r] in bad]


def memory(p: ExpressionParams, inputs) -> int:
    """Bytes needed: float64 copies of the inputs and one temporary array per operation of the formula."""
    size = signal_bytes(inputs.get("x")) + signal_bytes(inputs.get("y"))
    ops = len(re.findall(r"[-+*/%<>=!&|^]+|\w+\s*\(", p.formula or ""))
    return int(size * (6 + 1.0 * ops))


@processor(BLOCK_NAME, inputs={"x": SignalData, "y?": SignalData}, outputs={"out": SignalData},
           params=ExpressionParams, window=BLOCK_NAME, describe=describe, memory=memory)
def expression(p: ExpressionParams, **inputs) -> SignalData:
    """Apply a formula to every channel: "x * 2", "abs(x)", "x - mean(x)", "x - chmean(x)", "x - y" (two
    signals). Open the block (Edit…) to write it with buttons and a preview."""
    x, y = inputs["x"], inputs.get("y")
    try:
        f = parse(p.formula)
        values = evaluate(f, x, y)
    except ValueError as e:
        raise ValueError(f"{BLOCK_NAME}: {e}") from None
    if y is not None and "y" in f.uses and y.fs != x.fs:
        warn(f"{BLOCK_NAME}: x and y have different sampling rates ({x.fs:g} / {y.fs:g} Hz); x's is kept")
    bad = list(x.bad_channels)
    intervals = [list(iv) for iv in x.bad_intervals]
    if y is not None and "y" in f.uses:
        y_bad_rows = {i for i, c in enumerate(y.channels) if c in set(y.bad_channels)}
        bad += [x.channels[i] for i in sorted(y_bad_rows) if x.channels[i] not in bad]
        shift = float(x.t0) - float(y.t0)          # y is used sample by sample from its own start
        if abs(shift) > 0.5 / float(x.fs):
            warn(f"{BLOCK_NAME}: x and y start at different times ({x.t0:g} / {y.t0:g} s) — y is used sample by "
                 f"sample from its start" + ("; its bad intervals are moved to x's time" if y.bad_intervals else ""))
        intervals = merge_intervals(intervals + [[a + shift, b + shift] for a, b in y.bad_intervals])
    read_bad = bad_refs(f, x)
    if read_bad:
        warn(f"{BLOCK_NAME}: the formula reads bad channel(s) {read_bad}: every output channel is marked bad")
        bad = list(x.channels)
    if not np.all(np.isfinite(values)):
        warn(f"{BLOCK_NAME}: the result has invalid values (e.g. log or sqrt of a negative number, division by 0)")
    dtype = x.data.dtype if x.data.dtype.kind == "f" else np.dtype(np.float32)
    units = dict(unit=p.unit.strip(), channel_units={}) if p.unit.strip() else {}
    return x.derive(values.astype(dtype, copy=False), {"op": BLOCK_NAME, **to_dict(p)},
                    bad_channels=bad, bad_intervals=intervals, **units)
