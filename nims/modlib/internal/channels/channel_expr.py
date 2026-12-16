"""Channel lists with virtual channels, as typed in the Channel editor.

One output = items separated by "," (commas inside brackets do not split):

    "1-8"              channels 1..8 (also "8-1" reversed, "1:8")
    "20, 18, 19"       these channels in this order
    "all"              every channel (input order)
    "A-001"            a non-numeric channel id, or a channel name
    "ch1 - ch2"        virtual channel: an expression (written order is kept)
    "Diff = ch3 - ch4" virtual channel with a name
    "Ref = 3"          channel 3, renamed "Ref" in this output
    "mean(ch1:ch8)"    per-sample mean of channels 1..8 (also sum, median, min, max)
    "ch5 - mean(ch1:ch8)", "(ch1 + ch2) / 2", "abs(ch3)", "2 * {Ref}"

In an expression, a channel is "ch<id>" or "{id or name}" ("{A-001}", "{CA1}"); "chA:chB" (or
"chA:B") is a range, allowed as a function argument. Operators: + - * / and brackets.
Note "1-2" is the channel RANGE 1..2; the difference of channels 1 and 2 is "ch1-ch2".

    items = parse_items(text)            # raises ValueError with a readable message
    resolve(items, ids, names) -> rows   # see Item; evaluate(item, data, lookup) -> 1D array
"""
from __future__ import annotations

import ast
import re
from dataclasses import dataclass, field

import numpy as np

from nims.api import parse_id_list

FUNCS = {"mean": np.mean, "sum": np.sum, "median": np.median, "min": np.min, "max": np.max}
ELEMENTWISE = {"abs": np.abs}
_OPS = {ast.Add: np.add, ast.Sub: np.subtract, ast.Mult: np.multiply, ast.Div: np.divide}

_NAMED = re.compile(r"^\s*([^,;=(){}]+?)\s*=(?!=)\s*(.+)$")
NAME_FORBIDDEN = ",;=(){}"  # characters a channel name cannot contain (they separate items)
_RANGE_REF = re.compile(r"\bch(\d+)\s*:\s*(?:ch)?(\d+)\b", re.IGNORECASE)
_REF = re.compile(r"\bch(\d+)\b", re.IGNORECASE)
_BRACE = re.compile(r"\{([^{}]*)\}")
_EXPR_HINT = re.compile(r"[()+*/{}]|\bch\d|\b(?:" + "|".join(list(FUNCS) + list(ELEMENTWISE)) + r")\b",
                        re.IGNORECASE)


def split_top(text: str, sep: str) -> list[str]:
    """Split on `sep` outside (), [], {} — "mean(ch1, ch2), 3" -> ["mean(ch1, ch2)", "3"]."""
    out, depth, cur = [], 0, []
    for c in str(text or ""):
        if c in "([{":
            depth += 1
        elif c in ")]}":
            depth = max(0, depth - 1)
        if c == sep and depth == 0:
            out.append("".join(cur))
            cur = []
        else:
            cur.append(c)
    out.append("".join(cur))
    return [s.strip() for s in out]


@dataclass
class Item:
    """One parsed item: real channels (`ids`, or every channel when ids is None) or one virtual channel."""
    text: str
    ids: list | None = None          # real channel ids (None = all)
    expr: ast.AST | None = None      # virtual channel expression (placeholders __r<i>)
    refs: list = field(default_factory=list)    # placeholder -> reference text ("3" or "{CA1}" content)
    ranges: list = field(default_factory=list)  # placeholder -> (a, b) id range
    name: str = ""
    source: str = ""                 # the text after an optional "Name=" prefix

    @property
    def virtual(self) -> bool:
        return self.expr is not None


def parse_items(text: str, where: str = "") -> list[Item]:
    items = []
    for piece in split_top(text, ","):
        if piece:
            items.append(parse_item(piece, where))
    return items


def parse_item(text: str, where: str = "") -> Item:
    t = text.strip()
    pre = f"{where}: " if where else ""
    named = _NAMED.match(t)
    name = ""
    if named:
        name, t = named.group(1).strip(), named.group(2).strip()
    if not _EXPR_HINT.search(t):
        try:
            ids = parse_id_list(t)
        except ValueError:
            if re.fullmatch(r"[\w.:\-]+", t) and re.search(r"[A-Za-z_]", t):  # text channel id / name
                ids = [t]
            else:
                raise ValueError(f'{pre}cannot read "{text.strip()}". Use channel ids like "1-8" or '
                                 f'"20,18,19", or an expression like "ch1-ch2".') from None
        if name and (ids is None or len(ids) != 1):
            raise ValueError(f'{pre}"{text.strip()}": a name can only be given to one channel, e.g. "Ref=3".')
        return Item(text=text.strip(), ids=ids, name=name, source=t)
    item = Item(text=text.strip(), name=name, source=t)

    def sub_brace(m):
        item.refs.append(m.group(1).strip())
        return f"__r{len(item.refs) - 1}"

    def sub_range(m):
        item.ranges.append((int(m.group(1)), int(m.group(2))))
        return f"__g{len(item.ranges) - 1}"

    def sub_ref(m):
        item.refs.append(m.group(1))
        return f"__r{len(item.refs) - 1}"

    code = _BRACE.sub(sub_brace, t)
    code = _RANGE_REF.sub(sub_range, code)
    code = _REF.sub(sub_ref, code)
    try:
        tree = ast.parse(code, mode="eval")
    except SyntaxError:
        raise ValueError(f'{pre}cannot read the expression "{t}". Example: "ch1 - ch2" or "mean(ch1:ch8)".') from None
    _check(tree.body, t, pre, top=True)
    if not item.refs and not item.ranges:
        raise ValueError(f'{pre}"{t}" uses no channel. Channels are written ch<id> or {{name}}, '
                         f'e.g. "mean(ch1:ch8)" ("1-8" alone is the channel range 1..8).')
    item.expr = tree.body
    return item


def _check(node, text, pre, top=False, in_func=False):
    bad = f'{pre}"{text}": '
    if isinstance(node, ast.BinOp):
        if type(node.op) not in _OPS:
            raise ValueError(bad + "only + - * / are allowed.")
        _check(node.left, text, pre)
        _check(node.right, text, pre)
    elif isinstance(node, ast.UnaryOp):
        if not isinstance(node.op, (ast.USub, ast.UAdd)):
            raise ValueError(bad + "only + - * / are allowed.")
        _check(node.operand, text, pre)
    elif isinstance(node, ast.Constant):
        if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
            raise ValueError(bad + f"unexpected {node.value!r}.")
        if top:
            raise ValueError(bad + "a constant is not a channel; use e.g. \"ch1 * 2\".")
    elif isinstance(node, ast.Name):
        if node.id.startswith("__g"):
            if not in_func:
                raise ValueError(bad + "a range like ch1:ch8 must be inside a function, e.g. mean(ch1:ch8).")
        elif not node.id.startswith("__r"):
            raise ValueError(bad + f'unknown name "{node.id}". Channels are written ch<id> or {{name}}.')
    elif isinstance(node, ast.Call):
        fname = node.func.id.lower() if isinstance(node.func, ast.Name) else ""
        if fname not in FUNCS and fname not in ELEMENTWISE:
            raise ValueError(bad + f"unknown function. Use {', '.join(list(FUNCS) + list(ELEMENTWISE))}.")
        if node.keywords or not node.args:
            raise ValueError(bad + f"{fname}() needs channels, e.g. {fname}(ch1:ch8).")
        if fname in ELEMENTWISE and len(node.args) != 1:
            raise ValueError(bad + f"{fname}() takes one argument.")
        for a in node.args:
            _check(a, text, pre, in_func=fname in FUNCS)
    else:
        raise ValueError(bad + "only channels, numbers, + - * /, brackets and functions are allowed.")


class Lookup:
    """Finds data rows by channel id (int or text) or channel name."""

    def __init__(self, ids: list, names: list):
        self.ids = list(ids)
        self.index = {c: i for i, c in enumerate(self.ids)}
        self.by_text = {str(c): i for i, c in enumerate(self.ids)}
        self.by_name = {}
        for i, n in enumerate(names or []):
            if n and str(n) not in self.by_name:
                self.by_name[str(n)] = i

    def find(self, ref) -> int | None:
        if ref in self.index:
            return self.index[ref]
        key = str(ref).strip()
        if key in self.by_text:
            return self.by_text[key]
        return self.by_name.get(key)

    def row(self, ref, where: str = "") -> int:
        r = self.find(ref)
        if r is not None:
            return r
        raise ValueError(f"{where}unknown channel {ref!r}. Available: {id_range_text(self.ids)}")

    def range_rows(self, a: int, b: int, where: str = "") -> list[int]:
        step = 1 if a <= b else -1
        return [self.row(c, where) for c in range(a, b + step, step)]


def item_rows(item: Item, lookup: Lookup, where: str = "") -> list[int]:
    """Real item: its data rows. Virtual item: every row it reads (for bad-channel propagation)."""
    pre = f"{where}: " if where else ""
    if not item.virtual:
        if item.ids is None:
            return list(range(len(lookup.ids)))
        missing = [c for c in item.ids if lookup.find(c) is None]
        if missing:
            raise ValueError(f"{pre}unknown channel ids {missing}. Available: {id_range_text(lookup.ids)}")
        return [lookup.find(c) for c in item.ids]
    rows = [lookup.row(r, pre) for r in item.refs]
    for a, b in item.ranges:
        rows += lookup.range_rows(a, b, pre)
    return list(dict.fromkeys(rows))


def evaluate(item: Item, data: np.ndarray, lookup: Lookup, where: str = "") -> np.ndarray:
    """Values of a virtual channel (1D, float64)."""
    pre = f"{where}: " if where else ""

    def ev(node):
        if isinstance(node, ast.BinOp):
            return _OPS[type(node.op)](ev(node.left), ev(node.right))
        if isinstance(node, ast.UnaryOp):
            v = ev(node.operand)
            return -v if isinstance(node.op, ast.USub) else v
        if isinstance(node, ast.Constant):
            return float(node.value)
        if isinstance(node, ast.Name):
            if node.id.startswith("__r"):
                return data[lookup.row(item.refs[int(node.id[3:])], pre)].astype(np.float64)
            a, b = item.ranges[int(node.id[3:])]
            return data[lookup.range_rows(a, b, pre)].astype(np.float64)  # 2D, only inside FUNCS
        fname = node.func.id.lower()
        if fname in ELEMENTWISE:
            return ELEMENTWISE[fname](ev(node.args[0]))
        parts = []
        for a in node.args:
            v = np.asarray(ev(a), dtype=np.float64)
            parts.append(v if v.ndim == 2 else np.broadcast_to(v, data.shape[1:])[None, :])
        return FUNCS[fname](np.vstack(parts), axis=0)

    with np.errstate(divide="ignore", invalid="ignore"):
        out = ev(item.expr)
    return np.broadcast_to(np.asarray(out, dtype=np.float64), data.shape[1:]).copy()


def id_range_text(ids: list) -> str:
    if len(ids) > 12:
        return f"{ids[0]} … {ids[-1]} ({len(ids)} channels)"
    return ", ".join(map(str, ids))
