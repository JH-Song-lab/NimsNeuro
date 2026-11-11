"""Block: Artifact rejection (Processor ▸ Preprocess) — mark bad time intervals / bad channels by hand and
automatically. Double-click opens its window, where the marks are drawn.

One block, two sources of marks, both applied:
  * drawn by hand: the block's window (nims/gui/viewers/artifact_rejection_window.py) scrolls through
    the input; drag bad intervals, click channels bad. The marks are stored in the block PARAMS as
    editable text, so they are saved with the workspace, reproduced by pipeline templates and change
    the block fingerprint (everything downstream recomputes).
  * automatic (Automatic detection on): amplitude / jump / flat-line detectors
    (nims/processing/editor/_artifact_detect.py) run on the input every time the block runs, so they
    also work file by file in a For-each frame. The window shows these marks in purple; "Copy to my
    marks" turns them into hand marks (then editable) and switches the detection off.
Marks already on the input (upstream) are kept (Upstream marks = add) or dropped (replace).

The output is the input annotated with the marks (nims/data/annotations.py): the data itself is never
cut; every block respects the annotations. The history step reports what the detection found.

Older workspaces: "Artifact rejection (manual)" and "Artifact rejection (auto)" blocks load as this
block (the auto block with Automatic detection on; its "replace existing" as Upstream marks = replace).

Text formats (hand-editable, e.g. inline on the block):
    intervals     "12.30-12.85; 40.1-41.0"   absolute seconds (same clock as SignalData.time()),
                  separated by ";" "," or new lines; "a-b", "a..b", "a to b" and "[[a, b], ...]" all work.
    bad_channels  "3, 17" or "1-4, 9"         channel ids (non-numeric ids such as "A-001" are kept as text).
"""
from __future__ import annotations

import ast
import math
import numbers
import re
from dataclasses import dataclass

from nims.core.params import param, to_dict
from nims.core.registry import PARAM_UPGRADES, RENAMED, processor
from nims.core.warnings import warn
from nims.data import SignalData
from nims.data.annotations import annotate, merge_intervals
from nims.processing.editor._artifact_detect import SCOPE_ANY, SCOPE_CHANNEL, auto_marks

BLOCK_NAME = "Artifact rejection"
OLD_MANUAL, OLD_AUTO = "Artifact rejection (manual)", "Artifact rejection (auto)"
MODES = ["add", "replace"]

_NUM = r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?"
_RANGE = re.compile(rf"^\s*({_NUM})\s*s?\s*(?:-|–|—|\.\.|to)\s*({_NUM})\s*s?\s*$", re.IGNORECASE)
_INT_RANGE = re.compile(r"^\s*(\d+)\s*-\s*(\d+)\s*$")


# --- text <-> marks -----------------------------------------------------------------------
def parse_intervals(text: str) -> list[list[float]]:
    """ "12.30-12.85; 40.1-41.0" -> [[12.3, 12.85], [40.1, 41.0]] (sorted, merged).

    Reversed pairs are swapped. Raises ValueError with the offending piece on anything else.
    """
    text = (text or "").strip()
    if not text:
        return []
    if text.startswith("["):  # python / JSON list of pairs
        try:
            value = ast.literal_eval(text)
            pairs = [(float(a), float(b)) for a, b in value]
        except (ValueError, SyntaxError, TypeError) as e:
            raise ValueError(f"Bad intervals list {text[:40]!r}: expected [[start, end], ...]") from e
    else:
        pairs = []
        for piece in re.split(r"[;,\n]+", text):
            if not piece.strip():
                continue
            m = _RANGE.match(piece)
            if m is None:
                raise ValueError(f"Bad interval {piece.strip()!r}: expected 'start-end' in seconds, "
                                 f"e.g. '12.30-12.85; 40.1-41.0'")
            pairs.append((float(m.group(1)), float(m.group(2))))
    out = []
    for a, b in pairs:
        if a > b:
            a, b = b, a
        if b == a:
            raise ValueError(f"Empty interval {a:g}-{b:g}: start and end are equal")
        out.append([a, b])
    return merge_intervals(out)


def _fmt_time(t: float) -> str:
    s = f"{t:.4f}".rstrip("0").rstrip(".")
    return "0" if s in ("-0", "") else s


def format_intervals(intervals) -> str:
    """[[12.3, 12.85], [40.1, 41]] -> "12.3-12.85; 40.1-41" (sorted, merged).

    Resolution 0.1 ms; starts are rounded down and ends up, so a mark never shrinks or vanishes."""
    q = 1e4
    rounded = [[math.floor(a * q + 1e-6) / q, math.ceil(b * q - 1e-6) / q] for a, b in merge_intervals(intervals)]
    return "; ".join(f"{_fmt_time(a)}-{_fmt_time(b)}" for a, b in merge_intervals(rounded))


def parse_channels(text: str) -> list:
    """ "3, 17" / "1-4; 9" / "3 17" -> [3, 17] / [1, 2, 3, 4, 9]. Non-numeric ids stay strings."""
    out: list = []
    for tok in re.split(r"[,;\s]+", (text or "").strip()):
        if not tok:
            continue
        m = _INT_RANGE.match(tok)
        if m:
            a, b = int(m.group(1)), int(m.group(2))
            if abs(b - a) > 100000:
                raise ValueError(f"Channel range {tok!r} is too large")
            out.extend(range(a, b + 1) if a <= b else range(a, b - 1, -1))
        elif re.fullmatch(r"[-+]?\d+", tok):
            out.append(int(tok))
        elif re.fullmatch(r"[\w.:\-]+", tok):
            out.append(tok)
        else:
            raise ValueError(f"Bad channel id {tok!r}: expected ids like '3, 17' or '1-4'")
    return list(dict.fromkeys(out))


def format_channels(channels) -> str:
    """[1, 2, 3, 4, 9, "A-1"] -> "1-4, 9, A-1" (runs of 3+ consecutive ints become ranges)."""
    def is_int(c):
        return isinstance(c, numbers.Integral) and not isinstance(c, bool)
    ints = sorted({int(c) for c in channels if is_int(c)})
    others = [str(c) for c in dict.fromkeys(channels) if not is_int(c)]
    parts, i = [], 0
    while i < len(ints):
        j = i
        while j + 1 < len(ints) and ints[j + 1] == ints[j] + 1:
            j += 1
        if j - i >= 2:
            parts.append(f"{ints[i]}-{ints[j]}")
        else:
            parts.extend(str(c) for c in ints[i:j + 1])
        i = j + 1
    return ", ".join(parts + others)


def resolve_channels(wanted, channels) -> tuple[list, list]:
    """Match parsed ids to the data's channel ids (also by text). Returns (found ids, unknown ids)."""
    by_text = {str(c): c for c in channels}
    found, unknown = [], []
    for w in wanted:
        if w in channels:
            found.append(w)
        elif str(w) in by_text:
            found.append(by_text[str(w)])
        else:
            unknown.append(w)
    return list(dict.fromkeys(found)), unknown


# --- block ----------------------------------------------------------------------------------
def _auto(p) -> bool:
    return bool(p.auto)


@dataclass
class ArtifactParams:
    intervals: str = param("", label="Bad intervals (s)",
                           help="Absolute seconds, e.g. '12.30-12.85; 40.1-41.0'. Drag in the window to edit.")
    bad_channels: str = param("", label="Bad channels", help="Channel ids, e.g. '3, 17' or '1-4'")
    mode: str = param("add", label="Upstream marks", choices=MODES,
                      help="add: keep marks already on the input and add these; replace: only this block's marks")
    auto: bool = param(False, label="Automatic detection",
                       help="Also mark amplitude / jump / flat-line artifacts automatically (every run)")
    channels: str = param("all", label="Channels to check", help='Channel ids, e.g. "all" or "1-8, 12"', show=_auto)
    amplitude: bool = param(True, label="Amplitude detector", show=_auto)
    amp_abs_uv: float = param(0.0, label="  Absolute threshold (µV)", min=0.0,
                              help="Flag |x| above this value (0 = off)", show=lambda p: p.auto and p.amplitude)
    amp_k: float = param(8.0, label="  k x robust std", min=0.0, decimals=2,
                         help="Flag |x - median| above k x 1.4826 x MAD of the channel (0 = off)",
                         show=lambda p: p.auto and p.amplitude)
    jump: bool = param(True, label="Jump / gradient detector", show=_auto)
    jump_k: float = param(10.0, label="  k x robust std of diff", min=0.0, decimals=2,
                          help="Flag |x[i+1] - x[i]| above k x 1.4826 x MAD of the difference",
                          show=lambda p: p.auto and p.jump)
    flat: bool = param(True, label="Flat-line detector", show=_auto)
    flat_window_ms: float = param(100.0, label="  Window (ms)", min=0.1, decimals=2,
                                  show=lambda p: p.auto and p.flat)
    flat_std_uv: float = param(0.01, label="  Std below (µV)", min=0.0, decimals=4,
                               help="A window whose standard deviation is below this is flat",
                               show=lambda p: p.auto and p.flat)
    padding_ms: float = param(50.0, label="Padding (ms)", min=0.0, decimals=2,
                              help="Added before and after every detection", show=_auto)
    min_gap_ms: float = param(100.0, label="Merge gap (ms)", min=0.0, decimals=2,
                              help="Detections closer than this are joined into one interval", show=_auto)
    scope: str = param(SCOPE_ANY, label="Scope", choices=[SCOPE_ANY, SCOPE_CHANNEL], show=_auto)
    bad_channel_fraction: float = param(50.0, label="Bad channel above (% of time)", min=0.0, max=100.0,
                                        decimals=1, show=_auto,
                                        help="A channel marked for more than this share of the time becomes "
                                             "a bad channel (100 = never)")


AUTO_FIELDS = ["auto", "channels", "amplitude", "amp_abs_uv", "amp_k", "jump", "jump_k", "flat", "flat_window_ms",
               "flat_std_uv", "padding_ms", "min_gap_ms", "scope", "bad_channel_fraction"]


def _from_auto_block(d: dict) -> dict:
    """Params of an old "Artifact rejection (auto)" block -> this block with the detection on."""
    d = dict(d, auto=True)
    if d.pop("replace_existing", False):
        d["mode"] = "replace"
    return d


RENAMED.update({OLD_MANUAL: BLOCK_NAME, OLD_AUTO: BLOCK_NAME})
PARAM_UPGRADES[OLD_AUTO] = _from_auto_block


@processor(BLOCK_NAME, inputs={"in": SignalData}, outputs={"out": SignalData}, params=ArtifactParams,
           category="Preprocess", window=BLOCK_NAME)
def artifact_rejection(p: ArtifactParams, **inputs) -> SignalData:
    """Mark bad time intervals and bad channels by hand (open the block to scroll and mark) and / or
    automatically (amplitude, jump, flat line). The data is not cut: the marks travel with it as
    annotations that every block respects."""
    x: SignalData = inputs["in"]
    replace = p.mode == "replace"
    auto_iv, auto_ch, report = auto_marks(x, p, replace) if p.auto else ([], [], None)
    intervals = parse_intervals(p.intervals)
    wanted = parse_channels(p.bad_channels)
    chans, unknown = resolve_channels(wanted, list(x.channels))
    if unknown:
        warn(f"Unknown bad channel id(s) ignored: {format_channels(unknown)}")
    if intervals and x.n_samples:
        t_start, t_end = x.t0, x.t0 + x.duration
        outside = [iv for iv in intervals if iv[1] <= t_start or iv[0] >= t_end]
        if outside:
            warn(f"{len(outside)} bad interval(s) outside the data ({t_start:g}-{t_end:g} s)")
    y = annotate(x, intervals=intervals + auto_iv, channels=list(dict.fromkeys(chans + auto_ch)), replace=replace)
    if report is None:
        return y
    return y.derive(y.data, {"op": BLOCK_NAME, **to_dict(p), "report": report})
