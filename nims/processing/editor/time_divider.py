"""Block: Time divider — cut the recording into time segments, one output port per segment.

Modes
  * Ranges:       "0-10; 10-20; 30-end" → out1 = 0..10 s, out2 = 10..20 s, out3 = 30 s..end.
                  Times are seconds *relative to the start of the data* (like the Select block),
                  not absolute clock time. Ranges are separated by ";" (or ","); "end" or an empty
                  end ("30-") means the end of the data. Ranges may overlap.
  * Equal parts:  `parts` segments of (almost) equal length covering the whole recording.
  * Fixed length: `parts` consecutive segments of `length` seconds from the start of the data.
                  The number of output ports must be known before any data exists (ports are drawn
                  while the user edits the block), so it cannot depend on the recording length:
                  `parts` sets it here too. Time after the last segment is not used; a segment
                  running past the end is shortened (warning), one starting after the end is an error.

Outputs nobody connects to are simply dropped, so an unconnected segment is removed from the pipeline.
Each output's t0 is its absolute start time. Bad intervals are absolute seconds, so they stay valid;
intervals outside a segment are dropped and the rest are clipped to the segment.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np

from nims.core.params import param, to_dict
from nims.core.registry import processor
from nims.core.warnings import warn
from nims.data import SignalData

MODES = ["Ranges", "Equal parts", "Fixed length"]
MAX_PARTS = 256


@dataclass
class TimeDividerParams:
    mode: str = param("Ranges", label="Mode", choices=MODES)
    ranges: str = param("0-end", label="Ranges (s)",
                        help='Ranges mode: seconds from the start of the data, e.g. "0-10; 10-20; 30-end"')
    parts: int = param(2, label="Parts", min=1, max=MAX_PARTS,
                       help="Equal parts / Fixed length: number of segments (= output ports)")
    length: float = param(10.0, label="Length (s)", min=0.0, decimals=4, help="Fixed length: segment length")


def _range_texts(text: str) -> list[str]:
    """The ";"/","-separated range texts. Never raises."""
    parts = [s.strip() for s in str(text or "").replace(",", ";").split(";")]
    return [s for s in parts if s]


def _n_outputs(p: TimeDividerParams) -> int:
    if p.mode == "Ranges":
        return max(1, len(_range_texts(p.ranges)))
    try:
        n = int(p.parts)
    except (TypeError, ValueError):
        n = 1
    return min(max(1, n), MAX_PARTS)


def _outputs(p: TimeDividerParams) -> dict:
    try:
        n = _n_outputs(p)
    except Exception:  # called while the user types: never raise here
        n = 1
    return {f"out{i + 1}": SignalData for i in range(n)}


_NUM = r"(?:\d+(?:\.\d*)?|\.\d+)"
_RANGE = re.compile(rf"^({_NUM})\s*-\s*({_NUM}|end|)$", re.IGNORECASE)


def _parse_range(text: str, index: int) -> tuple[float, float | None]:
    """ "10-20" -> (10, 20); "30-end" / "30-" -> (30, None)."""
    m = _RANGE.match(text.strip())
    if not m:
        raise ValueError(f'Time divider: cannot read range {index} "{text}". '
                         f'Use "start-end" in seconds, e.g. "0-10" or "30-end".')
    a = float(m.group(1))
    b = None if m.group(2).lower() in ("", "end") else float(m.group(2))
    if b is not None and b <= a:
        raise ValueError(f'Time divider: range {index} "{text}" is empty (end must be after start).')
    return a, b


def _segments(p: TimeDividerParams, x: SignalData) -> list[tuple[int, int, str]]:
    """Sample ranges [a, b) per output, with a label for messages."""
    n, fs = x.n_samples, x.fs
    duration = n / fs if fs else 0.0
    if n == 0:
        raise ValueError("Time divider: the input has no samples.")
    count = _n_outputs(p)
    segs: list[tuple[int, int, str]] = []
    if p.mode == "Ranges":
        texts = _range_texts(p.ranges)
        if not texts:
            raise ValueError('Time divider: no ranges given. Type e.g. "0-10; 10-20; 30-end".')
        for i, text in enumerate(texts, start=1):
            t_a, t_b = _parse_range(text, i)
            a = int(round(t_a * fs))
            b = n if t_b is None else int(round(t_b * fs))
            if a >= n:
                raise ValueError(f'Time divider: range {i} "{text}" starts after the end of the data '
                                 f'({duration:g} s).')
            if b > n:
                warn(f'Time divider: range {i} "{text}" ends after the end of the data; '
                     f'clipped to {duration:g} s')
                b = n
            if b <= a:
                raise ValueError(f'Time divider: range {i} "{text}" is shorter than one sample.')
            segs.append((a, b, f'range {i} "{text}"'))
    elif p.mode == "Equal parts":
        if count > n:
            raise ValueError(f"Time divider: cannot split {n} samples into {count} parts.")
        edges = np.linspace(0, n, count + 1).round().astype(int)
        segs = [(int(edges[i]), int(edges[i + 1]), f"part {i + 1}") for i in range(count)]
    elif p.mode == "Fixed length":
        step = int(round(float(p.length) * fs))
        if step < 1:
            raise ValueError("Time divider: the segment length is shorter than one sample.")
        if (count - 1) * step >= n:
            a, b = (count - 1) * step, count * step
            raise ValueError(f"Time divider: segment {count} ({a / fs:g}-{b / fs:g} s) starts after the end "
                             f"of the data ({duration:g} s). Use at most {-(-n // step)} parts.")
        for i in range(count):
            a, b = i * step, (i + 1) * step
            if b > n:
                warn(f"Time divider: segment {i + 1} ({a / fs:g}-{b / fs:g} s) is shortened to "
                     f"{(n - a) / fs:g} s by the end of the data")
                b = n
            segs.append((a, b, f"segment {i + 1}"))
        if count * step < n:
            warn(f"Time divider: the last {(n - count * step) / fs:g} s are not in any segment")
    else:
        raise ValueError(f"Time divider: unknown mode {p.mode!r} (use one of {', '.join(MODES)}).")
    return segs


def _clip_intervals(intervals, t_a: float, t_b: float) -> list[list[float]]:
    return [[max(float(a), t_a), min(float(b), t_b)] for a, b in intervals if float(b) > t_a and float(a) < t_b]


@processor("Time divider", inputs={"in": SignalData}, outputs={"out1": SignalData},
           params=TimeDividerParams, category="Data Editor", outputs_fn=_outputs)
def time_divider(p: TimeDividerParams, **inputs) -> dict:
    """Cut the recording into time segments (ranges, equal parts or fixed length), one output each."""
    x: SignalData = inputs["in"]
    out = {}
    for i, (a, b, _label) in enumerate(_segments(p, x)):
        port = f"out{i + 1}"
        t_a, t_b = x.t0 + a / x.fs, x.t0 + b / x.fs
        step = {"op": "Time divider", "output": port, "t_start": a / x.fs, "t_end": b / x.fs, **to_dict(p)}
        out[port] = x.derive(x.data[:, a:b], step, t0=t_a,
                             bad_intervals=_clip_intervals(x.bad_intervals, t_a, t_b))
    return out
