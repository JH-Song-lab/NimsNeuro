"""Block: Time editor — cut the recording into time segments, one output port per segment.

Edited in its window (double-click the block): each output gets a start and an end time (number
boxes, or drag the output's bar over the signal). The block face shows "out1: 0–10 s", … and an
"Edit…" button. Joining several pieces into one output is not done here: use Stitch (time).

Modes
  * Ranges:       one time range per output, in seconds *relative to the start of the data*, not
                  absolute clock time. Stored as text "0-10; 10-20; 30-end"
                  ("end", or an empty end "30-", = the end of the data). Ranges may overlap.
  * Equal parts:  `parts` segments of (almost) equal length covering the whole recording.
  * Fixed length: `parts` consecutive segments of `length` seconds from the start of the data.
                  The number of output ports must be known before any data exists (ports are drawn
                  while the user edits the block), so it cannot depend on the recording length:
                  `parts` sets it here too. Time after the last segment is not used; a segment
                  running past the end is shortened (warning), one starting after the end is an error.

Outputs nobody connects to are simply dropped, so an unconnected segment is removed from the pipeline.
Each output's t0 is its absolute start time. Bad intervals and the recording's events are absolute seconds,
so they stay valid; those outside a segment are dropped and the rest are cut to the segment: an event that
starts before the segment starts at the segment start, one that ends after it ends at the segment end
(a warning tells how many). Events outside the whole recording are dropped (warning).

Nothing is copied: a segment of an array is a view of it, and a segment of a recording still in its file
(FileArray, large recordings) is the same file with a shorter part, read only by the blocks below.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np

from nims.api import LazyArray, SignalData, param, processor, to_dict, warn

BLOCK_NAME = "Time editor"
MODES = ["Ranges", "Equal parts", "Fixed length"]
MAX_PARTS = 256


@dataclass
class TimeEditorParams:
    mode: str = param("Ranges", label="Mode", choices=MODES, hidden=True)
    ranges: str = param("0-end", label="Ranges (s)", hidden=True,
                        help='Ranges mode: one range per output, seconds from the start of the data, '
                             'e.g. "0-10; 10-20; 30-end"')
    parts: int = param(2, label="Parts", min=1, max=MAX_PARTS, hidden=True,
                       help="Equal parts / Fixed length: number of segments (= output ports)")
    length: float = param(10.0, label="Length (s)", min=0.0, decimals=4, hidden=True,
                          help="Fixed length: segment length")


def range_texts(text: str) -> list[str]:
    """The ";"/","-separated range texts. Never raises."""
    parts = [s.strip() for s in str(text or "").replace(",", ";").split(";")]
    return [s for s in parts if s]


def _n_outputs(p: TimeEditorParams) -> int:
    if p.mode == "Ranges":
        return max(1, len(range_texts(p.ranges)))
    try:
        n = int(p.parts)
    except (TypeError, ValueError):
        n = 1
    return min(max(1, n), MAX_PARTS)


def _outputs(p: TimeEditorParams) -> dict:
    try:
        n = _n_outputs(p)
    except Exception:  # called while the user types: never raise here
        n = 1
    return {f"out{i + 1}": SignalData for i in range(n)}


_NUM = r"(?:\d+(?:\.\d*)?|\.\d+)"
_RANGE = re.compile(rf"^({_NUM})\s*-\s*({_NUM}|end|)$", re.IGNORECASE)


def parse_range(text: str, index: int) -> tuple[float, float | None]:
    """ "10-20" -> (10, 20); "30-end" / "30-" -> (30, None)."""
    m = _RANGE.match(text.strip())
    if not m:
        raise ValueError(f'Time editor: cannot read range {index} "{text}". '
                         f'Use "start-end" in seconds, e.g. "0-10" or "30-end".')
    a = float(m.group(1))
    b = None if m.group(2).lower() in ("", "end") else float(m.group(2))
    if b is not None and b <= a:
        raise ValueError(f'Time editor: range {index} "{text}" is empty (end must be after start).')
    return a, b


def fmt_time(t: float) -> str:
    s = f"{t:.4f}".rstrip("0").rstrip(".")
    return "0" if s in ("", "-0") else s


def format_ranges(ranges: list[tuple[float, float | None]]) -> str:
    """[(0, 10), (30, None)] -> "0-10; 30-end"."""
    return "; ".join(f"{fmt_time(a)}-{'end' if b is None else fmt_time(b)}" for a, b in ranges)


def segments(p: TimeEditorParams, n: int, fs: float) -> list[tuple[int, int]]:
    """Sample ranges [a, b) per output. Raises ValueError."""
    duration = n / fs if fs else 0.0
    if n == 0:
        raise ValueError("Time editor: the input has no samples.")
    count = _n_outputs(p)
    segs: list[tuple[int, int]] = []
    if p.mode == "Ranges":
        texts = range_texts(p.ranges)
        if not texts:
            raise ValueError("Time editor: no ranges given. Open the block and add an output.")
        for i, text in enumerate(texts, start=1):
            t_a, t_b = parse_range(text, i)
            a = int(round(t_a * fs))
            b = n if t_b is None else int(round(t_b * fs))
            if a >= n:
                raise ValueError(f'Time editor: range {i} "{text}" starts after the end of the data '
                                 f'({duration:g} s).')
            if b > n:
                warn(f'Time editor: range {i} "{text}" ends after the end of the data; '
                     f'clipped to {duration:g} s')
                b = n
            if b <= a:
                raise ValueError(f'Time editor: range {i} "{text}" is shorter than one sample.')
            segs.append((a, b))
    elif p.mode == "Equal parts":
        if count > n:
            raise ValueError(f"Time editor: cannot split {n} samples into {count} parts.")
        edges = np.linspace(0, n, count + 1).round().astype(int)
        segs = [(int(edges[i]), int(edges[i + 1])) for i in range(count)]
    elif p.mode == "Fixed length":
        step = int(round(float(p.length) * fs))
        if step < 1:
            raise ValueError("Time editor: the segment length is shorter than one sample.")
        if (count - 1) * step >= n:
            a, b = (count - 1) * step, count * step
            raise ValueError(f"Time editor: segment {count} ({a / fs:g}-{b / fs:g} s) starts after the end "
                             f"of the data ({duration:g} s). Use at most {-(-n // step)} parts.")
        for i in range(count):
            a, b = i * step, (i + 1) * step
            if b > n:
                warn(f"Time editor: segment {i + 1} ({a / fs:g}-{b / fs:g} s) is shortened to "
                     f"{(n - a) / fs:g} s by the end of the data")
                b = n
            segs.append((a, b))
        if count * step < n:
            warn(f"Time editor: the last {(n - count * step) / fs:g} s are not in any segment")
    else:
        raise ValueError(f"Time editor: unknown mode {p.mode!r} (use one of {', '.join(MODES)}).")
    return segs


def describe(p: TimeEditorParams) -> list[tuple[str, str]]:
    """Block face: "out1: 0–10 s", … (or the equal / fixed split)."""
    if p.mode == "Equal parts":
        return [("Split", f"{_n_outputs(p)} equal parts")]
    if p.mode == "Fixed length":
        return [("Split", f"{_n_outputs(p)} × {fmt_time(float(p.length))} s")]
    out = []
    for i, text in enumerate(range_texts(p.ranges), start=1):
        try:
            a, b = parse_range(text, i)
            out.append((f"out{i}", f"{fmt_time(a)} s – end" if b is None else f"{fmt_time(a)}–{fmt_time(b)} s"))
        except ValueError:
            out.append((f"out{i}", f'"{text}" (invalid)'))
    return out or [("out1", "whole recording")]


def _clip_intervals(intervals, t_a: float, t_b: float) -> list[list[float]]:
    return [[max(float(a), t_a), min(float(b), t_b)] for a, b in intervals if float(b) > t_a and float(a) < t_b]


@processor(BLOCK_NAME, inputs={"in": SignalData}, outputs={"out1": SignalData},
           params=TimeEditorParams, outputs_fn=_outputs, window=BLOCK_NAME,
           describe=describe, lazy=True, memory=lambda p, inputs: 0)
def time_editor(p: TimeEditorParams, **inputs) -> dict:
    """Cut the recording into time segments, one output each. Open the block (Edit…) to set each
    output's start and end time, or split into equal / fixed-length parts."""
    x: SignalData = inputs["in"]
    out, cut = {}, []
    outside = x.n_events - x.events.within(x.t0, x.t0 + x.duration)[0].n_events
    for i, (a, b) in enumerate(segments(p, x.n_samples, x.fs)):
        port = f"out{i + 1}"
        t_a, t_b = x.t0 + a / x.fs, x.t0 + b / x.fs
        step = {"op": BLOCK_NAME, "output": port, "t_start": a / x.fs, "t_end": b / x.fs, **to_dict(p)}
        part = x.data.view(start=a, stop=b) if isinstance(x.data, LazyArray) else x.data[:, a:b]
        events, n_cut = x.events.within(t_a, t_b)
        if n_cut:
            cut.append(f"{port}: {n_cut}")
        out[port] = x.derive(part, step, t0=t_a, events=events,
                             bad_intervals=_clip_intervals(x.bad_intervals, t_a, t_b))
    if cut:
        warn(f"{BLOCK_NAME}: events running over a segment edge were cut to the segment (their start or "
             f"duration changed) — {', '.join(cut)}")
    if outside:
        warn(f"{BLOCK_NAME}: {outside} event(s) outside the recording were left out")
    return out


