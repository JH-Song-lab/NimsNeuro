"""Helpers for metadata-only probes: build the same summary a loaded SignalData would show."""
from __future__ import annotations

import contextlib
import io
import json

from nims.data import SignalData, format_duration


def annotation_summary(bad_intervals=(), bad_channels=()) -> dict:
    """Same keys/text as ChannelData.annotation_summary(), from plain lists."""
    out = {}
    if bad_intervals:
        total = sum(float(b) - float(a) for a, b in bad_intervals)
        out["artifacts"] = f"{len(bad_intervals)} intervals ({total:.2f} s)"
    if bad_channels:
        out["bad ch"] = ", ".join(map(str, bad_channels))
    return out


def signal_probe(fmt: str, n_channels: int, n_samples: int | None, fs: float | None, header: dict | None = None,
                 bad_intervals=(), bad_channels=(), **extra) -> dict:
    """Probe result for continuous data, matching SignalData.summary() of the loaded object."""
    summary = {"type": SignalData.label, "format": fmt, "channels": int(n_channels)}
    if n_samples is not None and fs:
        summary["length"] = format_duration(n_samples / fs)
    if fs:
        summary["fs"] = f"{fs:g} Hz"
    summary.update(annotation_summary(bad_intervals, bad_channels))
    summary.update(extra)
    return {"kind": "signal", "summary": summary, "header": dict(header or {}, samples=n_samples)}


def parse_meta(text) -> dict:
    """NIMS metadata JSON written by nims.io.writers (bytes/str/0-d array); {} when absent or invalid."""
    if text is None:
        return {}
    if hasattr(text, "item"):
        text = text.item() if getattr(text, "size", 1) == 1 else ""
    if isinstance(text, bytes):
        text = text.decode("utf-8", "replace")
    try:
        meta = json.loads(str(text))
    except (TypeError, ValueError):
        return {}
    return meta if isinstance(meta, dict) else {}


@contextlib.contextmanager
def quiet():
    """Silence vendor loaders that print progress to stdout."""
    with contextlib.redirect_stdout(io.StringIO()):
        yield
