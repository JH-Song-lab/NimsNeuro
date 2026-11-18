"""Helpers shared by Stitch (channels) and Stitch (time) (private module: not a block)."""
from __future__ import annotations

from nims.framework.datatype import SignalData


def input_label(x: SignalData, k: int) -> str:
    """The input's file name, else "in<k>"."""
    return str(x.source.get("name") or f"in{k}")


def check_same_rate(xs: list[SignalData]):
    fs0 = float(xs[0].fs)
    if any(abs(float(x.fs) - fs0) > 1e-9 * max(1.0, fs0) for x in xs[1:]):
        rates = ", ".join(f"in{k + 1}: {x.fs:g} Hz" for k, x in enumerate(xs))
        raise ValueError(f"Sampling rates differ ({rates}). Resample the inputs to the same rate first.")
