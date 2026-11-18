"""Reader: CSV with ch* columns and an optional time column. Needs pandas.

Channel ids come from ch<number> headers (else 1..n); fs and t0 from the time column (else 1000 Hz,
like the legacy app). The probe reads the first rows and counts lines (estimated for big files).
Recording events come from a sidecar "<name>.events.csv" next to the file (written by the NIMS CSV
writer: columns time (absolute s, same clock as the time column), label), when it exists.
"""
import csv
import os
import re

import numpy as np

from nims.framework.core.registry import reader
from nims.framework.datatype import SignalData

from nims.modlib.internal.io.reader_common import source_info
from nims.modlib.internal.io.reader_probe import signal_probe

TIME_COLUMNS = ("t", "time", "time_s")
EXACT_COUNT_BYTES = 200_000_000  # count lines exactly below this size, estimate above


EVENTS_SUFFIX = ".events.csv"
EVENTS_HEADER = ["time", "label"]


def events_path(path: str) -> str:
    return os.path.splitext(path)[0] + EVENTS_SUFFIX


def read_events_sidecar(path: str) -> tuple[np.ndarray, list[str]] | None:
    """(times, labels) from "<name>.events.csv" next to `path` (None when there is no such NIMS sidecar)."""
    ev = events_path(path)
    if not os.path.isfile(ev):
        return None
    times, labels = [], []
    try:
        with open(ev, encoding="utf-8-sig", newline="") as fh:
            rows = csv.reader(fh)
            if [c.strip().lower() for c in next(rows, [])][:2] != EVENTS_HEADER:
                return None
            for row in rows:
                if not row or not row[0].strip():
                    continue
                times.append(float(row[0]))
                labels.append(row[1] if len(row) > 1 else "")
    except (OSError, ValueError, csv.Error, UnicodeDecodeError):
        return None
    return np.asarray(times, np.float64), labels


def _layout(df):
    """(channel columns, time column or None) of a table."""
    ch_cols = [c for c in df.columns if re.fullmatch(r"ch\d*", str(c).strip(), re.I)]
    if not ch_cols:
        from pandas.api.types import is_bool_dtype, is_numeric_dtype  # text columns: StringDtype in pandas 3
        ch_cols = [c for c in df.columns if is_numeric_dtype(df[c]) and not is_bool_dtype(df[c])]
    time_col = next((c for c in df.columns if str(c).strip().lower() in TIME_COLUMNS), None)
    if time_col is not None:
        ch_cols = [c for c in ch_cols if c != time_col]
    return ch_cols, time_col


def _channel_ids(ch_cols) -> list:
    nums = [re.fullmatch(r"ch(\d+)", str(c).strip(), re.I) for c in ch_cols]
    if all(nums) and len({int(m.group(1)) for m in nums}) == len(nums):
        return [int(m.group(1)) for m in nums]
    return list(range(1, len(ch_cols) + 1))


def _rate(t: np.ndarray) -> float:
    """Sampling rate of a uniformly sampled time column (snapped to a round value when it is one)."""
    fs = (len(t) - 1) / float(t[-1] - t[0])
    r = round(fs, 3)
    return r if abs(fs - r) < 1e-6 * fs else fs


def _count_rows(path: str) -> tuple[int, bool]:
    """Data rows (excluding the header) and whether the count is exact."""
    size = os.path.getsize(path)
    with open(path, "rb") as fh:
        if size <= EXACT_COUNT_BYTES:
            n, last = 0, b"\n"
            for chunk in iter(lambda: fh.read(1 << 24), b""):
                n, last = n + chunk.count(b"\n"), chunk[-1:]
            n += last != b"\n"  # last line without a newline
            return max(0, n - 1), True
        head = fh.read(1 << 22)
    lines = head.count(b"\n")
    return int(size / (len(head) / max(1, lines))) - 1, False


def probe_csv(path: str) -> dict:
    import pandas as pd
    df = pd.read_csv(path, nrows=1000)
    ch_cols, time_col = _layout(df)
    n, exact = _count_rows(path)
    header = {"columns": [str(c) for c in df.columns]}
    if not exact:
        header["rows_estimated"] = True
    if time_col is not None and len(df) > 1:
        fs = _rate(df[time_col].to_numpy(dtype=float))
    else:
        fs = 1000.0
        header["fs_assumed"] = True
    ev = read_events_sidecar(path)
    return signal_probe("csv", len(ch_cols), n, fs, header,
                        **({"events": len(ev[0])} if ev is not None and len(ev[0]) else {}))


@reader("CSV", extensions=["csv"], description="CSV with ch* columns (optional time column)", probe=probe_csv)
def read_csv(path: str) -> SignalData:
    import pandas as pd
    df = pd.read_csv(path)
    ch_cols, time_col = _layout(df)
    header = {"columns": [str(c) for c in df.columns]}
    t0 = 0.0
    if time_col is not None and len(df) > 1:
        t = df[time_col].to_numpy(dtype=float)
        fs, t0 = _rate(t), float(t[0])
    else:
        fs = 1000.0
        header["fs_assumed"] = True  # no time column: same default as the legacy app
    data = df[ch_cols].to_numpy(dtype=np.float32).T
    ev = read_events_sidecar(path)
    if ev is not None:
        header["events_file"] = os.path.basename(events_path(path))
    ev_times, ev_labels = ev if ev is not None else (np.zeros(0), [])
    return SignalData(data=data, fs=fs, t0=t0, channels=_channel_ids(ch_cols), event_times=ev_times,
                      event_labels=ev_labels,
                      channel_names=[str(c) for c in ch_cols], header=header, source=source_info(path, "csv"))
