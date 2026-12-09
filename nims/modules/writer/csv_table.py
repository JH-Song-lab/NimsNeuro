"""Writer: CSV — result tables (TableData, as they are) and small continuous data.

Continuous data: columns time (s), ch<id>... in µV.

Read back by the CSV reader (channel ids from the ch<id> headers, fs and t0 from the time column).
Recording events (SignalData.events) cannot go into the signal table; they are
written to a sidecar "<name>.events.csv" (columns time = absolute s on the same clock as the time
column, exact; label = text as is; duration (s); kind; channel = channel id, empty = common; UTF-8 with BOM
for Excel), read back by the CSV reader. No sidecar
is written without events (an old NIMS sidecar of the same name is removed). Note: the Events block's
"File" source reads the sidecar too, but treats its times as relative unless "Relative to data start"
is off.
Channel names, bad channels/intervals and history are not stored — use NWB or .npz for those.
"""
from __future__ import annotations

import os

import numpy as np

from nims.api import SignalData, TableData, after_saved, final_path, writer
from nims.modlib.internal.io.csv_events import events_path, read_events_sidecar, write_events_sidecar
from nims.modlib.internal.io.writer_meta import recording_events


def _write_events(obj: SignalData, path: str):
    ev = recording_events(obj, "CSV")
    if not ev.n_events:
        target = final_path(path)

        def drop_stale():   # a NIMS sidecar of the file saved before (another user's file is left alone)
            if read_events_sidecar(target) is not None:
                os.remove(events_path(target))
        after_saved(drop_stale)
        return
    write_events_sidecar(ev, path)


@writer("CSV", extension="csv", data_types=(TableData, SignalData),
        description="CSV table (.csv: result tables, small signals)", options={"max_values": 20_000_000})
def write_csv(obj, path: str, max_values: int = 20_000_000):
    if isinstance(obj, TableData):
        obj.df.to_csv(path, index=False, encoding="utf-8-sig")  # BOM: Excel opens Korean text correctly
        return
    if obj.n_channels * obj.n_samples > max_values:
        raise ValueError(f"CSV: {obj.n_channels} x {obj.n_samples} values is too large for a text table "
                         f"(limit {max_values:,}); use NWB, Binary .dat or NIMS .npz.")
    cols = ["time"] + [f"ch{c}" for c in obj.channels]
    step = 100_000
    with open(path, "w", encoding="utf-8", newline="") as fh:
        fh.write(",".join(cols) + "\n")
        for a in range(0, obj.n_samples, step):
            b = min(a + step, obj.n_samples)
            t = obj.t0 + np.arange(a, b) / obj.fs
            block = np.column_stack([t, np.asarray(obj.data[:, a:b], float).T])
            np.savetxt(fh, block, delimiter=",", fmt=["%.9f"] + ["%.9g"] * obj.n_channels)
    _write_events(obj, path)
