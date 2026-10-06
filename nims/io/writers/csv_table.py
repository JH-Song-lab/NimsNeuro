"""Writer: CSV — result tables (TableData, as they are) and small continuous data.

Continuous data: columns time (s), ch<id>... in µV.

Read back by the CSV reader (channel ids from the ch<id> headers, fs and t0 from the time column).
Channel names, bad channels/intervals and history are not stored — use NWB or .npz for those.
"""
from __future__ import annotations

import numpy as np

from nims.data import SignalData, TableData

from . import writer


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
