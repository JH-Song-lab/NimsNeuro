"""Reader: CSV with ch* columns and an optional time column. Needs pandas."""
import re

import numpy as np

from nims.core.registry import reader
from nims.data import SignalData

from ._common import source_info


@reader("CSV", extensions=["csv"], description="CSV with ch* columns (optional time column)")
def read_csv(path: str) -> SignalData:
    import pandas as pd
    df = pd.read_csv(path)
    ch_cols = [c for c in df.columns if re.fullmatch(r"ch\d*", str(c).strip(), re.I)]
    if not ch_cols:
        ch_cols = [c for c in df.columns if np.issubdtype(df[c].dtype, np.number)]
    time_col = next((c for c in df.columns if str(c).strip().lower() in ("t", "time", "time_s")), None)
    header = {"columns": [str(c) for c in df.columns]}
    if time_col is not None and len(df) > 1:
        fs = 1.0 / float(np.median(np.diff(df[time_col].to_numpy(dtype=float))))
        ch_cols = [c for c in ch_cols if c != time_col]
    else:
        fs = 1000.0
        header["fs_assumed"] = True  # no time column: same default as the legacy app
    data = df[ch_cols].to_numpy(dtype=np.float32).T
    return SignalData(data=data, fs=fs, channels=list(range(1, len(ch_cols) + 1)),
                      channel_names=[str(c) for c in ch_cols], header=header, source=source_info(path, "csv"))
