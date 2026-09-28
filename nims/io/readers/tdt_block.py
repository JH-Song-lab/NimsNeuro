"""Reader: TDT tank block (a folder). Needs tdt."""
import os

import numpy as np

from nims.core.registry import reader
from nims.data import SignalData

from ._common import source_info


@reader("TDT block", extensions=["tsq", "tev", "tbk"], folder=True,
        description="TDT tank block (select any file inside the block folder)")
def read_tdt(path: str) -> SignalData:
    from tdt import read_block
    folder = path if os.path.isdir(path) else os.path.dirname(path)
    blk = read_block(folder)
    streams = blk.streams
    if "rawa" in streams.keys():  # the stream the legacy app used
        name = "rawa"
    else:  # otherwise the largest stream
        name = max(streams.keys(), key=lambda k: np.asarray(streams[k].data).size)
    st = streams[name]
    data = np.atleast_2d(np.asarray(st.data, dtype=np.float32)) * 1e6  # V -> µV
    return SignalData(
        data=data, fs=float(st.fs), channels=list(range(1, data.shape[0] + 1)),
        header={"stream": name, "streams": list(streams.keys()), "info": dict(getattr(blk, "info", {}))},
        source=source_info(folder, "tdt"),
    )
