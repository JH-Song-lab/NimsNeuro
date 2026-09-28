"""Reader: CED Spike2 (.smr). Needs neo; reads in chunks to limit memory."""
import numpy as np

from nims.core.registry import reader
from nims.data import SignalData

from ._common import source_info


@reader("Spike2 SMR", extensions=["smr"], description="CED Spike2 (.smr)")
def read_smr(path: str) -> SignalData:
    from neo.rawio import Spike2RawIO
    r = Spike2RawIO(filename=path, try_signal_grouping=False)
    r.parse_header()
    sig = r.header["signal_channels"]
    n_ch = len(sig)
    n = int(r.get_signal_size(0, 0, stream_index=0))
    fs = float(r.get_signal_sampling_rate(stream_index=0))
    data = np.empty((n_ch, n), np.float32)
    for c in range(n_ch):
        gain = float(sig[c]["gain"])
        for a in range(0, n, 2_000_000):
            b = min(a + 2_000_000, n)
            data[c, a:b] = r.get_analogsignal_chunk(0, 0, a, b, stream_index=c).ravel() * gain
    return SignalData(
        data=data, fs=fs, channels=list(range(1, n_ch + 1)),
        channel_names=[str(s["name"]) for s in sig],
        header={"signal_channels": [dict(zip(sig.dtype.names, map(str, s))) for s in sig]},
        source=source_info(path, "smr"),
    )
