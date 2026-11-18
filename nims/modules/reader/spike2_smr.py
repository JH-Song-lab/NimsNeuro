"""Reader: CED Spike2 (.smr). Needs neo; reads in chunks to limit memory.

The probe parses the file header and block index only (neo parse_header), not the samples.
"""
import numpy as np

from nims.framework.core.registry import reader
from nims.framework.datatype import SignalData

from nims.modlib.internal.io.reader_common import source_info
from nims.modlib.internal.io.reader_probe import signal_probe


def _open(path: str):
    from neo.rawio import Spike2RawIO
    r = Spike2RawIO(filename=path, try_signal_grouping=False)
    r.parse_header()
    return r


def probe_smr(path: str) -> dict:
    r = _open(path)
    sig = r.header["signal_channels"]
    n = int(r.get_signal_size(0, 0, stream_index=0)) if len(sig) else 0
    fs = float(r.get_signal_sampling_rate(stream_index=0)) if len(sig) else None
    return signal_probe("smr", len(sig), n, fs, {"channel_names": [str(s["name"]) for s in sig],
                                                   "units": sorted({str(s["units"]) for s in sig})})


@reader("Spike2 SMR", extensions=["smr"], description="CED Spike2 (.smr)", probe=probe_smr)
def read_smr(path: str) -> SignalData:
    r = _open(path)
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
