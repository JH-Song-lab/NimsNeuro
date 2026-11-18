"""Reader: TDT tank block (a folder). Uses tdt when installed, else neo (TdtRawIO).

Stream: "rawa" when present (the one the legacy app used), else the largest. Values are volts in
the block and become µV. The probe parses the block index with neo (no samples are read).
"""
import os

import numpy as np

from nims.framework.core.registry import reader
from nims.framework.datatype import SignalData

from nims.modlib.internal.io.reader_common import source_info


def _folder(path: str) -> str:
    return path if os.path.isdir(path) else os.path.dirname(path)


def _neo(folder: str):
    from neo.rawio import TdtRawIO
    r = TdtRawIO(dirname=folder)
    r.parse_header()
    return r


def _neo_stream(r) -> int:
    streams = r.header["signal_streams"]
    if len(streams) == 0:
        raise ValueError("The TDT block has no continuous streams.")
    names = [str(s["name"]).lower() for s in streams]
    if "rawa" in names:
        return names.index("rawa")
    sig = r.header["signal_channels"]

    def size(i):
        n_ch = int(np.sum(sig["stream_id"] == streams[i]["id"]))
        return n_ch * int(r.get_signal_size(block_index=0, seg_index=0, stream_index=i))
    return max(range(len(streams)), key=size)


def probe_tdt(path: str) -> dict:
    from nims.modules.reader.neo_generic import neo_probe
    r = _neo(_folder(path))
    return neo_probe(r, "tdt", _neo_stream(r))


@reader("TDT block", extensions=["tsq", "tev", "tbk"], folder=True,
        description="TDT tank block (select any file inside the block folder)", probe=probe_tdt)
def read_tdt(path: str) -> SignalData:
    folder = _folder(path)
    try:
        from tdt import read_block
    except ImportError:
        from nims.modules.reader.neo_generic import neo_read
        r = _neo(folder)
        # neo labels TDT streams "uV" but the stored floats are volts (as with the tdt package)
        return neo_read(r, folder, "tdt", _neo_stream(r), scale=1e6)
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
