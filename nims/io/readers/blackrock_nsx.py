"""Reader: Blackrock NSx (.ns1 – .ns9). Needs brpylib."""
import os
import re

import numpy as np

from nims.core.registry import reader
from nims.data import SignalData

from ._common import source_info


@reader("Blackrock NSx", description="Blackrock (.ns1-.ns9)",
        matcher=lambda ext: re.fullmatch(r"ns\d", ext) is not None)
def read_nsx(path: str) -> SignalData:
    from brpylib import NsxFile
    with open(path, "rb") as fh:
        nsx = NsxFile(fh)
        try:
            cont = nsx.getdata("all", 0)
            header = {"basic_header": dict(getattr(nsx, "basic_header", {}))}
        finally:
            nsx.close()
    data = np.asarray(cont["data"][0], dtype=np.float32)
    header["n_segments"] = len(cont["data"])
    header["data_headers"] = cont.get("data_headers")
    return SignalData(
        data=data, fs=float(cont["samp_per_s"]),
        channels=list(range(1, data.shape[0] + 1)),
        channel_names=[str(e) for e in cont["elec_ids"]],
        header=header, source=source_info(path, os.path.splitext(path)[1].lstrip(".").lower()),
    )
