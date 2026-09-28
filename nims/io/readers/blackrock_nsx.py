"""Reader: Blackrock NSx (.ns1 – .ns9). Uses brpylib when installed, else MNE (mne.io.read_raw_nsx).

The probe reads the header through MNE (preload=False), without the samples.
"""
import importlib.util
import os
import re

import numpy as np

from nims.core.registry import reader
from nims.data import SignalData

from ._common import source_info


def _fmt(path: str) -> str:
    return os.path.splitext(path)[1].lstrip(".").lower()


def probe_nsx(path: str) -> dict:
    from .mne_formats import mne_probe
    return mne_probe(path, _fmt(path))


def _read_brpylib(path: str) -> SignalData:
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
        header=header, source=source_info(path, _fmt(path)),
    )


@reader("Blackrock NSx", description="Blackrock (.ns1-.ns9)",
        matcher=lambda ext: re.fullmatch(r"ns\d", ext) is not None, probe=probe_nsx)
def read_nsx(path: str) -> SignalData:
    if importlib.util.find_spec("brpylib") is None:
        from .mne_formats import mne_read
        return mne_read(path, _fmt(path))
    return _read_brpylib(path)
