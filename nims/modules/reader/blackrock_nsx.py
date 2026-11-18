"""Reader: Blackrock NSx (.ns1 – .ns9). Uses MNE (mne.io.read_raw_nsx), else brpylib when MNE cannot read the file.

The probe reads the header through MNE (preload=False), without the samples.
"""
import importlib.util
import os
import re

import numpy as np

from nims.framework.core.registry import reader
from nims.framework.datatype import SignalData

from nims.modlib.internal.io.reader_common import source_info


def _fmt(path: str) -> str:
    return os.path.splitext(path)[1].lstrip(".").lower()


def probe_nsx(path: str) -> dict:
    from nims.modules.reader.mne_formats import mne_probe
    return mne_probe(path, _fmt(path))


def _read_brpylib(path: str) -> SignalData:
    """First data segment only, scaled from ADC counts to the file's analog units (µV for neural channels)."""
    from brpylib import NsxFile
    nsx = NsxFile(path)                     # brpylib 2.x opens the file itself; it takes a path, not a handle
    try:
        cont = nsx.getdata("all")
        basic = dict(nsx.basic_header)
        ext = {int(e["ElectrodeID"]): e for e in nsx.extended_headers}
    finally:
        nsx.close()
    ids = [int(e) for e in cont["elec_ids"]]
    data = np.asarray(cont["data"][0], dtype=np.float32)
    if ext:
        h = [ext[i] for i in ids]
        d0 = np.array([e["MinDigitalValue"] for e in h], np.float64)
        d1 = np.array([e["MaxDigitalValue"] for e in h], np.float64)
        a0 = np.array([e["MinAnalogValue"] for e in h], np.float64)
        a1 = np.array([e["MaxAnalogValue"] for e in h], np.float64)
        gain = (a1 - a0) / np.where(d1 == d0, 1.0, d1 - d0)
        data = ((data - d0[:, None]) * gain[:, None] + a0[:, None]).astype(np.float32)
        names = [str(e.get("ElectrodeLabel") or i) for e, i in zip(h, ids)]
    else:                                   # File Spec 2.1 has no extended headers, so no scaling info
        names = [str(i) for i in ids]
    first = cont["data_headers"][0]["Timestamp"]
    t0 = float(first) / float(basic.get("TimeStampResolution") or cont["samp_per_s"])
    header = {"basic_header": {k: str(v) for k, v in basic.items()},
              "n_segments": len(cont["data"]),
              "data_headers": [{k: (int(v) if isinstance(v, (int, np.integer)) else float(v))
                                for k, v in dh.items() if k in ("Timestamp", "NumDataPoints", "data_time_s")}
                               for dh in cont["data_headers"]]}
    return SignalData(
        data=data, fs=float(cont["samp_per_s"]), t0=t0,
        channels=ids, channel_names=names,
        header=header, source=source_info(path, _fmt(path)),
    )


@reader("Blackrock NSx", description="Blackrock (.ns1-.ns9)",
        matcher=lambda ext: re.fullmatch(r"ns\d", ext) is not None, probe=probe_nsx)
def read_nsx(path: str) -> SignalData:
    from nims.modules.reader.mne_formats import mne_read
    try:
        return mne_read(path, _fmt(path))
    except Exception:
        if importlib.util.find_spec("brpylib") is None:
            raise
        return _read_brpylib(path)
