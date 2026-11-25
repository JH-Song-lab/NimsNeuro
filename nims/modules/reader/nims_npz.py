"""Reader: a block previously saved by a Save block (.npz). The probe reads only the metadata."""
import json
import zipfile

import numpy as np

from nims.api import DATA_TYPES, DataObject, format_duration, reader


def _array_shapes(path: str) -> dict:
    """Shapes of the arrays stored in an .npz without reading their data."""
    shapes = {}
    with zipfile.ZipFile(path) as z:
        for name in z.namelist():
            with z.open(name) as fh:
                version = np.lib.format.read_magic(fh)
                read = (np.lib.format.read_array_header_1_0 if version == (1, 0)
                        else np.lib.format.read_array_header_2_0)
                shape, _, dtype = read(fh)
                shapes[name[:-4] if name.endswith(".npy") else name] = (shape, str(dtype))
    return shapes


def probe_nims(path: str) -> dict:
    with np.load(path, allow_pickle=False) as f:
        meta = json.loads(str(f["__meta__"]))
    kind = meta.get("kind", "data")
    cls = DATA_TYPES.get(kind)
    shapes = _array_shapes(path)
    summary = {"type": getattr(cls, "label", kind), "format": meta.get("source", {}).get("format", "nims")}
    if "channels" in meta:
        summary["channels"] = len(meta["channels"])
    data_shape = shapes.get("data", (None,))[0]
    fs = meta.get("fs")
    if kind == "signal" and data_shape and fs:
        summary["length"] = format_duration(data_shape[1] / fs)
        summary["fs"] = f"{fs:g} Hz"
    elif kind == "epoched" and data_shape:
        summary["epochs"] = data_shape[0]
    elif kind in ("spikes", "clusters") and "spike_channel" in shapes:
        summary["spikes"] = shapes["spike_channel"][0][0]
    if meta.get("bad_intervals"):
        summary["artifacts"] = f"{len(meta['bad_intervals'])} intervals"
    if kind == "signal" and shapes.get("event_times", ((0,),))[0] and shapes["event_times"][0][0]:
        summary["events"] = int(shapes["event_times"][0][0])
    header = {"meta": {k: v for k, v in meta.items() if k not in ("header",)},
              "arrays": {k: f"{s} {d}" for k, (s, d) in shapes.items() if k != "__meta__"}}
    if kind == "signal" and data_shape and len(data_shape) == 2:
        header["samples"] = int(data_shape[1])   # as signal_probe: the recording's length without reading it
    return {"kind": kind, "summary": summary, "header": header}


@reader("NIMS data", extensions=["npz"], description="Saved NIMS block (.npz)", probe=probe_nims)
def read_nims(path: str) -> DataObject:
    return DataObject.load(path)
