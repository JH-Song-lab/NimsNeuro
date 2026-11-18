"""Writer: NIMS .npz (lossless, every data type). Read back by the "NIMS data" reader.

Everything is kept, recording events included (event_times as a float64 array, event_labels in the
JSON metadata, in their original order)."""
from __future__ import annotations

from nims.framework.datatype import DataObject

from nims.framework.io.writer_registry import writer


@writer("NIMS .npz", extension="npz", data_types=(DataObject,),
        description="NIMS data (.npz, lossless, all block types)")
def write_nims_npz(obj: DataObject, path: str):
    obj.save(path)
