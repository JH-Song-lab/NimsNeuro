"""Writer: NIMS .npz (lossless, every data type). Read back by the "NIMS data" reader.

Everything is kept, recording events included (times and durations as float64 arrays, kinds and labels as
code arrays with their name tables in the JSON metadata)."""
from __future__ import annotations

from nims.api import DataObject, writer



@writer("NIMS .npz", extension="npz", data_types=(DataObject,),
        description="NIMS data (.npz, lossless, all block types)")
def write_nims_npz(obj: DataObject, path: str):
    obj.save(path)
