"""Writer: NIMS .npz (lossless, every data type). Read back by the "NIMS data" reader."""
from __future__ import annotations

from nims.data import DataObject

from . import writer


@writer("NIMS .npz", extension="npz", data_types=(DataObject,),
        description="NIMS data (.npz, lossless, all block types)")
def write_nims_npz(obj: DataObject, path: str):
    obj.save(path)
