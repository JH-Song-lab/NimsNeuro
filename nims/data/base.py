"""Base class of everything that flows along the pipeline, plus shared helpers.

Every data type knows how to describe itself briefly (summary, shown on the block
face) and in full (details, double-click), and how to save/load itself as .npz.
"""
from __future__ import annotations

import json

import numpy as np

DATA_TYPES: dict[str, type["DataObject"]] = {}


def register_data_type(cls):
    DATA_TYPES[cls.kind] = cls
    return cls


def to_jsonable(obj, max_items=64):
    """Best-effort conversion of headers (numpy, nested dicts) to JSON-safe values.

    Large arrays are replaced by a short description so headers stay small.
    """
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v, max_items) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        if len(obj) > max_items:
            return f"<list len={len(obj)}>"
        return [to_jsonable(v, max_items) for v in obj]
    if isinstance(obj, np.ndarray):
        if obj.size > max_items:
            return f"<array shape={obj.shape} dtype={obj.dtype}>"
        return to_jsonable(obj.tolist(), max_items)
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, float) and not np.isfinite(obj):
        return None
    if isinstance(obj, (str, int, float, bool)) or obj is None:
        return obj
    if isinstance(obj, bytes):
        return obj.decode(errors="replace")
    return repr(obj)


def format_duration(seconds: float) -> str:
    if seconds >= 3600:
        return f"{seconds / 3600:.2f} h"
    if seconds >= 60:
        return f"{seconds / 60:.2f} min"
    return f"{seconds:.3f} s"


class DataObject:
    kind = "data"
    label = "Data"

    def summary(self) -> dict:
        return {}

    def details(self) -> dict:
        return self.summary()

    # persistence -----------------------------------------------------------
    def _arrays(self) -> dict[str, np.ndarray]:
        raise NotImplementedError

    def _meta(self) -> dict:
        raise NotImplementedError

    @classmethod
    def _from_saved(cls, arrays: dict, meta: dict) -> "DataObject":
        raise NotImplementedError

    def save(self, path: str):
        meta = dict(self._meta(), kind=self.kind)
        np.savez(path, __meta__=np.array(json.dumps(to_jsonable(meta, max_items=100000))), **self._arrays())

    @staticmethod
    def load(path: str) -> "DataObject":
        with np.load(path, allow_pickle=False) as f:
            meta = json.loads(str(f["__meta__"]))
            arrays = {k: f[k] for k in f.files if k != "__meta__"}
        cls = DATA_TYPES[meta.pop("kind")]
        return cls._from_saved(arrays, meta)
