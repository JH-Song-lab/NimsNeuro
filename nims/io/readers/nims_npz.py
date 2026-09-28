"""Reader: a block previously saved by a Save block (.npz)."""
from nims.core.registry import reader
from nims.data import DataObject


@reader("NIMS data", extensions=["npz"], description="Saved NIMS block (.npz)")
def read_nims(path: str) -> DataObject:
    return DataObject.load(path)
