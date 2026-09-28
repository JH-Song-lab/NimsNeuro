"""Reader: Intan RHS (.rhs). Uses the vendored Intan loader."""
import numpy as np

from nims.core.registry import reader
from nims.data import SignalData

from ._common import small_header, source_info


@reader("Intan RHS", extensions=["rhs"], description="Intan stimulation/recording (.rhs)")
def read_rhs(path: str) -> SignalData:
    from nims.io.vendor import importrhsutilities
    result, present = importrhsutilities.load_file(path)
    if not present:
        raise ValueError("RHS file has no data blocks (header-only file).")
    amp = result["amplifier_channels"]
    data = np.asarray(result["amplifier_data"], dtype=np.float32)
    fs = float(result["frequency_parameters"]["amplifier_sample_rate"])
    t = result.get("t")
    return SignalData(
        data=data, fs=fs, t0=float(t[0]) if t is not None and len(t) else 0.0,
        channels=list(range(1, data.shape[0] + 1)),
        channel_names=[c.get("custom_channel_name") or c.get("native_channel_name", "") for c in amp],
        header=small_header(result), source=source_info(path, "rhs"),
    )
