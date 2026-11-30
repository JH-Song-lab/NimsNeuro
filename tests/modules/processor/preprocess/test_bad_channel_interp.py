"""Bad channel interpolation: from adjacent ids or from the probe layout."""
import numpy as np

from nims.framework.core import load_plugins
from nims.framework.core.registry import PROCESSORS
from nims.framework.core.warnings import collect
from nims.framework.datatype import SignalData

load_plugins()
FS = 1000.0


def run(name, inputs, **params):
    spec = PROCESSORS[name]
    with collect() as w:
        out = spec.run(spec.params_cls(**params), inputs)
    return out, w.messages


# --- bad channel interpolation -------------------------------------------------------------------
def test_bad_channel_interp_adjacent_ids():
    rng = np.random.default_rng(0)
    data = rng.normal(size=(6, 500))
    x = SignalData(data=data, fs=FS, channels=[1, 2, 3, 4, 5, 6], bad_channels=[3, 6])
    out, _ = run("Bad channel interpolation", {"in": x})
    y = out["out"]
    assert np.allclose(y.data[2], (data[1] + data[3]) / 2, atol=1e-5)   # 2 and 4
    assert np.allclose(y.data[5], data[4], atol=1e-5)                    # only 5 (7 does not exist)
    assert np.array_equal(y.data[[0, 1, 3, 4]], data[[0, 1, 3, 4]].astype(np.float32))
    assert y.bad_channels == []
    out, _ = run("Bad channel interpolation", {"in": x}, keep_mark=True)
    assert out["out"].bad_channels == [3, 6]
    x2 = SignalData(data=data[:3], fs=FS, channels=[1, 2, 3], bad_channels=[1, 2])
    out, warns = run("Bad channel interpolation", {"in": x2})
    assert np.allclose(out["out"].data[1], data[2]) and np.allclose(out["out"].data[0], data[0])
    assert out["out"].bad_channels == [1] and any("No good neighbour" in w for w in warns)


def test_bad_channel_interp_probe_layout():
    from nims.framework.datatype.channel_map import NIMS_32_8x4
    rng = np.random.default_rng(1)
    data = rng.normal(size=(32, 300))
    x = SignalData(data=data, fs=FS, channels=list(range(1, 33)), bad_channels=[23])   # grid number 22
    out, _ = run("Bad channel interpolation", {"in": x})
    r, c = [int(v[0]) for v in np.nonzero(NIMS_32_8x4.grid == 22)]
    nb = [NIMS_32_8x4.grid[r + dr, c + dc] for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]
          if 0 <= r + dr < 8 and 0 <= c + dc < 4]
    assert np.allclose(out["out"].data[22], data[nb].mean(axis=0), atol=1e-5)
    assert out["out"].history[-1]["layout"] == NIMS_32_8x4.name
    out, _ = run("Bad channel interpolation", {"in": x}, neighbours="Adjacent channel ids")
    assert np.allclose(out["out"].data[22], (data[21] + data[23]) / 2, atol=1e-5)
