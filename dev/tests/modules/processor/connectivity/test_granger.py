"""Granger causality block: a known one-way influence is found in its direction only; orders, rows, artifacts,
window."""
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np  # noqa: E402

from nims.modlib.internal.spectral.granger import fit_pair, order_by_bic, spectral, time_domain  # noqa: E402
from nims.framework.core import load_plugins  # noqa: E402
from nims.framework.core.params import from_dict  # noqa: E402
from nims.framework.core.registry import PROCESSORS  # noqa: E402
from nims.framework.datatype import SignalData  # noqa: E402
from nims.framework.datatype.annotations import annotate  # noqa: E402
from nims.framework.core.block_plot import plot_of  # noqa: E402

load_plugins()
FS = 200.0
NAME = "Granger causality"


def var_signals(n=20000, seed=0, coupling=0.6):
    """ch1: an oscillating AR(2) process; ch2: its own AR(2) + `coupling` × ch1 one sample earlier; ch3: independent."""
    rng = np.random.default_rng(seed)
    x, y, z = np.zeros(n), np.zeros(n), np.zeros(n)
    e = rng.normal(size=(3, n))
    for t in range(2, n):
        x[t] = 0.55 * x[t - 1] - 0.7 * x[t - 2] + e[0, t]
        y[t] = 0.56 * y[t - 1] - 0.75 * y[t - 2] + coupling * x[t - 1] + e[1, t]
        z[t] = 0.5 * z[t - 1] - 0.3 * z[t - 2] + e[2, t]
    return SignalData(data=np.vstack([x, y, z]).astype(np.float32), fs=FS, channels=[1, 2, 3])


def run(x, **params):
    spec = PROCESSORS[NAME]
    return spec.run(from_dict(spec.params_cls, params), {"in": x})["table"]


def test_var_fit_directions_and_geweke():
    x = var_signals()
    seg = [(x.data[:2] - x.data[:2].mean(1, keepdims=True)) / x.data[:2].std(1, keepdims=True)]
    seg = [s.astype(np.float64) for s in seg]
    assert order_by_bic(seg, 15) == 2
    fit = fit_pair(seg, 2)
    td = time_domain(fit)
    assert td["0→1"][0] > 0.3 and td["0→1"][2] < 1e-10          # ch1 → ch2
    assert td["1→0"][0] < 0.001 and td["1→0"][2] > 0.01        # nothing back
    freqs = np.linspace(0, FS / 2, 512)
    sp = spectral(fit, freqs, FS)
    assert abs(np.mean(sp["0→1"]) - td["0→1"][0]) < 0.1 * td["0→1"][0]     # Geweke: the mean ≈ time domain
    assert np.nanmax(sp["1→0"]) < 0.01


def test_bic_order_is_the_per_order_fit():
    """order_by_bic shares one QR among the orders: the same choice as fitting each order on its own rows."""
    from nims.modlib.internal.spectral.granger import _stack

    def each_order(segments, top):
        best, best_bic = 1, np.inf
        for p in range(1, top + 1):
            try:
                y, z = _stack(segments, p)
            except ValueError:
                break
            n = len(y)
            if n <= 4 * p + 2:
                break
            beta, *_ = np.linalg.lstsq(z, y, rcond=None)
            det = np.linalg.det((y - z @ beta).T @ (y - z @ beta) / n)
            bic = np.log(det) + np.log(n) * 4 * p / n if det > 0 else np.inf
            if bic < best_bic:
                best, best_bic = p, bic
        return best

    rng = np.random.default_rng(3)
    x = var_signals(n=6000).data[:2].astype(np.float64)
    for top, cuts in ((8, [0, 6000]), (25, [0, 30, 1500, 1517, 6000]), (40, [0, 9, 60, 3000, 6000])):
        segs = [x[:, a:b] + 0.01 * rng.normal(size=(2, b - a)) for a, b in zip(cuts[:-1], cuts[1:])]
        assert order_by_bic(segs, top) == each_order(segs, top), (top, cuts)


def test_block_rows_orders_artifacts():
    x = var_signals()
    df = run(x).df
    assert list(df.columns) == ["pair", "source", "target", "order", "gc", "f_stat", "p_value"]
    assert len(df) == 6                                                     # 3 pairs × 2 directions
    row = lambda s, t: df[(df["source"] == s) & (df["target"] == t)].iloc[0]   # noqa: E731
    assert row(1, 2)["gc"] > 0.3 and row(1, 2)["p_value"] < 1e-6
    for s, t in ((2, 1), (1, 3), (3, 1), (2, 3), (3, 2)):
        assert row(s, t)["gc"] < 0.002, (s, t)
    # pair 1–2 is exactly a VAR(2); without ch1, ch2 alone carries ch1's influence and needs a longer history
    assert set(df[df["pair"] == "1–2"]["order"]) == {2} and (df[df["pair"] == "2–3"]["order"] > 2).all()
    fixed = run(x, order_mode="Fixed", order=5).df
    assert set(fixed["order"]) == {5} and fixed["gc"].max() > 0.3
    bands = run(x, rows="per direction × band", delta=False, theta=False, alpha=False, beta=True, gamma=True,
                high_gamma=False).df
    assert set(bands["band"]) == {"Beta", "Gamma"} and len(bands) == 12 and "spectral_gc" in bands.columns
    per_f = run(x, rows="per frequency", channels="1, 2").df
    assert len(per_f) == 2 * 256 and per_f["freq_hz"].max() == FS / 2
    cut = run(annotate(x, intervals=[[20.0, 40.0]]), channels="1, 2").df
    assert cut["gc"].max() > 0.3
    assert list(run(annotate(x, channels=[3])).df["pair"].unique()) == ["1–2"]
    view = plot_of(run(x, channels="1, 2"))
    assert view.ab.shape == (1, 256) and view.time[0][4] == 2
