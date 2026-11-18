"""Waveform metrics block: template shape measured on known waveforms, polarity, units, block window."""
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np  # noqa: E402

from nims.modlib.internal.spike.waveform_metrics import POSITIVE, template_metrics  # noqa: E402
from nims.framework.core import load_plugins  # noqa: E402
from nims.framework.core.params import from_dict  # noqa: E402
from nims.framework.core.registry import PROCESSORS  # noqa: E402
from nims.framework.datatype import ClusterData, SpikeData  # noqa: E402
from nims.framework.core.block_plot import plot_of  # noqa: E402

from helpers.spike import _pump, close, main_window  # noqa: E402

load_plugins()
FS, PRE, POST = 30000.0, 30, 60
NAME = "Waveform metrics"


def shape(trough_sigma_ms=0.2, peak_at_ms=0.5, peak_sigma_ms=0.3, trough=-100.0, peak=30.0):
    """A trough at t = 0 and a smaller later peak (Gaussians), on the snippet time axis."""
    t = (np.arange(PRE + POST) - PRE) / FS * 1000
    return (trough * np.exp(-0.5 * (t / trough_sigma_ms) ** 2)
            + peak * np.exp(-0.5 * ((t - peak_at_ms) / peak_sigma_ms) ** 2))


def spikes(templates, n=80, noise=1.0, cls=SpikeData, seed=0):
    rng = np.random.default_rng(seed)
    waves = np.vstack([tpl + rng.normal(0, noise, (n, len(tpl))) for tpl in templates]).astype(np.float32)
    k = len(templates)
    kw = dict(waveforms=waves, spike_channel=np.ones(k * n, int), peak_index=np.arange(k * n) * 300 + 100,
              pre=PRE, post=POST, fs=FS, channels=[1])
    if cls is ClusterData:
        kw.update(labels=np.repeat(np.arange(k), n), features=np.zeros((k * n, 0)), metrics=[])
    return cls(**kw)


def run(x, **params):
    spec = PROCESSORS[NAME]
    return spec.run(from_dict(spec.params_cls, params), {"spikes": x})["table"]


def test_template_metrics_of_a_known_shape_and_inverted():
    narrow, wide = template_metrics(shape(), FS, PRE), template_metrics(shape(0.4, 1.0, 0.4), FS, PRE)
    assert narrow["polarity"] == "negative" and narrow["trough_uv"] < -90 and 20 < narrow["peak_uv"] < 35
    assert abs(narrow["half_width_ms"] - 2.355 * 0.2) < 0.06           # FWHM of the trough Gaussian
    assert 0.5 < narrow["trough_to_peak_ms"] < 0.75 < wide["trough_to_peak_ms"]
    assert wide["half_width_ms"] > narrow["half_width_ms"]
    assert narrow["repolarization_slope"] > 0 and narrow["recovery_slope"] < 0
    assert abs(narrow["peak_trough_ratio"] - abs(narrow["peak_uv"] / narrow["trough_uv"])) < 1e-9
    flipped = template_metrics(-shape(), FS, PRE)                      # a positive-going spike: same timing
    assert flipped["polarity"] == "positive" and flipped["trough_uv"] > 90
    assert abs(flipped["trough_to_peak_ms"] - narrow["trough_to_peak_ms"]) < 1e-9
    assert abs(flipped["half_width_ms"] - narrow["half_width_ms"]) < 1e-9
    forced = template_metrics(shape(), FS, PRE, POSITIVE)              # told the wrong way: a different trough
    assert forced["polarity"] == "positive" and forced["trough_uv"] > 0
    edge = template_metrics(np.linspace(0, -10, PRE + POST), FS, PRE)  # the trough at the snippet's end
    assert np.isnan(edge["trough_to_peak_ms"])


def test_block_rows_per_unit_and_window():
    x = spikes([shape(), shape(0.4, 1.0, 0.4)], cls=ClusterData)
    table = run(x)
    df = table.df
    assert list(df["unit"]) == ["1/0", "1/1"] and list(df["spikes"]) == [80, 80]
    assert {"cluster", "unit_label", "half_width_ms", "trough_to_peak_ms", "repolarization_slope"} <= set(df.columns)
    assert df["trough_to_peak_ms"].iloc[1] > df["trough_to_peak_ms"].iloc[0]
    pooled = run(x, unit_mode="per channel")
    assert list(pooled.df["unit"]) == ["1"] and "cluster" not in pooled.df.columns
    assert list(run(x, units="1/1").df["unit"]) == ["1/1"]
    view = plot_of(table)
    assert view.units == ["1/0", "1/1"] and view.templates.shape == (2, PRE + POST)
    # the window draws the template with its marks
    from nims.framework.graph.model import DataNode, ProcessorNode
    app, mw = main_window()
    d = mw.graph.add_node(DataNode())
    d.data = x
    node = mw.graph.add_node(ProcessorNode(NAME, {}))
    mw.graph.connect(d, "out", node, "spikes")
    w = mw.open_viewer(node)
    try:
        assert _pump(app, lambda: w.view is not None and w.unit_combo.count() == 2)
        assert "half-width" in w.info.text() and len(w.plot.plotItem.listDataItems()) >= 3
        w.unit_combo.setCurrentIndex(1)
        assert w.plot.plotItem.titleLabel.text.endswith("1/1")
    finally:
        close(w, mw)
