"""Spike sorting speed-ups: exact numba silhouette, silhouette on demand, worker processes / threads."""
import os

import numpy as np

from nims.modlib.internal.spike import silhouette as S
from nims.framework.core import workers
from nims.framework.datatype import ClusterData
from nims.framework.graph.model import DataNode, ProcessorNode
from nims.modlib.internal.spike import spike_compute

from helpers.spike import close, cluster, detect, main_window, pump, spiky_signal


def test_silhouette_matches_sklearn_with_and_without_numba():
    from sklearn.metrics import silhouette_samples
    rng = np.random.default_rng(1)
    X = np.concatenate([rng.normal(m, 1.0, size=(60, 3)) for m in (-3, 0, 3)])
    lab = np.repeat([0, 1, 2], 60)
    lab[0] = 7   # a cluster of one spike: silhouette 0 (sklearn convention)
    ref = silhouette_samples(X, lab)
    np.testing.assert_allclose(S.silhouette_per_spike(X, lab), ref, atol=1e-12)
    has = S.HAS_NUMBA
    S.HAS_NUMBA = False   # fallback path
    try:
        np.testing.assert_allclose(S.silhouette_per_spike(X, lab), ref, atol=1e-12)
    finally:
        S.HAS_NUMBA = has
    assert np.all(np.isnan(S.silhouette_per_spike(X, np.zeros(len(X)))))   # one cluster: undefined


def test_cluster_silhouettes_are_remembered_by_content():
    rng = np.random.default_rng(2)
    X = rng.normal(size=(300, 2))
    lab = (X[:, 0] > 0).astype(int)
    assert S.known_silhouettes(X, lab) is None
    vals = S.cluster_silhouettes(X, lab)
    assert set(vals) == {0, 1} and S.known_silhouettes(X.copy(), lab.copy()) == vals


def test_silhouette_only_when_asked():
    s = detect(spiky_signal(), mode="Both", high=40, low=-40)
    c = cluster(s, n_clusters=2)
    assert c.metrics and all(r["sil"] is None for r in c.metrics)     # left for the window
    c2 = cluster(s, n_clusters=2, silhouette_all=True)
    np.testing.assert_array_equal(c.labels, c2.labels)
    from sklearn.metrics import silhouette_samples
    for ch in c2.channels:
        m = c2.mask(ch)
        sil = silhouette_samples(c2.features[m].astype(np.float64), c2.labels[m])
        for r in (r for r in c2.metrics if r["channel"] == ch):
            assert abs(r["sil"] - sil[c2.labels[m] == r["label"]].mean()) < 1e-6


def test_clustering_in_worker_processes_gives_the_same_result():
    x = spiky_signal(n_ch=6)
    s = detect(x, mode="Both", high=40, low=-40)
    spike_compute.MEMO.clear()
    serial = cluster(s, n_clusters=2)
    spike_compute.MEMO.clear()
    old, spike_compute.PARALLEL_MIN_SPIKES = spike_compute.PARALLEL_MIN_SPIKES, 0
    calls = []
    real_map = workers.POOL.map
    workers.POOL.map = lambda fn, items: calls.append(len(items)) or real_map(fn, items)
    try:
        spike_compute.MEMO.clear()
        par = cluster(s, n_clusters=2, n_pcs=2, silhouette_all=False, cluster_channels=["x"])   # new key
    finally:
        spike_compute.PARALLEL_MIN_SPIKES = old
        workers.POOL.map = real_map
    assert calls == [6]
    np.testing.assert_array_equal(serial.labels, par.labels)
    np.testing.assert_allclose(serial.features, par.features, atol=1e-4)
    assert [(r["channel"], r["label"], r["n"]) for r in serial.metrics] == \
           [(r["channel"], r["label"], r["n"]) for r in par.metrics]
    if workers.POOL.enabled:
        assert workers.POOL.running   # really ran in worker processes


def test_worker_count_setting_and_serial_fallbacks():
    try:
        workers.set_max_workers(0)
        assert not workers.POOL.enabled and workers.max_workers() == 0
        assert workers.POOL.map(abs, [-1, -2]) == [1, 2]       # runs here
        assert workers.thread_map(abs, [-1, -2]) == [1, 2]
        workers.set_max_workers(3)
        assert workers.max_workers() == 3
    finally:
        workers.set_max_workers(None)
    assert workers.max_workers() == workers.auto_workers() or os.environ.get("NIMS_WORKERS")


def test_window_fills_silhouette_on_demand():
    from nims.modules.viewer.cluster_view_window import ClustersScope
    from nims.modlib.internal.plots.silhouette_jobs import PENDING

    app, mw = main_window()
    g = mw.graph
    d = g.add_node(DataNode())
    d.data = spiky_signal(n_ch=4, seed=7)
    det = g.add_node(ProcessorNode("Spike Detection", {"method": "µV", "mode": "Both", "high": 40.0, "low": -40.0}))
    v = g.add_node(ProcessorNode("Spike Clustering", {"n_clusters": 2}))
    g.connect(d, "out", det, "in")
    g.connect(det, "spikes", v, "spikes")
    w = mw.open_viewer(v)
    try:
        assert pump(app, lambda: w.clusters is not None and w.clusters.cluster_ids(w.channel)), w._status.text()
        assert all(r["sil"] is None for r in w.clusters.metrics)
        cells = w.panel.sil_cells
        assert pump(app, lambda: cells and all(c.text() not in (PENDING, "n/a") for c in cells.values()))
        float(next(iter(cells.values())).text())
        # the "Silhouette for all channels" check box puts them into the output
        w.panel.sil_all.setChecked(True)
        assert v.params.silhouette_all
        assert pump(app, lambda: w.clusters is not None and all(r["sil"] is not None for r in w.clusters.metrics))
        # the clusters scope computes them on demand too
        plain = cluster(detect(d.data, mode="Both", high=40, low=-40), n_clusters=2)
        assert isinstance(plain, ClusterData)
        scope = ClustersScope(plain)
        assert pump(app, lambda: scope.sil_cells and all(c.text() != PENDING for c in scope.sil_cells.values()))
        scope.close()
    finally:
        close(w, mw)
