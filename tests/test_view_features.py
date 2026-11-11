"""The view blocks' ways of looking at data: modes, normalisations, filters, summaries (offscreen Qt)."""
import os
import tempfile

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("NIMS_PROBE_DIR", tempfile.mkdtemp())

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from PySide6.QtCore import Qt  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from nims.data import EpochedData, EventData, SpectrogramData, SpectrumData, TableData  # noqa: E402

from spike_fixtures import cluster, detect, spiky_signal  # noqa: E402

FS = 1000.0


def _app():
    return QApplication.instance() or QApplication([])


def test_spectrum_view_modes_peak_and_relative_power():
    _app()
    from nims.gui.scopes.spectrum import HEATMAP, NORM_REL, SHOWS, SpectrumScope, peak_index, transform
    f = np.linspace(0, 100, 201)
    psd = np.array([1 / (1 + f) + 2 * np.exp(-((f - (10 + 5 * k)) ** 2) / 2) for k in range(4)])
    s = SpectrumScope(SpectrumData(freqs=f, psd=psd, fs=FS, channels=[1, 2, 3, 4]))
    for show in SHOWS:
        s.show_box.setCurrentText(show)
        assert s.readout.text().startswith(show)
    assert s.table.rowCount() == 4
    # the peak is the rhythm, not the 1/f low end
    assert abs(f[peak_index(f, psd[2])] - 20) <= 0.5
    rel = transform(psd, f, "Linear", NORM_REL)
    assert np.allclose(np.trapezoid(rel, f, axis=-1), 100.0)
    s.channels.set_checked([0, 2])
    s.show_box.setCurrentText(HEATMAP)
    assert s.rows() == [0, 2]
    s.update_data(SpectrumData(freqs=f, psd=psd[:3], fs=FS, channels=[1, 2, 3]))
    assert s.rows() == [0, 2] and s.show_box.currentText() == HEATMAP


def test_spectrogram_view_normalisations_band_and_time_slice():
    _app()
    from nims.gui.scopes.spectrogram import (GRID, MEAN, NORM_BASE, NORM_CHANGE, NORM_Z, SpectrogramScope,
                                             tf_values)
    f, t = np.linspace(0, 50, 51), np.linspace(0, 10, 101)
    sxx = np.ones((3, 51, 101))
    sxx[:, 10, 50:] = 4.0                      # 10 Hz power ×4 after 5 s
    z = tf_values(sxx[0], t, "dB", NORM_BASE, (0.0, 4.0))
    assert np.isclose(z[10, -1], 300.0) and np.isclose(z[20, -1], 0.0)          # % change from the baseline
    ch = tf_values(sxx[0], t, "dB", NORM_CHANGE, (0, 0))
    assert ch[10, -1] > 0 > ch[10, 0]
    zs = tf_values(sxx[0], t, "dB", NORM_Z, (0, 0))
    assert np.isclose(np.nanmean(zs[10]), 0.0, atol=1e-9)
    s = SpectrogramScope(SpectrogramData(freqs=f, times=t, sxx=sxx.astype(np.float32), fs=FS, channels=[1, 2, 3]))
    s.norm.setCurrentText(NORM_CHANGE)
    lo, hi = s.colorbar.levels()
    assert np.isclose(lo, -hi)                                                   # changes: centred on 0
    s.band.setCurrentText("Custom")
    s.band_lo.setValue(9.5)
    s.band_hi.setValue(10.5)
    y = s.band_plot.plotItem.listDataItems()[0].yData
    assert y[-1] > y[0]
    s.show_time(8.0)
    curves = s.slice_plot.plotItem.listDataItems()
    assert any("at 8.000 s" in (c.opts.get("name") or "") for c in curves)
    for mode in (GRID, MEAN):
        s.show_box.setCurrentText(mode)
        assert s.readout.text().startswith(mode)


def test_epochs_view_butterfly_grid_baseline_and_bands():
    _app()
    from nims.gui.scopes.epochs import BUTTERFLY, GRID, SD, EpochsScope, average
    t = np.arange(-100, 300) / FS
    data = np.zeros((10, 3, len(t)))
    data += np.arange(1, 4)[None, :, None] * np.exp(-((t - 0.08) ** 2) / 0.0004)[None, None, :]
    data += 5.0                                       # an offset the baseline (mean before 0 s) removes
    E = EpochedData(data=data.astype(np.float32), fs=FS, channels=[1, 2, 3], t_pre=0.1,
                    epoch_labels=["a"] * 10, epoch_onsets=np.arange(10.0))
    s = EpochsScope(E)
    s.baseline.setChecked(True)
    assert "at 80.0 ms" in s.info.text()
    s.show_box.setCurrentText(BUTTERFLY)
    assert "on channel 3" in s.info.text()
    s.show_box.setCurrentText(GRID)
    assert "3 channels" in s.info.text()
    avg, half = average(np.vstack([np.zeros(5), np.ones(5) * 2]), "Mean", SD)
    assert np.allclose(avg, 1) and np.allclose(half, np.sqrt(2))


def test_event_view_interval_table():
    _app()
    from nims.gui.scopes.events import EventsScope, interval_stats
    st = interval_stats(np.arange(0, 10, 0.5))
    assert np.isclose(st["rate"], 2.0) and np.isclose(st["cv"], 0.0) and st["count"] == 20
    ev = EventData(times=np.r_[np.arange(0, 10, 1.0), np.arange(0.5, 10, 2.0)],
                   labels=["a"] * 10 + ["b"] * 5)
    s = EventsScope(ev)
    assert s.table.rowCount() == 2
    s.label_list.item(1).setCheckState(Qt.Unchecked)
    assert s.table.rowCount() == 1 and s.labels() == ["a"]


def test_table_view_search_filter_summary_and_copy():
    _app()
    from nims.gui.scopes.table import TableScope, filter_rows
    df = pd.DataFrame({"channel": [1, 2, 3, 4], "band": ["Alpha", "Beta", "Alpha", "Beta"], "power": [1., 2., 3., 4.]})
    assert list(filter_rows(df, "", "power", "≥", "3")["channel"]) == [3, 4]
    assert list(filter_rows(df, "beta", "", "=", "")["channel"]) == [2, 4]
    assert list(filter_rows(df, "", "band", "=", "Alpha")["channel"]) == [1, 3]
    s = TableScope(TableData(df=df))
    s.f_col.setCurrentText("power")
    s.f_op.setCurrentText(">")
    s.f_value.setText("1")
    s.sum_box.setChecked(True)
    assert s.table.rowCount() == 3 and s.summary.item(1, 1).text().startswith("3")     # mean of 2, 3, 4
    s.columns.set_checked(["power"])
    assert s.copy().splitlines()[0] == "power"


def test_bar_box_plot_view_kinds_split_and_order():
    _app()
    from nims.gui.figures.extract import extract
    from nims.gui.scopes.group_plot import BAR_CI, KINDS, GroupPlotScope, spread
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"week": np.repeat(["2", "4", "6"], 10), "animal": np.tile(["A", "B"], 15),
                       "rate": np.concatenate([rng.normal(m, 1, 10) for m in (5, 9, 7)])})
    s = GroupPlotScope(TableData(df=df))
    for kind in KINDS:
        s.kind_combo.setCurrentText(kind)
        assert not extract(s.plot.plotItem).skipped                       # the Pro editor redraws every kind
    s.set_columns("rate", "week", split="animal")
    assert [len(parts) for _, parts in s.split_groups()] == [2, 2, 2]
    s.order_combo.setCurrentText("By mean")
    assert [g for g, _ in s.groups()] == ["2", "6", "4"]
    v = np.array([1.0, 2.0, 3.0])
    assert spread(v, BAR_CI) > spread(v, "Bar: mean ± SD") > spread(v, "Bar: mean ± SEM")


def test_spike_views_align_amplitudes_tint_and_pc_axes():
    _app()
    from nims.gui.scopes.clusters import ClustersScope
    from nims.gui.scopes.spike_geometry import BY_AMP, SpikeGeometryScope
    from nims.gui.scopes.spike_waveforms import DENSITY, TO_MIN, SpikeWaveformsScope, align
    w = np.zeros((2, 10))
    w[0, 3], w[1, 6] = -5, -5
    assert list(np.nanargmin(np.nan_to_num(align(w, 5, TO_MIN), nan=1), axis=1)) == [5, 5]
    spikes = detect(spiky_signal(n_ch=3, seconds=4.0), mode="Both", high=40, low=-40)
    sw = SpikeWaveformsScope(spikes)
    sw.display.setCurrentText(DENSITY)
    assert "spikes" in sw.info.text() and sw.amp_hist.plotItem.listDataItems()
    geo = SpikeGeometryScope(spikes)
    geo.tint_box.setCurrentText(BY_AMP)
    assert "µV" in geo.legend.text()
    cl = ClustersScope(cluster(spikes, n_clusters=2))
    cl.pc_x.setCurrentIndex(1)
    assert cl.scatter.getAxis("bottom").labelText == "PC2"
    cl.checks[next(iter(cl.checks))].setChecked(True)
    assert cl.isi.plotItem.listDataItems()
