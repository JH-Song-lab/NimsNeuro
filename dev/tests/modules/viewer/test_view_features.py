"""The view blocks' ways of looking at data: modes, normalisations, filters, summaries (offscreen Qt)."""
import os
import tempfile

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("NIMS_CHANNEL_MAP_DIR", tempfile.mkdtemp())

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from PySide6.QtCore import Qt  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from nims.framework.datatype import EpochedData, EventData, SpectrogramData, SpectrumData, TableData  # noqa: E402

from helpers.spike import cluster, detect, spiky_signal  # noqa: E402

FS = 1000.0


def _app():
    return QApplication.instance() or QApplication([])


def test_spectrum_view_modes_peak_and_relative_power():
    _app()
    from nims.modules.viewer.spectrum_view_window import HEATMAP, NORM_REL, SHOWS, SpectrumScope, peak_index, transform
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
    from nims.modules.viewer.spectrogram_view_window import (GRID, MEAN, NORM_BASE, NORM_CHANGE, NORM_Z, SpectrogramScope,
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
    from nims.modules.viewer.epochs_view_window import BUTTERFLY, GRID, SD, EpochsScope, average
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
    from nims.modules.viewer.event_view_window import EventsScope, interval_stats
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
    from nims.modlib.internal.plots.table_widget import TableScope, filter_rows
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
    from nims.framework.gui.figures.extract import extract
    from nims.modules.viewer.bar_box_plot_view_window import BAR_CI, KINDS, GroupPlotScope, spread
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
    from nims.modules.viewer.cluster_view_window import ClustersScope
    from nims.modules.viewer.probe_spike_view_window import BY_AMP, SpikeGeometryScope
    from nims.modules.viewer.spike_waveform_view_window import DENSITY, TO_MIN, SpikeWaveformsScope, align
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


def test_spike_waveform_view_per_unit_panels_and_sem():
    _app()
    from nims.framework.gui.figures.extract import Band, extract
    from nims.modules.viewer.spike_waveform_view_window import ALL_UNITS, MEAN_SD, MEAN_SEM, SpikeWaveformsScope, mean_spread
    rng = np.random.default_rng(4)
    w = rng.normal(0, 2.0, (100, 30))
    assert np.allclose(mean_spread(w, MEAN_SEM)[1] * np.sqrt(100), mean_spread(w, MEAN_SD)[1])
    c = cluster(detect(spiky_signal(n_ch=2, seconds=4.0), mode="Both", high=40, low=-40), n_clusters=2)
    sw = SpikeWaveformsScope(c)
    units = sw.units()
    assert len([k for k in units if k >= 0]) == 2 and sw.unit_box.currentText() == ALL_UNITS
    assert sw.unit_box.isVisibleTo(sw) and sw.panels_box.isVisibleTo(sw)
    # all units, mean ± SEM: one band and one mean per unit, and the figure export keeps the bands
    sw.display.setCurrentText(MEAN_SEM)
    spec = extract(sw.plot.plotItem)
    bands = [it for it in spec.items if isinstance(it, Band)]
    assert len(bands) == len(units) and all(np.all(b.hi >= b.lo) for b in bands)
    sem_width = float(np.mean(bands[0].hi - bands[0].lo))
    sw.display.setCurrentText(MEAN_SD)
    sd_band = next(it for it in extract(sw.plot.plotItem).items if isinstance(it, Band))
    assert float(np.mean(sd_band.hi - sd_band.lo)) > sem_width
    # one unit only: the plots below follow
    k = units[-1]
    sw.set_unit(k)
    row = sw.picker.current_row()
    n_k = int(((c.spike_channel == c.channels[row]) & (c.labels == k)).sum())
    assert sw.info.text().startswith(f"{n_k} spikes")
    assert len([it for it in extract(sw.plot.plotItem).items if isinstance(it, Band)]) == 1
    # one panel per unit, the same amplitude scale; the choice of unit is kept on a live update
    sw.set_unit(None)
    sw.panels_box.setChecked(True)
    assert sw.stack.currentWidget() is sw.grid and len(sw.panels) == len(units)
    assert sw.panels[1].getViewBox().linkedView(1) is sw.panels[0].getViewBox()
    sw.panels_box.setChecked(False)
    sw.set_unit(k)
    sw.update_data(c)
    assert sw.unit_box.currentData() == k
    # plain spikes: no unit controls
    plain = SpikeWaveformsScope(detect(spiky_signal(n_ch=2, seconds=2.0), mode="Both", high=40, low=-40))
    assert not plain.unit_box.isVisibleTo(plain) and plain.units() == []


def test_probe_spike_view_shows_each_cluster():
    _app()
    from nims.modules.viewer.probe_spike_view_window import MEAN, MEAN_SD, SpikeGeometryScope
    c = cluster(detect(spiky_signal(n_ch=3, seconds=4.0), mode="Both", high=40, low=-40), n_clusters=2)
    ch = next(ch for ch in c.channels if len(c.cluster_ids(ch)) == 2)
    geo = SpikeGeometryScope(c)
    assert geo.by_unit() and not geo.each_unit.isHidden() and "Clusters:" in geo.unit_legend.text()
    cell = next(s for s in geo.scopes if s.channel_id == ch)

    def mean_pens(scope):
        return {item.opts["pen"].color().name() for item in scope.plotItem.listDataItems()
                if item.opts["pen"].widthF() > 1.5}
    assert len(mean_pens(cell)) == 2 and "2 units" in cell.text.toPlainText()     # one mean per cluster
    geo.cell_mode.setCurrentText(MEAN)
    cell = next(s for s in geo.scopes if s.channel_id == ch)
    assert len(cell.plotItem.listDataItems()) == 2
    geo.cell_mode.setCurrentText(MEAN_SD)
    geo.select(ch)
    assert "2 clusters" in geo.big_label.text() and len(geo.big.plotItem.listDataItems()) >= 2
    # same cluster number = same colour on every channel
    other = next(s for s in geo.scopes if s.channel_id not in (None, ch) and len(c.cluster_ids(s.channel_id)) == 2)
    assert mean_pens(other) == mean_pens(next(s for s in geo.scopes if s.channel_id == ch))
    # curated noise units can be hidden; switching "Each cluster" off gives the single mean again
    c.metrics = [dict(m, group="noise" if (m["channel"] == ch and m["label"] == 1) else "good") for m in c.metrics]
    geo.update_data(c)
    assert not geo.hide_noise.isHidden()
    geo.hide_noise.setChecked(True)
    assert list(geo.unit_means(ch)) == [0]
    geo.each_unit.setChecked(False)
    geo.cell_mode.setCurrentText(MEAN)
    cell = next(s for s in geo.scopes if s.channel_id == ch)
    assert len(cell.plotItem.listDataItems()) == 1 and not geo.unit_legend.text()
    # the electrodes' positions in the file: the probe as the file gives it, like the other probe views
    import dataclasses
    placed = dataclasses.replace(c, electrodes={str(k): {"x": 0.0, "y": 20.0 * i, "frame": "probe"}
                                                for i, k in enumerate(c.channels)})
    assert SpikeGeometryScope(placed).picker.current().name == "From the recording"
