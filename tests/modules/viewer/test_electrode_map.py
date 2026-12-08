"""Electrode map view blocks: one value per channel coloured on the channel map, for tables and spectra (offscreen Qt)."""
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from nims.framework.datatype import SpectrumData, TableData  # noqa: E402
from nims.framework.datatype.channel_map import NIMS_32_8x4, Contact, ChannelMap  # noqa: E402


def _app():
    return QApplication.instance() or QApplication([])


def _by_channel(view):
    return {r["channel"]: r for r in view.map.drawn}


def test_table_values_on_the_grid_in_value_order_and_missing_grey():
    _app()
    from nims.modules.viewer.electrode_map_view_window import TableElectrodeMap
    from nims.modlib.internal.widgets.electrode_map import GRID, MISSING
    chans = [c for c in range(1, 33) if c != 7]                        # channel 7 is missing
    df = pd.DataFrame({"name": [f"A{c}" for c in chans], "channel": chans, "peak": [float(c) for c in chans]})
    s = TableElectrodeMap(TableData(df=df))
    assert s.channel_col.currentText() == "channel" and s.value_col.currentText() == "peak"
    assert s.view.picker.current().name.startswith("Auto")         # a probe preset only when chosen
    s.view.picker.select(NIMS_32_8x4.name)
    assert s.view.picker.current().name == NIMS_32_8x4.name and s.view.map.mode == GRID
    drawn = _by_channel(s.view)
    assert len(drawn) == 32 and len(s.view.map.cells.opts["x0"]) == 32
    for c in range(1, 33):                                             # cell = layout grid position
        con = NIMS_32_8x4.contact_of(c)
        assert (drawn[c]["x"], drawn[c]["y"]) == (con.col, -con.row)
    assert drawn[7]["color"] == MISSING and not drawn[7]["present"]
    # viridis: brighter (more green / yellow) for larger values
    green = [drawn[c]["color"][1] for c in chans]
    assert all(a < b for a, b in zip(green, green[1:]))
    assert s.view.map.levels == (1.0, 32.0)
    assert "1 without (grey)" in s.view.info.text()
    # hover text and click
    assert s.view.map.text_of(drawn[12]) == "Channel 12: 12"
    con = NIMS_32_8x4.contact_of(5)
    hit = s.view.map.electrode_at(con.col + 0.2, -con.row - 0.3)
    assert hit is not None and hit["channel"] == 5
    got = []
    s.view.channelClicked.connect(got.append)
    s.view.map.channelClicked.emit(5)
    assert got == [5]


def test_filter_and_combine_rows_per_channel_change_the_drawing():
    _app()
    from nims.modules.viewer.electrode_map_view_window import ALL, TableElectrodeMap, channel_values, key_columns
    rows = []
    for c in range(1, 33):
        for b, k in (("Alpha", 1.0), ("Beta", -1.0)):
            for e in (1, 2):
                rows.append({"channel": c, "name": f"ch{c}", "band": b, "epoch": e, "power": k * c + 100 * e})
    df = pd.DataFrame(rows)
    assert key_columns(df, "channel", "power") == ["band", "epoch"]           # name does not change per channel
    ch, v = channel_values(df, "channel", "power", {"band": "Beta", "epoch": ALL}, "mean")
    assert ch == list(range(1, 33)) and np.allclose(v, [-c + 150 for c in ch])
    s = TableElectrodeMap(TableData(df=df))
    assert list(s.filters) == ["band", "epoch"]
    assert s.filters["band"].currentText() == "Alpha" and s.filters["epoch"].currentText() == ALL
    assert s.combine.isVisible() or not s.isVisible()
    d = _by_channel(s.view)
    assert d[32]["value"] == 32 + 150 and d[32]["color"][1] > d[1]["color"][1]
    s.filters["band"].setCurrentText("Beta")                                 # Beta: order reversed
    d = _by_channel(s.view)
    assert d[32]["value"] == -32 + 150 and d[32]["color"][1] < d[1]["color"][1]
    assert "band = Beta" in s.view.map.plotItem.titleLabel.text
    s.filters["epoch"].setCurrentText("2")
    assert _by_channel(s.view)[3]["value"] == -3 + 200
    s.filters["epoch"].setCurrentText(ALL)
    s.combine.setCurrentText("Largest")
    assert _by_channel(s.view)[3]["value"] == -3 + 200
    # a new table keeps the choices
    df2 = df.assign(power=df["power"] * 2, rate=1.0)
    s.update_data(TableData(df=df2))
    assert s.filters["band"].currentText() == "Beta" and s.combine.currentText() == "Largest"
    assert _by_channel(s.view)[3]["value"] == 2 * (-3 + 200)
    s.value_col.setCurrentText("rate")
    assert s.filters["band"].currentText() == "Beta"
    assert all(r["value"] == 1.0 for r in s.view.map.drawn)


def test_band_table_shows_power_not_the_band_edges():
    """Spectral analysis's "bands" table: the band edges (f_lo / f_hi) are the same on every channel, so the map
    shows power first and lists only the band (not the edges, not the power values) to choose from."""
    _app()
    from nims.framework.core import load_plugins
    from nims.framework.core.registry import PROCESSORS
    from nims.framework.datatype import SignalData
    from nims.modules.viewer.electrode_map_view_window import TableElectrodeMap, default_value_column, key_columns
    load_plugins()
    fs, t = 1000.0, np.arange(10000) / 1000.0
    rng = np.random.default_rng(0)
    data = rng.normal(0, 1, (4, len(t)))
    data += np.arange(1, 5)[:, None] * np.sin(2 * np.pi * 10 * t)          # alpha grows with the channel
    spec = PROCESSORS["Spectral analysis"]
    table = spec.run(spec.params_cls(segment=2.0, relative=True),
                     {"in": SignalData(data=data.astype(np.float32), fs=fs, channels=[1, 2, 3, 4])})["bands"]
    df = table.df
    assert default_value_column(df, "channel") == "power"
    assert key_columns(df, "channel", "power") == ["band"]
    s = TableElectrodeMap(table)
    assert s.value_col.currentText() == "power" and list(s.filters) == ["band"]
    s.filters["band"].setCurrentText("Alpha")
    v = [_by_channel(s.view)[c]["value"] for c in (1, 2, 3, 4)]
    assert len(set(v)) == 4 and v == sorted(v)


def test_display_choices_range_log_labels_and_modes():
    _app()
    from nims.modules.viewer.electrode_map_view_window import TableElectrodeMap
    from nims.modlib.internal.widgets.electrode_map import LABELS_BOTH, POSITIONS, RANGE_FIXED, RANGE_SYM, SMOOTH
    df = pd.DataFrame({"Channel": list(range(1, 33)), "amp": np.linspace(-5, 10, 32)})
    s = TableElectrodeMap(TableData(df=df))
    v = s.view
    v.picker.select(NIMS_32_8x4.name)
    assert s.channel_col.currentText() == "Channel"
    v.range.setCurrentText(RANGE_SYM)
    assert v.map.levels == (-10.0, 10.0)
    v.range.setCurrentText(RANGE_FIXED)
    assert v.lo.isEnabled() and abs(v.lo.value() + 5) < 1e-6 and abs(v.hi.value() - 10) < 1e-6
    v.hi.setValue(0.0)
    d = _by_channel(v)
    assert d[32]["color"] == d[31]["color"]                                  # both above the top: same colour
    v.range.setCurrentText("Auto (min – max)")
    v.log.setChecked(True)
    assert not _by_channel(v)[1]["present"]                                  # -5 has no log
    v.log.setChecked(False)
    v.labels.setCurrentText(LABELS_BOTH)
    assert len(v.map.texts) == 32 and "\n" in v.map.texts[0].textItem.toPlainText()
    v.cmap.setCurrentText("Blue – white – red (around 0)")
    assert v.map.colorbar.cmap.name == "CET-D1"
    v.mode.setCurrentText(POSITIONS)
    con = NIMS_32_8x4.contact_of(9)
    assert (_by_channel(v)[9]["x"], _by_channel(v)[9]["y"]) == (con.x, con.y) and len(v.map.dots.data) == 32
    v.mode.setCurrentText(SMOOTH)
    img = v.map.image.image
    assert v.map.image.isVisible() and img.ndim == 2
    assert np.isfinite(img).all() and np.nanmax(img) <= 10 + 1e-9 and np.nanmin(img) >= -5 - 1e-9


def test_coordinate_layout_draws_circles_automatically():
    _app()
    from nims.modlib.internal.widgets.electrode_map import POSITIONS, ElectrodeMap, follows_grid
    lay = ChannelMap("stagger", contacts=[Contact(i + 1, i, 0, x=(i % 2) * 20.0, y=100.0 - 10 * i)
                                           for i in range(8)], rows=8, cols=1)
    assert not follows_grid(lay) and follows_grid(NIMS_32_8x4)
    m = ElectrodeMap()
    m.show_values(lay, [1, 2, 3, 4, 5, 6, 7, 8], np.arange(8.0))
    assert m.mode == POSITIONS and len(m.dots.data) == 8 and len(m.cells.opts["x0"]) == 0
    assert m.electrode_at(20.0, 90.0)["channel"] == 2


def test_head_maps_draw_the_data_electrodes_on_the_head():
    _app()
    from nims.framework.datatype.channel_map import top_view
    from nims.modules.viewer.electrode_map_view_window import TableElectrodeMap
    from nims.modlib.internal.widgets.electrode_map import GRID, MODES, POSITIONS, SMOOTH
    # a table whose channel column holds electrode names: the standard 10-20 montage finds them by name
    df = pd.DataFrame({"channel": ["Fz", "Cz", "Pz", "O1", "EKG"], "power": [1.0, 2.0, 3.0, 4.0, 9.0]})
    s = TableElectrodeMap(TableData(df=df))
    v = s.view
    names = [l.name for l in v.picker.layouts]
    assert "Standard 10-20" in names and "BioSemi 128" not in names               # its names are A1, A2 …
    v.picker.select("Standard 10-20")
    std = v.picker.current()
    drawn = _by_channel(v)
    assert sorted(drawn) == ["Cz", "Fz", "O1", "Pz"] and v.map.mode == POSITIONS   # only the data's electrodes
    xy, radius = top_view(std)
    cz = [c.name for c in std.contacts].index("Cz")
    assert (drawn["Cz"]["x"], drawn["Cz"]["y"]) == (xy[cz, 0], xy[cz, 1]) == (0.0, 0.0)
    assert drawn["Fz"]["y"] > 0 > drawn["O1"]["y"] and drawn["O1"]["x"] < 0      # front up, left left
    assert v.map._outline and not v.mode.model().item(MODES.index(GRID)).isEnabled()
    assert "1 channels not on this map" in v.info.text()                           # EKG
    v.mode.setCurrentText(SMOOTH)
    img = v.map.image.image
    assert v.map.image.isVisible() and np.isnan(img[0, 0]) and np.isfinite(img[img.shape[0] // 2, img.shape[1] // 2])
    v.picker.select([l.name for l in v.picker.layouts if l.kind == "probe"][0])  # back to a probe map: grid again
    assert v.mode.model().item(MODES.index(GRID)).isEnabled() and not v.map._outline


def test_spectrum_band_power_map_and_view_blocks():
    _app()
    from nims.framework.gui.views import views_for
    from nims.modules.viewer.spectrum_map_view_window import RELATIVE, SpectrumElectrodeMap, band_values
    assert [s.name for s in views_for(TableData)][0] == "Table view"
    assert "Electrode map view" in [s.name for s in views_for(TableData)]
    assert "Spectrum map view" in [s.name for s in views_for(SpectrumData)]
    freqs = np.linspace(0, 100, 201)
    psd = np.ones((32, 201)) * np.arange(1, 33)[:, None]                     # channel c: flat power c
    spec = SpectrumData(freqs=freqs, psd=psd, fs=1000.0, channels=list(range(1, 33)))
    s = SpectrumElectrodeMap(spec)
    d = _by_channel(s.view)
    assert abs(d[1]["value"] - 5.0) < 1e-6 and abs(d[32]["value"] - 32 * 5.0) < 1e-6   # Alpha 8–13 Hz
    s.how.setCurrentText(RELATIVE)
    assert abs(_by_channel(s.view)[10]["value"] - 5.0) < 1e-6                         # 5 of 100 Hz
    assert np.allclose(band_values(spec, 8, 13, RELATIVE), 5.0)
    s.update_data(SpectrumData(freqs=freqs, psd=psd, fs=1000.0, channels=list(range(1, 33)), averaged=True))
    assert s.message.text() and not s.view.map.drawn
