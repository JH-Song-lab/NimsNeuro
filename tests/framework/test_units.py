"""Units of channel data: µV by default; kept through blocks, saving and loading; channels in another unit by id;
blocks that change the quantity say so (power, a.u., rad, a unit chosen in Expression); readers give channels that
are not voltages their file's unit; blocks whose settings are in µV warn about other units; windows show them."""
import os
import tempfile

import numpy as np

from nims.framework.core import load_plugins
from nims.framework.core.params import from_dict
from nims.framework.core.registry import PROCESSORS, units_from_electrodes
from nims.framework.core.warnings import collect
from nims.framework.datatype import EpochedData, SignalData

load_plugins()
FS = 1000.0


def run(block, inputs, **params):
    spec = PROCESSORS[block]
    with collect() as w:
        out = spec.run(from_dict(spec.params_cls, params), inputs)
    return out, w.messages


def sig(n_ch=4, n=4000, **kw):
    rng = np.random.default_rng(0)
    t = np.arange(n) / FS
    d = rng.normal(0, 5, (n_ch, n)) + 20 * np.sin(2 * np.pi * 10 * t)
    return SignalData(data=d.astype(np.float32), fs=FS, channels=list(range(1, n_ch + 1)), **kw)


def test_units_follow_the_channels_through_blocks_and_files():
    x = sig(channel_units={"4": "V"})
    assert x.units() == ["µV", "µV", "µV", "V"] and x.mixed_units()
    y = run("Frequency filter", {"in": x}, low=1.0, high=100.0)[0]["out"]
    assert y.units() == x.units()
    with tempfile.TemporaryDirectory() as tmp:
        p = os.path.join(tmp, "x.npz")
        y.save(p)
        assert SignalData.load(p).units() == x.units()
    picked = run("Channel editor", {"in": x}, groups="4, 1")[0]
    picked = next(iter(picked.values()))
    assert dict(zip(picked.channels, picked.units())) == {4: "V", 1: "µV"}
    other = sig(2, unit="a.u.")
    both, _ = run("Stitch (channels)", {"in": [sig(2), other]})
    assert both["out"].units() == ["µV", "µV", "a.u.", "a.u."]
    _, msgs = run("Stitch (time)", {"in": [sig(2), other]})
    assert any("units differ" in m for m in msgs)


def test_blocks_that_change_the_quantity_say_its_unit():
    x = sig(channel_units={"2": "V"})
    psd = run("Spectral analysis", {"in": x})[0]["psd"]
    assert psd.unit == "µV²/Hz" and psd.unit_of(2) == "V²/Hz"
    assert run("Whitening", {"in": x})[0]["out"].units() == ["a.u."] * 4
    h = run("Hilbert (amplitude & phase)", {"in": x})[0]
    assert h["phase"].unit == "rad" and h["amplitude"].units() == x.units()
    assert run("FastICA artifact removal", {"in": sig()})[0]["sources"].unit == "a.u."
    assert run("Expression", {"x": x}, formula="x ** 2", unit="µV²")[0]["out"].units() == ["µV²"] * 4
    assert run("Expression", {"x": x}, formula="x * 2")[0]["out"].units() == x.units()
    ep = EpochedData(data=np.random.default_rng(1).normal(size=(6, 2, 1000)).astype(np.float32), fs=FS,
                     channels=[1, 2], epoch_onsets=np.arange(6.0), t_pre=0.2)
    assert run("Epoch time-frequency", {"in": ep}, baseline="none")[0]["out"].unit == "µV²"
    assert run("Epoch time-frequency", {"in": ep})[0]["out"].unit == "%"   # (percent change: the default)
    assert run("Epoch time-frequency", {"in": ep}, baseline="dB")[0]["out"].unit == "dB"


def test_readers_give_channels_that_are_not_voltages_their_unit():
    x = sig(electrodes={"1": {"unit": "uV"}, "2": {"unit": "uV"}, "3": {"unit": "g"}, "4": {"unit": "none"}})
    assert units_from_electrodes(x).units() == ["µV", "µV", "g", "a.u."]
    acc = units_from_electrodes(sig(2, electrodes={"1": {"unit": "deg"}, "2": {"unit": "deg"}}))
    assert acc.unit == "deg" and not acc.channel_units
    with tempfile.TemporaryDirectory() as tmp:       # NIMS's own NWB keeps the units
        from nims.framework.core.registry import find_reader
        from nims.framework.datatype.lazy import close_files
        from nims.framework.io.writer_registry import write
        path = write(sig(channel_units={"3": "V"}, unit="a.u."), os.path.join(tmp, "x.nwb"))
        try:
            back = find_reader(path).func(path)
            back = back["out"] if isinstance(back, dict) else back
            assert back.unit == "a.u." and back.unit_of(3) == "V"
        finally:
            close_files()


def test_spike2_voltages_are_read_in_microvolts():
    """A Spike2 channel stored in mV (or V) is read in µV, as every reader does (it used to keep mV)."""
    import nims.modules.reader.spike2_smr as smr
    from nims.framework.datatype.lazy import close_files

    class Fake:
        header = {"signal_channels": np.array([("a", "mV", 1.0, "0"), ("b", "deg", 1.0, "1")],
                                              dtype=[("name", "U5"), ("units", "U5"), ("gain", "f8"), ("id", "U5")])}

        def get_signal_sampling_rate(self, stream_index):
            return 1000.0

        def get_signal_t_start(self, block_index, seg_index, stream_index):
            return 0.0

        def get_signal_size(self, block_index, seg_index, stream_index):
            return 100

        def get_analogsignal_chunk(self, block_index, seg_index, i_start, i_stop, stream_index):
            return np.ones((i_stop - i_start, 1))

    real = smr._open
    smr._open = lambda path: Fake()
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "rec.smr")
        open(path, "wb").close()
        try:
            x = units_from_electrodes(smr._signal(Fake(), path, 1000.0, [0, 1], None))
            assert np.allclose(np.asarray(x.data)[:, 0], [1000.0, 1.0]) and x.units() == ["µV", "deg"]
        finally:
            smr._open = real
            close_files()


def test_blocks_with_settings_in_microvolts_warn_about_other_units():
    x = sig(channel_units={"3": "V"})
    _, msgs = run("Spike Detection", {"in": x}, method="µV", mode="Low", low=-40.0)
    assert any("µV" in m and "3 (V)" in m for m in msgs)
    _, msgs = run("Spike Detection", {"in": sig()}, method="µV", mode="Low", low=-40.0)
    assert not any("not:" in m for m in msgs)
    _, msgs = run("Saturation blanking", {"in": x})
    assert any("the level" in m for m in msgs)


def test_windows_show_the_unit_of_the_channel():
    from helpers.qt import close_window, main_window, pump
    from nims.framework.graph import model as M
    mw = main_window()
    try:
        g = mw.graph
        d = g.add_node(M.DataNode())
        d.data = sig(channel_units={"2": "V"})
        v = g.add_node(M.ProcessorNode("Signal view", {}))
        g.connect(d, "out", v, "in")
        w = mw.open_viewer(v)
        assert pump(lambda: w.traces.data is not None, 10)
        tr = w.traces
        assert tr.spin.suffix() == "" and tr.scale_box.text() == "Scale"      # mixed: each row in its own unit
        tr.set_single(1)
        assert "(V)" in tr.plot.getAxis("left").labelText
        from nims.modlib.internal.widgets.measure import Point
        assert tr.measure._time_value(Point(2, 500))[1].endswith(" V")
    finally:
        close_window(mw)


def test_units_survive_the_file_formats_that_can_hold_them():
    """FIF and NWB keep a signal's units exactly; EDF keeps each channel's unit and does not scale a channel that is
    not a voltage (it used to read g / a.u. / rad as V: a million times too large); a channel subset in one other
    unit is labelled with it."""
    from nims.framework.core.registry import find_reader
    from nims.framework.datatype.lazy import close_files
    from nims.framework.io.writer_registry import write
    x = sig(channel_units={"2": "g", "3": "a.u.", "4": "rad"})
    with tempfile.TemporaryDirectory() as tmp:
        try:
            for ext in ("fif", "edf"):
                path = write(x, os.path.join(tmp, f"x.{ext}"))
                back = find_reader(path).func(path)
                back = back["out"] if isinstance(back, dict) else back
                assert back.units() == x.units(), (ext, back.units())
                np.testing.assert_allclose(np.asarray(back.data).max(axis=1), np.asarray(x.data).max(axis=1),
                                           rtol=1e-3, atol=1e-2)
        finally:
            close_files()
    picked = next(iter(run("Channel editor", {"in": sig(channel_units={"2": "V"})}, groups="2")[0].values()))
    assert picked.common_unit() == "V"
    assert run("Spectral analysis", {"in": picked})[0]["psd"].common_unit() == "V²/Hz"


def test_voltage_units_in_every_spelling_are_read_in_microvolts():
    from nims.framework.datatype import microvolt_factor
    assert [microvolt_factor(u) for u in ("Volts", "volt", "mV", "millivolts", "uV", "µV", "nanovolts")] ==         [1e6, 1e6, 1e3, 1e3, 1.0, 1.0, 1e-3]
    assert microvolt_factor("g") is None and microvolt_factor("") is None
    from nims.framework.core.registry import find_reader
    from nims.framework.datatype.lazy import close_files
    path = os.path.join(os.path.dirname(__file__), "..", "..", "testdata", "spike2", "File_spike2_1.smr")
    try:
        x = find_reader(path).func(path)
        x = x if isinstance(x, SignalData) else next(v for v in x.values() if isinstance(v, SignalData))
        assert x.common_unit() == "µV" and float(np.abs(np.asarray(x.data)).max()) > 1000   # file in volts
    finally:
        close_files()
