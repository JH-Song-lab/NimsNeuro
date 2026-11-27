"""Intan RHS: writer -> NIMS reader / vendored Intan loader round trips, header reproduction,
digital-input and stimulation events, clipping, padding of odd sample counts."""
import contextlib
import io
import os
import struct
import tempfile

import numpy as np

from nims.framework.core import load_plugins
from nims.framework.core.registry import find_reader
from nims.framework.core.warnings import collect
from nims.framework.datatype import EventData, SignalData
from nims.modules.reader.intan_rhs import read_intan_header, read_rhs
from nims.modlib.external import importrhsutilities as vendor
from nims.framework.io.writer_registry import write

load_plugins()
STEP = 0.195
HALF = STEP / 2 + 1e-4
TMP = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)  # removed at exit


def signal(n_ch=4, n=12_345, fs=30000.0, t0=2.5, seed=0, **kw) -> SignalData:
    rng = np.random.default_rng(seed)
    kw = dict(dict(channels=[1, 2, 5, 7][:n_ch], channel_names=["a", "b", "", "d"][:n_ch],
                   bad_intervals=[[2.6, 2.7]], bad_channels=[5], history=[{"op": "Bandpass", "low": 300}],
                   source={"format": "npz", "name": "x.npz", "path": "x.npz"}), **kw)
    return SignalData(data=(rng.normal(size=(n_ch, n)) * 80).astype(np.float32), fs=fs, t0=t0, **kw)


def vendor_load(path):
    with contextlib.redirect_stdout(io.StringIO()):
        return vendor.load_file(path)[0]


def header_of(path):
    with open(path, "rb") as fh:
        return read_intan_header(fh)


def file_bytes(path):
    with open(path, "rb") as fh:
        return fh.read()


def written(x, name="rec.rhs", **kw):
    tmp = tempfile.mkdtemp(dir=TMP.name)
    with collect() as w:
        p = write(x, os.path.join(tmp, name), **kw)
    return p, w.messages


def test_roundtrip_data_and_metadata():
    x = signal()
    p, warnings = written(x)
    assert warnings == []
    y = find_reader(p).func(p)
    assert y.data.shape == x.data.shape and y.data.dtype == np.float32
    assert np.abs(y.data - x.data).max() <= HALF  # 0.195 µV/bit quantization
    assert y.fs == x.fs and abs(y.t0 - x.t0) < 1e-12
    assert y.channels == x.channels and y.channel_names == x.channel_names
    assert y.history == x.history and y.bad_intervals == x.bad_intervals and y.bad_channels == x.bad_channels
    assert y.header["original_source"] == x.source and y.header["notes"]["note3"] == ""  # not a user note
    assert y.n_events == 0
    info = find_reader(p).probe(p)
    assert info["summary"] == y.summary() and info["header"]["channel_names"] == x.channel_names


def test_vendor_loader_reads_the_file():
    x = signal(n=1000, t0=1.0)
    p, _ = written(x)
    r = vendor_load(p)
    amp = np.asarray(r["amplifier_data"])
    assert amp.shape == (4, 1024)  # padded to whole 128-sample blocks
    assert np.abs(amp[:, :1000] - x.data).max() <= HALF
    np.testing.assert_array_equal(amp[:, 1000:], np.repeat(amp[:, 999:1000], 24, axis=1))  # last value repeated
    np.testing.assert_allclose(r["t"], 1.0 + np.arange(1024) / 30000.0)
    assert [c["custom_channel_name"] for c in r["amplifier_channels"]] == ["a", "b", "A-002", "d"]
    assert [c["native_channel_name"] for c in r["amplifier_channels"]] == ["A-000", "A-001", "A-002", "A-003"]
    assert r["frequency_parameters"]["amplifier_sample_rate"] == 30000.0
    assert r["notes"]["note3"].startswith("NIMS:") and not np.any(r["stim_data"])
    assert "board_dig_in_channels" not in r and "dc_amplifier_data" not in r


def test_events_roundtrip():
    fs, t0 = 20000.0, 3.0
    times = [3.01, 3.02, 3.02005, 3.0201, 3.03, 3.0302, 3.04, 3.05, 99.0, 3.0, 3.06]
    labels = ["DIN1", "DIN1", "DIN1", "DIN1", "stim", "stim", "stim", "tone", "DIN2", "DIN16", "stim"]
    chans = [None, None, None, None, 5, 5, 2, None, None, None, 42]  # channel 42 is not in the recording
    x = signal(fs=fs, t0=t0, n=2000, events=EventData(np.array(times), labels=labels, channels=chans))
    p, warnings = written(x)
    assert warnings == []
    y = read_rhs(p)
    key = lambda e: (str(e[1]), str(e[2]), e[0])  # noqa: E731
    got = sorted(zip(np.round(y.events.times, 9), y.events.labels, y.events.event_channels), key=key)
    want = sorted(zip(np.round(times, 9), labels, chans), key=key)
    assert [(s, c) for _, s, c in got] == [(s, c) for _, s, c in want]  # labels and channels come back
    assert np.abs(np.array([t for t, _, _ in got]) - np.array([t for t, _, _ in want])).max() <= 0.5 / fs + 1e-9
    # what Intan tools see: digital input bits and stimulation markers
    r = vendor_load(p)
    din = {c["native_channel_name"]: r["board_dig_in_data"][i] for i, c in enumerate(r["board_dig_in_channels"])}
    assert sorted(din) == ["DIGITAL-IN-01", "DIGITAL-IN-16"]
    assert list(np.flatnonzero(din["DIGITAL-IN-01"])) == [200, 400, 402]  # 3.02005 is adjacent to 3.02: kept in the note
    assert list(np.flatnonzero(din["DIGITAL-IN-16"])) == [0]
    stim = np.asarray(r["stim_data"])
    assert list(np.flatnonzero(stim[2])) == [600] and list(np.flatnonzero(stim[1])) == [800]  # ids 5 and 2
    assert np.isclose(stim[2, 600], r["stim_parameters"]["stim_step_size"] * 1e6)  # one step (µA)
    # only the events that are not digital / stim samples ride in the note
    note = r["notes"]["note3"]
    assert '"tone"' in note and '"DIN2"' in note and '"stim", 0.0, "", 42]' in note and '"stim", 0.0, "", 5]' in note
    assert '"DIN16"' not in note


def test_renamed_digital_input_keeps_its_name():
    x = signal(n=1000, events=EventData(np.array([2.501, 2.502]), labels=["DIN2", "DIN2"]))
    y = read_rhs(written(x)[0])
    rec = next(r for g in y.header["intan"]["groups"] for r in g["channels"] if r[4] == 5)
    assert rec[0] == "DIGITAL-IN-02" and y.events.labels == ["DIN2", "DIN2"]
    rec[1] = "camera"  # renamed in RHX: events carry the custom name
    y.events = EventData(y.events.times, labels=["camera", "camera"])
    z = read_rhs(written(y, "b.rhs")[0])
    assert z.events.labels == ["camera", "camera"] and np.allclose(z.events.times, y.events.times)
    assert z.header["board_dig_in_channels"] == ["camera"] and "camera" not in z.header["intan"]["notes"][2]


def test_reader_events_from_recorded_stim_and_din():
    """Real-looking stimulation: biphasic pulses with an interphase gap count once per pulse."""
    x = signal(n_ch=2, n=3000, fs=30000.0, t0=0.0, channels=[1, 2], channel_names=["", ""], bad_intervals=[],
               bad_channels=[])
    p, _ = written(x)
    h = header_of(p)
    raw = bytearray(file_bytes(p))
    n_ch = 2
    block = 4 * 128 + 2 * (2 * n_ch * 128)  # t + amp + stim (no DC, no digital in)

    def set_stim(ch, k, value):
        b, s = divmod(k, 128)
        off = h["header_bytes"] + b * block + 4 * 128 + 2 * n_ch * 128 + 2 * (ch * 128 + s)
        raw[off:off + 2] = struct.pack("<H", value)

    for start in (100, 1000):  # cathodic 10 samples, 5-sample gap, anodic 10 samples (polarity bit 8)
        for k in range(start, start + 10):
            set_stim(1, k, 0x100 | 20)
        for k in range(start + 15, start + 25):
            set_stim(1, k, 20)
    set_stim(1, 2000, 1 << 13)  # amp settle flag only: no current, no event
    set_stim(0, 1500, 3)
    with open(p, "wb") as fh:
        fh.write(raw)
    y = read_rhs(p)
    assert y.events.labels == ["stim"] * 3 and y.events.event_channels == [2, 2, 1]
    np.testing.assert_allclose(y.events.times, [100 / 30000, 1000 / 30000, 1500 / 30000])


def test_rhs_to_rhs_keeps_header():
    x = signal(n_ch=3, n=5000, channels=[1, 2, 3], channel_names=["a", "b", "c"], bad_channels=[])
    y = read_rhs(written(x)[0])
    h = y.header["intan"]
    h["notes"] = ["first note", "second", ""]
    h.update(notch_filter_mode=2, desired_upper_bandwidth=6000.0, stim_step_size=2e-6, eval_board_mode=14,
             reference_channel="A-001", version=[3, 5])
    h["groups"][0]["channels"][1][13:15] = [123456.0, -45.5]  # impedance
    h["groups"].insert(0, {"name": "Port Z", "prefix": "Z", "enabled": 0, "n_channels": 0, "n_amp": 0,
                           "channels": []})
    p2 = written(y, "b.rhs")[0]
    z = read_rhs(p2)
    hz = z.header["intan"]
    for k in ("notes", "notch_filter_mode", "stim_step_size", "eval_board_mode", "reference_channel", "version",
              "groups", "sample_rate", "actual_dsp_cutoff_frequency"):
        assert hz[k] == (np.float32(h[k]).item() if isinstance(h[k], float) else h[k]), k
    assert z.header["frequency_parameters"]["notch_filter_frequency"] == 60
    assert z.header["notes"]["note1"] == "first note"
    assert np.abs(z.data - x.data).max() <= HALF and z.channel_names == ["a", "b", "c"]
    # saving the unchanged signal again gives the same header and data bytes (note 3 names the new source)
    p3 = written(z, "c.rhs")[0]
    h2, h3 = header_of(p2), header_of(p3)
    assert file_bytes(p2)[h2.pop("header_bytes"):] == file_bytes(p3)[h3.pop("header_bytes"):]
    assert h2["notes"][2].startswith("NIMS:") and h3["notes"][2].startswith("NIMS:")
    h2["notes"][2] = h3["notes"][2] = ""
    assert h2 == h3
    # a channel subset keeps the layout: dropped channels stay as disabled records
    sub = z.derive(z.data[[0, 2]], channels=[1, 3], channel_names=["a", "c"])
    w = read_rhs(written(sub, "d.rhs")[0])
    assert w.channel_names == ["a", "c"] and w.channels == [1, 3]
    recs = [r for g in w.header["intan"]["groups"] for r in g["channels"]]
    assert [(r[1], r[5]) for r in recs] == [("a", 1), ("b", 0), ("c", 1)]
    # renamed / reordered channels get a fresh layout
    rev = z.derive(z.data[::-1], channels=[3, 2, 1], channel_names=["c", "b", "a"])
    v = read_rhs(written(rev, "e.rhs")[0])
    assert v.channel_names == ["c", "b", "a"] and v.header["intan"]["groups"][0]["name"] == "Port A"
    assert v.header["intan"]["stim_step_size"] == np.float32(2e-6).item()


def test_clipping_nan_and_user_note_warnings():
    x = signal(n=500)
    x.data[0, :10] = 7000.0
    x.data[1, 5:8] = -9000.0
    x.data[2, 3] = np.nan
    x.header = {"intan": read_rhs(written(signal(n=500))[0]).header["intan"]}
    x.header["intan"]["notes"][2] = "user note"
    p, warnings = written(x)
    assert any("13 samples" in m and "clipped" in m for m in warnings), warnings
    assert any("1 NaN/inf" in m for m in warnings), warnings
    assert any("note 3" in m for m in warnings), warnings
    y = read_rhs(p)
    assert y.data.shape == (4, 512)  # no sample count in the note: the padding stays
    assert np.allclose(y.data[0, :10], (65535 - 32768) * STEP) and np.allclose(y.data[1, 5:8], -32768 * STEP)
    assert y.data[2, 3] == 0.0 and y.header["notes"]["note3"] == "user note"
    assert y.channels == [1, 2, 3, 4] and y.history == []


def test_odd_sample_counts():
    for n in (1, 127, 128, 129, 300):
        x = signal(n_ch=2, n=n, t0=-0.5, seed=n)
        y = read_rhs(written(x)[0])
        assert y.data.shape == (2, n), n
        assert np.abs(y.data - x.data).max() <= HALF and abs(y.t0 + 0.5) < 1e-12


def test_errors():
    try:
        written(signal(t0=1e6))
        raise AssertionError("t0 beyond the int32 timestamps must fail")
    except ValueError as e:
        assert "timestamps" in str(e)
    try:
        written(signal(n=0))
        raise AssertionError("empty signal must fail")
    except ValueError as e:
        assert "empty" in str(e)


def test_old_version_notch_like_vendor():
    """Files from RHX < 3.0 recorded with a notch filter: the reader applies the vendor's notch."""
    x = signal(n_ch=2, n=3000, channel_names=["a", "b"], bad_intervals=[], bad_channels=[])
    x.data += (300 * np.sin(2 * np.pi * 60 * np.arange(3000) / 30000)).astype(np.float32)
    p, _ = written(x)
    raw = bytearray(file_bytes(p))
    raw[4:8] = struct.pack("<hh", 1, 2)   # version 1.2
    raw[46:48] = struct.pack("<h", 2)     # notch 60 Hz
    with open(p, "wb") as fh:
        fh.write(raw)
    y, r = read_rhs(p), vendor_load(p)
    assert y.data.shape == (2, 3000)
    np.testing.assert_allclose(y.data, np.asarray(r["amplifier_data"])[:, :3000], atol=1e-3)
    assert np.abs(y.data - x.data).max() > 10  # really filtered
