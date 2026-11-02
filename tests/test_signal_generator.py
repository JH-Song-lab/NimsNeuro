"""Signal generator block: function-generator waveforms and modes, signals added per channel, the other
signal kinds (noise, line noise, spikes, events, artifacts) as other blocks see them, and its window."""
import os

import numpy as np
from scipy import signal

from nims.core import load_plugins
from nims.core.registry import PROCESSORS
from nims.core.warnings import collect
from nims.data import SignalData
from nims.processing.generator import signal_generator as G

load_plugins()
NAME = G.BLOCK_NAME
SPEC = PROCESSORS[NAME]


def S(kind, channels=None, on=True, **settings):
    return kind, channels, on, settings


def signals(*specs) -> list:
    out = []
    for kind, channels, on, settings in specs:
        s = G.new_signal(kind, out, **settings)
        s.channels, s.on = channels, on
        out.append(s)
    return out


def params(*specs, **rec) -> G.SignalGeneratorParams:
    rec = {"fs": 1000.0, "duration": 2.0, **rec}
    return G.SignalGeneratorParams(**rec, signals=G.format_signals(signals(*specs)))


def gen(*specs, **rec) -> SignalData:
    return SPEC.run(params(*specs, **rec), {})["out"]


def run(name, inputs, **kw):
    spec = PROCESSORS[name]
    from nims.core.params import from_dict
    return spec.run(from_dict(spec.params_cls, kw), inputs)


def expect_error(fn, *fragments):
    try:
        fn()
    except ValueError as e:
        for f in fragments:
            assert f in str(e), (f, str(e))
        return
    raise AssertionError("ValueError expected")


def t_of(x: SignalData) -> np.ndarray:
    return np.arange(x.n_samples) / x.fs


def test_defaults_and_stored_list():
    assert SPEC.inputs == {} and SPEC.category == "Generator" and SPEC.window == NAME
    p = G.SignalGeneratorParams()
    x = SPEC.run(p, {})["out"]
    assert x.data.shape == (4, 300000) and x.data.dtype == np.float32 and x.channels == [1, 2, 3, 4]
    np.testing.assert_allclose(x.data[3], 50 * np.sin(2 * np.pi * 10 * t_of(x)), atol=1e-3)   # one sine, all ch
    assert x.history[-1]["op"] == NAME and x.source["format"] == "generated"
    assert SPEC.describe(p) == [("Sine", "10 Hz 50 µV · all channels")]
    sigs = signals(S(G.NOISE, [1, 2, 3, 7]), S(G.WAVEFORM, None, False, shape=G.SQUARE, mode=G.AM))
    back = G.parse_signals(G.format_signals(sigs))
    assert back == sigs and [s.id for s in back] == [1, 2]
    assert G.parse_signals("not json") == [] and G.parse_signals('[{"kind": "Nope", "id": 1}]') == []
    expect_error(lambda: SPEC.run(G.SignalGeneratorParams(signals="{oops"), {}), "cannot be read")
    flat = gen()
    assert not flat.data.any() and SPEC.describe(params()) == [("signals", "none (flat)")]


def test_waveform_shapes_amplitude_offset_phase():
    def one(**w):
        return gen(S(G.WAVEFORM, freq_hz=5.0, amplitude=10.0, offset_uv=1.0, **w)).data[0]
    t = np.arange(2000) / 1000.0
    np.testing.assert_allclose(one(phase_deg=90.0), 1 + 10 * np.cos(2 * np.pi * 5 * t), atol=1e-4)
    sq = one(shape=G.SQUARE, duty_pct=25.0)
    assert set(np.round(sq, 4)) == {11.0, -9.0} and np.isclose(np.mean(sq > 1), 0.25, atol=0.01)
    assert sq[0] == 11.0                                                  # phase 0 = rising edge
    saw = one(shape=G.RAMP, symmetry_pct=100.0)
    assert abs(saw[0] - 1.0) < 1e-6 and saw[1] > saw[0]                   # starts at the middle, rising
    assert np.isclose(saw.max(), 11.0, atol=0.1) and np.isclose(saw.min(), -9.0, atol=0.1)
    tri = one(shape=G.RAMP, symmetry_pct=50.0)
    assert np.isclose(tri[50], 11.0, atol=1e-3) and np.isclose(tri[150], -9.0, atol=1e-3)  # quarter / 3 quarters
    pulse = one(shape=G.PULSE, width_ms=20.0)                              # 10 % of a 200 ms period
    assert np.isclose(np.mean(pulse > 1), 0.10, atol=0.01)
    soft = one(shape=G.PULSE, width_ms=40.0, edge_ms=10.0)
    assert np.sum((soft > -8.5) & (soft < 10.5)) > 50                      # sloped edges
    np.testing.assert_array_equal(one(shape=G.DC), np.ones(2000, np.float32))
    pp = gen(S(G.WAVEFORM, freq_hz=5.0, amplitude=20.0, amplitude_unit=G.PEAK_TO_PEAK)).data[0]
    assert np.isclose(pp.max(), 10.0, atol=1e-3)
    rms = gen(S(G.WAVEFORM, freq_hz=5.0, amplitude=10.0, amplitude_unit=G.RMS)).data[0]
    assert np.isclose(np.sqrt(np.mean(rms ** 2)), 10.0, rtol=1e-3)
    sq_rms = gen(S(G.WAVEFORM, shape=G.SQUARE, freq_hz=5.0, amplitude=10.0, amplitude_unit=G.RMS)).data[0]
    assert np.isclose(sq_rms.max(), 10.0, atol=1e-3)


def test_modulation_sweep_burst_and_on_time():
    fs = 10000.0
    t = np.arange(int(2 * fs)) / fs
    am = gen(S(G.WAVEFORM, freq_hz=200.0, amplitude=40.0, mode=G.AM, mod_hz=2.0, am_depth_pct=100.0),
             fs=fs).data[0]
    env = np.abs(signal.hilbert(am))[1000:-1000]
    assert np.isclose(env.max(), 40.0, rtol=0.02) and env.min() < 1.5              # 100 % depth: down to 0

    def inst_freq(x):
        return np.diff(np.unwrap(np.angle(signal.hilbert(x)))) * fs / (2 * np.pi)
    fm = inst_freq(gen(S(G.WAVEFORM, freq_hz=500.0, mode=G.FM, mod_hz=2.0, fm_dev_hz=100.0), fs=fs).data[0])
    assert 390 < np.percentile(fm[500:-500], 1) < 410 and 590 < np.percentile(fm[500:-500], 99) < 610
    fm_sq = inst_freq(gen(S(G.WAVEFORM, freq_hz=500.0, mode=G.FM, mod_shape=G.SQUARE, mod_hz=2.0, fm_dev_hz=100.0),
                          fs=fs).data[0])
    assert abs(np.median(fm_sq[500:2000]) - 600) < 2 and abs(np.median(fm_sq[3000:4500]) - 400) < 2
    pm = gen(S(G.WAVEFORM, freq_hz=100.0, amplitude=1.0, mode=G.PM, mod_hz=1.0, pm_dev_deg=90.0), fs=fs).data[0]
    np.testing.assert_allclose(pm, np.sin(2 * np.pi * (100 * t + 0.25 * np.sin(2 * np.pi * t))), atol=1e-4)

    for spacing in (G.LINEAR, G.LOG):
        sw = gen(S(G.WAVEFORM, mode=G.SWEEP, sweep_from_hz=10.0, sweep_to_hz=1000.0, sweep_s=1.0,
                   sweep_spacing=spacing), fs=fs).data[0]
        f, tt, sxx = signal.spectrogram(sw[:int(fs)], fs=fs, nperseg=512)
        peaks = f[sxx.argmax(axis=0)]
        assert peaks[0] < 80 and peaks[-1] > 750 and np.all(np.diff(peaks) >= -25), spacing
        mid = peaks[len(peaks) // 2]
        assert (mid > 400) if spacing == G.LINEAR else (mid < 250)     # log: half way = √(10·1000) Hz
        np.testing.assert_allclose(sw[:int(fs)], sw[int(fs):], atol=1e-3)  # repeats every sweep time

    burst = gen(S(G.WAVEFORM, freq_hz=50.0, amplitude=10.0, mode=G.BURST, burst_cycles=3, burst_interval_s=0.5),
                fs=fs).data[0]
    on = burst != 0
    assert np.isclose(on[:5000].sum(), 3 / 50 * fs, atol=3) and not on[700:5000].any()   # 60 ms, then quiet
    np.testing.assert_allclose(burst[5000:5600], burst[:600], atol=1e-4)                  # every 0.5 s

    gated = gen(S(G.WAVEFORM, freq_hz=10.0, amplitude=5.0, offset_uv=2.0, start_s=0.5, stop_s=1.5), fs=fs).data[0]
    assert not gated[:5000].any() and not gated[15000:].any()
    np.testing.assert_allclose(gated[5000:15000], 2 + 5 * np.sin(2 * np.pi * 10 * t[:10000]), atol=1e-4)


def test_signals_add_up_per_channel():
    x = gen(S(G.WAVEFORM, [1], freq_hz=7.0, amplitude=20.0),
            S(G.WAVEFORM, [2, 3], shape=G.SQUARE, freq_hz=3.0, amplitude=5.0),
            S(G.NOISE, None, rms_uv=4.0, common=True),
            S(G.WAVEFORM, [4], False, shape=G.DC, offset_uv=100.0))      # switched off
    t = t_of(x)
    noise = x.data[3]
    assert np.isclose(noise.std(), 4.0, rtol=0.1)
    np.testing.assert_allclose(x.data[0] - noise, 20 * np.sin(2 * np.pi * 7 * t), atol=1e-3)
    np.testing.assert_allclose(x.data[1], x.data[2])
    assert set(np.round(x.data[1] - noise, 3)) == {5.0, -5.0}
    # adding a signal leaves the others (and their random draws) unchanged
    more = gen(S(G.WAVEFORM, [1], freq_hz=7.0, amplitude=20.0),
               S(G.WAVEFORM, [2, 3], shape=G.SQUARE, freq_hz=3.0, amplitude=5.0),
               S(G.NOISE, None, rms_uv=4.0, common=True),
               S(G.WAVEFORM, [4], False, shape=G.DC, offset_uv=100.0),
               S(G.WAVEFORM, [4], shape=G.DC, offset_uv=1.0))
    np.testing.assert_allclose(more.data[:3], x.data[:3])
    np.testing.assert_allclose(more.data[3] - x.data[3], 1.0, atol=1e-5)
    with collect() as w:
        gen(S(G.NOISE, [2, 9]), S(G.NOISE, []))
    assert any("9 do not exist" in m for m in w.messages) and any("no channel ticked" in m for m in w.messages)
    assert SPEC.describe(params(S(G.NOISE, [2, 3, 4]), S(G.SPIKES, None, False))) == [
        ("Noise", "white 10 µV RMS · ch 2-4")]


def test_noise_colours_and_seed():
    x = gen(S(G.NOISE, rms_uv=10.0), duration=4.0)
    assert np.allclose(x.data.std(axis=1), 10.0, rtol=0.05)
    assert abs(np.corrcoef(x.data[0], x.data[1])[0, 1]) < 0.05                       # own noise per channel
    assert not np.array_equal(gen(S(G.NOISE), seed=1).data, gen(S(G.NOISE)).data)
    for color, ratio in ((G.PINK, 100), (G.BROWN, 10000)):
        y = gen(S(G.NOISE, color=color), duration=20.0).data[0]
        f, pxx = signal.welch(y, fs=1000.0, nperseg=2000)
        r = pxx[(f > 2) & (f < 4)].mean() / pxx[(f > 200) & (f < 400)].mean()
        assert ratio / 2.5 < r < ratio * 2.5, (color, r)                             # 100× freq: 1/f, 1/f²


def test_line_noise_removal_cleans_the_generated_hum():
    base = (S(G.WAVEFORM, freq_hz=7.0), S(G.NOISE))
    x = gen(*base, S(G.LINE, freq_hz=50.0, harmonics=3, amplitude_uv=40.0), duration=10.0, fs=2000.0)
    clean = gen(*base, duration=10.0, fs=2000.0)
    y = run("Line noise removal", {"in": x}, freq=50.0, harmonics=3)["out"]
    assert np.abs(y.data - clean.data)[:, 4000:-4000].max() < 5.0                   # hum gone, the rest kept
    with collect() as w:
        hum = gen(S(G.LINE, freq_hz=60.0, harmonics=20, amplitude_uv=30.0, falloff=False)).data[0]
    assert any("skipped" in m for m in w.messages)                                   # 540 Hz+ above Nyquist
    t = np.arange(2000) / 1000.0
    np.testing.assert_allclose(hum, sum(30 * np.sin(2 * np.pi * 60 * k * t) for k in range(1, 9)), atol=1e-3)


def test_spikes_are_found_by_spike_detection():
    x = gen(S(G.SPIKES, units=2, rate_hz=10.0, amplitude_uv=120.0), S(G.NOISE), fs=30000.0, duration=10.0)
    made = x.header["generated"]["spikes"]
    assert 0.85 * 4 * 2 * 10 * 10 < made < 1.05 * 4 * 2 * 10 * 10
    spec = PROCESSORS["Spike Detection"]
    found = spec.run(spec.params_cls(), {"in": x})["spikes"].n_spikes
    assert 0.9 * made <= found <= 1.02 * made, (made, found)
    alone = gen(S(G.SPIKES, [3], units=1, rate_hz=50.0, amplitude_uv=100.0), fs=30000.0).data
    assert not alone[:2].any() and np.isclose(np.median(np.sort(alone[2])[:50]), -100.0, rtol=1e-3)


def test_events_evoked_response_and_stim_artifact():
    x = gen(S(G.NOISE, rms_uv=2.0),
            S(G.EVENTS, [1, 2], alternate=True, interval_s=1.0, first_s=1.0, evoked_uv=30.0), duration=20.0)
    np.testing.assert_allclose(x.event_times, np.arange(1.0, 20.0))
    assert x.event_labels[:3] == ["stim", "sham", "stim"]
    ev = run("Events", {"in": x}, source="From recording")["out"]
    ep = run("Epochs", {"in": x, "events": ev}, before=0.1, after=0.3)["out"]
    stim = run("Epoch average", {"in": ep}, labels="stim")["out"]
    sham = run("Epoch average", {"in": ep}, labels="sham")["out"]
    t = stim.time()
    assert abs(t[stim.data[0].argmin()] - 0.03) < 0.003 and stim.data[0].min() < -25    # N30
    assert abs(t[stim.data[0].argmax()] - 0.08) < 0.005                                 # P80
    assert np.abs(sham.data).max() < 3 and np.abs(stim.data[2]).max() < 3              # no response / channel
    a = gen(S(G.EVENTS, evoked_uv=0.0, artifact_uv=800.0), fs=10000.0, duration=3.0).data[0]
    assert a[10000] == 800.0 and a[10002] == -800.0 and a[:10000].max() == 0.0
    j = gen(S(G.EVENTS, interval_s=0.5, first_s=0.25, jitter_ms=20.0, label="tone", evoked_uv=0.0), duration=10.0)
    d = j.event_times - (0.25 + 0.5 * np.arange(len(j.event_times)))
    assert len(j.event_times) == 20 and 0.005 < np.abs(d).max() <= 0.02 and set(j.event_labels) == {"tone"}


def test_spike_burst_after_stim_shows_in_psth():
    x = gen(S(G.SPIKES, units=1, rate_hz=2.0, burst_after_events=True), S(G.EVENTS, evoked_uv=0.0),
            fs=30000.0, duration=30.0)
    spk = PROCESSORS["Spike Detection"].run(PROCESSORS["Spike Detection"].params_cls(), {"in": x})["spikes"]
    ev = run("Events", {"in": x}, source="From recording")["out"]
    table = run("PSTH", {"spikes": spk, "events": ev})["table"].df
    rate = table.groupby("bin_start")["rate_hz"].mean()
    assert rate[(rate.index >= 0.0) & (rate.index < 0.03)].max() > 10 * rate[rate.index < 0].mean()


def test_artifacts_are_detected_by_artifact_rejection():
    import dataclasses
    x = gen(S(G.NOISE), S(G.ARTIFACTS, count=3, amplitude_uv=800.0), duration=20.0)
    spec = PROCESSORS["Artifact rejection"]
    y = spec.run(dataclasses.replace(spec.params_cls(), auto=True), {"in": x})["out"]
    assert 1 <= len(y.bad_intervals) <= 3
    pops = gen(S(G.ARTIFACTS, count=2, shape=G.POP, amplitude_uv=300.0, common=False), duration=20.0).data
    assert np.allclose(np.abs(pops).max(axis=1), 300.0, rtol=0.01)
    assert not np.array_equal(np.argmax(np.abs(pops[0])), np.argmax(np.abs(pops[1])))  # own times per channel


def test_errors_are_readable():
    expect_error(lambda: gen(S(G.WAVEFORM), S(G.WAVEFORM, freq_hz=600.0)), "signal 2 (Sine)", "600 Hz",
                 "below Nyquist")
    expect_error(lambda: gen(S(G.WAVEFORM, mode=G.SWEEP, sweep_to_hz=800.0)), "stop frequency")
    expect_error(lambda: gen(S(G.WAVEFORM, mode=G.SWEEP, sweep_from_hz=0.0, sweep_spacing=G.LOG)), "logarithmic")
    expect_error(lambda: gen(S(G.WAVEFORM, mode=G.FM, freq_hz=10.0, fm_dev_hz=20.0)), "FM deviation")
    expect_error(lambda: gen(S(G.WAVEFORM, mode=G.BURST, freq_hz=10.0, burst_cycles=20, burst_interval_s=1.0)),
                 "longer than the burst interval")
    expect_error(lambda: gen(S(G.WAVEFORM, shape=G.PULSE, freq_hz=100.0, width_ms=12.0)), "shorter than one period")
    expect_error(lambda: gen(S(G.LINE, freq_hz=60.0), fs=100.0), "line frequency")
    expect_error(lambda: gen(n_channels=256, fs=30000.0, duration=3600.0), "too large")
    expect_error(lambda: gen(fs=10.0, duration=0.1), "shorter than 2 samples")
    # a switched-off signal is not checked
    gen(S(G.WAVEFORM, None, False, freq_hz=600.0))


def test_preview_is_the_signal_alone():
    p = params(S(G.WAVEFORM, [2], shape=G.SQUARE, freq_hz=4.0), S(G.NOISE), S(G.SPIKES, [2], False),
               S(G.EVENTS, None, False, evoked_uv=10.0), fs=30000.0)
    sigs = G.parse_signals(p.signals)
    out = SPEC.run(p, {})["out"]
    t, y = G.preview(p, sigs, 1, 2)
    assert np.isclose(t[-1], 0.75, atol=1e-3)                                  # 3 cycles of 4 Hz
    noise = G.render(p, sigs, [2], only=2)[0][0]
    np.testing.assert_allclose(y, (out.data[1] - noise)[:len(y)], atol=1e-3)   # the square alone
    t, y = G.preview(p, sigs, 3, 2)                                            # switched off: still shown
    assert y.min() < -50 and len(t) == 30000
    t, y = G.preview(p, sigs, 4, 1)
    assert np.isclose(t[0], 0.8, atol=1e-3) and y.min() < -9                   # around the first event
    expect_error(lambda: G.preview(params(S(G.WAVEFORM, freq_hz=900.0)), G.parse_signals(
        params(S(G.WAVEFORM, freq_hz=900.0)).signals), 1, 1), "below Nyquist")


def test_generator_window_and_live_scope():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    import time
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QApplication
    from nims.gui.main_window.window import MainWindow
    from nims.gui.scopes.registry import SCOPES
    app = QApplication.instance() or QApplication([])

    def pump(cond, timeout=20.0):
        end = time.time() + timeout
        while time.time() < end:
            app.processEvents()
            if cond():
                return True
            time.sleep(0.02)
        return cond()

    w = MainWindow()
    try:
        menu = w.block_menus["processor"]
        assert NAME in [a.text() for m in menu.actions() if m.menu() and m.text() == "Generator"
                        for a in m.menu().actions()]
        node = w.add_processor(NAME)
        node.set_params(G.SignalGeneratorParams(fs=1000.0, duration=2.0))
        assert node.inputs() == {} and set(node.outputs()) == {"out"}
        sw = w.open_scope(node, next(s for s in SCOPES if s.name.startswith("Traces")), "out")
        assert pump(lambda: sw.updates >= 1 and sw.scope.data.data.shape == (4, 2000))

        w.on_double_click(node)
        win = w._viewer_windows[node.id]
        assert type(win).__name__ == "SignalGeneratorWindow"
        assert win.list.count() == 1 and win.current.kind == G.WAVEFORM
        visible = {n for n, c in win.form.controls.items() if not c.isHidden()}
        assert "freq_hz" in visible and "duty_pct" not in visible and "mod_hz" not in visible
        win.set_setting(shape=G.SQUARE, mode=G.AM)
        visible = {n for n, c in win.form.controls.items() if not c.isHidden()}
        assert {"duty_pct", "mod_hz", "am_depth_pct"} <= visible and "fm_dev_hz" not in visible
        assert G.parse_signals(node.params.signals)[0].settings.shape == G.SQUARE
        assert len(win.preview_data()[0]) > 100

        # add a noise on channel 2 only: the scope follows, the selection stays on the new signal
        s = win.add_signal(G.NOISE, rms_uv=20.0)
        win.set_channels([2])
        assert win.current is s and win.list.currentRow() == 1 and "ch 2" in win.list.item(1).text()
        assert pump(lambda: sw.scope.data is not None and sw.scope.data.data[1].std() > 15)
        assert node.spec.describe(node.params)[1] == ("Noise", "white 20 µV RMS · ch 2")
        win.list.item(0).setCheckState(Qt.Unchecked)                             # switch the square off
        assert not G.parse_signals(node.params.signals)[0].on
        assert pump(lambda: np.abs(sw.scope.data.data[0]).max() == 0)

        # recording settings: the channel ticks follow
        win.rec_controls["n_channels"].setValue(6)
        win._rec_finished("n_channels")
        assert node.params.n_channels == 6 and win.ticks.list.count() == 6
        assert pump(lambda: sw.scope.data.data.shape == (6, 2000))

        # undo comes back into the window (no merging of quick edits into one step here)
        w.history.coalesce_s = 0.0
        w.flush_history()
        win.remove()
        assert win.list.count() == 1 and len(G.parse_signals(node.params.signals)) == 1
        w.flush_history()
        w.undo()
        assert pump(lambda: win.list.count() == 2)
        win.select_signal(s.id)
        win.duplicate()
        sigs = G.parse_signals(node.params.signals)
        assert [x.kind for x in sigs] == [G.WAVEFORM, G.NOISE, G.NOISE] and len({x.id for x in sigs}) == 3
        assert pump(lambda: "Output: 6 channels" in win.result_text())
        win.close()
        sw.close()
    finally:
        w.dirty = False
        w.live.wait(5000)
        w.close()
        app.processEvents()
